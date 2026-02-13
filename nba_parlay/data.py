"""NBA API data fetching: player lookup, game logs, splits, defense, schedule."""
from __future__ import annotations
import difflib
import logging
import statistics
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

from nba_api.stats.static import players, teams
from nba_api.stats.endpoints import (
    playergamelog, commonplayerinfo, commonteamroster,
    playerdashboardbygeneralsplits, playerdashboardbylastngames,
    leaguedashteamstats, scoreboardv2,
)
try:
    from nba_api.stats.endpoints import (
        playerdashptreb, playerdashptshots, playerdashptpass,
        leaguehustlestatsplayer, infographicfanduelplayer, fantasywidget,
        leagueseasonmatchups, leaguedashplayerstats,
    )
except ImportError:
    playerdashptreb = playerdashptshots = playerdashptpass = None
    leaguehustlestatsplayer = infographicfanduelplayer = fantasywidget = None
    leagueseasonmatchups = leaguedashplayerstats = None

try:
    from nba_api.stats.endpoints import (
        teamplayeronoffsummary,
        playerdashboardbyshootingsplits,
        gamerotation,
        leaguedashptdefend,
    )
except ImportError:
    teamplayeronoffsummary = None
    playerdashboardbyshootingsplits = None
    gamerotation = None
    leaguedashptdefend = None

try:
    from nba_api.stats.endpoints import (
        playerdashboardbyclutch,
        playerdashboardbygamesplits,
        playerestimatedmetrics,
        synergyplaytypes,
        scheduleleaguev2,
    )
except ImportError:
    playerdashboardbyclutch = None
    playerdashboardbygamesplits = None
    playerestimatedmetrics = None
    synergyplaytypes = None
    scheduleleaguev2 = None

try:
    from nba_api.stats.endpoints import playergamelogs
except ImportError:
    playergamelogs = None

try:
    from nba_api.stats.endpoints import boxscoresummaryv2
except ImportError:
    boxscoresummaryv2 = None

try:
    from nba_api.stats.endpoints import boxscoresummaryv3
except ImportError:
    boxscoresummaryv3 = None

from nba_parlay.config import SEASON, FALLBACK_SEASON, SEASON_TYPE, PROPS, REQ_DELAY
from nba_parlay.console import ok, warn, err, pr, rule, _use_rich, RichPrompt, box, Table
from nba_parlay.utils import (
    get_api_kwargs, safe_float, is_valid, is_quit, today_str, get_all_teams,
)
from nba_parlay.cache import api_counter, _try_endpoint, cache_get, cache_set
from nba_parlay.models import (
    PlayerCandidate, PlayerInfo, InjuryContext, TeamDefense, GameInfo,
    HustleStats, ShotProfile, ReboundProfile, OnOffImpact,
    VsOpponentStats, TeammateAbsence, TeammateAbsenceContext,
    OpponentAbsenceContext, ScheduleDensity, PlayTypeProfile,
)

log = logging.getLogger("nba_parlay")

# --- Player lookup ---

def find_player(query: str, limit: int = 8) -> List[PlayerCandidate]:
    q = query.strip()
    if not q:
        return []
    found = players.find_players_by_full_name(q)
    scored = []
    ql = q.lower()
    pool = found if found else players.get_players()
    for p in pool:
        full = p.get("full_name", "")
        sc = difflib.SequenceMatcher(None, ql, full.lower()).ratio()
        if found or sc >= 0.50:
            scored.append(PlayerCandidate(
                int(p["id"]), full, bool(p.get("is_active", False)), sc
            ))
    scored.sort(key=lambda x: (not x.is_active, -x.score, x.full_name))
    return scored[:limit]


def select_player(query: str) -> Optional[PlayerCandidate]:
    cands = find_player(query)
    if not cands:
        err(f"No player found for '{query}'")
        return None
    if len(cands) == 1:
        return cands[0]
    if _use_rich():
        rule("Multiple matches")
        t = Table(box=box.SIMPLE_HEAVY, header_style="bold magenta")
        t.add_column("#", justify="right", style="bold")
        t.add_column("Player", style="white")
        for i, c in enumerate(cands, 1):
            t.add_row(str(i), c.full_name)
        pr(t)
        sel = (RichPrompt.ask("[bold cyan]#[/bold cyan] (Enter=1)", default="1") or "1").strip()
    else:
        for i, c in enumerate(cands, 1):
            print(f"  {i}) {c.full_name}")
        sel = input("# (Enter=1): ").strip() or "1"
    if is_quit(sel):
        return None
    try:
        idx = int(sel)
        if 1 <= idx <= len(cands):
            return cands[idx - 1]
    except ValueError:
        pass
    return cands[0]


# --- Player info (cached in-session) ---

_player_info_cache: Dict[int, PlayerInfo] = {}


def fetch_player_info(pid: int) -> PlayerInfo:
    if pid in _player_info_cache:
        return _player_info_cache[pid]
    info = PlayerInfo(player_id=pid, full_name="Unknown")
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dfs = commonplayerinfo.CommonPlayerInfo(
            player_id=pid, **get_api_kwargs()
        ).get_data_frames()
        if dfs and not dfs[0].empty:
            r = dfs[0].iloc[0]
            info.full_name = r.get('DISPLAY_FIRST_LAST', 'Unknown')
            info.team_id = int(r['TEAM_ID']) if pd.notna(r.get('TEAM_ID')) else None
            info.team_name = r.get('TEAM_NAME')
            info.team_abbr = r.get('TEAM_ABBREVIATION')
            info.position = r.get('POSITION')
            info.height = r.get('HEIGHT')
            info.weight = r.get('WEIGHT')
            info.experience = int(r['SEASON_EXP']) if pd.notna(r.get('SEASON_EXP')) else None
            info.jersey = r.get('JERSEY')
            if pd.notna(r.get('BIRTHDATE')):
                try:
                    info.age = (datetime.now() - pd.to_datetime(r['BIRTHDATE'])).days // 365
                except (ValueError, TypeError):
                    pass
    except (ConnectionError, TimeoutError) as e:
        warn(f"Player info network error: {e}")
    except Exception as e:
        warn(f"Player info error: {e}")
    _player_info_cache[pid] = info
    return info


# --- Game log ---

def fetch_game_log(pid: int, season: str = SEASON) -> Tuple[pd.DataFrame, str]:
    kw = get_api_kwargs()
    for szn in [season, FALLBACK_SEASON]:
        try:
            time.sleep(REQ_DELAY)
            api_counter.tick()
            dfs = playergamelog.PlayerGameLog(
                player_id=pid, season=szn,
                season_type_all_star=SEASON_TYPE, **kw
            ).get_data_frames()
            if dfs and not dfs[0].empty:
                df = dfs[0].copy()
                if "GAME_DATE" in df.columns:
                    df["_dt_"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
                    df = df.sort_values("_dt_", ascending=False).drop(columns=["_dt_"])
                return df, szn
        except (ConnectionError, TimeoutError) as e:
            warn(f"Game log network error ({szn}): {e}")
        except Exception as e:
            warn(f"Game log error ({szn}): {e}")
    return pd.DataFrame(), season


# --- General splits ---

def fetch_general_splits(pid: int, season: str = SEASON) -> dict:
    data = {}
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dash = playerdashboardbygeneralsplits.PlayerDashboardByGeneralSplits(
            player_id=pid, season=season, season_type_playoffs=SEASON_TYPE,
            per_mode_detailed="PerGame", **get_api_kwargs()
        )
        for rs in dash.get_dict().get('resultSets', []):
            if rs.get('rowSet'):
                df = pd.DataFrame(rs['rowSet'], columns=rs['headers'])
                data[rs.get('name', '')] = df
    except (ConnectionError, TimeoutError) as e:
        warn(f"Splits network error: {e}")
    except Exception as e:
        warn(f"Splits error: {e}")
    return data


# --- Injury / absence detection ---

def detect_injury_context(game_log: pd.DataFrame) -> InjuryContext:
    ctx = InjuryContext()
    if game_log.empty or "GAME_DATE" not in game_log.columns:
        return ctx

    dates = pd.to_datetime(game_log["GAME_DATE"], errors="coerce").dropna().tolist()
    if not dates:
        return ctx

    ctx.days_since_last_game = (datetime.now() - dates[0]).days

    for i in range(len(dates) - 1):
        gap = (dates[i] - dates[i + 1]).days
        if gap > 7:
            # Only flag as "returning from absence" if they've played
            # fewer than 5 games since coming back — beyond that the rust
            # has worn off and the recent game log already reflects their
            # current level.
            if i < 5:
                ctx.is_returning_from_absence = True
                ctx.absence_length_days = gap
                ctx.games_since_return = i
                ctx.flags.append(
                    f"\u00a73 RUST: {gap}-day absence detected, only {i} game(s) back"
                )
            break

    if "MIN" in game_log.columns:
        mins = pd.to_numeric(game_log["MIN"], errors="coerce").dropna().head(8).tolist()
        if len(mins) >= 4:
            recent_3 = mins[:3]
            older_3 = mins[3:6] if len(mins) >= 6 else mins[3:]
            if older_3 and statistics.mean(recent_3) > statistics.mean(older_3) + 3:
                if min(older_3) < 25:
                    ctx.minutes_ramp_detected = True
                    ctx.flags.append(
                        f"\u00a73 MINUTES RAMP: Recent {statistics.mean(recent_3):.0f} MPG "
                        f"up from {statistics.mean(older_3):.0f} \u2014 still ramping"
                    )

    if "MATCHUP" in game_log.columns:
        matchups = game_log["MATCHUP"].dropna().head(20).tolist()
        team_abbrs = set()
        for m in matchups:
            parts = str(m).split()
            if parts:
                team_abbrs.add(parts[0])
        if len(team_abbrs) > 1:
            ctx.trade_detected = True
            recent_team = str(matchups[0]).split()[0] if matchups else "?"
            old_teams = team_abbrs - {recent_team}
            ctx.pre_trade_team = ", ".join(old_teams)
            ctx.flags.append(
                f"\u00a73 TRADE: Player was on {ctx.pre_trade_team} earlier this season. "
                f"Pre-trade games may not reflect current role."
            )

    return ctx


# --- Team defense ---

def fetch_team_defense(season: str = SEASON) -> dict:
    kw = get_api_kwargs()
    for szn in [season, FALLBACK_SEASON]:
        try:
            time.sleep(REQ_DELAY)
            api_counter.tick()
            dfs = leaguedashteamstats.LeagueDashTeamStats(
                season=szn, season_type_all_star=SEASON_TYPE,
                measure_type_detailed_defense="Opponent",
                per_mode_detailed="PerGame", **kw
            ).get_data_frames()
            if dfs and not dfs[0].empty:
                out = {}
                for _, r in dfs[0].iterrows():
                    tid = int(r.get('TEAM_ID', 0))
                    out[tid] = TeamDefense(
                        team_id=tid,
                        team_abbr=r.get('TEAM_ABBREVIATION', ''),
                        def_rating=safe_float(r.get('DEF_RATING', 110.0)),
                        opp_pts=safe_float(r.get('OPP_PTS', 114.0)),
                        opp_reb=safe_float(r.get('OPP_REB', 44.0)),
                        opp_ast=safe_float(r.get('OPP_AST', 26.0)),
                        opp_3pm=safe_float(r.get('OPP_FG3M', 13.0)),
                        opp_tov=safe_float(r.get('OPP_TOV', 14.0)),
                        opp_stl=safe_float(r.get('OPP_STL', 8.0)),
                        pace=safe_float(r.get('PACE', 100.0)),
                    )
                return out
        except (ConnectionError, TimeoutError) as e:
            warn(f"Team defense network error ({szn}): {e}")
        except Exception as e:
            warn(f"Team defense error ({szn}): {e}")
    return {}


def fetch_team_defense_l10(season: str = SEASON) -> dict:
    kw = get_api_kwargs()
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dfs = leaguedashteamstats.LeagueDashTeamStats(
            season=season, season_type_all_star=SEASON_TYPE,
            measure_type_detailed_defense="Opponent",
            per_mode_detailed="PerGame",
            last_n_games=10, **kw
        ).get_data_frames()
        if dfs and not dfs[0].empty:
            out = {}
            for _, r in dfs[0].iterrows():
                tid = int(r.get('TEAM_ID', 0))
                out[tid] = TeamDefense(
                    team_id=tid,
                    team_abbr=r.get('TEAM_ABBREVIATION', ''),
                    def_rating=safe_float(r.get('DEF_RATING', 110.0)),
                    opp_pts=safe_float(r.get('OPP_PTS', 114.0)),
                    opp_reb=safe_float(r.get('OPP_REB', 44.0)),
                    opp_ast=safe_float(r.get('OPP_AST', 26.0)),
                    opp_3pm=safe_float(r.get('OPP_FG3M', 13.0)),
                    opp_tov=safe_float(r.get('OPP_TOV', 14.0)),
                    opp_stl=safe_float(r.get('OPP_STL', 8.0)),
                    pace=safe_float(r.get('PACE', 100.0)),
                )
            return out
    except Exception as e:
        log.debug(f"L10 defense fetch failed: {e}")
    return {}


# --- Today's games ---

def fetch_todays_games() -> List[GameInfo]:
    games = []
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        sb = scoreboardv2.ScoreboardV2(
            game_date=today_str(), league_id="00", **get_api_kwargs()
        )
        gh = next(
            (rs for rs in sb.get_dict().get('resultSets', [])
             if rs.get('name') == 'GameHeader'), None
        )
        if gh and gh.get('rowSet'):
            at = get_all_teams()
            for row in gh['rowSet']:
                rd = dict(zip(gh['headers'], row))
                g = GameInfo(
                    game_id=str(rd.get('GAME_ID', '')),
                    game_date=str(rd.get('GAME_DATE_EST', '')),
                    game_time=str(rd.get('GAME_STATUS_TEXT', '')),
                    game_status=str(rd.get('GAME_STATUS_TEXT', '')),
                    home_team_id=int(rd.get('HOME_TEAM_ID', 0)),
                    home_team_abbr='', home_team_name='',
                    away_team_id=int(rd.get('VISITOR_TEAM_ID', 0)),
                    away_team_abbr='', away_team_name='',
                    arena=rd.get('ARENA_NAME'),
                )
                if g.home_team_id in at:
                    g.home_team_abbr = at[g.home_team_id]['abbreviation']
                    g.home_team_name = at[g.home_team_id]['full_name']
                if g.away_team_id in at:
                    g.away_team_abbr = at[g.away_team_id]['abbreviation']
                    g.away_team_name = at[g.away_team_id]['full_name']
                games.append(g)
    except Exception as e:
        warn(f"Today's games error: {e}")
    return games


# --- Matchup history ---

def fetch_matchup_history(pid: int, opp_tid: int, season: str = SEASON) -> Tuple[int, Dict[str, float]]:
    if leagueseasonmatchups is None or opp_tid <= 0:
        return 0, {}
    dfs = _try_endpoint(leagueseasonmatchups.LeagueSeasonMatchups, [
        {"season": season, "season_type_playoffs": SEASON_TYPE,
         "off_player_id_nullable": pid, "def_team_id_nullable": opp_tid,
         "per_mode_simple": "PerGame"},
        {"season": season, "off_player_id_nullable": pid,
         "def_team_id_nullable": opp_tid, "per_mode_simple": "PerGame"},
    ], "matchup_all", {"pid": pid, "opp": opp_tid, "season": season}, age=24*3600)
    if not dfs:
        return 0, {}
    df = dfs[0]
    if df is None or df.empty:
        return 0, {}

    r = df.iloc[0]
    gp_col = "GP" if "GP" in df.columns else ("G" if "G" in df.columns else None)
    gp = int(float(r[gp_col])) if gp_col and pd.notna(r.get(gp_col)) else 0

    stats = {}
    col_map = {
        "PTS": ["PTS", "OFF_PLAYER_PTS"],
        "AST": ["AST", "OFF_PLAYER_AST"],
        "REB": ["REB", "OFF_PLAYER_REB"],
        "FG3M": ["FG3M", "OFF_PLAYER_FG3M"],
        "STL": ["STL", "OFF_PLAYER_STL"],
        "BLK": ["BLK", "OFF_PLAYER_BLK"],
        "TOV": ["TOV", "OFF_PLAYER_TOV"],
    }
    for stat_key, possible_cols in col_map.items():
        for col in possible_cols:
            if col in df.columns and pd.notna(r.get(col)):
                val = float(r[col])
                if is_valid(val):
                    stats[stat_key] = val
                    break
    return gp, stats


# --- Hustle stats (player tracking) ---

def fetch_hustle_stats(pid: int, season: str = SEASON) -> Optional[HustleStats]:
    """Fetch per-game hustle stats from player tracking data."""
    if leaguehustlestatsplayer is None:
        return None
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dfs = leaguehustlestatsplayer.LeagueHustleStatsPlayer(
            season=season, season_type_all_star=SEASON_TYPE,
            per_mode_time="PerGame", **get_api_kwargs()
        ).get_data_frames()
        if not dfs or dfs[0].empty:
            return None
        df = dfs[0]
        row = df[df["PLAYER_ID"] == pid]
        if row.empty:
            return None
        r = row.iloc[0]
        return HustleStats(
            contested_shots=safe_float(r.get("CONTESTED_SHOTS", 0)),
            contested_shots_2pt=safe_float(r.get("CONTESTED_SHOTS_2PT", 0)),
            contested_shots_3pt=safe_float(r.get("CONTESTED_SHOTS_3PT", 0)),
            deflections=safe_float(r.get("DEFLECTIONS", 0)),
            loose_balls_recovered=safe_float(r.get("LOOSE_BALLS_RECOVERED", 0)),
            charges_drawn=safe_float(r.get("CHARGES_DRAWN", 0)),
            screen_assists=safe_float(r.get("SCREEN_ASSISTS", 0)),
            box_outs=safe_float(r.get("BOX_OUTS", 0)),
        )
    except Exception as e:
        log.debug(f"Hustle stats fetch failed: {e}")
        return None


# --- Shot tracking (catch-shoot, pull-up, zones, defender distance) ---

def fetch_shot_profile(pid: int, team_id: int, season: str = SEASON) -> Optional[ShotProfile]:
    """Fetch detailed shot breakdown from player tracking."""
    if playerdashptshots is None or not team_id:
        return None
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = playerdashptshots.PlayerDashPtShots(
            player_id=pid, team_id=team_id,
            season=season, season_type_all_star=SEASON_TYPE,
            per_mode_simple="PerGame", **get_api_kwargs()
        ).get_dict()

        result_sets = {rs["name"]: rs for rs in raw.get("resultSets", [])}
        sp = ShotProfile()

        # GeneralShooting: Catch and Shoot vs Pull Up
        gen = result_sets.get("GeneralShooting")
        if gen and gen.get("rowSet"):
            gen_df = pd.DataFrame(gen["rowSet"], columns=gen["headers"])
            for _, row in gen_df.iterrows():
                kind = str(row.get("SHOT_TYPE", "")).strip()
                if "Catch" in kind and "Shoot" in kind:
                    sp.catch_shoot_fga = safe_float(row.get("FGA", 0))
                    sp.catch_shoot_fg_pct = safe_float(row.get("FG_PCT", 0))
                    sp.catch_shoot_fg3_pct = safe_float(row.get("FG3_PCT", 0))
                elif "Pull Up" in kind:
                    sp.pullup_fga = safe_float(row.get("FGA", 0))
                    sp.pullup_fg_pct = safe_float(row.get("FG_PCT", 0))
                    sp.pullup_fg3_pct = safe_float(row.get("FG3_PCT", 0))

        # ClosestDefenderShooting: open vs tight
        cdef = result_sets.get("ClosestDefenderShooting")
        if cdef and cdef.get("rowSet"):
            cdef_df = pd.DataFrame(cdef["rowSet"], columns=cdef["headers"])
            for _, row in cdef_df.iterrows():
                dist = str(row.get("CLOSE_DEF_DIST_RANGE", ""))
                if "6+" in dist or "Wide Open" in dist:
                    sp.open_fg_pct = safe_float(row.get("FG_PCT", 0))
                elif "0-2" in dist or "2-4" in dist or "Tight" in dist:
                    sp.tight_fg_pct = safe_float(row.get("FG_PCT", 0))

        # DribbleShooting: dribble tendencies
        drib = result_sets.get("DribbleShooting")
        if drib and drib.get("rowSet"):
            drib_df = pd.DataFrame(drib["rowSet"], columns=drib["headers"])
            for _, row in drib_df.iterrows():
                drange = str(row.get("DRIBBLE_RANGE", ""))
                if "0 Dribble" in drange:
                    sp.zero_dribble_fg_pct = safe_float(row.get("FG_PCT", 0))
                elif "7+" in drange:
                    sp.many_dribble_fg_pct = safe_float(row.get("FG_PCT", 0))

        return sp
    except Exception as e:
        log.debug(f"Shot profile fetch failed: {e}")
        return None


# --- Rebound tracking (contested/uncontested breakdown) ---

def fetch_rebound_profile(pid: int, team_id: int, season: str = SEASON) -> Optional[ReboundProfile]:
    """Fetch rebound tracking data: contested vs uncontested."""
    if playerdashptreb is None or not team_id:
        return None
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = playerdashptreb.PlayerDashPtReb(
            player_id=pid, team_id=team_id,
            season=season, season_type_all_star=SEASON_TYPE,
            per_mode_simple="PerGame", **get_api_kwargs()
        ).get_dict()

        result_sets = {rs["name"]: rs for rs in raw.get("resultSets", [])}
        rp = ReboundProfile()

        # OverallRebounding
        overall = result_sets.get("OverallRebounding")
        if overall and overall.get("rowSet"):
            ov_df = pd.DataFrame(overall["rowSet"], columns=overall["headers"])
            if not ov_df.empty:
                r = ov_df.iloc[0]
                rp.reb_chance_pct = safe_float(r.get("REB_CHANCE_PCT", 0))

        # NumContestedRebounding
        nc = result_sets.get("NumContestedRebounding")
        if nc and nc.get("rowSet"):
            nc_df = pd.DataFrame(nc["rowSet"], columns=nc["headers"])
            for _, row in nc_df.iterrows():
                kind = str(row.get("REB_NUM_CONTESTING_RANGE", ""))
                if "0" in kind:  # Uncontested
                    rp.uncontested_reb_pct = safe_float(row.get("REB_PCT", 0))
                elif any(n in kind for n in ["1", "2", "3+"]):
                    rp.contested_reb_pct += safe_float(row.get("REB_PCT", 0))
                    rp.contested_oreb += safe_float(row.get("OREB", 0))
                    rp.contested_dreb += safe_float(row.get("DREB", 0))

        return rp
    except Exception as e:
        log.debug(f"Rebound profile fetch failed: {e}")
        return None


# --- On/Off court impact ---

def fetch_on_off_impact(pid: int, team_id: int, season: str = SEASON) -> Optional[OnOffImpact]:
    """Fetch on/off court team stats split by player presence."""
    if teamplayeronoffsummary is None or not team_id:
        return None
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = teamplayeronoffsummary.TeamPlayerOnOffSummary(
            team_id=team_id, season=season,
            season_type_all_star=SEASON_TYPE,
            per_mode_detailed="PerGame", **get_api_kwargs()
        ).get_dict()

        result_sets = {rs["name"]: rs for rs in raw.get("resultSets", [])}
        impact = OnOffImpact()

        # On-court stats
        on_rs = result_sets.get("PlayersOnCourtTeamPlayerOnOffSummary")
        if on_rs and on_rs.get("rowSet"):
            on_df = pd.DataFrame(on_rs["rowSet"], columns=on_rs["headers"])
            prow = on_df[on_df["VS_PLAYER_ID"] == pid] if "VS_PLAYER_ID" in on_df.columns else pd.DataFrame()
            if prow.empty and "PLAYER_ID" in on_df.columns:
                prow = on_df[on_df["PLAYER_ID"] == pid]
            if not prow.empty:
                r = prow.iloc[0]
                impact.on_court_off_rating = safe_float(r.get("OFF_RATING", 0))
                impact.on_court_def_rating = safe_float(r.get("DEF_RATING", 0))
                impact.on_court_net_rating = safe_float(r.get("NET_RATING", 0))
                impact.on_court_pace = safe_float(r.get("PACE", 0))

        # Off-court stats
        off_rs = result_sets.get("PlayersOffCourtTeamPlayerOnOffSummary")
        if off_rs and off_rs.get("rowSet"):
            off_df = pd.DataFrame(off_rs["rowSet"], columns=off_rs["headers"])
            prow = off_df[off_df["VS_PLAYER_ID"] == pid] if "VS_PLAYER_ID" in off_df.columns else pd.DataFrame()
            if prow.empty and "PLAYER_ID" in off_df.columns:
                prow = off_df[off_df["PLAYER_ID"] == pid]
            if not prow.empty:
                r = prow.iloc[0]
                impact.off_court_off_rating = safe_float(r.get("OFF_RATING", 0))
                impact.off_court_def_rating = safe_float(r.get("DEF_RATING", 0))
                impact.off_court_net_rating = safe_float(r.get("NET_RATING", 0))
                impact.off_court_pace = safe_float(r.get("PACE", 0))

        # Only return if we got meaningful data
        if impact.on_court_off_rating > 0 or impact.on_court_net_rating != 0:
            return impact
        return None
    except Exception as e:
        log.debug(f"On/off impact fetch failed: {e}")
        return None


# --- Game rotation (recent minutes patterns from box scores) ---

def fetch_recent_rotation_minutes(pid: int, game_log: pd.DataFrame,
                                  n_games: int = 5) -> Optional[dict]:
    """Pull rotation data from recent games to understand minutes patterns.
    Returns dict with fourth_q_pct, avg_stints, crunch_time_mins."""
    if gamerotation is None or game_log.empty or "Game_ID" not in game_log.columns:
        return None
    try:
        game_ids = game_log["Game_ID"].dropna().head(n_games).tolist()
        if not game_ids:
            return None

        fourth_q_mins_list = []
        total_stints_list = []
        crunch_mins_list = []  # last 5 min of 4th quarter

        for gid in game_ids:
            time.sleep(REQ_DELAY)
            api_counter.tick()
            raw = gamerotation.GameRotation(
                game_id=str(gid), **get_api_kwargs()
            ).get_dict()
            for rs in raw.get("resultSets", []):
                if rs.get("rowSet"):
                    df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
                    prows = df[df["PERSON_ID"] == pid] if "PERSON_ID" in df.columns else pd.DataFrame()
                    if prows.empty:
                        continue
                    # Count stints
                    total_stints_list.append(len(prows))
                    # Measure 4th quarter and crunch time
                    for _, r in prows.iterrows():
                        in_t = safe_float(r.get("IN_TIME_REAL", 0)) / 10.0  # tenths of sec -> sec
                        out_t = safe_float(r.get("OUT_TIME_REAL", 0)) / 10.0
                        # 4th quarter is roughly 2160-2880 seconds (36-48 min)
                        if in_t >= 2160 or out_t >= 2160:
                            stint_in_4q = max(0, out_t - max(in_t, 2160))
                            fourth_q_mins_list.append(stint_in_4q / 60.0)
                        # Crunch time: last 5 minutes = 2580-2880 sec
                        if in_t >= 2580 or out_t >= 2580:
                            stint_crunch = max(0, out_t - max(in_t, 2580))
                            crunch_mins_list.append(stint_crunch / 60.0)
                    break  # found the player in this result set

        if not total_stints_list:
            return None

        return {
            "avg_stints": statistics.mean(total_stints_list),
            "fourth_q_min_avg": sum(fourth_q_mins_list) if fourth_q_mins_list else 0.0,
            "crunch_time_min_avg": sum(crunch_mins_list) if crunch_mins_list else 0.0,
            "games_sampled": len(total_stints_list),
        }
    except Exception as e:
        log.debug(f"Rotation fetch failed: {e}")
        return None


# --- Position defense (league-wide position vs stat) ---

_position_defense_cache: Dict[str, dict] = {}


def fetch_position_defense(season: str = SEASON) -> Dict[str, dict]:
    """Fetch league-wide defensive stats by position using LeagueDashPtDefend.
    Returns {position: {stat_key: factor}} where factor is vs-lg-avg ratio."""
    if leaguedashptdefend is None:
        return {}
    cache_key = f"posdef_{season}"
    if cache_key in _position_defense_cache:
        return _position_defense_cache[cache_key]
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dfs = leaguedashptdefend.LeagueDashPtDefend(
            season=season, season_type_all_star=SEASON_TYPE,
            defense_category="Overall", per_mode_simple="PerGame",
            **get_api_kwargs()
        ).get_data_frames()
        if not dfs or dfs[0].empty:
            return {}
        # This endpoint returns team-level position defense; aggregate by position
        # For now, cache the raw DataFrame for engine to use
        _position_defense_cache[cache_key] = {"_raw": dfs[0]}
        return _position_defense_cache[cache_key]
    except Exception as e:
        log.debug(f"Position defense fetch failed: {e}")
        return {}


# --- Player dashboard shooting splits (zone breakdown) ---

def fetch_shooting_splits(pid: int, season: str = SEASON) -> Optional[dict]:
    """Fetch zone-level shooting splits for shot quality analysis."""
    if playerdashboardbyshootingsplits is None:
        return None
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = playerdashboardbyshootingsplits.PlayerDashboardByShootingSplits(
            player_id=pid, season=season,
            season_type_all_star=SEASON_TYPE,
            per_mode_detailed="PerGame", **get_api_kwargs()
        ).get_dict()

        splits = {}
        for rs in raw.get("resultSets", []):
            if rs.get("rowSet"):
                df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
                splits[rs.get("name", "")] = df
        return splits if splits else None
    except Exception as e:
        log.debug(f"Shooting splits fetch failed: {e}")
        return None


# ============================================================================
# V12: DATA INTELLIGENCE FUNCTIONS
# ============================================================================

# --- VS Opponent: extract from existing game log (0 API calls) ---

def extract_vs_opponent_from_log(
    game_log: pd.DataFrame, opp_abbr: str, prop_key: str
) -> List[float]:
    """Filter the already-fetched game log for games vs a specific opponent.
    Returns list of stat values for those games (most recent first)."""
    if game_log.empty or "MATCHUP" not in game_log.columns or not opp_abbr:
        return []
    prop = PROPS.get(prop_key)
    if not prop:
        return []
    mask = game_log["MATCHUP"].apply(
        lambda m: opp_abbr.upper() in str(m).upper() if pd.notna(m) else False
    )
    opp_gl = game_log[mask]
    if opp_gl.empty:
        return []
    cols = prop["cols"]
    if prop["mode"] == "combo":
        if any(c not in opp_gl.columns for c in cols):
            return []
        return [float(v) for v in opp_gl[list(cols)].apply(
            pd.to_numeric, errors="coerce"
        ).sum(axis=1).dropna().tolist()]
    col = cols[0]
    if col not in opp_gl.columns:
        return []
    return [float(v) for v in pd.to_numeric(
        opp_gl[col], errors="coerce"
    ).dropna().tolist()]


# --- VS Opponent: fetch previous season (0-1 API calls) ---

def fetch_prev_season_vs_opponent(
    pid: int, opp_team_id: int, season: str = FALLBACK_SEASON
) -> pd.DataFrame:
    """Fetch game logs for a player vs a specific opponent from a previous season."""
    if playergamelogs is None or opp_team_id <= 0:
        return pd.DataFrame()
    cached = cache_get("prev_vs_opp", {"pid": pid, "opp": opp_team_id, "szn": season})
    if cached is not None:
        return cached
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dfs = playergamelogs.PlayerGameLogs(
            player_id_nullable=pid,
            opp_team_id_nullable=opp_team_id,
            season_nullable=season,
            season_type_nullable="Regular Season",
            **get_api_kwargs()
        ).get_data_frames()
        if dfs and not dfs[0].empty:
            cache_set("prev_vs_opp", {"pid": pid, "opp": opp_team_id, "szn": season}, dfs[0])
            return dfs[0]
    except Exception as e:
        log.debug(f"Prev season vs opponent fetch failed: {e}")
    cache_set("prev_vs_opp", {"pid": pid, "opp": opp_team_id, "szn": season}, pd.DataFrame())
    return pd.DataFrame()


def compute_vs_opponent_stats(
    current_values: List[float], prev_season_gl: pd.DataFrame,
    opp_abbr: str, overall_avg: float, prop_key: str
) -> Optional[VsOpponentStats]:
    """Compute combined vs-opponent stats from current + prev season data."""
    prop = PROPS.get(prop_key)
    if not prop:
        return None
    # Extract prev season values
    prev_values = []
    if not prev_season_gl.empty:
        cols = prop["cols"]
        if prop["mode"] == "combo":
            if all(c in prev_season_gl.columns for c in cols):
                prev_values = [float(v) for v in prev_season_gl[list(cols)].apply(
                    pd.to_numeric, errors="coerce"
                ).sum(axis=1).dropna().tolist()]
        else:
            col = cols[0]
            if col in prev_season_gl.columns:
                prev_values = [float(v) for v in pd.to_numeric(
                    prev_season_gl[col], errors="coerce"
                ).dropna().tolist()]

    all_values = current_values + prev_values
    if not all_values:
        return None

    avg = statistics.mean(all_values)
    vs = VsOpponentStats(
        opp_abbr=opp_abbr,
        games_played=len(all_values),
        games_this_season=len(current_values),
        games_prev_season=len(prev_values),
        avg=avg,
        median=statistics.median(all_values),
        stdev=statistics.pstdev(all_values) if len(all_values) >= 2 else 0.0,
        min_val=min(all_values),
        max_val=max(all_values),
        vs_overall_ratio=avg / overall_avg if overall_avg > 0 else 1.0,
        game_values=all_values[:10],
    )
    return vs


# --- Box score inactive players (for teammate/opponent absence) ---

def _team_abbr_from_id(team_id: int) -> str:
    """Resolve team abbreviation from team ID using static data."""
    try:
        at = get_all_teams()
        return at.get(team_id, {}).get("abbreviation", "")
    except Exception:
        return ""


def _fetch_inactive_v3(gid_str: str) -> Optional[List[Dict]]:
    """Try BoxScoreSummaryV3 for inactive players. Returns None on failure."""
    if boxscoresummaryv3 is None:
        return None
    try:
        akw = get_api_kwargs()
        summary = boxscoresummaryv3.BoxScoreSummaryV3(
            game_id=gid_str,
            proxy=akw.get("proxy"),
            headers=akw.get("headers"),
            timeout=akw.get("timeout", 30),
        )
        df = summary.inactive_players.get_data_frame()
        inactive_list = []
        if df is not None and not df.empty:
            for _, row in df.iterrows():
                tid = int(row.get("teamId", 0))
                inactive_list.append({
                    "player_id": int(row.get("personId", 0)),
                    "name": f"{row.get('firstName', '')} {row.get('familyName', '')}".strip(),
                    "team_id": tid,
                    "team_abbr": _team_abbr_from_id(tid),
                })
        return inactive_list
    except Exception as e:
        log.debug(f"V3 inactive fetch failed for {gid_str}: {e}")
        return None


def _fetch_inactive_v2(gid_str: str) -> Optional[List[Dict]]:
    """Fallback: BoxScoreSummaryV2 for inactive players. Returns None on failure."""
    if boxscoresummaryv2 is None:
        return None
    try:
        raw = boxscoresummaryv2.BoxScoreSummaryV2(
            game_id=gid_str, **get_api_kwargs()
        ).get_dict()
        inactive_list = []
        for rs in raw.get("resultSets", []):
            if rs.get("name") == "InactivePlayers" and rs.get("rowSet"):
                for row in rs["rowSet"]:
                    rd = dict(zip(rs["headers"], row))
                    inactive_list.append({
                        "player_id": int(rd.get("PLAYER_ID", 0)),
                        "name": f"{rd.get('FIRST_NAME', '')} {rd.get('LAST_NAME', '')}".strip(),
                        "team_id": int(rd.get("TEAM_ID", 0)),
                        "team_abbr": rd.get("TEAM_ABBREVIATION", ""),
                    })
                break
        return inactive_list
    except Exception as e:
        log.debug(f"V2 inactive fetch failed for {gid_str}: {e}")
        return None


def _fetch_inactive_for_game(gid_str: str) -> List[Dict]:
    """Fetch inactive players for one game: V3 first, V2 fallback."""
    result = _fetch_inactive_v3(gid_str)
    if result is not None:
        return result
    result = _fetch_inactive_v2(gid_str)
    if result is not None:
        return result
    return []


def fetch_game_inactive_players(game_ids: List[str]) -> Dict[str, List[Dict]]:
    """Fetch inactive player lists for multiple games. Aggressively cached (7-day TTL)."""
    if boxscoresummaryv3 is None and boxscoresummaryv2 is None:
        return {}
    result = {}
    INACTIVE_TTL = 7 * 24 * 3600  # 7 days — past game inactives never change
    for gid in game_ids:
        if not gid:
            continue
        gid_str = str(gid).strip()
        cached = cache_get("inactive", {"gid": gid_str}, age=INACTIVE_TTL)
        if cached is not None:
            result[gid_str] = cached
            continue
        time.sleep(REQ_DELAY)
        api_counter.tick()
        inactive_list = _fetch_inactive_for_game(gid_str)
        cache_set("inactive", {"gid": gid_str}, inactive_list)
        result[gid_str] = inactive_list
    return result


def fetch_today_inactive(game_id: str) -> List[Dict]:
    """Fetch inactive players for today's game. Short TTL (1 hour)."""
    if (boxscoresummaryv3 is None and boxscoresummaryv2 is None) or not game_id:
        return []
    gid_str = str(game_id).strip()
    cached = cache_get("today_inactive", {"gid": gid_str}, age=3600)
    if cached is not None:
        return cached
    time.sleep(REQ_DELAY)
    api_counter.tick()
    inactive_list = _fetch_inactive_for_game(gid_str)
    cache_set("today_inactive", {"gid": gid_str}, inactive_list)
    return inactive_list


# --- Team roster ---

_roster_cache: Dict[int, List[Dict]] = {}


def fetch_team_roster(team_id: int, season: str = SEASON) -> List[Dict]:
    """Fetch team roster. Cached in-session + 24h disk cache."""
    if team_id in _roster_cache:
        return _roster_cache[team_id]
    cached = cache_get("roster", {"tid": team_id, "szn": season}, age=24 * 3600)
    if cached is not None:
        _roster_cache[team_id] = cached
        return cached
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        dfs = commonteamroster.CommonTeamRoster(
            team_id=team_id, season=season, **get_api_kwargs()
        ).get_data_frames()
        if dfs and not dfs[0].empty:
            roster = []
            for _, r in dfs[0].iterrows():
                roster.append({
                    "player_id": int(r.get("PLAYER_ID", 0)),
                    "name": r.get("PLAYER", ""),
                    "position": r.get("POSITION", ""),
                    "jersey": r.get("NUM", ""),
                    "age": safe_float(r.get("AGE", 0)),
                    "exp": r.get("EXP", ""),
                })
            cache_set("roster", {"tid": team_id, "szn": season}, roster)
            _roster_cache[team_id] = roster
            return roster
    except Exception as e:
        log.debug(f"Team roster fetch failed: {e}")
    _roster_cache[team_id] = []
    return []


# --- Teammate absence computation ---

def compute_teammate_absence_context(
    pid: int, team_id: int, game_log: pd.DataFrame,
    inactive_map: Dict[str, List[Dict]], today_inactive: List[Dict],
    roster: List[Dict], prop_key: str
) -> Optional[TeammateAbsenceContext]:
    """Compute how absent teammates affect this player's production."""
    if game_log.empty or "Game_ID" not in game_log.columns:
        return None

    prop = PROPS.get(prop_key)
    if not prop:
        return None

    # Get our player's team's inactive players for today
    today_out_ids = {
        p["player_id"] for p in today_inactive
        if p.get("team_id") == team_id and p["player_id"] != pid
    }
    if not today_out_ids:
        return None

    # Build per-game stat values and game IDs
    game_ids = game_log["Game_ID"].dropna().head(15).tolist()
    cols = prop["cols"]
    if prop["mode"] == "combo":
        if any(c not in game_log.columns for c in cols):
            return None
        stat_vals = game_log[list(cols)].apply(
            pd.to_numeric, errors="coerce"
        ).sum(axis=1).dropna().head(15).tolist()
    else:
        col = cols[0]
        if col not in game_log.columns:
            return None
        stat_vals = pd.to_numeric(
            game_log[col], errors="coerce"
        ).dropna().head(15).tolist()

    if len(game_ids) != len(stat_vals):
        n = min(len(game_ids), len(stat_vals))
        game_ids = game_ids[:n]
        stat_vals = stat_vals[:n]

    if not game_ids:
        return None

    # For each teammate who is out today, find games they were also out
    roster_ids = {p["player_id"] for p in roster if p["player_id"] != pid}
    roster_map = {p["player_id"]: p for p in roster}
    absent_results = []

    for tm_id in today_out_ids:
        if tm_id not in roster_ids:
            continue
        tm_info = roster_map.get(tm_id, {})
        tm_name = tm_info.get("name", f"Player {tm_id}")

        games_without = []
        games_with = []
        for gid, val in zip(game_ids, stat_vals):
            gid_str = str(gid).strip()
            inactives_for_game = inactive_map.get(gid_str, [])
            inactive_ids = {p["player_id"] for p in inactives_for_game}
            if tm_id in inactive_ids:
                games_without.append(float(val))
            else:
                games_with.append(float(val))

        if not games_without or not games_with:
            continue

        avg_without = statistics.mean(games_without)
        avg_with = statistics.mean(games_with)
        delta = avg_without - avg_with
        delta_pct = delta / avg_with if avg_with > 0 else 0.0

        absent_results.append(TeammateAbsence(
            teammate_name=tm_name,
            teammate_id=tm_id,
            teammate_position=tm_info.get("position", ""),
            games_without=len(games_without),
            avg_without=round(avg_without, 1),
            avg_with=round(avg_with, 1),
            delta=round(delta, 1),
            delta_pct=round(delta_pct, 3),
        ))

    if not absent_results:
        return None

    # Compute combined adjustment — weighted by sample size
    from nba_parlay.utils import clamp
    total_weight = 0.0
    weighted_delta = 0.0
    for ta in absent_results:
        w = min(ta.games_without / 5.0, 1.0) * 0.15
        weighted_delta += ta.delta_pct * w
        total_weight += w

    combined_adj = 1.0 + clamp(weighted_delta, -0.10, 0.10)

    min_sample = min(ta.games_without for ta in absent_results)
    if min_sample >= 5:
        conf = "HIGH"
    elif min_sample >= 3:
        conf = "MEDIUM"
    else:
        conf = "LOW"

    flags = []
    if conf == "LOW":
        flags.append("Small sample — teammate absence impact may be unreliable")

    return TeammateAbsenceContext(
        absent_today=absent_results,
        combined_adj=round(combined_adj, 4),
        confidence=conf,
        flags=flags,
    )


# ============================================================================
# V12.4: CONTEXTUAL INTELLIGENCE — NEW ENDPOINTS
# ============================================================================

# --- Schedule density & travel ---

# City coordinates for travel distance estimation (approximate)
_TEAM_CITIES = {
    "ATL": (33.76, -84.39), "BOS": (42.37, -71.06), "BKN": (40.68, -73.97),
    "CHA": (35.23, -80.84), "CHI": (41.88, -87.63), "CLE": (41.50, -81.69),
    "DAL": (32.79, -96.81), "DEN": (39.75, -104.99), "DET": (42.34, -83.05),
    "GSW": (37.77, -122.39), "HOU": (29.75, -95.36), "IND": (39.76, -86.16),
    "LAC": (34.04, -118.27), "LAL": (34.04, -118.27), "MEM": (35.14, -90.05),
    "MIA": (25.78, -80.19), "MIL": (43.04, -87.92), "MIN": (44.98, -93.28),
    "NOP": (29.95, -90.08), "NYK": (40.75, -73.99), "OKC": (35.46, -97.52),
    "ORL": (28.54, -81.38), "PHI": (39.90, -75.17), "PHX": (33.45, -112.07),
    "POR": (45.53, -122.67), "SAC": (38.58, -121.50), "SAS": (29.43, -98.44),
    "TOR": (43.64, -79.38), "UTA": (40.77, -111.90), "WAS": (38.90, -77.02),
}

_ALTITUDE_TEAMS = {"DEN"}  # 5280+ ft


def _haversine_miles(lat1, lon1, lat2, lon2):
    """Approximate distance in miles between two lat/lon points."""
    R = 3959  # Earth radius in miles
    import math as _m
    dlat = _m.radians(lat2 - lat1)
    dlon = _m.radians(lon2 - lon1)
    a = _m.sin(dlat / 2) ** 2 + _m.cos(_m.radians(lat1)) * _m.cos(_m.radians(lat2)) * _m.sin(dlon / 2) ** 2
    return R * 2 * _m.atan2(_m.sqrt(a), _m.sqrt(1 - a))


def compute_schedule_density(
    game_log: pd.DataFrame, team_abbr: str, opp_abbr: str,
    is_home: bool, opp_game_log: Optional[pd.DataFrame] = None
) -> ScheduleDensity:
    """Compute schedule density, travel, and rest context from game log dates.
    Uses only data already in the game log — zero API calls."""
    sd = ScheduleDensity()
    if game_log.empty or "GAME_DATE" not in game_log.columns:
        return sd

    dates = pd.to_datetime(game_log["GAME_DATE"], errors="coerce").dropna().tolist()
    if not dates:
        return sd

    now = datetime.now()
    sd.rest_days_player = (now - dates[0]).days if dates else -1

    # Schedule density: count games in recent windows
    for d in dates:
        days_ago = (now - d).days
        if days_ago <= 4:
            sd.games_in_last_4_days += 1
        if days_ago <= 6:
            sd.games_in_last_6_days += 1
        if days_ago <= 7:
            sd.games_in_last_7_days += 1

    # Road trip / home stand detection from MATCHUP column
    if "MATCHUP" in game_log.columns:
        matchups = game_log["MATCHUP"].dropna().head(10).tolist()
        # Count consecutive home or away games
        consecutive_away = 0
        consecutive_home = 0
        for m in matchups:
            m_str = str(m)
            if "@" in m_str or "@ " in m_str:
                if consecutive_home == 0:
                    consecutive_away += 1
                else:
                    break
            else:
                if consecutive_away == 0:
                    consecutive_home += 1
                else:
                    break

        if consecutive_away >= 2:
            sd.is_road_trip = True
            sd.road_trip_length = consecutive_away
            sd.road_trip_game_number = consecutive_away
        if consecutive_home >= 2:
            sd.is_home_stand = True
            sd.home_stand_game_number = consecutive_home

    # Travel distance estimation
    team_pos = _TEAM_CITIES.get(team_abbr)
    opp_pos = _TEAM_CITIES.get(opp_abbr)
    if team_pos and opp_pos and not is_home:
        dist = _haversine_miles(team_pos[0], team_pos[1], opp_pos[0], opp_pos[1])
        if dist > 2000:
            sd.travel_cross_country = True
            sd.flags.append(f"Cross-country travel: ~{dist:.0f} miles")

    # Altitude detection
    playing_at = opp_abbr if not is_home else team_abbr
    if playing_at in _ALTITUDE_TEAMS and team_abbr not in _ALTITUDE_TEAMS:
        sd.is_altitude = True
        sd.flags.append("Playing at altitude (Denver, 5280 ft) as visitor")

    # Opponent rest days (from opponent game log if provided)
    if opp_game_log is not None and not opp_game_log.empty and "GAME_DATE" in opp_game_log.columns:
        opp_dates = pd.to_datetime(opp_game_log["GAME_DATE"], errors="coerce").dropna().tolist()
        if opp_dates:
            sd.rest_days_opponent = (now - opp_dates[0]).days
            if sd.rest_days_player >= 0 and sd.rest_days_opponent >= 0:
                sd.rest_advantage = sd.rest_days_player - sd.rest_days_opponent

    # Compute fatigue factor
    fatigue = 1.0
    if sd.games_in_last_4_days >= 3:
        fatigue *= 0.94
        sd.flags.append(f"3-in-4: {sd.games_in_last_4_days} games in 4 days — high fatigue")
    elif sd.games_in_last_6_days >= 4:
        fatigue *= 0.96
        sd.flags.append(f"4-in-6: {sd.games_in_last_6_days} games in 6 days — moderate fatigue")

    if sd.road_trip_game_number >= 4:
        fatigue *= 0.98
        sd.flags.append(f"Long road trip: game {sd.road_trip_game_number} — accumulated travel fatigue")

    if sd.travel_cross_country:
        fatigue *= 0.98

    if sd.is_altitude:
        fatigue *= 0.97

    sd.fatigue_factor = round(fatigue, 4)
    return sd


# --- Play Type Profile (Synergy) ---

def fetch_play_type_profile(pid: int, season: str = SEASON) -> Optional[PlayTypeProfile]:
    """Fetch Synergy play type breakdown for a player."""
    if synergyplaytypes is None:
        return None
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = synergyplaytypes.SynergyPlayTypes(
            player_id_nullable=pid,
            season=season,
            season_type_all_star=SEASON_TYPE,
            play_type_nullable="",
            type_grouping_nullable="offensive",
            per_mode_simple="PerGame",
            **get_api_kwargs()
        ).get_dict()

        ptp = PlayTypeProfile()
        for rs in raw.get("resultSets", []):
            if not rs.get("rowSet"):
                continue
            df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
            prow = df[df.get("PLAYER_ID", df.get("personId", pd.Series())) == pid] if not df.empty else pd.DataFrame()
            if prow.empty:
                # Try filtering by player ID column variants
                for col in ["PLAYER_ID", "personId", "PLAYER_NAME"]:
                    if col in df.columns:
                        prow = df[df[col] == pid] if col != "PLAYER_NAME" else pd.DataFrame()
                        if not prow.empty:
                            break
            if prow.empty:
                continue
            for _, row in prow.iterrows():
                pt = str(row.get("PLAY_TYPE", row.get("playType", ""))).strip().lower()
                freq = safe_float(row.get("POSS_PCT", row.get("frequency", 0)))
                ppp = safe_float(row.get("PPP", row.get("pointsPerPossession", 0)))
                if "isolation" in pt:
                    ptp.isolation_freq = freq
                    ptp.isolation_ppp = ppp
                elif "p&r ball" in pt or "pnr ball" in pt or "pick.*roll.*ball" in pt:
                    ptp.pnr_ball_handler_freq = freq
                    ptp.pnr_ball_handler_ppp = ppp
                elif "p&r roll" in pt or "pnr roll" in pt or "roll man" in pt:
                    ptp.pnr_roll_man_freq = freq
                    ptp.pnr_roll_man_ppp = ppp
                elif "spot" in pt:
                    ptp.spot_up_freq = freq
                    ptp.spot_up_ppp = ppp
                elif "transition" in pt:
                    ptp.transition_freq = freq
                    ptp.transition_ppp = ppp
                elif "post" in pt:
                    ptp.post_up_freq = freq
                    ptp.post_up_ppp = ppp
                elif "cut" in pt:
                    ptp.cut_freq = freq
                    ptp.cut_ppp = ppp
                elif "off screen" in pt or "handoff" in pt:
                    ptp.off_screen_freq = freq
                    ptp.off_screen_ppp = ppp

        # Compute self-created vs teammate-dependent percentages
        ptp.self_created_pct = ptp.isolation_freq + ptp.pnr_ball_handler_freq + ptp.post_up_freq
        ptp.teammate_dependent_pct = ptp.spot_up_freq + ptp.cut_freq + ptp.off_screen_freq

        # Only return if we got meaningful data
        total = (ptp.isolation_freq + ptp.spot_up_freq + ptp.transition_freq +
                 ptp.pnr_ball_handler_freq + ptp.pnr_roll_man_freq)
        return ptp if total > 0.05 else None
    except Exception as e:
        log.debug(f"Play type profile fetch failed: {e}")
        return None


# --- Player Estimated Metrics (usage rate, etc.) ---

_estimated_metrics_cache: Optional[pd.DataFrame] = None


def fetch_player_estimated_metrics(pid: int, season: str = SEASON) -> dict:
    """Fetch estimated advanced metrics (USG%, TS%, pace) from PlayerEstimatedMetrics."""
    global _estimated_metrics_cache
    if playerestimatedmetrics is None:
        return {}
    try:
        if _estimated_metrics_cache is None:
            time.sleep(REQ_DELAY)
            api_counter.tick()
            dfs = playerestimatedmetrics.PlayerEstimatedMetrics(
                season=season, season_type=SEASON_TYPE,
                **get_api_kwargs()
            ).get_data_frames()
            if dfs and not dfs[0].empty:
                _estimated_metrics_cache = dfs[0]
            else:
                return {}

        df = _estimated_metrics_cache
        prow = df[df["PLAYER_ID"] == pid] if "PLAYER_ID" in df.columns else pd.DataFrame()
        if prow.empty:
            return {}
        r = prow.iloc[0]
        return {
            "usage_pct": safe_float(r.get("E_USG_PCT", 0)),
            "off_rating": safe_float(r.get("E_OFF_RATING", 0)),
            "def_rating": safe_float(r.get("E_DEF_RATING", 0)),
            "net_rating": safe_float(r.get("E_NET_RATING", 0)),
            "ast_ratio": safe_float(r.get("E_AST_RATIO", 0)),
            "reb_pct": safe_float(r.get("E_REB_PCT", 0)),
            "tov_pct": safe_float(r.get("E_TOV_PCT", 0)),
            "pace": safe_float(r.get("E_PACE", 0)),
        }
    except Exception as e:
        log.debug(f"Player estimated metrics fetch failed: {e}")
        return {}


# --- Clutch performance splits ---

def fetch_clutch_splits(pid: int, season: str = SEASON, prop_key: str = "PTS") -> dict:
    """Fetch player clutch splits (last 5 min, score within 5 pts)."""
    if playerdashboardbyclutch is None:
        return {}
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = playerdashboardbyclutch.PlayerDashboardByClutch(
            player_id=pid, season=season,
            season_type_all_star=SEASON_TYPE,
            per_mode_detailed="PerGame",
            **get_api_kwargs()
        ).get_dict()

        prop = PROPS.get(prop_key)
        if not prop:
            return {}

        result = {}
        for rs in raw.get("resultSets", []):
            name = rs.get("name", "")
            if not rs.get("rowSet"):
                continue
            df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
            if df.empty:
                continue
            r = df.iloc[0]
            gp = safe_float(r.get("GP", 0))
            if gp < 1:
                continue

            # Extract stat value for this prop
            if prop["mode"] == "combo":
                val = sum(safe_float(r.get(c, 0)) for c in prop["cols"])
            else:
                val = safe_float(r.get(prop["cols"][0], 0))

            if "Last5Min" in name and "5Point" in name:
                result["clutch_last5min"] = val
                result["clutch_last5min_gp"] = gp
            elif "Last3Min" in name and "5Point" in name:
                result["clutch_last3min"] = val
                result["clutch_last3min_gp"] = gp
            if "OverallPlayerDashboard" in name:
                result["overall_avg"] = val
                result["overall_gp"] = gp

        return result
    except Exception as e:
        log.debug(f"Clutch splits fetch failed: {e}")
        return {}


# --- Game splits by half/quarter/margin ---

def fetch_game_splits(pid: int, season: str = SEASON, prop_key: str = "PTS") -> dict:
    """Fetch player game splits: by half, quarter, and margin."""
    if playerdashboardbygamesplits is None:
        return {}
    try:
        time.sleep(REQ_DELAY)
        api_counter.tick()
        raw = playerdashboardbygamesplits.PlayerDashboardByGameSplits(
            player_id=pid, season=season,
            season_type_all_star=SEASON_TYPE,
            per_mode_detailed="PerGame",
            **get_api_kwargs()
        ).get_dict()

        prop = PROPS.get(prop_key)
        if not prop:
            return {}

        result = {}
        for rs in raw.get("resultSets", []):
            name = rs.get("name", "")
            if not rs.get("rowSet"):
                continue
            df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
            if df.empty or "GROUP_VALUE" not in df.columns:
                continue

            def _extract_val(row):
                if prop["mode"] == "combo":
                    return sum(safe_float(row.get(c, 0)) for c in prop["cols"])
                return safe_float(row.get(prop["cols"][0], 0))

            if "ByHalf" in name:
                for _, row in df.iterrows():
                    gv = str(row.get("GROUP_VALUE", ""))
                    if "First" in gv or "1st" in gv:
                        result["first_half_avg"] = _extract_val(row)
                    elif "Second" in gv or "2nd" in gv:
                        result["second_half_avg"] = _extract_val(row)

            if "ByScoreMargin" in name or "ByActualMargin" in name:
                for _, row in df.iterrows():
                    gv = str(row.get("GROUP_VALUE", ""))
                    gp = safe_float(row.get("GP", 0))
                    val = _extract_val(row)
                    if gp < 1:
                        continue
                    # Normalize per-game values (sometimes returns totals)
                    if val > 0 and gp > 0 and val > result.get("overall_avg", 100) * 2:
                        val = val / gp
                    if "blow" in gv.lower() or (">=" in gv and "10" in gv) or "+10" in gv:
                        result["blowout_win_avg"] = val
                    elif "close" in gv.lower() or ("+-" in gv and "5" in gv) or "<5" in gv:
                        result["close_game_avg_split"] = val

        return result
    except Exception as e:
        log.debug(f"Game splits fetch failed: {e}")
        return {}


# --- Derived metrics from existing game log (zero API calls) ---

def compute_derived_metrics(game_log: pd.DataFrame) -> dict:
    """Compute advanced per-game metrics from existing game log data.
    Zero additional API calls — uses columns already in the game log."""
    result = {}
    if game_log.empty:
        return result

    n = min(15, len(game_log))

    def _col_vals(col, head=15):
        if col not in game_log.columns:
            return []
        return pd.to_numeric(game_log[col], errors="coerce").dropna().head(head).tolist()

    pts = _col_vals("PTS", n)
    fga = _col_vals("FGA", n)
    fta = _col_vals("FTA", n)
    fg3a = _col_vals("FG3A", n)
    fg3m = _col_vals("FG3M", n)
    ast = _col_vals("AST", n)
    tov = _col_vals("TOV", n)
    mins = _col_vals("MIN", n)
    pf = _col_vals("PF", n)

    # True Shooting % per game (then average)
    ts_pcts = []
    for i in range(min(len(pts), len(fga), len(fta))):
        denom = 2 * (fga[i] + 0.44 * fta[i])
        if denom > 0:
            ts_pcts.append(pts[i] / denom)
    if ts_pcts:
        result["true_shooting_pct"] = round(statistics.mean(ts_pcts), 4)
        result["ts_pct_l5"] = round(statistics.mean(ts_pcts[:5]), 4) if len(ts_pcts) >= 5 else result["true_shooting_pct"]
        result["ts_pct_trend"] = round(result["ts_pct_l5"] - result["true_shooting_pct"], 4)

    # Usage proxy per minute: (FGA + 0.44*FTA + TOV) / MIN
    usage_rates = []
    for i in range(min(len(fga), len(fta), len(tov), len(mins))):
        if mins[i] > 0:
            usage_rates.append((fga[i] + 0.44 * fta[i] + tov[i]) / mins[i])
    if usage_rates:
        result["usage_proxy"] = round(statistics.mean(usage_rates), 4)

    # AST/TOV ratio
    ast_tov_ratios = []
    for i in range(min(len(ast), len(tov))):
        if tov[i] > 0:
            ast_tov_ratios.append(ast[i] / tov[i])
    if ast_tov_ratios:
        result["ast_tov_ratio"] = round(statistics.mean(ast_tov_ratios), 2)

    # Free throw rate (FTA / FGA)
    ft_rates = []
    for i in range(min(len(fta), len(fga))):
        if fga[i] > 0:
            ft_rates.append(fta[i] / fga[i])
    if ft_rates:
        result["ft_rate"] = round(statistics.mean(ft_rates), 4)

    # 3-point rate (FG3A / FGA)
    three_rates = []
    for i in range(min(len(fg3a), len(fga))):
        if fga[i] > 0:
            three_rates.append(fg3a[i] / fga[i])
    if three_rates:
        result["three_rate"] = round(statistics.mean(three_rates), 4)

    # Foul rate (PF / MIN) and foul trouble risk
    if pf and mins:
        foul_rates = []
        for i in range(min(len(pf), len(mins))):
            if mins[i] > 0:
                foul_rates.append(pf[i] / mins[i])
        if foul_rates:
            result["foul_rate"] = round(statistics.mean(foul_rates), 4)
            avg_pf = statistics.mean(pf)
            result["avg_pf"] = round(avg_pf, 1)
            # High-foul games (4+)
            high_foul_games = sum(1 for p in pf if p >= 4)
            result["high_foul_pct"] = round(high_foul_games / len(pf) * 100, 1)
            if avg_pf >= 4.0 or high_foul_games / len(pf) > 0.40:
                result["foul_trouble_risk"] = "HIGH"
            elif avg_pf >= 3.0 or high_foul_games / len(pf) > 0.25:
                result["foul_trouble_risk"] = "MODERATE"
            else:
                result["foul_trouble_risk"] = "LOW"

    # Points per minute (scoring efficiency relative to time)
    if pts and mins:
        ppm = [p / max(m, 1) for p, m in zip(pts, mins)]
        result["pts_per_min"] = round(statistics.mean(ppm), 4)

    return result


# --- Extract additional splits from already-fetched general splits ---

def extract_rest_day_split(splits: dict, prop_key: str, rest_days: int) -> float:
    """Extract player's average on N rest days from DaysRestPlayerDashboard."""
    df = splits.get("DaysRestPlayerDashboard")
    if df is None or df.empty:
        return float("nan")
    prop = PROPS.get(prop_key)
    if not prop:
        return float("nan")

    # Map rest days to GROUP_VALUE
    rest_map = {0: "0 Days Rest", 1: "1 Day Rest", 2: "2 Days Rest", 3: "3 Days Rest"}
    gv = rest_map.get(rest_days, f"{rest_days} Days Rest" if rest_days <= 3 else "3+ Days Rest")

    # Try exact match first, then 3+ for higher values
    row = df[df["GROUP_VALUE"] == gv]
    if row.empty and rest_days >= 3:
        row = df[df["GROUP_VALUE"].str.contains("3\\+|3 Day|4 Day|5 Day", regex=True, na=False)]
    if row.empty:
        return float("nan")

    r = row.iloc[0]
    gp = safe_float(r.get("GP", 0))
    if gp < 1:
        return float("nan")

    if prop["mode"] == "combo":
        total = sum(safe_float(r.get(c, 0)) for c in prop["cols"])
    else:
        total = safe_float(r.get(prop["cols"][0], 0))

    # Normalize if looks like totals
    if total > 0 and gp > 0 and total > 100:
        total = total / gp

    return total


def extract_month_split(splits: dict, prop_key: str) -> float:
    """Extract player's average in the current month from MonthPlayerDashboard."""
    df = splits.get("MonthPlayerDashboard")
    if df is None or df.empty:
        return float("nan")
    prop = PROPS.get(prop_key)
    if not prop:
        return float("nan")

    # Get current month name
    month_name = datetime.now().strftime("%B")  # e.g., "February"

    row = df[df["GROUP_VALUE"].str.contains(month_name, case=False, na=False)]
    if row.empty:
        return float("nan")

    r = row.iloc[0]
    gp = safe_float(r.get("GP", 0))
    if gp < 2:
        return float("nan")

    if prop["mode"] == "combo":
        total = sum(safe_float(r.get(c, 0)) for c in prop["cols"])
    else:
        total = safe_float(r.get(prop["cols"][0], 0))

    if total > 0 and gp > 0 and total > 100:
        total = total / gp

    return total


def extract_pre_post_asb_split(splits: dict, prop_key: str) -> float:
    """Extract player's pre or post all-star break average."""
    df = splits.get("PrePostAllStarPlayerDashboard")
    if df is None or df.empty:
        return float("nan")
    prop = PROPS.get(prop_key)
    if not prop:
        return float("nan")

    # Determine if we're pre or post ASB (ASB is typically mid-February)
    now = datetime.now()
    is_post = now.month >= 3 or (now.month == 2 and now.day >= 20)
    gv = "Post All-Star" if is_post else "Pre All-Star"

    row = df[df["GROUP_VALUE"].str.contains(gv.split()[0], case=False, na=False)]
    if row.empty:
        return float("nan")

    r = row.iloc[0]
    gp = safe_float(r.get("GP", 0))
    if gp < 2:
        return float("nan")

    if prop["mode"] == "combo":
        total = sum(safe_float(r.get(c, 0)) for c in prop["cols"])
    else:
        total = safe_float(r.get(prop["cols"][0], 0))

    if total > 0 and gp > 0 and total > 100:
        total = total / gp

    return total


def extract_starter_split(splits: dict, prop_key: str) -> float:
    """Extract player's average when starting vs coming off bench."""
    df = splits.get("StartingPosition")
    if df is None or df.empty:
        return float("nan")
    prop = PROPS.get(prop_key)
    if not prop:
        return float("nan")

    row = df[df["GROUP_VALUE"].str.contains("Start", case=False, na=False)]
    if row.empty:
        return float("nan")

    r = row.iloc[0]
    gp = safe_float(r.get("GP", 0))
    if gp < 2:
        return float("nan")

    if prop["mode"] == "combo":
        total = sum(safe_float(r.get(c, 0)) for c in prop["cols"])
    else:
        total = safe_float(r.get(prop["cols"][0], 0))

    if total > 0 and gp > 0 and total > 100:
        total = total / gp

    return total
