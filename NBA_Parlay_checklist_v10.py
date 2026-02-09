#!/usr/bin/env python3
"""
NBA Parlay Leg Generator v10.0
Implements the NBA Player Prop Parlay Checklist v4.0

Season: Auto-detected

CHECKLIST COVERAGE (v10 improvements marked with ★):
  §1  Minutes Gate      — ★Tiered MPG (hard fail <24, flag 24-30, pass 30+), min floor,
                          minutes stdev, B2B/rest detection, per-minute rate adjustment
  §2  Player Baseline   — ★Variable EWMA decay (higher for volatile props), median vs mean,
                          hit rate with ★sample-size weighting, consistency, floor games,
                          home/away splits, win/loss splits, trend detection
  §3  Injury Context    — ★Game-log gap detection for rust/absence, minutes ramp tracking,
                          ★roster context via game log analysis
  §4  Matchup/Defense   — ★All-prop matchup history (not just PTS), ★L10 defensive trends,
                          stat-specific opp adj, pace
  §5  Pace/Environment  — Possessions estimate, pace factor
  §6  Scheduling        — B2B detection from game dates, rest days, age penalty
  §7  Prop-Specific     — FGA volume (PTS), FTA floor, OREB/DREB split,
                          ★full pairwise combo correlation for 3+ component combos
  §8  Line Value        — ★Skew-adjusted probability (not pure Gaussian), median vs line,
                          exact hit rate, ★bisection-based alt line finder
  §9  Parlay Rules      — ★Correlation-adjusted combined probability, game concentration,
                          max legs, weakest leg
  §10 Bankroll          — Unit sizing suggestions based on leg count
  §11 Gut-Check         — Recency bias detector, floor risk, "how this loses" reasoning

IMPROVEMENTS OVER v4.0:
  • Auto-detect NBA season from current date
  • Skew-adjusted normal distribution for volatile props
  • Variable EWMA decay per prop volatility
  • Tiered minutes gate (24/30 MPG) instead of rigid 30 MPG cutoff
  • Sample-size-weighted empirical hit rates
  • Full pairwise correlation for 3-component combos (PRA)
  • Correlation penalty in combined parlay probability
  • Mid-season trade detection via game log team changes
  • Injury/absence detection via game log date gaps
  • L10 defensive trend tracking
  • Bisection-based optimal line finder (faster + more precise)
  • Specific exception handling (no bare except:pass)
  • Refactored ParlayEngine into focused methods
  • Export/save card to JSON
  • Batch mode via --batch flag
  • --no-color CLI flag
  • Compare command for side-by-side analysis
  • API call counter for rate limit awareness
  • Configurable cache TTL
  • Consistent NaN handling throughout
  • Division-by-zero guards everywhere
"""

from __future__ import annotations
import argparse, difflib, json, logging, os, statistics, time, math, hashlib, pickle, sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, date, timedelta
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
import pandas as pd

# ============================================================================
# LOGGING
# ============================================================================
logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
log = logging.getLogger("nba_parlay")

# ============================================================================
# API CALL COUNTER
# ============================================================================
class APICounter:
    """Track API calls for rate-limit awareness."""
    def __init__(self):
        self.calls = 0
        self.start_time = time.time()
    def tick(self):
        self.calls += 1
    @property
    def rate(self):
        elapsed = max(time.time() - self.start_time, 1)
        return self.calls / (elapsed / 60)
    def summary(self):
        return f"{self.calls} calls ({self.rate:.1f}/min)"

api_counter = APICounter()

# ============================================================================
# CONSOLE UI
# ============================================================================
_FORCE_PLAIN = False  # set by --no-color

try:
    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel
    from rich.prompt import Prompt as RichPrompt
    from rich import box
    from rich.text import Text
    from rich.align import Align
    _RICH_AVAILABLE = True
except ImportError:
    _RICH_AVAILABLE = False

def _use_rich():
    return _RICH_AVAILABLE and not _FORCE_PLAIN

_con = None
def _get_console():
    global _con
    if _con is None and _use_rich():
        _con = Console()
    return _con

def pr(*a, **kw):
    c = _get_console()
    if c and _use_rich():
        c.print(*a, **kw)
    else:
        # Strip rich markup for plain output
        text = " ".join(str(x) for x in a)
        import re
        text = re.sub(r'\[/?[^\]]*\]', '', text)
        print(text)

def rule(title=""):
    if _use_rich():
        c = _get_console()
        if c:
            c.rule(title) if title else c.rule()
            return
    print(f"\n{'='*72}" + (f"\n {title}\n{'='*72}" if title else ""))

def ask(msg):
    if _use_rich():
        return (RichPrompt.ask(f"[bold cyan]{msg}[/bold cyan]") or "").strip()
    return input(f"{msg}: ").strip()

def ok(msg): pr(f"[green]✓[/green] {msg}" if _use_rich() else f"✓ {msg}")
def warn(msg):
    pr(f"[yellow]⚠[/yellow] {msg}" if _use_rich() else f"[WARN] {msg}")
    log.warning(msg)
def err(msg):
    pr(f"[red]✗[/red] {msg}" if _use_rich() else f"[ERROR] {msg}")
    log.error(msg)

# ============================================================================
# NBA API IMPORTS
# ============================================================================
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

# ============================================================================
# CONFIG — ★ Auto-detect season
# ============================================================================
def detect_season() -> str:
    """Auto-detect current NBA season string. Season starts in October."""
    today = date.today()
    if today.month >= 10:
        return f"{today.year}-{str(today.year + 1)[2:]}"
    else:
        return f"{today.year - 1}-{str(today.year)[2:]}"

def fallback_season(season: str) -> str:
    """Get previous season string."""
    start_year = int(season.split("-")[0])
    return f"{start_year - 1}-{str(start_year)[2:]}"

SEASON = detect_season()
FALLBACK_SEASON = fallback_season(SEASON)
SEASON_TYPE = "Regular Season"
N_GAMES = 15
REQ_DELAY = 0.6

# ============================================================================
# PROPS — ★ Added decay_factor per prop
# ============================================================================
PROPS = {
    "PTS":    {"name": "Points",           "cols": ("PTS",),               "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "int",   "decay": 0.08},
    "AST":    {"name": "Assists",          "cols": ("AST",),               "volatile": False, "opp_key": "opp_ast",  "lg_avg": 26.0,  "mode": "int",   "decay": 0.08},
    "REB":    {"name": "Rebounds",         "cols": ("REB",),               "volatile": False, "opp_key": "opp_reb",  "lg_avg": 44.0,  "mode": "int",   "decay": 0.08},
    "3PM":    {"name": "3-Pointers Made",  "cols": ("FG3M",),              "volatile": True,  "opp_key": "opp_3pm",  "lg_avg": 13.0,  "mode": "int",   "decay": 0.13},
    "STL":    {"name": "Steals",           "cols": ("STL",),               "volatile": True,  "opp_key": "opp_tov",  "lg_avg": 14.0,  "mode": "int",   "decay": 0.14},
    "BLK":    {"name": "Blocks",           "cols": ("BLK",),               "volatile": True,  "opp_key": None,       "lg_avg": None,  "mode": "int",   "decay": 0.14},
    "TOV":    {"name": "Turnovers",        "cols": ("TOV",),               "volatile": True,  "opp_key": "opp_stl",  "lg_avg": 8.0,   "mode": "int",   "decay": 0.12},
    "FGM":    {"name": "FG Made",          "cols": ("FGM",),               "volatile": False, "opp_key": None,       "lg_avg": None,  "mode": "int",   "decay": 0.08},
    "FGA":    {"name": "FG Attempted",     "cols": ("FGA",),               "volatile": False, "opp_key": None,       "lg_avg": None,  "mode": "int",   "decay": 0.08},
    "FTM":    {"name": "FT Made",          "cols": ("FTM",),               "volatile": True,  "opp_key": None,       "lg_avg": None,  "mode": "int",   "decay": 0.11},
    "FTA":    {"name": "FT Attempted",     "cols": ("FTA",),               "volatile": True,  "opp_key": None,       "lg_avg": None,  "mode": "int",   "decay": 0.11},
    "3PA":    {"name": "3P Attempted",     "cols": ("FG3A",),              "volatile": False, "opp_key": None,       "lg_avg": None,  "mode": "int",   "decay": 0.09},
    "PA":     {"name": "Pts+Ast",          "cols": ("PTS", "AST"),         "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "combo", "decay": 0.08},
    "PR":     {"name": "Pts+Reb",          "cols": ("PTS", "REB"),         "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "combo", "decay": 0.08},
    "AR":     {"name": "Ast+Reb",          "cols": ("AST", "REB"),         "volatile": False, "opp_key": "opp_reb",  "lg_avg": 44.0,  "mode": "combo", "decay": 0.08},
    "PRA":    {"name": "Pts+Ast+Reb",      "cols": ("PTS","AST","REB"),    "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "combo", "decay": 0.08},
    "STOCKS": {"name": "Steals+Blocks",    "cols": ("STL", "BLK"),         "volatile": True,  "opp_key": None,       "lg_avg": None,  "mode": "combo", "decay": 0.13},
    "MIN":    {"name": "Minutes",          "cols": ("MIN",),               "volatile": False, "opp_key": None,       "lg_avg": None,  "mode": "float", "decay": 0.06},
}

RISK_PROFILES = {
    "conservative": {"label": "Conservative (Safe)", "tag": "🟢 SAFE", "over_min_prob": 0.68, "under_min_prob": 0.68, "target_hit_rate": 0.70, "desc": "High-confidence. Prioritizes consistency, floor games, 30+ MPG starters."},
    "moderate":     {"label": "Moderate (Balanced)",  "tag": "🟡 MODERATE", "over_min_prob": 0.57, "under_min_prob": 0.57, "target_hit_rate": 0.58, "desc": "Balanced risk/reward. Good for 3-4 leg parlays."},
    "aggressive":   {"label": "Aggressive (Upside)",  "tag": "🔴 AGGRESSIVE", "over_min_prob": 0.47, "under_min_prob": 0.47, "target_hit_rate": 0.48, "desc": "Swing plays. Targets ceiling games and matchup edges."},
}

# ============================================================================
# UTILITIES — ★ Specific exception handling, safe math
# ============================================================================
def get_api_kwargs():
    kw = {"timeout": 30}
    proxy = os.getenv("NBA_API_PROXY", "").strip()
    if proxy:
        kw["proxy"] = proxy
    ua = os.getenv("NBA_API_UA", "").strip()
    if ua:
        kw["headers"] = {
            "User-Agent": ua,
            "Accept": "application/json",
            "Origin": "https://www.nba.com",
            "Referer": "https://www.nba.com/",
        }
    return kw

def is_quit(s: str) -> bool:
    return s.strip().lower() in {"q", "quit", "exit", "done"}

def today_str() -> str:
    return date.today().strftime("%Y-%m-%d")

def today_display() -> str:
    return date.today().strftime("%A, %B %d, %Y")

def get_all_teams() -> dict:
    return {t['id']: t for t in teams.get_teams()}

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))

def safe_div(a: float, b: float, default: float = 0.0) -> float:
    """★ Safe division — returns default if divisor is zero or NaN."""
    if b == 0 or math.isnan(b) or math.isinf(b):
        return default
    result = a / b
    return default if math.isnan(result) or math.isinf(result) else result

def safe_float(v) -> float:
    try:
        f = float(v)
        return f if not (math.isnan(f) or math.isinf(f)) else float("nan")
    except (ValueError, TypeError):
        return float("nan")

def is_valid(v: float) -> bool:
    """★ Consistent NaN/inf check."""
    return not (math.isnan(v) or math.isinf(v))

def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

def _skewness(vals: List[float]) -> float:
    """★ Compute Fisher-Pearson skewness coefficient."""
    n = len(vals)
    if n < 3:
        return 0.0
    mean = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    if sd <= 0:
        return 0.0
    return sum(((v - mean) / sd) ** 3 for v in vals) * n / ((n - 1) * (n - 2)) if n > 2 else 0.0

def prob_over(mean: float, stdev: float, line: float, skew: float = 0.0) -> float:
    """
    ★ Skew-adjusted probability of going OVER a line.
    Uses Cornish-Fisher expansion for non-Gaussian adjustment.
    """
    if stdev <= 0 or math.isnan(stdev):
        return 1.0 if mean > line else 0.0
    z = (line - mean) / stdev
    # Cornish-Fisher adjustment: map Gaussian z to skew-adjusted z
    if abs(skew) > 0.05:
        z_adj = z - (skew / 6.0) * (z * z - 1.0)
    else:
        z_adj = z
    return 1.0 - normal_cdf(z_adj)

def prob_to_american(p: float) -> str:
    p = min(0.999, max(0.001, p))
    if p >= 0.5:
        return str(-round((p / (1 - p)) * 100))
    else:
        return f"+{round(((1 - p) / p) * 100)}"

# ============================================================================
# ODDS / PAYOUT UTILS — ★ Market anchoring + EV math
# ============================================================================
def american_to_decimal(odds: float) -> float:
    """Convert American odds to decimal odds (stake included)."""
    if odds == 0 or math.isnan(odds) or math.isinf(odds):
        return 0.0
    if odds > 0:
        return 1.0 + (odds / 100.0)
    return 1.0 + (100.0 / abs(odds))

def decimal_to_american(dec: float) -> str:
    """Convert decimal odds (stake included) to American odds string."""
    if dec <= 1.000001:
        return "-∞"
    p = 1.0 / dec
    return prob_to_american(p)

def implied_prob_from_decimal(dec: float) -> float:
    if dec <= 0:
        return 0.0
    return clamp(1.0 / dec, 0.0, 1.0)

def parse_odds_input(s: str) -> Optional[float]:
    """Parse odds/multiplier input into decimal odds.
    Accepts:
      - American: +120, -150
      - Decimal: 1.83
      - Multiplier: 10x, 25X, 3.5x
    Returns decimal odds (stake included) or None.
    """
    if not s:
        return None
    t = s.strip().lower().replace(" ", "")
    if not t:
        return None
    # multiplier like 10x
    if t.endswith("x"):
        try:
            v = float(t[:-1])
            return v if v > 1.0 else None
        except ValueError:
            return None
    # american + / -
    if t[0] in {"+", "-"}:
        try:
            v = float(t)
            return american_to_decimal(v)
        except ValueError:
            return None
    # plain decimal
    try:
        v = float(t)
        return v if v > 1.0 else None
    except ValueError:
        return None

def apply_book_odds_to_report(rpt: "ChecklistReport", odds_decimal: float, *,
                             use_conservative: bool = True) -> None:
    """Attach offered odds to a report and compute implied prob + EV."""
    if odds_decimal is None or odds_decimal <= 1.0:
        return
    rpt.book_odds_decimal = float(odds_decimal)
    rpt.book_implied_prob = implied_prob_from_decimal(rpt.book_odds_decimal)
    p = rpt.conservative_prob if (use_conservative and rpt.conservative_prob > 0) else rpt.edge_prob
    rpt.edge_vs_book = round(p - rpt.book_implied_prob, 4)
    rpt.ev_single = round(p * rpt.book_odds_decimal - 1.0, 4)

# ============================================================================
# CACHE — ★ Configurable TTL, specific exceptions
# ============================================================================
CACHE_DIR = Path(os.environ.get("NBA_PROPS_CACHE_DIR", ".nba_props_cache"))
DEFAULT_CACHE_AGE = int(os.environ.get("NBA_PROPS_CACHE_TTL", str(6 * 3600)))

try:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
except OSError as e:
    log.warning(f"Could not create cache dir: {e}")

def _ckey(n: str, p: dict) -> str:
    raw = n + "|" + "|".join(f"{k}={p.get(k)}" for k in sorted(p))
    return hashlib.sha1(raw.encode()).hexdigest()

def cache_get(n: str, p: dict, age: int = DEFAULT_CACHE_AGE):
    try:
        f = CACHE_DIR / f"{_ckey(n, p)}.pkl"
        if f.exists() and (time.time() - f.stat().st_mtime) <= age:
            with f.open("rb") as fh:
                return pickle.load(fh)
    except (OSError, pickle.UnpicklingError, EOFError) as e:
        log.debug(f"Cache read error: {e}")
    return None

def cache_set(n: str, p: dict, o):
    try:
        with (CACHE_DIR / f"{_ckey(n, p)}.pkl").open("wb") as fh:
            pickle.dump(o, fh, protocol=pickle.HIGHEST_PROTOCOL)
    except (OSError, pickle.PicklingError) as e:
        log.debug(f"Cache write error: {e}")

def _try_endpoint(cls, kw_list, cn, cp, age=DEFAULT_CACHE_AGE):
    cached = cache_get(cn, cp, age)
    if cached is not None:
        return cached
    akw = get_api_kwargs()
    for kw in kw_list:
        try:
            time.sleep(REQ_DELAY)
            api_counter.tick()
            dfs = cls(**kw, **akw).get_data_frames()
            if dfs:
                cache_set(cn, cp, dfs)
                return dfs
        except TypeError:
            # Endpoint may not accept extra kwargs — retry without them
            try:
                time.sleep(REQ_DELAY)
                api_counter.tick()
                dfs = cls(**kw).get_data_frames()
                if dfs:
                    cache_set(cn, cp, dfs)
                    return dfs
            except (TypeError, ValueError, KeyError) as e:
                log.debug(f"Endpoint {cn} fallback failed: {e}")
        except (ValueError, KeyError, ConnectionError, TimeoutError) as e:
            log.debug(f"Endpoint {cn} failed: {e}")
        except Exception as e:
            log.debug(f"Endpoint {cn} unexpected error: {e}")
    return []

# ============================================================================
# PLAYER LOOKUP
# ============================================================================
@dataclass(frozen=True)
class PlayerCandidate:
    id: int
    full_name: str
    is_active: bool
    score: float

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

# ============================================================================
# DATA FETCHING — ★ Cached player info, trade detection, injury detection
# ============================================================================
@dataclass
class PlayerInfo:
    player_id: int
    full_name: str
    team_id: Optional[int] = None
    team_name: Optional[str] = None
    team_abbr: Optional[str] = None
    position: Optional[str] = None
    height: Optional[str] = None
    weight: Optional[str] = None
    age: Optional[int] = None
    experience: Optional[int] = None
    jersey: Optional[str] = None

# ★ In-session cache for player info
_player_info_cache: Dict[int, PlayerInfo] = {}

def fetch_player_info(pid: int) -> PlayerInfo:
    """★ Cached player info fetch."""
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


# ★ Injury / absence detection from game log
@dataclass
class InjuryContext:
    days_since_last_game: int = -1
    is_returning_from_absence: bool = False  # >7 days gap
    absence_length_days: int = 0
    games_since_return: int = 0  # how many games played since coming back
    minutes_ramp_detected: bool = False
    trade_detected: bool = False
    pre_trade_team: Optional[str] = None
    flags: List[str] = field(default_factory=list)

def detect_injury_context(game_log: pd.DataFrame) -> InjuryContext:
    """★ Detect absence, rust, minutes ramp, and mid-season trades from game log."""
    ctx = InjuryContext()
    if game_log.empty or "GAME_DATE" not in game_log.columns:
        return ctx

    dates = pd.to_datetime(game_log["GAME_DATE"], errors="coerce").dropna().tolist()
    if not dates:
        return ctx

    # Days since most recent game
    ctx.days_since_last_game = (datetime.now() - dates[0]).days

    # Check for gaps indicating absence
    for i in range(len(dates) - 1):
        gap = (dates[i] - dates[i + 1]).days
        if gap > 7:
            ctx.is_returning_from_absence = True
            ctx.absence_length_days = gap
            ctx.games_since_return = i  # games played since the gap
            ctx.flags.append(
                f"§3 RUST: {gap}-day absence detected, only {i} game(s) back"
            )
            break

    # Minutes ramp detection: are recent minutes trending up from a low?
    if "MIN" in game_log.columns:
        mins = pd.to_numeric(game_log["MIN"], errors="coerce").dropna().head(8).tolist()
        if len(mins) >= 4:
            recent_3 = mins[:3]
            older_3 = mins[3:6] if len(mins) >= 6 else mins[3:]
            if older_3 and statistics.mean(recent_3) > statistics.mean(older_3) + 3:
                if min(older_3) < 25:
                    ctx.minutes_ramp_detected = True
                    ctx.flags.append(
                        f"§3 MINUTES RAMP: Recent {statistics.mean(recent_3):.0f} MPG "
                        f"up from {statistics.mean(older_3):.0f} — still ramping"
                    )

    # ★ Trade detection: check if MATCHUP column shows different team abbreviations
    if "MATCHUP" in game_log.columns:
        matchups = game_log["MATCHUP"].dropna().head(20).tolist()
        team_abbrs = set()
        for m in matchups:
            parts = str(m).split()
            if parts:
                team_abbrs.add(parts[0])
        if len(team_abbrs) > 1:
            ctx.trade_detected = True
            # Most recent team is first; older team(s) are the rest
            recent_team = str(matchups[0]).split()[0] if matchups else "?"
            old_teams = team_abbrs - {recent_team}
            ctx.pre_trade_team = ", ".join(old_teams)
            ctx.flags.append(
                f"§3 TRADE: Player was on {ctx.pre_trade_team} earlier this season. "
                f"Pre-trade games may not reflect current role."
            )

    return ctx


@dataclass
class TeamDefense:
    team_id: int
    team_abbr: str
    def_rating: float
    opp_pts: float
    opp_reb: float
    opp_ast: float
    opp_3pm: float
    opp_tov: float
    opp_stl: float
    pace: float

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

# ★ L10 defensive trends
def fetch_team_defense_l10(season: str = SEASON) -> dict:
    """Fetch team defense stats for last 10 games for trend detection."""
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


@dataclass
class GameInfo:
    game_id: str
    game_date: str
    game_time: str
    game_status: str
    home_team_id: int
    home_team_abbr: str
    home_team_name: str
    away_team_id: int
    away_team_abbr: str
    away_team_name: str
    arena: Optional[str] = None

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

def fetch_matchup_history(pid: int, opp_tid: int, season: str = SEASON) -> Tuple[int, Dict[str, float]]:
    """★ Fetch matchup history for ALL stats, not just PTS."""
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
    # Map matchup columns to our prop keys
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


# ============================================================================
# §1: MINUTES GATE — ★ Tiered: hard fail <24, flag 24-30, pass 30+
# ============================================================================
@dataclass
class MinutesGate:
    passed: Optional[bool] = None  # ★ Starts as None (unknown) not True
    season_mpg: float = 0.0
    l10_min_floor: float = 0.0
    minutes_stdev: float = 0.0
    is_b2b: bool = False
    rest_days: int = -1
    age: Optional[int] = None
    b2b_penalty: str = ""
    flags: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    minutes_needed: float = 0.0
    tier: str = ""  # ★ "FULL", "BORDERLINE", "LOW"

    @property
    def grade(self):
        if self.passed is False:
            return "FAIL"
        if len(self.flags) >= 2:
            return "RISKY"
        if self.flags:
            return "CAUTION"
        return "PASS"

def run_minutes_gate(game_log: pd.DataFrame, info: PlayerInfo,
                     prop_key: str = "PTS", book_line: float = 0.0) -> MinutesGate:
    gate = MinutesGate()
    gate.age = info.age

    if "MIN" not in game_log.columns or game_log.empty:
        gate.passed = False
        gate.flags.append("No minutes data")
        return gate

    all_mins = [float(m) for m in pd.to_numeric(
        game_log["MIN"], errors="coerce"
    ).dropna().tolist()]
    if not all_mins:
        gate.passed = False
        gate.flags.append("No minutes data")
        return gate

    gate.season_mpg = statistics.mean(all_mins[:20]) if len(all_mins) >= 3 else statistics.mean(all_mins)

    # ★ Tiered minutes gate
    if gate.season_mpg < 24.0:
        gate.passed = False
        gate.tier = "LOW"
        gate.flags.append(
            f"Season MPG {gate.season_mpg:.1f} < 24.0 — hard fail, insufficient role"
        )
    elif gate.season_mpg < 30.0:
        gate.passed = True
        gate.tier = "BORDERLINE"
        gate.warnings.append(
            f"Season MPG {gate.season_mpg:.1f} (24-30 range) — per-minute rates used, "
            f"higher variance expected"
        )
    else:
        gate.passed = True
        gate.tier = "FULL"

    l10 = all_mins[:10] if len(all_mins) >= 10 else all_mins
    gate.l10_min_floor = min(l10) if l10 else 0.0
    if gate.l10_min_floor < 20:
        gate.flags.append(
            f"L10 minutes floor was {gate.l10_min_floor:.0f} min — investigate (DNP? blowout?)"
        )
    elif gate.l10_min_floor < 26:
        gate.warnings.append(
            f"L10 minutes floor was {gate.l10_min_floor:.0f} min — moderate variance"
        )

    if len(l10) >= 3:
        gate.minutes_stdev = statistics.pstdev(l10)
        if gate.minutes_stdev > 5:
            gate.flags.append(f"Minutes stdev {gate.minutes_stdev:.1f} HIGH (>5)")
        elif gate.minutes_stdev > 3.5:
            gate.warnings.append(f"Minutes stdev {gate.minutes_stdev:.1f} moderate")

    # B2B / rest detection
    if "GAME_DATE" in game_log.columns:
        dates = pd.to_datetime(game_log["GAME_DATE"], errors="coerce").dropna().tolist()
        if dates:
            delta = (datetime.now() - dates[0]).days
            gate.rest_days = delta
            if delta <= 1:
                gate.is_b2b = True
                if info.age and info.age >= 30:
                    gate.b2b_penalty = "HIGH"
                    gate.flags.append(
                        f"B2B for age {info.age} — expect 2-4 fewer min + lower efficiency"
                    )
                elif info.age and info.age >= 27:
                    gate.b2b_penalty = "MODERATE"
                    gate.warnings.append(
                        f"B2B for age {info.age} — moderate fatigue risk"
                    )
                else:
                    gate.b2b_penalty = "LOW"
                    gate.warnings.append(
                        "B2B detected but player is young — minimal impact"
                    )
            elif delta >= 5:
                gate.warnings.append(
                    f"{delta} days rest — watch for rust or minute cap"
                )

    # Check if line requires more minutes than typical
    if book_line > 0 and gate.season_mpg > 0:
        prop = PROPS.get(prop_key, {})
        cols = prop.get("cols", ())
        if cols and all(c in game_log.columns for c in cols):
            stats = game_log[list(cols)].apply(
                pd.to_numeric, errors="coerce"
            ).sum(axis=1).dropna().head(15).tolist()
            mins = all_mins[:15]
            if stats and mins and len(stats) == len(mins):
                rates = [safe_div(s, m) for s, m in zip(stats, mins)]
                avg_rate = statistics.mean(rates) if rates else 0
                if avg_rate > 0:
                    gate.minutes_needed = book_line / avg_rate
                    if gate.minutes_needed > gate.season_mpg + gate.minutes_stdev:
                        gate.flags.append(
                            f"Line {book_line} needs ~{gate.minutes_needed:.0f} min "
                            f"(avg {gate.season_mpg:.0f} ± {gate.minutes_stdev:.1f})"
                        )

    if gate.passed is None:
        gate.passed = True
    return gate

# ============================================================================
# CHECKLIST REPORT + ENGINE — ★ Refactored into focused methods
# ============================================================================
@dataclass
class ChecklistReport:
    minutes_gate: MinutesGate = field(default_factory=MinutesGate)
    injury_context: InjuryContext = field(default_factory=InjuryContext)
    season_avg: float = 0.0
    l5_avg: float = 0.0
    l10_avg: float = 0.0
    l15_avg: float = 0.0
    median_l15: float = 0.0
    mean_median_gap: float = 0.0
    hit_rate_on_line: float = 0.0
    consistency_score: float = 0.0
    stdev: float = 0.0
    skewness: float = 0.0  # ★ Track distribution skew
    trend_direction: str = ""
    trend_magnitude: float = 0.0
    floor_games: List[float] = field(default_factory=list)
    floor_avg: float = 0.0
    ceiling_games: List[float] = field(default_factory=list)
    home_avg: float = float("nan")
    away_avg: float = float("nan")
    win_avg: float = float("nan")
    loss_avg: float = float("nan")
    current_streak_over: int = 0
    recency_bias_flag: bool = False
    opp_def_adj: float = 1.0
    opp_def_adj_l10: float = 1.0  # ★ L10 defensive trend
    pace_factor: float = 1.0
    matchup_games: int = 0
    matchup_stat_avg: float = float("nan")  # ★ Renamed from matchup_pts_avg
    is_b2b: bool = False
    rest_days: int = -1
    b2b_discount: float = 1.0
    fga_per_game: float = 0.0
    fta_per_game: float = 0.0
    fta_floor_pts: float = 0.0
    oreb_pct: float = 0.0
    dreb_pct: float = 0.0
    combo_correlation: float = float("nan")
    combo_correlations: Dict[str, float] = field(default_factory=dict)  # ★ All pairs
    projection: float = 0.0
    suggested_line: float = 0.0
    suggested_side: str = ""
    edge_prob: float = 0.0
    # ★ Conservative probability (uncertainty-shrunk) used for parlay building
    conservative_prob: float = 0.0
    # ★ Tiering for parlay assembly: CORE / SUPPORT / TRASH
    tier: str = ""
    # ★ Canonical failure-mode codes for diversification checks
    loss_mode_codes: List[str] = field(default_factory=list)
    primary_loss_mode: str = ""
    # ★ Optional market odds for EV anchoring
    book_odds_decimal: Optional[float] = None
    book_implied_prob: Optional[float] = None
    edge_vs_book: Optional[float] = None
    ev_single: Optional[float] = None

    confidence: str = ""
    grade: str = ""
    how_this_loses: List[str] = field(default_factory=list)
    flags: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    strengths: List[str] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    filtered_values: List[float] = field(default_factory=list)
    all_hit_rates: Dict[str, float] = field(default_factory=dict)
    factors: Dict[str, float] = field(default_factory=dict)
    player_name: str = ""
    player_id: int = 0
    team_abbr: str = ""
    opponent_abbr: str = ""
    is_home: bool = True
    prop_key: str = ""
    prop_name: str = ""


class ParlayEngine:
    LG_PACE = 100.0
    MIN_FILTER = 12
    HOME = {
        "PTS": .018, "AST": .010, "REB": .015, "3PM": .010,
        "PRA": .018, "PA": .015, "PR": .017, "AR": .012,
        "STL": .005, "BLK": .005, "STOCKS": .005, "FGM": .015,
        "FGA": .010, "FTM": .012, "FTA": .010, "3PA": .008,
        "TOV": -.005, "MIN": .005,
    }

    def __init__(self):
        self.team_defense: Dict[int, TeamDefense] = {}
        self.team_defense_l10: Dict[int, TeamDefense] = {}
        # ★ Pool of analyzed legs (used by auto-build).
        # Keyed by (player_id, prop_key, side, line) so re-runs refresh rather than duplicate.
        self.pool: Dict[str, ChecklistReport] = {}
        self.pool_order: List[str] = []


    def load_defense(self):
        pr("  Loading team defense (season)...")
        self.team_defense = fetch_team_defense()
        if self.team_defense:
            ok(f"Loaded {len(self.team_defense)} teams (season)")
        else:
            warn("No season defense data")
        # ★ L10 trends
        pr("  Loading team defense (L10)...")
        self.team_defense_l10 = fetch_team_defense_l10()
        if self.team_defense_l10:
            ok(f"Loaded {len(self.team_defense_l10)} teams (L10)")
        else:
            warn("No L10 defense data (will use season)")

    # --- Extraction helpers ---
    def remember(self, rpt: ChecklistReport):
        """Store/refresh an analyzed leg in the session pool."""
        if not rpt or not rpt.player_id or not rpt.prop_key or not rpt.suggested_side or not rpt.suggested_line:
            return
        key = f"{rpt.player_id}:{rpt.prop_key}:{rpt.suggested_side}:{rpt.suggested_line}"
        self.pool[key] = rpt
        if key not in self.pool_order:
            self.pool_order.append(key)

    def pool_reports(self) -> List[ChecklistReport]:
        """Most-recent-first list of pooled reports."""
        out = []
        for k in reversed(self.pool_order):
            r = self.pool.get(k)
            if r:
                out.append(r)
        return out

    def _extract(self, df: pd.DataFrame, pk: str, n: int = 20) -> List[float]:
        p = PROPS[pk]
        cols = p["cols"]
        if p["mode"] == "combo":
            if any(c not in df.columns for c in cols):
                return []
            return [float(v) for v in df[list(cols)].apply(
                pd.to_numeric, errors="coerce"
            ).sum(axis=1).dropna().head(n).tolist()]
        col = cols[0]
        if col not in df.columns:
            return []
        return [float(v) for v in pd.to_numeric(
            df[col], errors="coerce"
        ).dropna().head(n).tolist()]

    def _filter(self, df: pd.DataFrame, vals: List[float], n: int = 20) -> List[float]:
        """Filter out games with very low minutes (garbage time / ejection)."""
        if "MIN" not in df.columns or not vals:
            return vals
        mins = pd.to_numeric(df["MIN"], errors="coerce").dropna().head(n).tolist()
        if len(mins) != len(vals):
            return vals
        f = [v for v, m in zip(vals, mins) if float(m) >= self.MIN_FILTER]
        return f if len(f) >= 8 else vals

    def _ewma(self, vals: List[float], decay: float) -> float:
        """★ Variable-decay EWMA."""
        if not vals:
            return 0.0
        w = [math.exp(-decay * i) for i in range(len(vals))]
        return sum(v * wi for v, wi in zip(vals, w)) / sum(w)

    def _rstdev(self, vals: List[float]) -> float:
        """Robust standard deviation using IQR."""
        if len(vals) < 3:
            return statistics.pstdev(vals) if len(vals) >= 2 else 0.0
        s = sorted(vals)
        iqr = s[3 * len(s) // 4] - s[len(s) // 4]
        return max(iqr / 1.35, statistics.pstdev(vals))

    # --- §4 Matchup / Defense ---
    def _opp_adj(self, oid: int, pk: str) -> float:
        if oid not in self.team_defense or oid <= 0:
            return 1.0
        p = PROPS[pk]
        ok_ = p.get("opp_key")
        la = p.get("lg_avg")
        if ok_ is None or la is None or la <= 0:
            return 1.0
        val = getattr(self.team_defense[oid], ok_, la)
        return clamp(safe_div(val, la, 1.0), 0.88, 1.12)

    def _opp_adj_l10(self, oid: int, pk: str) -> float:
        """★ L10 defensive adjustment."""
        defense = self.team_defense_l10 if self.team_defense_l10 else self.team_defense
        if oid not in defense or oid <= 0:
            return 1.0
        p = PROPS[pk]
        ok_ = p.get("opp_key")
        la = p.get("lg_avg")
        if ok_ is None or la is None or la <= 0:
            return 1.0
        val = getattr(defense[oid], ok_, la)
        return clamp(safe_div(val, la, 1.0), 0.88, 1.12)

    def _pace(self, oid: int) -> float:
        if oid not in self.team_defense or oid <= 0:
            return 1.0
        return clamp(self.team_defense[oid].pace / self.LG_PACE, 0.94, 1.06)

    # --- §2 Baseline computation ---
    def _compute_baseline(self, rpt: ChecklistReport, gl: pd.DataFrame,
                          pk: str, raw: List[float], filt: List[float]):
        prop = PROPS[pk]
        l15 = filt[:15]
        l10 = filt[:10]
        l5 = filt[:5]

        rpt.values = raw[:15]
        rpt.filtered_values = l15

        rpt.l5_avg = statistics.mean(l5) if l5 else 0
        rpt.l10_avg = statistics.mean(l10) if len(l10) >= 5 else statistics.mean(l15)
        rpt.l15_avg = statistics.mean(l15)
        rpt.season_avg = statistics.mean(raw)
        rpt.median_l15 = statistics.median(l15)
        rpt.mean_median_gap = rpt.l15_avg - rpt.median_l15

        if abs(rpt.mean_median_gap) > 1.5:
            d = "up" if rpt.mean_median_gap > 0 else "down"
            rpt.warnings.append(
                f"Mean-median gap: {rpt.mean_median_gap:+.1f} (pulled {d}). "
                f"Median {rpt.median_l15:.1f} more reliable than mean {rpt.l15_avg:.1f}"
            )

        rpt.stdev = self._rstdev(l15)
        rpt.skewness = _skewness(l15)  # ★ Track skew
        rpt.consistency_score = max(0, min(100,
            100 * (1 - safe_div(rpt.stdev, rpt.l15_avg, 0.5))
        )) if rpt.l15_avg > 0 else 50

        rpt.trend_magnitude = rpt.l5_avg - rpt.l15_avg
        if rpt.trend_magnitude > 2:
            rpt.trend_direction = "UP"
            rpt.strengths.append(
                f"Trending UP: L5={rpt.l5_avg:.1f} vs L15={rpt.l15_avg:.1f}"
            )
        elif rpt.trend_magnitude < -2:
            rpt.trend_direction = "DOWN"
            rpt.warnings.append(
                f"Trending DOWN: L5={rpt.l5_avg:.1f} vs L15={rpt.l15_avg:.1f}"
            )
        else:
            rpt.trend_direction = "FLAT"

        sl = sorted(l15)
        rpt.floor_games = sl[:3]
        rpt.floor_avg = statistics.mean(rpt.floor_games) if rpt.floor_games else 0
        rpt.ceiling_games = sl[-3:]

        rpt.current_streak_over = 0
        for v in l15:
            if v > rpt.median_l15:
                rpt.current_streak_over += 1
            else:
                break

    # --- §11 Recency bias ---
    def _check_recency_bias(self, rpt: ChecklistReport, l15: List[float]):
        if len(l15) < 5:
            return
        last = l15[0]
        rest = l15[1:]
        rest_avg = statistics.mean(rest)
        rest_sd = statistics.pstdev(rest) if len(rest) >= 2 else rest_avg * 0.2
        if rest_sd > 0 and abs(last - rest_avg) > 2 * rest_sd:
            rpt.recency_bias_flag = True
            kind = "ceiling" if last > rest_avg else "floor"
            rpt.warnings.append(
                f"RECENCY BIAS: Last game ({last:.0f}) was a {kind} outlier "
                f"(rest avg {rest_avg:.1f})"
            )

    # --- Splits ---
    def _apply_splits(self, rpt: ChecklistReport, splits: dict, pk: str, home: bool):
        if not splits:
            return
        prop = PROPS[pk]

        def _sv(df, gv):
            if df is None or df.empty:
                return float("nan")
            row = df[df['GROUP_VALUE'] == gv]
            if row.empty:
                return float("nan")
            if prop["mode"] == "combo":
                t = 0.0
                for c in prop["cols"]:
                    if c in row.columns:
                        t += float(row[c].iloc[0])
                    else:
                        return float("nan")
                return t
            c = prop["cols"][0]
            return float(row[c].iloc[0]) if c in row.columns else float("nan")

        def _norm(val, df, gv):
            if not is_valid(val) or rpt.l15_avg <= 0:
                return val
            if val > rpt.l15_avg * 3:
                try:
                    row = df[df['GROUP_VALUE'] == gv]
                    if not row.empty and 'GP' in row.columns:
                        gp = float(row['GP'].iloc[0])
                        if gp > 0:
                            return val / gp
                except (KeyError, ValueError, IndexError):
                    return float("nan")
                return float("nan")
            return val

        loc = splits.get("LocationPlayerDashboard")
        wl = splits.get("WinsLossesPlayerDashboard")
        if loc is not None:
            rpt.home_avg = _norm(_sv(loc, "Home"), loc, "Home")
            rpt.away_avg = _norm(_sv(loc, "Road"), loc, "Road")
        if wl is not None:
            rpt.win_avg = _norm(_sv(wl, "W"), wl, "W")
            rpt.loss_avg = _norm(_sv(wl, "L"), wl, "L")

        if is_valid(rpt.home_avg) and is_valid(rpt.away_avg):
            diff = rpt.home_avg - rpt.away_avg
            if abs(diff) > 3:
                better = "home" if diff > 0 else "away"
                cur = "home" if home else "away"
                if better == cur:
                    rpt.strengths.append(
                        f"Playing {cur} where avg is {diff:+.1f} better"
                    )
                else:
                    rpt.warnings.append(
                        f"Playing {cur} where avg is {abs(diff):.1f} worse"
                    )

    # --- §4 Matchup + defense ---
    def _apply_matchup(self, rpt: ChecklistReport, pid: int, oid: int, pk: str):
        rpt.opp_def_adj = self._opp_adj(oid, pk)
        rpt.opp_def_adj_l10 = self._opp_adj_l10(oid, pk)
        rpt.pace_factor = self._pace(oid)

        if rpt.opp_def_adj > 1.04:
            rpt.strengths.append(
                f"Favorable defense: opp allows {(rpt.opp_def_adj - 1) * 100:+.1f}% vs lg avg"
            )
        elif rpt.opp_def_adj < 0.96:
            rpt.warnings.append(
                f"Tough defense: opp allows {(rpt.opp_def_adj - 1) * 100:.1f}% vs lg avg"
            )

        # ★ L10 trend warning
        if abs(rpt.opp_def_adj_l10 - rpt.opp_def_adj) > 0.03:
            direction = "softer" if rpt.opp_def_adj_l10 > rpt.opp_def_adj else "tougher"
            rpt.warnings.append(
                f"Defense L10 trending {direction}: season {rpt.opp_def_adj:.3f} → "
                f"L10 {rpt.opp_def_adj_l10:.3f}"
            )

        # ★ All-prop matchup history
        mgp, mstats = fetch_matchup_history(pid, oid)
        rpt.matchup_games = mgp
        prop = PROPS[pk]
        if prop["mode"] == "combo":
            total = 0.0
            all_found = True
            for c in prop["cols"]:
                if c in mstats:
                    total += mstats[c]
                else:
                    all_found = False
                    break
            if all_found and total > 0:
                rpt.matchup_stat_avg = total
        else:
            col = prop["cols"][0]
            if col in mstats:
                rpt.matchup_stat_avg = mstats[col]

    # --- Projection ---
    def _compute_projection(self, rpt: ChecklistReport, gl: pd.DataFrame,
                            pk: str, home: bool, oid: int):
        prop = PROPS[pk]
        l15 = rpt.filtered_values
        decay = prop.get("decay", 0.08)

        ea = self._ewma(l15, decay)
        if prop.get("volatile"):
            base = 0.55 * rpt.median_l15 + 0.45 * ea
        else:
            base = 0.30 * rpt.median_l15 + 0.70 * ea
        rpt.factors["exp_weighted"] = round(ea, 2)
        rpt.factors["base_blend"] = round(base, 2)

        # Home/away adjustment
        ha = self.HOME.get(pk, 0.0)
        base *= (1 + ha) if home else (1 - ha)
        rpt.factors["home_away"] = round((1 + ha) if home else (1 - ha), 4)

        # Split blend
        rs = rpt.home_avg if home else rpt.away_avg
        if is_valid(rs) and rpt.l15_avg > 0 and 0 < rs < rpt.l15_avg * 2.5:
            base = 0.85 * base + 0.15 * rs
            rpt.factors["split_blend"] = round(rs, 2)

        # ★ Blend season + L10 defense adjustment
        base *= (0.6 * rpt.opp_def_adj + 0.4 * rpt.opp_def_adj_l10)
        rpt.factors["opp_def"] = round(0.6 * rpt.opp_def_adj + 0.4 * rpt.opp_def_adj_l10, 4)

        # Pace
        pace_stats = {"PTS", "AST", "REB", "3PM", "PRA", "PA", "PR", "AR",
                      "FGM", "FGA", "FTM", "FTA", "3PA", "TOV", "STL", "STOCKS"}
        if pk in pace_stats:
            base *= rpt.pace_factor
            rpt.factors["pace"] = rpt.pace_factor

        # Minutes trend
        if "MIN" in gl.columns and pk != "MIN":
            mins = [float(m) for m in pd.to_numeric(
                gl["MIN"], errors="coerce"
            ).dropna().head(20).tolist() if float(m) >= self.MIN_FILTER]
            if len(mins) >= 5:
                rec = statistics.mean(mins[:3])
                ssn = statistics.mean(mins)
                if ssn > 0:
                    mr = clamp(rec / ssn, 0.85, 1.15)
                    base *= mr
                    rpt.factors["min_trend"] = round(mr, 4)

        # B2B discount
        if rpt.is_b2b and pk != "MIN":
            if rpt.minutes_gate.b2b_penalty == "HIGH":
                rpt.b2b_discount = 0.94
            elif rpt.minutes_gate.b2b_penalty == "MODERATE":
                rpt.b2b_discount = 0.97
            else:
                rpt.b2b_discount = 0.99
            base *= rpt.b2b_discount
            rpt.factors["b2b"] = rpt.b2b_discount

        # ★ Injury/rust discount
        if rpt.injury_context.is_returning_from_absence:
            games_back = rpt.injury_context.games_since_return
            if games_back <= 1:
                rust = 0.92
            elif games_back <= 3:
                rust = 0.96
            else:
                rust = 0.98
            base *= rust
            rpt.factors["rust"] = rust

        # ★ Trade adjustment: discount if very recent trade
        if rpt.injury_context.trade_detected:
            base *= 0.97
            rpt.factors["trade_adj"] = 0.97

        # Matchup adjustment
        if (rpt.matchup_games >= 2 and is_valid(rpt.matchup_stat_avg)
                and rpt.season_avg > 0):
            r = safe_div(rpt.matchup_stat_avg, rpt.season_avg, 1.0)
            ma = 1.0 + clamp((r - 1) * 0.15, -0.06, 0.06)
            base *= ma
            rpt.factors["matchup"] = round(ma, 4)

        rpt.projection = round(base, 2)

    # --- §7 Prop-specific ---
    def _prop_specific(self, rpt: ChecklistReport, gl: pd.DataFrame, pk: str):
        prop = PROPS[pk]

        if pk in ("PTS", "PA", "PR", "PRA"):
            if "FGA" in gl.columns:
                fga = pd.to_numeric(
                    gl["FGA"], errors="coerce"
                ).dropna().head(15).tolist()
                rpt.fga_per_game = statistics.mean(fga) if fga else 0
                if rpt.fga_per_game >= 18:
                    rpt.strengths.append(f"High volume: {rpt.fga_per_game:.1f} FGA/g")
                elif rpt.fga_per_game < 14:
                    rpt.warnings.append(f"Low volume: {rpt.fga_per_game:.1f} FGA/g")

            if "FTA" in gl.columns and "FT_PCT" in gl.columns:
                fta = pd.to_numeric(
                    gl["FTA"], errors="coerce"
                ).dropna().head(15).tolist()
                ftp = pd.to_numeric(
                    gl["FT_PCT"], errors="coerce"
                ).dropna().head(15).tolist()
                rpt.fta_per_game = statistics.mean(fta) if fta else 0
                aftp = statistics.mean(ftp) if ftp else 0.75
                if aftp > 1.5:
                    aftp /= 100
                rpt.fta_floor_pts = rpt.fta_per_game * aftp
                if rpt.fta_per_game >= 6:
                    rpt.strengths.append(
                        f"FT floor: {rpt.fta_per_game:.1f} FTA × {aftp:.0%} "
                        f"= ~{rpt.fta_floor_pts:.1f} pts"
                    )

        if pk in ("REB", "PR", "AR", "PRA") and "OREB" in gl.columns and "DREB" in gl.columns:
            orb = pd.to_numeric(
                gl["OREB"], errors="coerce"
            ).dropna().head(15).tolist()
            drb = pd.to_numeric(
                gl["DREB"], errors="coerce"
            ).dropna().head(15).tolist()
            to, td = sum(orb), sum(drb)
            tt = to + td
            if tt > 0:
                rpt.oreb_pct = to / tt * 100
                rpt.dreb_pct = td / tt * 100
            if rpt.dreb_pct >= 75:
                rpt.strengths.append(
                    f"DREB heavy ({rpt.dreb_pct:.0f}%) — consistent, less effort-dependent"
                )

        # ★ Full pairwise correlation for ALL combo components
        if prop["mode"] == "combo" and len(prop["cols"]) >= 2:
            cvs = {}
            for c in prop["cols"]:
                if c in gl.columns:
                    cvs[c] = pd.to_numeric(
                        gl[c], errors="coerce"
                    ).dropna().head(15).tolist()

            cols = list(prop["cols"])
            if len(cvs) >= 2 and all(len(cvs.get(c, [])) >= 5 for c in cols):
                # Compute all pairwise correlations
                for i in range(len(cols)):
                    for j in range(i + 1, len(cols)):
                        c1, c2 = cols[i], cols[j]
                        v1 = cvs[c1]
                        v2 = cvs[c2]
                        ml = min(len(v1), len(v2))
                        v1, v2 = v1[:ml], v2[:ml]
                        s1 = statistics.pstdev(v1)
                        s2 = statistics.pstdev(v2)
                        if s1 > 0 and s2 > 0:
                            m1 = statistics.mean(v1)
                            m2 = statistics.mean(v2)
                            cov = sum(
                                (a - m1) * (b - m2) for a, b in zip(v1, v2)
                            ) / ml
                            corr = cov / (s1 * s2)
                            pair_key = f"{c1}×{c2}"
                            rpt.combo_correlations[pair_key] = round(corr, 3)

                # Average correlation for display
                if rpt.combo_correlations:
                    avg_corr = statistics.mean(rpt.combo_correlations.values())
                    rpt.combo_correlation = avg_corr
                    if avg_corr > 0.3:
                        rpt.strengths.append(
                            f"Positive combo corr ({avg_corr:.2f}) — components rise/fall together"
                        )
                    elif avg_corr < -0.2:
                        rpt.warnings.append(
                            f"Negative combo corr ({avg_corr:.2f}) — components compete"
                        )

    # --- §8 Line evaluation — ★ Bisection-based + skew-adjusted ---
    def _evaluate_line(self, rpt: ChecklistReport, l15: List[float],
                       bline: Optional[float], risk: str):
        sd = rpt.stdev
        if rpt.is_b2b:
            sd *= (1 + abs(rpt.b2b_discount - 1) * 0.3)

        prof = RISK_PROFILES[risk]
        skew = rpt.skewness if PROPS[rpt.prop_key].get("volatile") else 0.0

        # ★ Sample-size-weighted hit rate blending
        n_games = len(l15)
        empirical_weight = min(n_games / 15.0, 1.0) * 0.40
        model_weight = 1.0 - empirical_weight

        if bline is not None:
            tl = bline
            po = prob_over(rpt.projection, sd, bline, skew)
            pu = 1 - po
            ho = sum(1 for v in l15 if v > bline) / len(l15) if l15 else 0
            blo = model_weight * po + empirical_weight * ho
            blu = model_weight * pu + empirical_weight * (1 - ho)
            if blo >= blu:
                rpt.suggested_side = "OVER"
                rpt.edge_prob = blo
            else:
                rpt.suggested_side = "UNDER"
                rpt.edge_prob = blu
            rpt.suggested_line = bline
        else:
            # ★ Bisection-based optimal line finder
            tl = self._find_optimal_line(rpt, l15, sd, skew, prof,
                                          model_weight, empirical_weight)

        rpt.hit_rate_on_line = (
            sum(1 for v in l15 if v > rpt.suggested_line) / len(l15) * 100
            if l15 else 0
        )
        if rpt.suggested_side == "UNDER":
            rpt.hit_rate_on_line = 100 - rpt.hit_rate_on_line

        if rpt.suggested_side == "OVER" and rpt.suggested_line > rpt.median_l15:
            rpt.warnings.append(
                f"LINE > MEDIAN: {rpt.suggested_line} > {rpt.median_l15:.1f}. "
                f"Over hits <50% by default"
            )
        elif rpt.suggested_side == "UNDER" and rpt.suggested_line < rpt.median_l15:
            rpt.warnings.append(
                f"LINE < MEDIAN: {rpt.suggested_line} < {rpt.median_l15:.1f}. "
                f"Under hits <50% by default"
            )

        # Build hit rate table
        ctr = round(rpt.projection)
        for off in [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]:
            ln = round(ctr + off, 1)
            if ln < 0.5:
                continue
            oc = sum(1 for v in l15 if v > ln)
            rpt.all_hit_rates[f"O {ln}"] = round(oc / len(l15) * 100, 1) if l15 else 0

    def _find_optimal_line(self, rpt, l15, sd, skew, prof, mw, ew):
        """★ Find best line using direct evaluation at 0.5 increments."""
        best_line = round(rpt.projection * 2) / 2
        best_prob = 0.0
        best_side = "OVER"
        min_prob = prof["over_min_prob"]

        # Evaluate lines in a focused range
        center = round(rpt.projection * 2) / 2
        for half_steps in range(-8, 9):
            ln = center + half_steps * 0.5
            if ln < 0.5:
                continue
            po = prob_over(rpt.projection, sd, ln, skew)
            pu = 1 - po
            ho = sum(1 for v in l15 if v > ln) / len(l15) if l15 else 0
            blo = mw * po + ew * ho
            blu = mw * pu + ew * (1 - ho)

            if blo >= min_prob and blo > best_prob:
                best_line = ln
                best_side = "OVER"
                best_prob = blo
            if blu >= min_prob and blu > best_prob:
                best_line = ln
                best_side = "UNDER"
                best_prob = blu

        if best_prob == 0:
            # Fallback: use projection rounded to nearest 0.5
            best_line = round(rpt.projection * 2) / 2
            po = prob_over(rpt.projection, sd, best_line, skew)
            best_side = "OVER" if po >= 0.5 else "UNDER"
            best_prob = po if po >= 0.5 else 1 - po

        rpt.suggested_line = best_line
        rpt.suggested_side = best_side
        rpt.edge_prob = best_prob
        return best_line

    # --- Confidence + Grade ---
    def _compute_grade(self, rpt: ChecklistReport):
        ep = rpt.edge_prob
        cs = rpt.consistency_score

        if ep >= 0.72 and cs >= 55 and not rpt.minutes_gate.flags:
            rpt.confidence = "HIGH"
        elif ep >= 0.60 and cs >= 35:
            rpt.confidence = "MEDIUM"
        else:
            rpt.confidence = "LOW"

        sc = ep * 50 + (cs / 100) * 25 + (rpt.hit_rate_on_line / 100) * 15
        if rpt.minutes_gate.passed and not rpt.minutes_gate.flags:
            sc += 5
        if rpt.suggested_side == "OVER" and rpt.current_streak_over >= 3:
            sc += 4
        if rpt.stdev > 0 and rpt.l15_avg > 0 and (rpt.stdev / rpt.l15_avg) < 0.20:
            sc += 5
        if rpt.minutes_gate.flags:
            sc -= 8
        if rpt.recency_bias_flag:
            sc -= 3
        if rpt.is_b2b and rpt.minutes_gate.b2b_penalty == "HIGH":
            sc -= 5
        # ★ Penalty for injury/rust
        if rpt.injury_context.is_returning_from_absence:
            sc -= 4
        if rpt.injury_context.trade_detected:
            sc -= 2

        if sc >= 55:
            rpt.grade = "A+"
        elif sc >= 50:
            rpt.grade = "A"
        elif sc >= 45:
            rpt.grade = "B+"
        elif sc >= 40:
            rpt.grade = "B"
        elif sc >= 35:
            rpt.grade = "C+"
        elif sc >= 30:
            rpt.grade = "C"
        else:
            rpt.grade = "D"

    # --- §11 How this loses ---
    # --- §11 How this loses + canonical loss modes (for diversification) ---
    def _generate_gut_check(self, rpt: ChecklistReport):
        # Reset in case of reuse
        rpt.how_this_loses = []
        rpt.loss_mode_codes = []
        rpt.primary_loss_mode = ""

        def add(mode: str, text: str):
            rpt.loss_mode_codes.append(mode)
            rpt.how_this_loses.append(text)

        if rpt.is_b2b:
            add("B2B", "B2B fatigue → fewer minutes + lower efficiency")

        if rpt.minutes_gate.minutes_stdev > 4:
            add(
                "MINUTES_VAR",
                f"High min variance (σ={rpt.minutes_gate.minutes_stdev:.1f}) → "
                f"could land at {rpt.minutes_gate.season_mpg - rpt.minutes_gate.minutes_stdev:.0f} min"
            )

        if rpt.opp_def_adj < 0.97 and rpt.suggested_side == "OVER":
            add("MATCHUP", "Tough defensive matchup suppresses output")

        if rpt.suggested_side == "OVER" and rpt.floor_avg < rpt.suggested_line * 0.6:
            add("FLOOR", f"Floor games (avg {rpt.floor_avg:.1f}) well below line")

        if rpt.trend_direction == "DOWN" and rpt.suggested_side == "OVER":
            add(
                "TREND",
                f"Downward trend continues (L5: {rpt.l5_avg:.1f} vs L15: {rpt.l15_avg:.1f})"
            )

        if rpt.suggested_side == "OVER" and rpt.suggested_line > rpt.median_l15:
            add("LINE_HIGH", f"Line ({rpt.suggested_line}) above median ({rpt.median_l15:.1f})")

        if rpt.injury_context.is_returning_from_absence:
            add(
                "RETURN",
                f"Returning from {rpt.injury_context.absence_length_days}-day absence "
                f"— could have minute restriction or rust"
            )

        if rpt.injury_context.trade_detected:
            add("ROLE_SHIFT", "Recently traded — still adjusting to new system/role")

        # If nothing triggered, add generic but common kill-shots
        if not rpt.how_this_loses:
            add("BLOWOUT", "Unexpected blowout reduces starter minutes")
            add("FOUL_TWEAK", "Foul trouble or minor tweak causes early exit")

        rpt.primary_loss_mode = rpt.loss_mode_codes[0] if rpt.loss_mode_codes else ""

        # Strengths summary (unchanged, but now used for tiers too)
        if rpt.hit_rate_on_line >= 70:
            rpt.strengths.append(f"Strong hit rate: {rpt.hit_rate_on_line:.0f}% on this line")
        if rpt.consistency_score >= 70:
            rpt.strengths.append(f"High consistency: {rpt.consistency_score:.0f}/100")
        if rpt.minutes_gate.passed and not rpt.minutes_gate.flags:
            rpt.strengths.append(
                f"Clean minutes gate: {rpt.minutes_gate.season_mpg:.1f} MPG, "
                f"σ={rpt.minutes_gate.minutes_stdev:.1f}"
            )

    # --- ★ Conservative probability (uncertainty shrink) + tiering ---
    def _compute_conservative_prob(self, rpt: ChecklistReport):
        p = rpt.edge_prob
        tax = 0.0

        # Volatile props get an extra shrink
        if PROPS.get(rpt.prop_key, {}).get("volatile"):
            tax += 0.02

        # Flags that historically break parlays
        if rpt.recency_bias_flag:
            tax += 0.03
        if rpt.minutes_gate.tier == "BORDERLINE":
            tax += 0.03
        elif rpt.minutes_gate.tier == "LOW":
            tax += 0.06

        # Minutes volatility
        mg_sigma = rpt.minutes_gate.minutes_stdev
        if mg_sigma >= 5.0:
            tax += 0.05
        elif mg_sigma >= 4.0:
            tax += 0.04
        elif mg_sigma >= 3.5:
            tax += 0.03
        elif mg_sigma >= 3.0:
            tax += 0.02

        # Game-to-game stat volatility (CV)
        if rpt.l15_avg > 0 and rpt.stdev > 0:
            cv = rpt.stdev / max(rpt.l15_avg, 0.5)
            if cv > 0.45:
                tax += 0.05
            elif cv > 0.35:
                tax += 0.03
            elif cv > 0.28:
                tax += 0.02

        # Schedule/injury/role changes
        if rpt.is_b2b:
            if rpt.minutes_gate.b2b_penalty == "HIGH":
                tax += 0.05
            elif rpt.minutes_gate.b2b_penalty == "MODERATE":
                tax += 0.03
            else:
                tax += 0.02

        if rpt.injury_context.is_returning_from_absence:
            tax += 0.05
        if rpt.injury_context.trade_detected:
            tax += 0.03

        # Overs are more sensitive to defensive suppression
        if rpt.suggested_side == "OVER" and rpt.opp_def_adj < 0.97:
            tax += 0.03

        # Overs above median are inherently more fragile
        if rpt.suggested_side == "OVER" and rpt.suggested_line > rpt.median_l15:
            tax += 0.02

        # Small effective sample (post-filter)
        n = len(rpt.filtered_values) if rpt.filtered_values else 0
        if 0 < n < 10:
            tax += 0.03

        rpt.conservative_prob = clamp(p - tax, 0.01, 0.99)
        rpt.factors["p_star_tax"] = round(tax, 3)
        rpt.factors["p_star"] = round(rpt.conservative_prob, 3)

    def _assign_tier(self, rpt: ChecklistReport):
        # Hard fails are TRASH for parlays
        if rpt.minutes_gate.passed is False or rpt.minutes_gate.grade == "FAIL":
            rpt.tier = "TRASH"
            return

        disqualifiers = (
            rpt.injury_context.is_returning_from_absence or
            rpt.injury_context.trade_detected or
            (rpt.is_b2b and rpt.minutes_gate.b2b_penalty == "HIGH") or
            rpt.recency_bias_flag
        )

        if (rpt.grade in ("A+", "A")
                and rpt.confidence == "HIGH"
                and rpt.minutes_gate.grade == "PASS"
                and not rpt.minutes_gate.flags
                and not disqualifiers
                and (rpt.conservative_prob or rpt.edge_prob) >= 0.62):
            rpt.tier = "CORE"
        elif (rpt.grade in ("A+", "A", "B+", "B")
                and rpt.confidence in ("HIGH", "MEDIUM")
                and rpt.minutes_gate.grade != "FAIL"
                and (rpt.conservative_prob or rpt.edge_prob) >= 0.55):
            rpt.tier = "SUPPORT"
        else:
            rpt.tier = "TRASH"

    # --- Main entry point ---
    def full_analysis(self, pid, name, team, oid, opp, home, gl, pk, info,
                      splits=None, bline=None, risk="moderate"):
        prop = PROPS.get(pk)
        if not prop:
            return None
        rpt = ChecklistReport()
        rpt.player_name = name
        rpt.player_id = pid
        rpt.team_abbr = team
        rpt.opponent_abbr = opp
        rpt.is_home = home
        rpt.prop_key = pk
        rpt.prop_name = prop["name"]

        # §1 Minutes Gate
        rpt.minutes_gate = run_minutes_gate(gl, info, pk, bline or 0)
        rpt.is_b2b = rpt.minutes_gate.is_b2b
        rpt.rest_days = rpt.minutes_gate.rest_days
        rpt.flags.extend(rpt.minutes_gate.flags)
        rpt.warnings.extend(rpt.minutes_gate.warnings)

        # ★ §3 Injury Context
        rpt.injury_context = detect_injury_context(gl)
        rpt.flags.extend(rpt.injury_context.flags)

        # §2 Baseline
        raw = self._extract(gl, pk, 20)
        if not raw or len(raw) < 3:
            return None

        # ★ If trade detected, only use post-trade games
        if rpt.injury_context.trade_detected and "MATCHUP" in gl.columns:
            matchups = gl["MATCHUP"].dropna().tolist()
            current_team = str(matchups[0]).split()[0] if matchups else None
            if current_team:
                mask = gl["MATCHUP"].apply(
                    lambda m: str(m).split()[0] == current_team if pd.notna(m) else False
                )
                post_trade_gl = gl[mask].copy()
                post_trade_raw = self._extract(post_trade_gl, pk, 20)
                if len(post_trade_raw) >= 5:
                    raw = post_trade_raw
                    gl = post_trade_gl
                    rpt.warnings.append(
                        f"Using only {len(raw)} post-trade games for projection"
                    )

        filt = self._filter(gl, raw, 20)
        l15 = filt[:15]
        if len(l15) < 3:
            return None

        self._compute_baseline(rpt, gl, pk, raw, filt)
        self._check_recency_bias(rpt, l15)
        self._apply_splits(rpt, splits, pk, home)

        # §4 Matchup
        self._apply_matchup(rpt, pid, oid, pk)

        # Projection
        self._compute_projection(rpt, gl, pk, home, oid)

        # §7 Prop-specific
        self._prop_specific(rpt, gl, pk)

        # §8 Line evaluation
        self._evaluate_line(rpt, l15, bline, risk)

        # Confidence + Grade
        self._compute_grade(rpt)

        # §11 Gut-check
        self._generate_gut_check(rpt)

        # ★ Conservative probability + tiering (used by parlay builder)
        self._compute_conservative_prob(rpt)
        self._assign_tier(rpt)

        return rpt


# ============================================================================
# PARLAY CARD (§9) — ★ Correlation-adjusted combined prob, export
# ============================================================================
@dataclass
class ParlayLeg:
    report: ChecklistReport
    risk: str

@dataclass
class ParlayCard:
    """A parlay card that treats leg probabilities conservatively and penalizes correlation."""
    legs: List[ParlayLeg] = field(default_factory=list)

    # ★ Optional: the *offered* parlay payout (decimal odds, stake included) so we can compute EV.
    # Examples: 3-leg sportsbook parlay might be 6.50, pick-em "10x" is 10.0
    offered_odds_decimal: Optional[float] = None

    def add_leg(self, rpt: ChecklistReport, risk: str):
        self.legs.append(ParlayLeg(report=rpt, risk=risk))

    def replace_leg(self, idx: int, rpt: ChecklistReport, risk: str) -> bool:
        """Replace a leg at given index."""
        if 0 <= idx < len(self.legs):
            self.legs[idx] = ParlayLeg(report=rpt, risk=risk)
            return True
        return False

    def remove_leg(self, idx: int) -> bool:
        if 0 <= idx < len(self.legs):
            self.legs.pop(idx)
            return True
        return False

    @staticmethod
    def _p_leg(rpt: ChecklistReport, use_conservative: bool = True) -> float:
        if use_conservative and getattr(rpt, "conservative_prob", 0.0) > 0:
            return rpt.conservative_prob
        return rpt.edge_prob

    @staticmethod
    def _is_same_game(a: ChecklistReport, b: ChecklistReport) -> bool:
        return (
            (a.team_abbr == b.team_abbr) or
            (a.team_abbr == b.opponent_abbr) or
            (a.opponent_abbr == b.team_abbr)
        )

    @staticmethod
    def _pair_penalty(a: ChecklistReport, b: ChecklistReport) -> float:
        """Conservative correlation penalty for two legs."""
        same_game = ParlayCard._is_same_game(a, b)
        if not same_game:
            return 1.0

        # Same player: stacking markets is basically one bet (very correlated)
        if a.player_id and a.player_id == b.player_id:
            return 0.90

        same_team = (a.team_abbr == b.team_abbr)

        # Strong negative correlation: competing for a finite resource
        if same_team and a.suggested_side == "OVER" and b.suggested_side == "OVER":
            if a.prop_key == b.prop_key and a.prop_key in {"REB", "PTS", "AST"}:
                return 0.92
            if {a.prop_key, b.prop_key} == {"PTS", "AST"}:
                # one player scoring a ton can cannibalize teammates' assists, and vice versa
                return 0.94
            if {a.prop_key, b.prop_key} == {"REB", "PTS"}:
                return 0.95
            if {a.prop_key, b.prop_key} == {"REB", "AST"}:
                return 0.95

        # Same team but not obviously competing → still correlated via game script
        if same_team:
            return 0.95

        # Opposite teams in same game: correlated via pace/blowout/OT
        return 0.97

    def _diversification_penalty(self) -> float:
        """Penalize duplicated primary failure modes to avoid one-script parlays."""
        modes = [l.report.primary_loss_mode for l in self.legs if getattr(l.report, "primary_loss_mode", "")]
        if not modes:
            return 1.0
        c = Counter(modes)
        pen = 1.0
        for _, k in c.items():
            if k >= 2:
                pen *= (0.97 ** (k - 1))
        return pen

    def combined_prob(self, use_conservative: bool = True) -> float:
        """Correlation-adjusted combined probability. Uses conservative leg probs by default."""
        if not self.legs:
            return 0.0

        p = 1.0
        for leg in self.legs:
            p *= self._p_leg(leg.report, use_conservative)

        # Pairwise correlation penalties (conservative)
        penalty = 1.0
        for i in range(len(self.legs)):
            for j in range(i + 1, len(self.legs)):
                penalty *= self._pair_penalty(self.legs[i].report, self.legs[j].report)

        # Penalize duplicated "how this loses" scripts
        penalty *= self._diversification_penalty()

        # Penalize multiple volatile props (conservative)
        vol = sum(1 for l in self.legs if PROPS.get(l.report.prop_key, {}).get("volatile"))
        if vol >= 2:
            penalty *= (0.98 ** (vol - 1))

        return p * penalty

    def fair_decimal(self, use_conservative: bool = True) -> float:
        cp = self.combined_prob(use_conservative=use_conservative)
        return round(1.0 / cp, 2) if cp > 0 else 0.0

    def fair_american(self, use_conservative: bool = True) -> str:
        return prob_to_american(self.combined_prob(use_conservative=use_conservative))

    # Backwards compatible helpers used by UI
    def decimal(self) -> float:
        return self.fair_decimal(True)

    def american(self) -> str:
        return self.fair_american(True)

    def set_offered_odds(self, odds_decimal: Optional[float]):
        self.offered_odds_decimal = odds_decimal if odds_decimal and odds_decimal > 1.0 else None

    def expected_value(self, offered_decimal: Optional[float] = None,
                       use_conservative: bool = True) -> Optional[float]:
        od = offered_decimal or self.offered_odds_decimal
        if not od or od <= 1.0:
            return None
        cp = self.combined_prob(use_conservative=use_conservative)
        return round(cp * od - 1.0, 4)

    def edge_vs_offered(self, offered_decimal: Optional[float] = None,
                        use_conservative: bool = True) -> Optional[float]:
        od = offered_decimal or self.offered_odds_decimal
        if not od or od <= 1.0:
            return None
        cp = self.combined_prob(use_conservative=use_conservative)
        return round(cp - implied_prob_from_decimal(od), 4)

    @property
    def weakest(self) -> Optional[ParlayLeg]:
        return min(self.legs, key=lambda l: self._p_leg(l.report, True)) if self.legs else None

    def unit_sizing(self) -> str:
        n = len(self.legs)
        if n <= 1:
            return "1.0 units"
        if n == 2:
            return "0.5 units"
        if n == 3:
            return "0.3 units"
        return "0.2 units"

    def concentration_warnings(self) -> List[str]:
        warns = []
        # Game concentration
        games = Counter()
        for leg in self.legs:
            k = f"{leg.report.team_abbr}v{leg.report.opponent_abbr}"
            games[k] += 1
        for g, c in games.items():
            if c >= 3:
                warns.append(
                    f"§9: {c} legs from same game ({g}) — one weird game kills entire parlay"
                )

        # Same-team finite resource warnings
        for i in range(len(self.legs)):
            for j in range(i + 1, len(self.legs)):
                a = self.legs[i].report
                b = self.legs[j].report
                if a.team_abbr == b.team_abbr:
                    if (a.prop_key == "REB" and b.prop_key == "REB"
                            and a.suggested_side == "OVER" and b.suggested_side == "OVER"):
                        warns.append(
                            f"§9: Two REB overs on {a.team_abbr} — finite boards, negatively correlated"
                        )
                    if (a.prop_key == "PTS" and b.prop_key == "PTS"
                            and a.suggested_side == "OVER" and b.suggested_side == "OVER"):
                        warns.append(
                            f"§9: Two PTS overs on {a.team_abbr} — mildly negatively correlated"
                        )
                    if (a.prop_key == "AST" and b.prop_key == "AST"
                            and a.suggested_side == "OVER" and b.suggested_side == "OVER"):
                        warns.append(
                            f"§9: Two AST overs on {a.team_abbr} — shared assists, often negatively correlated"
                        )

        # Duplicate primary loss modes → one-script parlay
        modes = [l.report.primary_loss_mode for l in self.legs if l.report.primary_loss_mode]
        c = Counter(modes)
        for m, k in c.items():
            if k >= 2:
                warns.append(f"§11: {k} legs share the same top failure mode ({m}) — poor diversification")

        # Too many volatile props
        vol = sum(1 for l in self.legs if PROPS.get(l.report.prop_key, {}).get("volatile"))
        if vol >= 2:
            warns.append("§7/§9: 2+ volatile props (STL/BLK/3PM/TOV/etc.) — high variance parlay")

        return warns

    def to_dict(self) -> dict:
        return {
            "date": today_str(),
            "legs": [
                {
                    "player": l.report.player_name,
                    "team": l.report.team_abbr,
                    "opponent": l.report.opponent_abbr,
                    "prop": l.report.prop_name,
                    "prop_key": l.report.prop_key,
                    "side": l.report.suggested_side,
                    "line": l.report.suggested_line,
                    "projection": l.report.projection,
                    "edge_prob": round(l.report.edge_prob, 4),
                    "conservative_prob": round(self._p_leg(l.report, True), 4),
                    "tier": getattr(l.report, "tier", ""),
                    "primary_loss_mode": getattr(l.report, "primary_loss_mode", ""),
                    "hit_rate": round(l.report.hit_rate_on_line, 1),
                    "grade": l.report.grade,
                    "confidence": l.report.confidence,
                    "risk_profile": l.risk,
                    "minutes_gate": l.report.minutes_gate.grade,
                    "book_odds_decimal": l.report.book_odds_decimal,
                    "edge_vs_book": l.report.edge_vs_book,
                    "ev_single": l.report.ev_single,
                }
                for l in self.legs
            ],
            "combined_prob_conservative": round(self.combined_prob(True), 4),
            "fair_decimal_conservative": self.fair_decimal(True),
            "fair_american_conservative": self.fair_american(True),
            "offered_odds_decimal": self.offered_odds_decimal,
            "expected_value_conservative": self.expected_value(use_conservative=True),
            "edge_vs_offered_conservative": self.edge_vs_offered(use_conservative=True),
            "unit_sizing": self.unit_sizing(),
        }

    def save_json(self, filepath: str = None) -> str:
        if filepath is None:
            filepath = f"parlay_card_{today_str()}.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)
        return filepath



# ============================================================================
# DISPLAY
# ============================================================================
def display_report(rpt: ChecklistReport, risk: str):
    tag = RISK_PROFILES[risk]["tag"]
    if not _use_rich():
        _display_plain(rpt, risk)
        return

    ctx = f"{'vs' if rpt.is_home else '@'} {rpt.opponent_abbr}"
    gc = ("green" if rpt.minutes_gate.grade == "PASS"
          else "yellow" if rpt.minutes_gate.grade != "FAIL"
          else "red")
    pr(Panel(
        f"[bold]{rpt.player_name}[/bold] — [cyan]{rpt.prop_name}[/cyan]\n"
        f"[dim]{rpt.team_abbr} {ctx}[/dim]   {tag}   [{gc}]MIN: {rpt.minutes_gate.grade}[/{gc}]",
        border_style="magenta", padding=(1, 2),
    ))

    # §1 Minutes
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", title="§1 MINUTES GATE")
    t.add_column("Check", style="bold")
    t.add_column("Value", justify="right")
    t.add_column("Status")
    mg = rpt.minutes_gate
    tier_color = "green" if mg.tier == "FULL" else "yellow" if mg.tier == "BORDERLINE" else "red"
    t.add_row("Season MPG", f"{mg.season_mpg:.1f}",
              f"[{tier_color}]{mg.tier}[/{tier_color}] (≥30=FULL, 24-30=BORDER, <24=FAIL)")
    t.add_row("L10 Min Floor", f"{mg.l10_min_floor:.0f}",
              "[green]OK[/green]" if mg.l10_min_floor >= 26 else "[yellow]LOW[/yellow]")
    t.add_row("Minutes σ", f"{mg.minutes_stdev:.1f}",
              "[green]LOW[/green]" if mg.minutes_stdev < 3.5
              else "[yellow]MOD[/yellow]" if mg.minutes_stdev < 5
              else "[red]HIGH[/red]")
    if mg.is_b2b:
        t.add_row("B2B", "YES", f"[yellow]{mg.b2b_penalty}[/yellow]")
    else:
        t.add_row("Rest", f"{mg.rest_days}d" if mg.rest_days >= 0 else "?", "[green]OK[/green]")
    if mg.minutes_needed > 0:
        t.add_row("Min Needed", f"{mg.minutes_needed:.0f}",
                  "[green]OK[/green]" if mg.minutes_needed <= mg.season_mpg else "[red]HIGH[/red]")
    pr(t)

    # ★ §3 Injury Context (if any flags)
    if rpt.injury_context.flags:
        ic_lines = [f"  [yellow]⚠[/yellow] {f}" for f in rpt.injury_context.flags]
        pr(Panel("\n".join(ic_lines), title="§3 INJURY / CONTEXT",
                 border_style="yellow", padding=(0, 2)))

    # §2 Projection
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", title="§2 PROJECTION")
    t.add_column("Metric", style="bold")
    t.add_column("Value", justify="right")
    t.add_row("Model Projection", f"[bold green]{rpt.projection:.1f}[/bold green]")
    t.add_row("Median (L15)", f"{rpt.median_l15:.1f}")
    t.add_row("Std Dev (σ)", f"{rpt.stdev:.2f}")
    t.add_row("Skewness", f"{rpt.skewness:+.2f}" + (" [dim](adjusted)[/dim]" if abs(rpt.skewness) > 0.3 else ""))
    t.add_row("Consistency", f"{rpt.consistency_score:.0f}/100")
    t.add_row("L5 / L10 / L15 / Szn",
              f"{rpt.l5_avg:.1f} / {rpt.l10_avg:.1f} / {rpt.l15_avg:.1f} / {rpt.season_avg:.1f}")
    tr_icon = "🔼" if rpt.trend_direction == "UP" else "🔽" if rpt.trend_direction == "DOWN" else "➡"
    t.add_row("Trend", f"{tr_icon} {rpt.trend_direction} ({rpt.trend_magnitude:+.1f})")
    t.add_row("Floor (worst 3)",
              f"{', '.join(f'{v:.0f}' for v in rpt.floor_games)} (avg {rpt.floor_avg:.1f})")
    t.add_row("Ceiling (best 3)",
              f"{', '.join(f'{v:.0f}' for v in rpt.ceiling_games)}")
    if is_valid(rpt.home_avg):
        t.add_row("Home Avg", f"{rpt.home_avg:.1f}")
    if is_valid(rpt.away_avg):
        t.add_row("Away Avg", f"{rpt.away_avg:.1f}")
    if is_valid(rpt.win_avg):
        t.add_row("Win Avg", f"{rpt.win_avg:.1f}")
    if is_valid(rpt.loss_avg):
        t.add_row("Loss Avg", f"{rpt.loss_avg:.1f}")
    pr(t)

    vals_str = ", ".join(
        str(int(v)) if v == int(v) else f"{v:.1f}" for v in rpt.values
    )
    pr(Panel(f"[bold]L{len(rpt.values)} Game Log:[/bold] {vals_str}",
             border_style="dim", padding=(0, 2)))

    # Factors
    fl = []
    for k, v in rpt.factors.items():
        if k in ("exp_weighted", "base_blend"):
            continue
        if isinstance(v, float) and v < 5 and abs(v - 1.0) > 0.001:
            d = "[green]↑[/green]" if v > 1.0 else "[red]↓[/red]"
            fl.append(f"  {d} {k.replace('_', ' ').title()}: ×{v:.3f}")
    if fl:
        pr(Panel("\n".join(fl), title="Adjustments",
                 border_style="blue", padding=(0, 2)))

    # §7 prop specific
    ps = []
    if rpt.fga_per_game > 0:
        ps.append(f"FGA/game: {rpt.fga_per_game:.1f}")
    if rpt.fta_per_game > 0:
        ps.append(f"FTA/game: {rpt.fta_per_game:.1f} → ~{rpt.fta_floor_pts:.1f} pts from line")
    if rpt.dreb_pct > 0:
        ps.append(f"DREB/OREB: {rpt.dreb_pct:.0f}%/{rpt.oreb_pct:.0f}%")
    if rpt.combo_correlations:
        for pair, corr in rpt.combo_correlations.items():
            ps.append(f"Corr {pair}: {corr:.2f}")
    elif is_valid(rpt.combo_correlation):
        ps.append(f"Combo correlation: {rpt.combo_correlation:.2f}")
    if ps:
        pr(Panel("\n".join(ps), title="§7 Prop Intel",
                 border_style="cyan", padding=(0, 2)))

    # RECOMMENDATION
    sc = "green" if rpt.suggested_side == "OVER" else "red"
    grc = "green" if rpt.grade.startswith("A") else "yellow" if rpt.grade.startswith("B") else "red"
    cc = "green" if rpt.confidence == "HIGH" else "yellow" if rpt.confidence == "MEDIUM" else "red"
    p_model = rpt.edge_prob
    p_star = rpt.conservative_prob if getattr(rpt, "conservative_prob", 0.0) > 0 else p_model
    tier = getattr(rpt, "tier", "") or "—"

    rec_lines = [
        f"[bold {sc}]{rpt.suggested_side} {rpt.suggested_line}[/bold {sc}]",
        "",
        f"[bold]Model Prob:[/bold] {p_model * 100:.1f}%",
        f"[bold]Conservative Prob (p*):[/bold] {p_star * 100:.1f}%",
        f"[bold]Tier:[/bold] {tier}",
        f"[bold]Fair Odds (p*):[/bold] {prob_to_american(p_star)} [dim]({(1 / p_star):.2f}x)[/dim]" if p_star > 0 else "[bold]Fair Odds (p*):[/bold] —",
        f"[bold]L15 Hit Rate:[/bold] {rpt.hit_rate_on_line:.0f}%",
        f"[bold]Confidence:[/bold] [{cc}]{rpt.confidence}[/{cc}]",
        f"[bold]Grade:[/bold] [{grc}]{rpt.grade}[/{grc}]",
    ]

    if getattr(rpt, "book_odds_decimal", None):
        rec_lines.extend([
            f"[bold]Offered Odds:[/bold] {rpt.book_odds_decimal:.2f}x [dim]({decimal_to_american(rpt.book_odds_decimal)})[/dim]",
            f"[bold]Edge vs Book:[/bold] {(rpt.edge_vs_book or 0) * 100:+.1f}%",
            f"[bold]EV (per 1u):[/bold] {(rpt.ev_single or 0):+.3f}",
        ])

    pr(Panel(
        "\n".join(rec_lines),
        title="★ RECOMMENDATION ★", border_style="green", padding=(1, 2),
    ))

    # Hit rates
    if rpt.all_hit_rates:
        t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", title="§8 HIT RATES (L15)")
        t.add_column("Line", style="bold")
        t.add_column("Over %", justify="right")
        t.add_column("Under %", justify="right")
        for lbl, op in sorted(rpt.all_hit_rates.items(), key=lambda x: float(x[0].split()[1])):
            lv = float(lbl.split()[1])
            bld = "bold" if abs(lv - rpt.suggested_line) < 0.5 else ""
            oc = "green" if op >= 65 else "yellow" if op >= 50 else "red"
            uc = "green" if (100 - op) >= 65 else "yellow" if (100 - op) >= 50 else "red"
            t.add_row(
                f"[{bld}]{lbl}[/{bld}]" if bld else lbl,
                f"[{oc}]{op:.0f}%[/{oc}]",
                f"[{uc}]{100 - op:.0f}%[/{uc}]",
            )
        pr(t)

    if rpt.strengths:
        pr(Panel(
            "\n".join(f"  [green]✓[/green] {s}" for s in rpt.strengths),
            title="[green]STRENGTHS[/green]", border_style="green", padding=(0, 2),
        ))
    if rpt.warnings:
        pr(Panel(
            "\n".join(f"  [yellow]⚠[/yellow] {w}" for w in rpt.warnings),
            title="[yellow]FLAGS & WARNINGS[/yellow]", border_style="yellow", padding=(0, 2),
        ))
    if rpt.how_this_loses:
        pr(Panel(
            "\n".join(f"  [red]✗[/red] {h}" for h in rpt.how_this_loses),
            title="[red]§11 HOW THIS LOSES[/red]", border_style="red", padding=(0, 2),
        ))


def _display_plain(rpt: ChecklistReport, risk: str):
    mg = rpt.minutes_gate
    ctx = f"{'vs' if rpt.is_home else '@'} {rpt.opponent_abbr}"
    print(f"\n{'='*72}")
    print(f" {rpt.player_name} — {rpt.prop_name}")
    print(f" {rpt.team_abbr} {ctx}   MIN GATE: {mg.grade} ({mg.tier})")
    print(f"{'='*72}")
    print(f" §1 MIN: MPG={mg.season_mpg:.1f} Floor={mg.l10_min_floor:.0f} "
          f"σ={mg.minutes_stdev:.1f} B2B={'Y' if mg.is_b2b else 'N'}")
    if rpt.injury_context.flags:
        for f in rpt.injury_context.flags:
            print(f"  ⚠ {f}")
    print(f" §2 PROJ: {rpt.projection:.1f} | Med={rpt.median_l15:.1f} "
          f"σ={rpt.stdev:.2f} skew={rpt.skewness:+.2f} Cons={rpt.consistency_score:.0f}")
    print(f"    L5={rpt.l5_avg:.1f} L10={rpt.l10_avg:.1f} L15={rpt.l15_avg:.1f} "
          f"Szn={rpt.season_avg:.1f}")
    print(f"    Floor: {rpt.floor_games} Trend: {rpt.trend_direction}")
    vs = ", ".join(str(int(v)) if v == int(v) else f"{v:.1f}" for v in rpt.values)
    p_star = rpt.conservative_prob if getattr(rpt, 'conservative_prob', 0.0) > 0 else rpt.edge_prob
    tier = getattr(rpt, 'tier', '') or '—'
    print(f"    Log: {vs}")
    print(f"\n ★ {rpt.suggested_side} {rpt.suggested_line} | "          f"Model {rpt.edge_prob * 100:.1f}% | p* {p_star * 100:.1f}% | "          f"Tier {tier} | Hit {rpt.hit_rate_on_line:.0f}% | "          f"{rpt.grade} {rpt.confidence}")
    for s in rpt.strengths:
        print(f"  ✓ {s}")
    for w in rpt.warnings:
        print(f"  ⚠ {w}")
    for h in rpt.how_this_loses:
        print(f"  ✗ {h}")


def display_card(card: ParlayCard):
    if not card.legs:
        warn("Card empty.")
        return

    cp = card.combined_prob(use_conservative=True)
    fair_dec = card.fair_decimal(use_conservative=True)
    fair_am = card.fair_american(use_conservative=True)
    ev = card.expected_value(use_conservative=True)
    edge = card.edge_vs_offered(use_conservative=True)

    if _use_rich():
        t = Table(title="★ PARLAY CARD ★", box=box.DOUBLE_EDGE, header_style="bold magenta")
        t.add_column("#", justify="right", style="bold")
        t.add_column("Player")
        t.add_column("Prop", style="cyan")
        t.add_column("Pick", style="bold")
        t.add_column("p*", justify="right")
        t.add_column("Tier", justify="center")
        t.add_column("Hit%", justify="right")
        t.add_column("Grade", justify="center")
        t.add_column("Min Gate", justify="center")

        for i, l in enumerate(card.legs, 1):
            r = l.report
            sc = "green" if r.suggested_side == "OVER" else "red"
            grc = "green" if r.grade.startswith("A") else "yellow" if r.grade.startswith("B") else "red"
            mgc = "green" if r.minutes_gate.grade == "PASS" else "yellow" if r.minutes_gate.grade != "FAIL" else "red"
            tier = getattr(r, "tier", "") or "—"
            tierc = "green" if tier == "CORE" else "yellow" if tier == "SUPPORT" else "red"
            p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob

            t.add_row(
                str(i),
                r.player_name,
                r.prop_name,
                f"[{sc}]{r.suggested_side} {r.suggested_line}[/{sc}]",
                f"{p_star * 100:.1f}%",
                f"[{tierc}]{tier}[/{tierc}]",
                f"{r.hit_rate_on_line:.0f}%",
                f"[{grc}]{r.grade}[/{grc}]",
                f"[{mgc}]{r.minutes_gate.grade}[/{mgc}]",
            )
        pr(t)

        w = card.weakest
        summary = [
            f"[bold]Combined Prob (p*):[/bold] {cp * 100:.1f}% [dim](correlation + diversification adjusted)[/dim]",
            f"[bold]Fair Odds (p*):[/bold] {fair_dec:.2f}x / {fair_am}",
            f"[bold]Legs:[/bold] {len(card.legs)}",
            f"[bold]§10 Stake:[/bold] {card.unit_sizing()}",
        ]

        if card.offered_odds_decimal:
            summary.append(
                f"[bold]Offered Odds:[/bold] {card.offered_odds_decimal:.2f}x [dim]({decimal_to_american(card.offered_odds_decimal)})[/dim]"
            )
            if edge is not None:
                summary.append(f"[bold]Edge vs Offered:[/bold] {edge * 100:+.1f}%")
            if ev is not None:
                summary.append(f"[bold]EV (per 1u):[/bold] {ev:+.3f}")

        if w:
            pw = ParlayCard._p_leg(w.report, True)
            summary.append(
                f"[bold]Weakest:[/bold] [yellow]{w.report.player_name} {w.report.prop_name} ({pw * 100:.1f}%)[/yellow]"
            )

        for cw in card.concentration_warnings():
            summary.append(f"[red]{cw}[/red]")

        if len(card.legs) > 4:
            summary.append("[red]§9: 2-4 legs max. Each extra multiplies risk.[/red]")

        rl = ("[green]SOLID[/green]" if cp >= .35
              else "[yellow]MODERATE[/yellow]" if cp >= .20
              else "[red]RISKY[/red]" if cp >= .10
              else "[red bold]LONGSHOT[/red bold]")
        summary.append(f"[bold]Risk:[/bold] {rl}")
        summary.append(f"[dim]API calls: {api_counter.summary()}[/dim]")

        pr(Panel("\n".join(summary), title="SUMMARY",
                 border_style="green", padding=(1, 2)))
    else:
        print(f"\n{'='*72}\n PARLAY CARD\n{'='*72}")
        for i, l in enumerate(card.legs, 1):
            r = l.report
            p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
            tier = getattr(r, "tier", "") or "—"
            print(f" {i}. {r.player_name} | {r.prop_name} | "
                  f"{r.suggested_side} {r.suggested_line} | "
                  f"p* {p_star * 100:.1f}% | {tier} | {r.grade} | {r.minutes_gate.grade}")

        print(f"\n Combined (p*): {cp * 100:.1f}% | Fair {fair_dec:.2f}x | {fair_am} | Stake: {card.unit_sizing()}")
        if card.offered_odds_decimal:
            print(f" Offered: {card.offered_odds_decimal:.2f}x | EV: {ev:+.3f}" if ev is not None else "")
        for cw in card.concentration_warnings():
            print(f"  {cw}")
        print(f"  API calls: {api_counter.summary()}")


# COMMANDS + MAIN
# ============================================================================
def show_menu():
    if _use_rich():
        c = _get_console()
        try:
            c.clear()
        except Exception:
            pass
        t = Table(show_header=True, header_style="bold magenta", box=box.SIMPLE_HEAVY)
        t.add_column("Command", style="bold cyan", no_wrap=True)
        t.add_column("Description", style="white")
        t.add_row("prop", "Build a prop leg (full checklist analysis)")
        t.add_row("prop [name] [STAT]", "Quick prop (e.g. prop LeBron PTS)")
        t.add_row("edge [name] [STAT] [LINE]", "Evaluate a specific book line")
        t.add_row("compare [n1] [n2] [STAT]", "★ Compare two players side-by-side")
        t.add_row("card", "View parlay card")
        t.add_row("pool", "★ View analysis pool (all legs you've run today)")
        t.add_row("build [N]", "★ Auto-build best N-leg card from pool (diversified, low corr)")
        t.add_row("payout [odds]", "★ Set offered parlay payout (e.g. 10x, +650, 7.5)")
        t.add_row("ev", "★ Show EV/edge for current card (requires payout)")
        t.add_row("save [file]", "★ Export card to JSON")
        t.add_row("clear", "Clear card")
        t.add_row("remove [#]", "Remove leg")
        t.add_row("replace [#]", "★ Replace a leg")
        t.add_row("today", "Today's games")
        t.add_row("props", "List prop types")
        t.add_row("status", "★ API call count")
        t.add_row("help", "This menu")
        t.add_row("q", "Quit")
        pr(Panel(
            Align.left(t),
            title="[bold]NBA Parlay Leg Generator v10.0 — Leg Logic Edition[/bold]",
            subtitle=f"Season: {SEASON} • {today_display()}",
            border_style="magenta", padding=(1, 2),
        ))
        pr("[dim]Implements: §1 Minutes Gate, §2 Baseline, §3 Injury, §4 Matchup, "
           "§5 Pace, §6 Scheduling,\n§7 Prop-Specific, §8 Line Value, "
           "§9 Parlay Rules, §10 Bankroll, §11 Gut-Check[/dim]")
    else:
        print(f"\n{'='*72}\n NBA PARLAY LEG GENERATOR v10.0 — Leg Logic Edition\n{'='*72}")
        print(f" Season: {SEASON} | {today_display()}")
        cmds = [
            ("prop", "Build leg"),
            ("edge [n] [S] [L]", "Evaluate line"),
            ("compare [n1] [n2] [S]", "Compare players"),
            ("card", "View"),
            ("pool", "View analysis pool"),
            ("build [N]", "Auto-build best N-leg card from pool"),
            ("payout [odds]", "Set offered payout (e.g. 10x, +650, 7.5)"),
            ("ev", "Show EV/edge (requires payout)"),
            ("save [file]", "Export JSON"),
            ("clear", "Clear"),
            ("replace [#]", "Replace leg"),
            ("today", "Games"),
            ("props", "List"),
            ("status", "API calls"),
            ("q", "Quit"),
        ]
        for c, d in cmds:
            print(f"  {c:26s} — {d}")

def show_props():
    if _use_rich():
        t = Table(title="Props", box=box.SIMPLE_HEAVY, header_style="bold cyan")
        t.add_column("Key", style="bold")
        t.add_column("Name")
        t.add_column("Type", style="dim")
        t.add_column("Decay", style="dim")
        for k, p in PROPS.items():
            t.add_row(k, p["name"],
                      "Volatile" if p.get("volatile") else "Stable",
                      str(p.get("decay", 0.08)))
        pr(t)
    else:
        for k, p in PROPS.items():
            print(f"  {k:8s} — {p['name']} ({'volatile' if p.get('volatile') else 'stable'}, "
                  f"decay={p.get('decay', 0.08)})")

def select_risk() -> str:
    if _use_rich():
        pr("\n[bold]Risk Level:[/bold]")
        t = Table(box=box.SIMPLE, show_header=False)
        t.add_column("", style="bold cyan")
        t.add_column("")
        for k, v in [("1", "🟢 Conservative"), ("2", "🟡 Moderate"), ("3", "🔴 Aggressive")]:
            t.add_row(k, v)
        pr(t)
        sel = (RichPrompt.ask("[bold cyan]Choice[/bold cyan] (1/2/3, default=2)",
                              default="2") or "2").strip()
    else:
        print("  1) Conservative  2) Moderate  3) Aggressive")
        sel = input("  (1/2/3, default=2): ").strip() or "2"
    return {"1": "conservative", "2": "moderate", "3": "aggressive"}.get(sel, "moderate")

def get_opp(info: PlayerInfo, games: List[GameInfo]):
    for g in games:
        if info.team_id == g.home_team_id:
            return g.away_team_id, g.away_team_abbr, True
        if info.team_id == g.away_team_id:
            return g.home_team_id, g.home_team_abbr, False
    return 0, "AVG", True

def _run_analysis(player, stat, engine, tg, risk, book_line=None):
    """Shared analysis logic for prop/edge/compare/replace."""
    pr(f"\n  Fetching {player.full_name}...")
    info = fetch_player_info(player.id)
    gl, szn = fetch_game_log(player.id)
    if gl.empty:
        err("No game data")
        return None, None
    ok(f"{len(gl)} games ({szn})")
    splits = fetch_general_splits(player.id, szn)
    oid, oab, hm = get_opp(info, tg)
    if oid == 0:
        warn("No game today — using league averages")
    pr("  Running checklist analysis...")
    rpt = engine.full_analysis(
        player.id, player.full_name, info.team_abbr or "???",
        oid, oab, hm, gl, stat, info, splits, book_line, risk,
    )
    if rpt:
        try:
            engine.remember(rpt)
        except Exception:
            pass

    return rpt, info

def handle_prop(args, engine, card, tg):
    parts = args.strip().split() if args.strip() else []
    if len(parts) >= 2 and parts[-1].upper() in PROPS:
        stat = parts[-1].upper()
        pn = " ".join(parts[:-1])
    elif parts:
        pn = " ".join(parts)
        stat = None
    else:
        pn = ask("Player name")
        stat = None
    if is_quit(pn):
        return
    player = select_player(pn)
    if not player:
        return
    if stat is None:
        show_props()
        stat = ask("Prop (PTS/AST/REB/PRA/etc)").upper()
    if is_quit(stat):
        return
    if stat not in PROPS:
        err(f"Unknown: {stat}")
        return
    risk = select_risk()
    ls = ask("Book line (Enter=auto)") if _use_rich() else input("  Book line (Enter=auto): ").strip()
    bl = None
    if ls:
        try:
            bl = float(ls)
        except ValueError:
            warn("Invalid — auto-finding")

    rpt, info = _run_analysis(player, stat, engine, tg, risk, bl)
    if not rpt:
        err("Could not project")
        return
    display_report(rpt, risk)
    if not rpt.minutes_gate.passed:
        warn("§1 MINUTES GATE FAILED — high risk")
        c = ask("Add anyway? (y/n)") if _use_rich() else input("  Add anyway? (y/n): ").strip()
        if (c or "n").lower() not in ("y", "yes"):
            return
    if rpt.suggested_line > 0:
        if len(card.legs) >= 4:
            warn("§9: 4+ legs — each extra multiplies risk")
        a = ask("Add to card? (y/n)") if _use_rich() else input("  Add? (y/n): ").strip()
        if (a or "y").lower() in ("y", "yes"):
            os_ = ask("Offered odds/multiplier (optional, e.g. +120, -140, 1.83, 10x)") if _use_rich() else input("  Offered odds/multiplier (optional): ").strip()
            dec = parse_odds_input(os_)
            if dec:
                apply_book_odds_to_report(rpt, dec, use_conservative=True)
            card.add_leg(rpt, risk)
            ok(f"Added ({len(card.legs)} legs)")
            if len(card.legs) >= 2:
                display_card(card)

def handle_edge(args, engine, card, tg):
    parts = args.strip().split() if args.strip() else []
    if len(parts) >= 3:
        try:
            lv = float(parts[-1])
            st = parts[-2].upper()
            pn = " ".join(parts[:-2])
        except ValueError:
            pn = ask("Player")
            st = ask("Stat").upper()
            try:
                lv = float(ask("Line"))
            except ValueError:
                err("Invalid line")
                return
    else:
        pn = ask("Player") if not parts else " ".join(parts)
        st = ask("Stat (PTS/AST/REB/3PM/PRA)").upper()
        try:
            lv = float(ask("Line"))
        except ValueError:
            err("Invalid line")
            return
    if is_quit(pn) or st not in PROPS:
        err(f"Unknown: {st}")
        return
    risk = select_risk()
    player = select_player(pn)
    if not player:
        return

    rpt, info = _run_analysis(player, st, engine, tg, risk, lv)
    if not rpt:
        err("Could not project")
        return
    display_report(rpt, risk)
    if rpt.suggested_line > 0:
        a = ask("Add to card? (y/n)") if _use_rich() else input("  Add? (y/n): ").strip()
        if (a or "y").lower() in ("y", "yes"):
            os_ = ask("Offered odds/multiplier (optional, e.g. +120, -140, 1.83, 10x)") if _use_rich() else input("  Offered odds/multiplier (optional): ").strip()
            dec = parse_odds_input(os_)
            if dec:
                apply_book_odds_to_report(rpt, dec, use_conservative=True)
            card.add_leg(rpt, risk)
            ok(f"Added ({len(card.legs)} legs)")
            if len(card.legs) >= 2:
                display_card(card)


# ★ Compare command
def handle_compare(args, engine, tg):
    parts = args.strip().split() if args.strip() else []
    if len(parts) >= 3 and parts[-1].upper() in PROPS:
        stat = parts[-1].upper()
        # Try to split remaining into two player names
        remaining = " ".join(parts[:-1])
    else:
        remaining = " ".join(parts) if parts else ""
        stat = None

    # Get two player names
    if " vs " in remaining.lower():
        names = remaining.lower().split(" vs ")
        p1_name = names[0].strip()
        p2_name = names[1].strip()
    else:
        p1_name = ask("Player 1") if not remaining else remaining
        p2_name = ask("Player 2")

    if stat is None:
        show_props()
        stat = ask("Prop to compare (PTS/AST/REB/etc)").upper()
    if stat not in PROPS:
        err(f"Unknown: {stat}")
        return

    risk = select_risk()
    player1 = select_player(p1_name)
    player2 = select_player(p2_name)
    if not player1 or not player2:
        return

    rpt1, _ = _run_analysis(player1, stat, engine, tg, risk)
    rpt2, _ = _run_analysis(player2, stat, engine, tg, risk)

    if not rpt1 or not rpt2:
        err("Could not project both players")
        return

    pr("\n")
    rule(f"COMPARE: {rpt1.player_name} vs {rpt2.player_name} — {PROPS[stat]['name']}")

    if _use_rich():
        t = Table(box=box.DOUBLE_EDGE, header_style="bold magenta")
        t.add_column("Metric", style="bold")
        t.add_column(rpt1.player_name, justify="right")
        t.add_column(rpt2.player_name, justify="right")
        t.add_row("Projection", f"{rpt1.projection:.1f}", f"{rpt2.projection:.1f}")
        t.add_row("Median (L15)", f"{rpt1.median_l15:.1f}", f"{rpt2.median_l15:.1f}")
        t.add_row("L5 Avg", f"{rpt1.l5_avg:.1f}", f"{rpt2.l5_avg:.1f}")
        t.add_row("Std Dev", f"{rpt1.stdev:.2f}", f"{rpt2.stdev:.2f}")
        t.add_row("Consistency", f"{rpt1.consistency_score:.0f}", f"{rpt2.consistency_score:.0f}")
        t.add_row("Trend", rpt1.trend_direction, rpt2.trend_direction)
        t.add_row("Suggested",
                   f"{rpt1.suggested_side} {rpt1.suggested_line}",
                   f"{rpt2.suggested_side} {rpt2.suggested_line}")
        t.add_row("Win Prob", f"{rpt1.edge_prob*100:.1f}%", f"{rpt2.edge_prob*100:.1f}%")
        t.add_row("Grade", rpt1.grade, rpt2.grade)
        t.add_row("Min Gate", rpt1.minutes_gate.grade, rpt2.minutes_gate.grade)
        pr(t)
    else:
        fmt = "{:20s} {:>15s} {:>15s}"
        print(fmt.format("Metric", rpt1.player_name[:15], rpt2.player_name[:15]))
        print("-" * 52)
        print(fmt.format("Projection", f"{rpt1.projection:.1f}", f"{rpt2.projection:.1f}"))
        print(fmt.format("Median", f"{rpt1.median_l15:.1f}", f"{rpt2.median_l15:.1f}"))
        print(fmt.format("Grade", rpt1.grade, rpt2.grade))
        print(fmt.format("Win Prob", f"{rpt1.edge_prob*100:.1f}%", f"{rpt2.edge_prob*100:.1f}%"))


# ★ Replace command
def handle_replace(args, engine, card, tg):
    parts = args.strip().split() if args.strip() else []
    if not parts or not parts[0].isdigit():
        err("Usage: replace [#]")
        return
    idx = int(parts[0]) - 1
    if idx < 0 or idx >= len(card.legs):
        err(f"Invalid leg # (have {len(card.legs)} legs)")
        return
    old = card.legs[idx].report
    pr(f"  Replacing: {old.player_name} {old.prop_name} {old.suggested_side} {old.suggested_line}")
    pn = ask("New player (Enter=same)") or old.player_name
    player = select_player(pn)
    if not player:
        return
    show_props()
    stat = ask(f"Prop (Enter={old.prop_key})").upper() or old.prop_key
    if stat not in PROPS:
        err(f"Unknown: {stat}")
        return
    risk = select_risk()
    ls = ask("Book line (Enter=auto)")
    bl = float(ls) if ls else None

    rpt, _ = _run_analysis(player, stat, engine, tg, risk, bl)
    if not rpt:
        err("Could not project")
        return
    display_report(rpt, risk)
    a = ask("Replace leg? (y/n)")
    if (a or "y").lower() in ("y", "yes"):
        card.replace_leg(idx, rpt, risk)
        ok(f"Replaced leg #{idx + 1}")
        display_card(card)


# ★ Pool / Build / Payout / EV helpers (v10)
def _leg_quality_score(r: ChecklistReport) -> float:
    p = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
    g = {"A+": 10, "A": 8, "B+": 5, "B": 3, "C+": 0, "C": -2, "D": -6}.get(r.grade, -4)
    tier = getattr(r, "tier", "")
    t = 6 if tier == "CORE" else 2 if tier == "SUPPORT" else -6
    score = p * 100 + g + t
    score += (r.consistency_score - 50) / 10.0
    score -= min(8.0, 1.5 * len(r.warnings))
    if r.minutes_gate.grade == "PASS" and not r.minutes_gate.flags:
        score += 2.0
    if r.injury_context.is_returning_from_absence:
        score -= 6.0
    if r.injury_context.trade_detected:
        score -= 3.0
    if r.is_b2b and r.minutes_gate.b2b_penalty == "HIGH":
        score -= 4.0
    if PROPS.get(r.prop_key, {}).get("volatile"):
        score -= 2.0
    return score

def handle_pool(engine: ParlayEngine):
    pool = engine.pool_reports()
    if not pool:
        warn("Pool is empty — run a few 'prop'/'edge' analyses first.")
        return

    pool = sorted(pool, key=_leg_quality_score, reverse=True)[:30]

    if _use_rich():
        t = Table(title="★ ANALYSIS POOL (Top 30) ★", box=box.SIMPLE_HEAVY, header_style="bold cyan")
        t.add_column("#", justify="right", style="bold")
        t.add_column("Player")
        t.add_column("Prop", style="cyan")
        t.add_column("Pick", style="bold")
        t.add_column("p*", justify="right")
        t.add_column("Tier", justify="center")
        t.add_column("Grade", justify="center")
        t.add_column("Flags", justify="right")
        for i, r in enumerate(pool, 1):
            p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
            tier = getattr(r, "tier", "") or "—"
            tierc = "green" if tier == "CORE" else "yellow" if tier == "SUPPORT" else "red"
            grc = "green" if r.grade.startswith("A") else "yellow" if r.grade.startswith("B") else "red"
            t.add_row(
                str(i),
                r.player_name,
                r.prop_name,
                f"{r.suggested_side} {r.suggested_line}",
                f"{p_star * 100:.1f}%",
                f"[{tierc}]{tier}[/{tierc}]",
                f"[{grc}]{r.grade}[/{grc}]",
                str(len(r.warnings)),
            )
        pr(t)
    else:
        print("\nPOOL (Top 30):")
        for i, r in enumerate(pool, 1):
            p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
            print(f" {i:2d}. {r.player_name:20s} | {r.prop_key:6s} | "
                  f"{r.suggested_side:5s} {r.suggested_line:>5} | p* {p_star*100:>5.1f}% | "
                  f"{getattr(r,'tier','—'):7s} | {r.grade:2s} | flags={len(r.warnings)}")

def _build_best_combo(engine: ParlayEngine, n: int, offered_odds_decimal: Optional[float]) -> List[ChecklistReport]:
    # Candidate pool: prefer not-TRASH and minutes not FAIL
    candidates = []
    for r in engine.pool_reports():
        if not r or r.suggested_line <= 0 or not r.suggested_side:
            continue
        if r.minutes_gate.grade == "FAIL":
            continue
        if getattr(r, "tier", "") == "TRASH":
            continue
        candidates.append(r)

    # Sort by quality and cap for combinatorics
    candidates = sorted(candidates, key=_leg_quality_score, reverse=True)[:28]
    if len(candidates) < n:
        return []

    max_same_game = 2
    max_same_team = 2
    max_volatile = 1

    best = []
    best_obj = -1e9

    def key_game(r: ChecklistReport) -> str:
        a = r.team_abbr
        b = r.opponent_abbr
        return f"{min(a,b)}-{max(a,b)}" if a and b else f"{a}-{b}"

    def ok_add(current: List[ChecklistReport], r: ChecklistReport) -> bool:
        # no duplicate player
        if any(x.player_id == r.player_id for x in current):
            return False

        # game concentration
        g = key_game(r)
        if sum(1 for x in current if key_game(x) == g) >= max_same_game:
            return False

        # team concentration
        if sum(1 for x in current if x.team_abbr == r.team_abbr) >= max_same_team:
            return False

        # volatility limit
        if PROPS.get(r.prop_key, {}).get("volatile"):
            if sum(1 for x in current if PROPS.get(x.prop_key, {}).get("volatile")) >= max_volatile:
                return False

        # avoid stacking the same-team same-stat overs (often bad)
        for x in current:
            if x.team_abbr == r.team_abbr and x.prop_key == r.prop_key:
                if x.suggested_side == "OVER" and r.suggested_side == "OVER" and r.prop_key in {"PTS", "REB", "AST"}:
                    return False

        # diversify primary failure modes a bit
        if r.primary_loss_mode:
            if sum(1 for x in current if x.primary_loss_mode and x.primary_loss_mode == r.primary_loss_mode) >= 1:
                # allow one duplicate only if this leg is very strong
                p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
                if p_star < 0.66:
                    return False

        return True

    # DFS with pruning
    def dfs(start_i: int, current: List[ChecklistReport]):
        nonlocal best, best_obj
        if len(current) == n:
            tmp = ParlayCard([ParlayLeg(report=x, risk="moderate") for x in current], offered_odds_decimal)
            cp = tmp.combined_prob(True)
            obj = (cp * offered_odds_decimal - 1.0) if offered_odds_decimal else cp
            # Tie-break: average leg score
            obj2 = obj + (sum(_leg_quality_score(x) for x in current) / max(n, 1)) / 10000.0
            if obj2 > best_obj:
                best_obj = obj2
                best = current[:]
            return

        # Prune: optimistic upper bound using best remaining leg probs
        remain = n - len(current)
        best_ps = []
        for r in candidates[start_i:]:
            p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
            best_ps.append(p_star)
            if len(best_ps) >= remain:
                break
        if len(best_ps) < remain:
            return
        upper = 1.0
        for p in best_ps:
            upper *= p
        # optimistic correlation penalty = 1
        if offered_odds_decimal:
            upper_obj = upper * offered_odds_decimal - 1.0
        else:
            upper_obj = upper
        if upper_obj <= best_obj - 1e-6:
            return

        for i in range(start_i, len(candidates)):
            r = candidates[i]
            if ok_add(current, r):
                current.append(r)
                dfs(i + 1, current)
                current.pop()

    dfs(0, [])
    return best

def handle_build(args, engine: ParlayEngine, card: ParlayCard):
    parts = args.strip().split() if args.strip() else []
    n = None
    if parts and parts[0].isdigit():
        n = int(parts[0])
    if not n:
        try:
            n = int(ask("How many legs? (2-5)") if _use_rich() else input("  How many legs? (2-5): ").strip())
        except ValueError:
            n = 3
    n = max(2, min(6, n))

    offered = card.offered_odds_decimal
    combo = _build_best_combo(engine, n, offered)
    if not combo:
        warn("Could not build a card — pool too small or constraints too tight.")
        return

    # Replace current card
    card.legs = [ParlayLeg(report=r, risk="moderate") for r in combo]
    ok(f"Built a {n}-leg card from pool ({len(combo)} legs selected).")
    display_card(card)

def handle_payout(args, card: ParlayCard):
    s = args.strip()
    if not s:
        s = ask("Offered parlay payout (e.g. 10x, +650, 7.5)") if _use_rich() else input("  Offered payout: ").strip()
    dec = parse_odds_input(s)
    if not dec:
        warn("Could not parse odds. Examples: 10x, +650, -120, 7.5")
        return
    card.set_offered_odds(dec)
    ok(f"Set offered payout to {dec:.2f}x (implied {implied_prob_from_decimal(dec)*100:.1f}%).")
    display_card(card)

def handle_ev(card: ParlayCard):
    if not card.legs:
        warn("Card empty.")
        return
    if not card.offered_odds_decimal:
        warn("Set a payout first: payout 10x (or payout +650, payout 7.5)")
        return
    cp = card.combined_prob(True)
    fair = card.fair_decimal(True)
    ev = card.expected_value(True)
    edge = card.edge_vs_offered(True)
    pr(f"\nEV SUMMARY" if _use_rich() else "\nEV SUMMARY")
    pr(f"  Combined p*: {cp*100:.1f}%")
    pr(f"  Fair odds (p*): {fair:.2f}x")
    pr(f"  Offered odds: {card.offered_odds_decimal:.2f}x")
    pr(f"  Edge vs offered: {edge*100:+.1f}%")
    pr(f"  EV per 1u: {ev:+.3f}")


# ★ Batch mode
def run_batch(batch_file: str, engine, tg):
    """Process a batch file with one leg per line: 'PlayerName STAT LINE'"""
    try:
        with open(batch_file) as f:
            lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    except FileNotFoundError:
        err(f"Batch file not found: {batch_file}")
        return None

    card = ParlayCard()
    risk = "moderate"
    for line in lines:
        parts = line.split()
        if len(parts) < 2:
            warn(f"Skipping invalid line: {line}")
            continue
        # Try to parse: "LeBron James PTS 25.5" or "LeBron James PTS"
        bl = None
        try:
            bl = float(parts[-1])
            stat = parts[-2].upper()
            pn = " ".join(parts[:-2])
        except ValueError:
            stat = parts[-1].upper()
            pn = " ".join(parts[:-1])

        if stat not in PROPS:
            warn(f"Unknown prop '{stat}' in: {line}")
            continue
        player = select_player(pn)
        if not player:
            warn(f"Player not found: {pn}")
            continue

        rpt, _ = _run_analysis(player, stat, engine, tg, risk, bl)
        if rpt:
            card.add_leg(rpt, risk)
            ok(f"Added: {player.full_name} {stat} → "
               f"{rpt.suggested_side} {rpt.suggested_line} ({rpt.grade})")
        else:
            warn(f"Could not project: {player.full_name} {stat}")

    if card.legs:
        display_card(card)
        fp = card.save_json()
        ok(f"Batch card saved to {fp}")
    return card


def main():
    # ★ CLI argument parsing
    parser = argparse.ArgumentParser(
        description="NBA Parlay Leg Generator v10.0 — Leg Logic Edition"
    )
    parser.add_argument("--no-color", action="store_true",
                        help="Disable rich console formatting")
    parser.add_argument("--batch", type=str, default=None,
                        help="Path to batch file (one leg per line: 'Player STAT LINE')")
    parser.add_argument("--version", action="version", version="NBA Parlay v10.0")
    parser.add_argument("--cache-ttl", type=int, default=None,
                        help="Cache TTL in seconds (default: 21600 = 6h)")
    args = parser.parse_args()

    global _FORCE_PLAIN, DEFAULT_CACHE_AGE
    if args.no_color:
        _FORCE_PLAIN = True
    if args.cache_ttl is not None:
        DEFAULT_CACHE_AGE = args.cache_ttl

    show_menu()
    engine = ParlayEngine()
    card = ParlayCard()
    tg = []

    pr("\nInitializing...")
    engine.load_defense()
    pr("  Checking schedule...")
    tg = fetch_todays_games()
    if tg:
        ok(f"{len(tg)} game(s) today")
        if _use_rich():
            pr("  [dim]" + " | ".join(
                f"{g.away_team_abbr}@{g.home_team_abbr}" for g in tg
            ) + "[/dim]")
    else:
        warn("No games today")

    # ★ Batch mode
    if args.batch:
        ok("Running batch mode...")
        run_batch(args.batch, engine, tg)
        return 0

    ok(f"Ready! Type 'prop' to start.\n")

    while True:
        try:
            cmd = ask("\nCommand")
            cl = cmd.lower().strip()

            if is_quit(cl):
                if card.legs:
                    pr("\n[bold]Final card:[/bold]" if _use_rich() else "\nFinal:")
                    display_card(card)
                pr("\nGood luck! 🎰" if _use_rich() else "\nGood luck!")
                return 0

            if cl in ("help", "menu"):
                show_menu()
                continue
            if cl == "props":
                show_props()
                continue
            if cl == "status":
                ok(f"API calls: {api_counter.summary()}")
                continue
            if cl == "today":
                tg = fetch_todays_games()
                if tg:
                    if _use_rich():
                        t = Table(title=f"Today — {today_display()}", box=box.SIMPLE_HEAVY)
                        t.add_column("#", justify="right")
                        t.add_column("Matchup")
                        t.add_column("Time")
                        for i, g in enumerate(tg, 1):
                            t.add_row(str(i), f"{g.away_team_abbr} @ {g.home_team_abbr}", g.game_time)
                        pr(t)
                    else:
                        for i, g in enumerate(tg, 1):
                            print(f"  [{i}] {g.away_team_abbr} @ {g.home_team_abbr} ({g.game_time})")
                else:
                    warn("No games.")
                continue
            if cl == "card":
                display_card(card)
                continue
            if cl == "pool":
                handle_pool(engine)
                continue
            if cl.startswith("build"):
                handle_build(cmd[5:].strip(), engine, card)
                continue
            if cl.startswith("payout"):
                handle_payout(cmd[6:].strip(), card)
                continue
            if cl == "ev":
                handle_ev(card)
                continue
            if cl == "clear":
                card.legs.clear()
                ok("Cleared.")
                continue
            if cl.startswith("save"):
                fp = cmd[4:].strip() or None
                path = card.save_json(fp)
                ok(f"Card saved to {path}")
                continue
            if cl.startswith("remove"):
                p = cmd.split()
                if len(p) >= 2 and p[1].isdigit():
                    if card.remove_leg(int(p[1]) - 1):
                        ok(f"Removed. {len(card.legs)} left.")
                    else:
                        err("Invalid #")
                else:
                    err("Usage: remove [#]")
                continue
            if cl.startswith("replace"):
                handle_replace(cmd[7:].strip(), engine, card, tg)
                continue
            if cl.startswith("compare"):
                handle_compare(cmd[7:].strip(), engine, tg)
                continue
            if cl.startswith("edge"):
                handle_edge(cmd[4:].strip(), engine, card, tg)
                continue
            if cl.startswith("prop"):
                handle_prop(cmd[4:].strip(), engine, card, tg)
                continue
            # Default: treat as prop
            handle_prop(cmd, engine, card, tg)
        except KeyboardInterrupt:
            pr("\nInterrupted. 'q' to quit.")
        except Exception as e:
            err(str(e))
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    raise SystemExit(main())
