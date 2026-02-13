"""ParlayEngine: the core analysis pipeline and minutes gate."""
from __future__ import annotations
import math
import statistics
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import pandas as pd

from nba_parlay.config import PROPS, RISK_PROFILES, DEFAULT_LG_AVGS, update_league_averages
from nba_parlay.console import ok, warn, pr
from nba_parlay.utils import (
    safe_div, is_valid, clamp, _skewness, prob_over,
    wilson_score, coeff_of_variation, floor_value,
    compute_trend_projection, momentum_score, consistency_profile,
    hit_rate_confidence, detect_regime_change,
    weighted_linear_regression,
)
from nba_parlay.models import (
    PlayerInfo, MinutesGate, ChecklistReport, InjuryContext,
    HustleStats, ShotProfile, ReboundProfile, OnOffImpact,
    GameLogQuality, VsOpponentStats, TeammateAbsenceContext,
    OpponentAbsenceContext, ScheduleDensity, PlayTypeProfile,
)
from nba_parlay.data import detect_injury_context, fetch_matchup_history


# ============================================================================
# §1: MINUTES GATE
# ============================================================================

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

    if gate.season_mpg < 24.0:
        gate.passed = False
        gate.tier = "LOW"
        gate.flags.append(
            f"Season MPG {gate.season_mpg:.1f} < 24.0 \u2014 hard fail, insufficient role"
        )
    elif gate.season_mpg < 30.0:
        gate.passed = True
        gate.tier = "BORDERLINE"
        gate.warnings.append(
            f"Season MPG {gate.season_mpg:.1f} (24-30 range) \u2014 per-minute rates used, "
            f"higher variance expected"
        )
    else:
        gate.passed = True
        gate.tier = "FULL"

    l10 = all_mins[:10] if len(all_mins) >= 10 else all_mins
    gate.l10_min_floor = min(l10) if l10 else 0.0
    if gate.l10_min_floor < 20:
        gate.flags.append(
            f"L10 minutes floor was {gate.l10_min_floor:.0f} min \u2014 investigate (DNP? blowout?)"
        )
    elif gate.l10_min_floor < 26:
        gate.warnings.append(
            f"L10 minutes floor was {gate.l10_min_floor:.0f} min \u2014 moderate variance"
        )

    if len(l10) >= 3:
        gate.minutes_stdev = statistics.pstdev(l10)
        if gate.minutes_stdev > 5:
            gate.flags.append(f"Minutes stdev {gate.minutes_stdev:.1f} HIGH (>5)")
        elif gate.minutes_stdev > 3.5:
            gate.warnings.append(f"Minutes stdev {gate.minutes_stdev:.1f} moderate")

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
                        f"B2B for age {info.age} \u2014 expect 2-4 fewer min + lower efficiency"
                    )
                elif info.age and info.age >= 27:
                    gate.b2b_penalty = "MODERATE"
                    gate.warnings.append(
                        f"B2B for age {info.age} \u2014 moderate fatigue risk"
                    )
                else:
                    gate.b2b_penalty = "LOW"
                    gate.warnings.append(
                        "B2B detected but player is young \u2014 minimal impact"
                    )
            elif delta >= 5:
                gate.warnings.append(
                    f"{delta} days rest \u2014 watch for rust or minute cap"
                )

    if book_line > 0 and gate.season_mpg > 0:
        prop = PROPS.get(prop_key, {})
        cols = prop.get("cols", ())
        if cols and all(c in game_log.columns for c in cols):
            stat_vals = game_log[list(cols)].apply(
                pd.to_numeric, errors="coerce"
            ).sum(axis=1).dropna().head(15).tolist()
            mins = all_mins[:15]
            if stat_vals and mins and len(stat_vals) == len(mins):
                rates = [safe_div(s, m) for s, m in zip(stat_vals, mins)]
                avg_rate = statistics.mean(rates) if rates else 0
                if avg_rate > 0:
                    gate.minutes_needed = book_line / avg_rate
                    if gate.minutes_needed > gate.season_mpg + gate.minutes_stdev:
                        gate.flags.append(
                            f"Line {book_line} needs ~{gate.minutes_needed:.0f} min "
                            f"(avg {gate.season_mpg:.0f} \u00b1 {gate.minutes_stdev:.1f})"
                        )

    if gate.passed is None:
        gate.passed = True
    return gate


# ============================================================================
# PARLAY ENGINE
# ============================================================================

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
        self.team_defense: Dict[int, object] = {}
        self.team_defense_l10: Dict[int, object] = {}
        self.pool: Dict[str, ChecklistReport] = {}
        self.pool_order: List[str] = []

    def load_defense(self):
        from nba_parlay.data import fetch_team_defense, fetch_team_defense_l10
        pr("  Loading team defense (season)...")
        self.team_defense = fetch_team_defense()
        if self.team_defense:
            ok(f"Loaded {len(self.team_defense)} teams (season)")
            # Patch league averages with live data
            update_league_averages(self.team_defense)
            ok("Live league averages patched into PROPS")
        else:
            warn("No season defense data — using hardcoded league averages")
        pr("  Loading team defense (L10)...")
        self.team_defense_l10 = fetch_team_defense_l10()
        if self.team_defense_l10:
            ok(f"Loaded {len(self.team_defense_l10)} teams (L10)")
        else:
            warn("No L10 defense data (will use season)")

    def remember(self, rpt: ChecklistReport):
        if not rpt or not rpt.player_id or not rpt.prop_key or not rpt.suggested_side or not rpt.suggested_line:
            return
        key = f"{rpt.player_id}:{rpt.prop_key}:{rpt.suggested_side}:{rpt.suggested_line}"
        self.pool[key] = rpt
        if key not in self.pool_order:
            self.pool_order.append(key)

    def pool_reports(self) -> List[ChecklistReport]:
        out = []
        for k in reversed(self.pool_order):
            r = self.pool.get(k)
            if r:
                out.append(r)
        return out

    # --- Extraction helpers ---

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
        if "MIN" not in df.columns or not vals:
            return vals
        mins = pd.to_numeric(df["MIN"], errors="coerce").dropna().head(n).tolist()
        if len(mins) != len(vals):
            return vals
        f = [v for v, m in zip(vals, mins) if float(m) >= self.MIN_FILTER]
        return f if len(f) >= 8 else vals

    def _ewma(self, vals: List[float], decay: float) -> float:
        if not vals:
            return 0.0
        w = [math.exp(-decay * i) for i in range(len(vals))]
        return sum(v * wi for v, wi in zip(vals, w)) / sum(w)

    def _rstdev(self, vals: List[float]) -> float:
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
        td = self.team_defense[oid]
        # Combo props: weighted blend of each component's defense
        combo_def = p.get("combo_defense")
        if combo_def:
            adj = 0.0
            total_weight = 0.0
            for opp_key, weight in combo_def:
                lg_avg = DEFAULT_LG_AVGS.get(opp_key, 1.0)
                val = getattr(td, opp_key, lg_avg)
                component = clamp(safe_div(val, lg_avg, 1.0), 0.88, 1.12)
                adj += weight * component
                total_weight += weight
            # Remaining weight (untracked components) gets neutral 1.0
            if total_weight < 1.0:
                adj += (1.0 - total_weight) * 1.0
            return adj if adj > 0 else 1.0
        # Single-stat props: original logic
        ok_ = p.get("opp_key")
        la = p.get("lg_avg")
        if ok_ is None or la is None or la <= 0:
            return 1.0
        val = getattr(td, ok_, la)
        return clamp(safe_div(val, la, 1.0), 0.88, 1.12)

    def _opp_adj_l10(self, oid: int, pk: str) -> float:
        defense = self.team_defense_l10 if self.team_defense_l10 else self.team_defense
        if oid not in defense or oid <= 0:
            return 1.0
        p = PROPS[pk]
        td = defense[oid]
        # Combo props: weighted blend of each component's defense
        combo_def = p.get("combo_defense")
        if combo_def:
            adj = 0.0
            total_weight = 0.0
            for opp_key, weight in combo_def:
                lg_avg = DEFAULT_LG_AVGS.get(opp_key, 1.0)
                val = getattr(td, opp_key, lg_avg)
                component = clamp(safe_div(val, lg_avg, 1.0), 0.88, 1.12)
                adj += weight * component
                total_weight += weight
            if total_weight < 1.0:
                adj += (1.0 - total_weight) * 1.0
            return adj if adj > 0 else 1.0
        # Single-stat props: original logic
        ok_ = p.get("opp_key")
        la = p.get("lg_avg")
        if ok_ is None or la is None or la <= 0:
            return 1.0
        val = getattr(td, ok_, la)
        return clamp(safe_div(val, la, 1.0), 0.88, 1.12)

    def _pace(self, oid: int, player_team_id: int = 0) -> float:
        """Two-team pace: average of player's team pace + opponent pace."""
        opp_pace = (self.team_defense[oid].pace
                    if oid in self.team_defense and oid > 0
                    else self.LG_PACE)
        own_pace = (self.team_defense[player_team_id].pace
                    if player_team_id in self.team_defense and player_team_id > 0
                    else self.LG_PACE)
        game_pace = (opp_pace + own_pace) / 2.0
        return clamp(game_pace / self.LG_PACE, 0.94, 1.06)

    def _def_rating_adj(self, oid: int) -> float:
        """Composite DEF_RATING adjustment — higher DEF_RATING = worse defense = easier matchup.
        League average DEF_RATING is ~112. Returns multiplicative factor."""
        if oid not in self.team_defense or oid <= 0:
            return 1.0
        td = self.team_defense[oid]
        dr = td.def_rating
        if dr <= 0 or dr > 200:
            return 1.0
        # Compute league avg DEF_RATING
        all_dr = [t.def_rating for t in self.team_defense.values() if 80 < t.def_rating < 150]
        lg_avg_dr = statistics.mean(all_dr) if all_dr else 112.0
        # Higher DEF_RATING than average = weaker defense = helps offensive player
        ratio = dr / lg_avg_dr
        # Small effect: 1% bump per 2 points of DEF_RATING above average
        return clamp(1.0 + (ratio - 1.0) * 0.5, 0.95, 1.05)

    # --- §2 Baseline computation ---

    def _compute_baseline(self, rpt: ChecklistReport, gl: pd.DataFrame,
                          pk: str, raw: List[float], filt: List[float]):
        prop = PROPS[pk]
        l15 = filt[:15]
        l10_ = filt[:10]
        l5 = filt[:5]

        rpt.values = raw[:15]
        rpt.filtered_values = l15

        rpt.l5_avg = statistics.mean(l5) if l5 else 0
        rpt.l10_avg = statistics.mean(l10_) if len(l10_) >= 5 else statistics.mean(l15)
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
        rpt.skewness = _skewness(l15)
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

    # --- §4.5 Game Log Quality ---

    def _analyze_game_quality(self, rpt: ChecklistReport, gl: pd.DataFrame,
                              pk: str, raw_values: List[float]):
        """Detect blowouts (player sat early), overtime inflation, close games."""
        gq = GameLogQuality()
        l15 = raw_values[:15]
        gq.total_games = len(l15)
        if gq.total_games < 3:
            rpt.game_quality = gq
            return

        avg_mpg = rpt.minutes_gate.season_mpg
        has_pm = "PLUS_MINUS" in gl.columns
        has_min = "MIN" in gl.columns

        mins = (
            pd.to_numeric(gl["MIN"], errors="coerce").dropna().head(15).tolist()
            if has_min else []
        )
        pm = (
            pd.to_numeric(gl["PLUS_MINUS"], errors="coerce").dropna().head(15).tolist()
            if has_pm else []
        )

        blowout_vals, ot_vals, close_vals, normal_vals = [], [], [], []
        clean_vals = []

        for i, val in enumerate(l15):
            m = float(mins[i]) if i < len(mins) else avg_mpg
            p = float(pm[i]) if i < len(pm) else 0

            is_blowout = abs(p) >= 20 and m < avg_mpg - 5
            is_ot = m > avg_mpg + 5
            is_close = abs(p) <= 5

            if is_blowout:
                gq.blowout_games += 1
                gq.blowout_indices.append(i)
                blowout_vals.append(val)
            elif is_ot:
                gq.overtime_games += 1
                gq.overtime_indices.append(i)
                ot_vals.append(val)
                clean_vals.append(val)
            else:
                normal_vals.append(val)
                clean_vals.append(val)

            if is_close:
                gq.close_game_count += 1
                close_vals.append(val)

        gq.blowout_avg = statistics.mean(blowout_vals) if blowout_vals else 0.0
        gq.overtime_avg = statistics.mean(ot_vals) if ot_vals else 0.0
        gq.close_game_avg = statistics.mean(close_vals) if close_vals else 0.0
        gq.normal_game_avg = statistics.mean(normal_vals) if normal_vals else 0.0
        gq.clean_values = clean_vals
        gq.clean_avg = statistics.mean(clean_vals) if clean_vals else rpt.l15_avg
        gq.clean_median = statistics.median(clean_vals) if clean_vals else rpt.median_l15

        # Flags
        if gq.blowout_games >= 3:
            gq.flags.append(
                f"{gq.blowout_games}/{gq.total_games} games were blowouts "
                f"where player sat early (avg {gq.blowout_avg:.1f} in blowouts "
                f"vs {gq.normal_game_avg:.1f} normal)"
            )
            rpt.warnings.append(
                f"Game quality: {gq.blowout_games} blowout games in L{gq.total_games} "
                f"\u2014 high variance from game environment"
            )
        elif gq.blowout_games >= 2:
            gq.flags.append(
                f"{gq.blowout_games} blowout games with reduced minutes"
            )

        if gq.overtime_games >= 2:
            gq.flags.append(
                f"{gq.overtime_games} likely OT games (inflated minutes/stats: "
                f"avg {gq.overtime_avg:.1f})"
            )
            if rpt.suggested_side == "OVER" or not rpt.suggested_side:
                rpt.warnings.append(
                    f"OT inflation: {gq.overtime_games} OT games inflate baseline "
                    f"(OT avg {gq.overtime_avg:.1f} vs normal {gq.normal_game_avg:.1f})"
                )

        if clean_vals and abs(gq.clean_avg - rpt.l15_avg) > 1.5:
            diff = gq.clean_avg - rpt.l15_avg
            rpt.warnings.append(
                f"Clean avg (excl blowouts): {gq.clean_avg:.1f} "
                f"vs L15 avg {rpt.l15_avg:.1f} ({diff:+.1f})"
            )

        if gq.close_game_count >= 3 and abs(gq.close_game_avg - rpt.l15_avg) > 2:
            rpt.strengths.append(
                f"Close-game avg: {gq.close_game_avg:.1f} over {gq.close_game_count} close games"
            ) if gq.close_game_avg > rpt.l15_avg else rpt.warnings.append(
                f"Close-game avg: {gq.close_game_avg:.1f} (below L15 {rpt.l15_avg:.1f}) "
                f"over {gq.close_game_count} close games"
            )

        rpt.game_quality = gq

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

    def _apply_matchup(self, rpt: ChecklistReport, pid: int, oid: int, pk: str,
                        player_team_id: int = 0):
        rpt.opp_def_adj = self._opp_adj(oid, pk)
        rpt.opp_def_adj_l10 = self._opp_adj_l10(oid, pk)
        rpt.pace_factor = self._pace(oid, player_team_id)

        if rpt.opp_def_adj > 1.04:
            rpt.strengths.append(
                f"Favorable defense: opp allows {(rpt.opp_def_adj - 1) * 100:+.1f}% vs lg avg"
            )
        elif rpt.opp_def_adj < 0.96:
            rpt.warnings.append(
                f"Tough defense: opp allows {(rpt.opp_def_adj - 1) * 100:.1f}% vs lg avg"
            )

        if abs(rpt.opp_def_adj_l10 - rpt.opp_def_adj) > 0.03:
            direction = "softer" if rpt.opp_def_adj_l10 > rpt.opp_def_adj else "tougher"
            rpt.warnings.append(
                f"Defense L10 trending {direction}: season {rpt.opp_def_adj:.3f} \u2192 "
                f"L10 {rpt.opp_def_adj_l10:.3f}"
            )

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

        # V12: Enhanced vs-opponent history using game-level data
        self._apply_vs_opponent(rpt, pid, oid, rpt.opponent_abbr, pk)

    def _apply_vs_opponent(self, rpt, pid, oid, opp_abbr, pk):
        """Enhanced vs-opponent analysis using game-by-game data."""
        from nba_parlay.data import (
            extract_vs_opponent_from_log, fetch_prev_season_vs_opponent,
            compute_vs_opponent_stats,
        )
        if not hasattr(self, '_game_log_cache') or pid not in self._game_log_cache:
            return
        gl = self._game_log_cache[pid]
        current_vals = extract_vs_opponent_from_log(gl, opp_abbr, pk)
        prev_gl = fetch_prev_season_vs_opponent(pid, oid) if oid > 0 else pd.DataFrame()
        overall_avg = rpt.season_avg if rpt.season_avg > 0 else rpt.l15_avg
        vs = compute_vs_opponent_stats(current_vals, prev_gl, opp_abbr, overall_avg, pk)
        if vs is None or vs.games_played < 2:
            return
        rpt.vs_opponent = vs

        # Compute matchup history adjustment from game-level data
        # (sole matchup factor — LeagueSeasonMatchups duplicate removed)
        ratio = vs.vs_overall_ratio
        if vs.games_played >= 4:
            weight = 0.25
        else:
            weight = 0.12
        adj = 1.0 + clamp((ratio - 1.0) * weight, -0.10, 0.10)
        rpt.factors["matchup_history"] = round(adj, 4)

        if ratio > 1.15:
            rpt.strengths.append(
                f"Historically strong vs {opp_abbr}: avg {vs.avg:.1f} "
                f"({(ratio - 1) * 100:+.0f}% vs overall) over {vs.games_played} games"
            )
        elif ratio < 0.85:
            rpt.warnings.append(
                f"Historically weak vs {opp_abbr}: avg {vs.avg:.1f} "
                f"({(ratio - 1) * 100:.0f}% vs overall) over {vs.games_played} games"
            )

    # --- §9.5 Teammate / Opponent context ---

    def _fetch_teammate_context(self, rpt: ChecklistReport, pid: int,
                                info: PlayerInfo, gl: pd.DataFrame, pk: str):
        """Detect absent teammates and compute historical stat impact."""
        from nba_parlay.data import (
            fetch_game_inactive_players, fetch_today_inactive,
            fetch_team_roster, compute_teammate_absence_context,
        )
        if not rpt.game_id_today or not info.team_id:
            return
        try:
            game_ids = gl["Game_ID"].dropna().head(15).tolist() if "Game_ID" in gl.columns else []
            if not game_ids:
                return

            inactive_map = fetch_game_inactive_players(game_ids)
            today_inactive = fetch_today_inactive(rpt.game_id_today)
            if not today_inactive:
                return

            roster = fetch_team_roster(info.team_id)
            if not roster:
                return

            ctx = compute_teammate_absence_context(
                pid, info.team_id, gl, inactive_map, today_inactive, roster, pk
            )
            if ctx is None:
                return

            rpt.teammate_context = ctx
            if abs(ctx.combined_adj - 1.0) > 0.005:
                rpt.factors["teammate_absent"] = ctx.combined_adj
        except Exception as e:
            import logging
            logging.getLogger("nba_parlay").debug(f"Teammate context failed: {e}")

    def _fetch_opponent_context(self, rpt: ChecklistReport, oid: int,
                                opp_abbr: str):
        """Check for absent opponent key players and assess defensive impact."""
        from nba_parlay.data import fetch_team_roster, fetch_today_inactive
        if not rpt.game_id_today or oid <= 0:
            return
        try:
            today_inactive = fetch_today_inactive(rpt.game_id_today)
            if not today_inactive:
                return

            opp_out = [p for p in today_inactive if p.get("team_id") == oid]
            if not opp_out:
                return

            roster = fetch_team_roster(oid)
            opp_names = [p["name"] for p in opp_out]

            # Assess defensive impact using L10 vs season defense differential
            l10_delta = rpt.opp_def_adj_l10 - rpt.opp_def_adj
            key_absences = len(opp_out)

            if l10_delta > 0.02 and key_absences >= 1:
                impact = "WEAKENED"
                adj = 1.0 + clamp(l10_delta * 0.3, 0.0, 0.04)
            elif l10_delta < -0.02 and key_absences >= 1:
                impact = "STRENGTHENED"
                adj = 1.0
            else:
                impact = "NEUTRAL"
                adj = 1.0

            rpt.opponent_context = OpponentAbsenceContext(
                absent_opponents=opp_names,
                key_absences=key_absences,
                defensive_impact=impact,
                adj=round(adj, 4),
                flags=[],
            )

            if adj != 1.0:
                rpt.factors["opp_absent"] = adj
                if impact == "WEAKENED":
                    rpt.strengths.append(
                        f"Opponent missing {key_absences} player(s): "
                        f"{', '.join(opp_names[:3])} \u2014 defense weakened"
                    )
        except Exception as e:
            import logging
            logging.getLogger("nba_parlay").debug(f"Opponent context failed: {e}")

    # --- Projection ---

    def _shooting_trend_adj(self, rpt: ChecklistReport,
                            gl: pd.DataFrame, pk: str) -> float:
        """Adjust for recent shooting efficiency trends (L3 vs L15).

        Applies to scoring-related props: PTS, 3PM, FGM, PA, PR, PRA.
        Returns multiplicative factor (e.g. 0.96 for cold streak, 1.04 for hot).
        """
        if pk not in ("PTS", "3PM", "FGM", "PA", "PR", "PRA"):
            return 1.0
        if "FG_PCT" not in gl.columns:
            return 1.0

        fg_pct = pd.to_numeric(
            gl["FG_PCT"], errors="coerce"
        ).dropna().head(15).tolist()
        if len(fg_pct) < 5:
            return 1.0

        # Normalize percentages (some game logs return 0-100 instead of 0-1)
        if fg_pct[0] > 1.5:
            fg_pct = [v / 100.0 for v in fg_pct]

        recent = statistics.mean(fg_pct[:3])
        baseline = statistics.mean(fg_pct)

        if baseline <= 0:
            return 1.0

        # Apply 30% of delta (mean reversion assumed)
        delta = (recent - baseline) / baseline
        adj = 1.0 + delta * 0.30
        adj = clamp(adj, 0.92, 1.08)

        # For 3PM, also factor in FG3_PCT specifically
        if pk == "3PM" and "FG3_PCT" in gl.columns:
            fg3_pct = pd.to_numeric(
                gl["FG3_PCT"], errors="coerce"
            ).dropna().head(15).tolist()
            if len(fg3_pct) >= 5:
                if fg3_pct[0] > 1.5:
                    fg3_pct = [v / 100.0 for v in fg3_pct]
                rec3 = statistics.mean(fg3_pct[:3])
                base3 = statistics.mean(fg3_pct)
                if base3 > 0:
                    delta3 = (rec3 - base3) / base3
                    adj3 = 1.0 + delta3 * 0.30
                    adj = (adj + clamp(adj3, 0.90, 1.10)) / 2

        rpt.factors["shooting_trend"] = round(adj, 4)
        return adj

    def _efficiency_model_pts(self, gl: pd.DataFrame,
                              decay: float) -> float:
        """Decompose points into volume × efficiency components.

        Returns expected points from:
          (FGA × FG_PCT × 2) + (FG3A × FG3_PCT) + (FTA × FT_PCT)
        using EWMA-weighted components.
        """
        required = ["FGA", "FG_PCT", "FG3A", "FG3_PCT", "FTA", "FT_PCT"]
        if not all(c in gl.columns for c in required):
            return 0.0

        def _col(name: str) -> List[float]:
            vals = pd.to_numeric(
                gl[name], errors="coerce"
            ).dropna().head(15).tolist()
            # Normalize percentages
            if vals and vals[0] > 1.5 and "PCT" in name:
                vals = [v / 100.0 for v in vals]
            return vals

        fga = _col("FGA")
        fg_pct = _col("FG_PCT")
        fg3a = _col("FG3A")
        fg3_pct = _col("FG3_PCT")
        fta = _col("FTA")
        ft_pct = _col("FT_PCT")

        if len(fga) < 5:
            return 0.0

        ewma = self._ewma
        # Expected PTS = (FGA × FG% × 2) + (FG3A × FG3% × extra point) + (FTA × FT%)
        # Note: FGA includes 3PA, so 3PM are worth 2pts from FGA×FG%
        # plus an extra 1pt from FG3A×FG3%.
        eff_pts = (ewma(fga, decay) * ewma(fg_pct, decay) * 2
                   + ewma(fg3a, decay) * ewma(fg3_pct, decay) * 1
                   + ewma(fta, decay) * ewma(ft_pct, decay))
        return eff_pts

    def _per_minute_projection(self, rpt: ChecklistReport,
                               gl: pd.DataFrame, l15: List[float],
                               decay: float) -> Tuple[float, float, float]:
        """Decompose projection into rate × minutes.

        Applies B2B and rust discounts to projected minutes (not to rate),
        since those factors primarily affect playing time.

        Returns (raw_projection, projected_minutes, per_minute_rate).
        Falls back to (0, 0, 0) if insufficient data.
        """
        if "MIN" not in gl.columns or not l15:
            return 0.0, 0.0, 0.0

        mins_raw = pd.to_numeric(
            gl["MIN"], errors="coerce"
        ).dropna().head(20).tolist()
        mins = [float(m) for m in mins_raw if float(m) >= self.MIN_FILTER]
        if len(mins) < 5:
            return 0.0, 0.0, 0.0

        # Per-minute rates: stat_value / minutes for each game
        min_count = min(len(l15), len(mins))
        rates = []
        for i in range(min_count):
            m = max(mins[i], 1.0)
            rates.append(l15[i] / m)

        if not rates:
            return 0.0, 0.0, 0.0

        # Project minutes (slower decay — minutes are more stable)
        proj_mins = self._ewma(mins[:15], 0.06)

        # Apply B2B and rust to projected minutes (not to rate)
        if rpt.is_b2b:
            if rpt.minutes_gate.b2b_penalty == "HIGH":
                proj_mins *= 0.94
            elif rpt.minutes_gate.b2b_penalty == "MODERATE":
                proj_mins *= 0.97
            else:
                proj_mins *= 0.99

        if rpt.injury_context.is_returning_from_absence:
            gb = rpt.injury_context.games_since_return
            if gb <= 1:
                proj_mins *= 0.92
            elif gb <= 3:
                proj_mins *= 0.96
            else:
                proj_mins *= 0.98

        # Project per-minute rate (use prop-specific decay)
        proj_rate = self._ewma(rates, decay)

        raw_proj = proj_rate * proj_mins
        return raw_proj, proj_mins, proj_rate

    def _apply_contextual_data(self, rpt: ChecklistReport, pid: int,
                               info: Optional[PlayerInfo], gl: pd.DataFrame,
                               splits: Optional[dict], pk: str,
                               oid: int, opp_abbr: str, is_home: bool):
        """V12.4: Gather and store all contextual intelligence on the report.
        This runs before _compute_projection so the projection can use these signals."""
        from nba_parlay.data import (
            compute_derived_metrics, extract_rest_day_split,
            extract_month_split, extract_pre_post_asb_split,
            extract_starter_split, compute_schedule_density,
            fetch_play_type_profile, fetch_player_estimated_metrics,
            fetch_clutch_splits, fetch_game_splits,
        )

        # --- Derived metrics from existing game log (zero API calls) ---
        derived = compute_derived_metrics(gl)
        rpt.derived_metrics = derived
        rpt.true_shooting_pct = derived.get("true_shooting_pct", 0.0)
        rpt.ast_tov_ratio = derived.get("ast_tov_ratio", 0.0)
        rpt.ft_rate = derived.get("ft_rate", 0.0)
        rpt.foul_rate = derived.get("foul_rate", 0.0)
        rpt.foul_trouble_risk = derived.get("foul_trouble_risk", "")

        # Foul trouble: safety flag and minutes risk
        if rpt.foul_trouble_risk == "HIGH":
            rpt.safety_flags.append(
                f"HIGH foul trouble risk: avg {derived.get('avg_pf', 0):.1f} PF, "
                f"{derived.get('high_foul_pct', 0):.0f}% games with 4+ fouls"
            )
            rpt.warnings.append(
                f"Foul-prone: {derived.get('avg_pf', 0):.1f} PF/game — "
                f"risk of reduced 4th-quarter minutes"
            )
        elif rpt.foul_trouble_risk == "MODERATE":
            rpt.factors["foul_trouble_risk"] = "MODERATE"

        # Usage proxy storage
        if derived.get("usage_proxy"):
            rpt.factors["usage_proxy"] = derived["usage_proxy"]

        # TS% trend intelligence
        ts_trend = derived.get("ts_pct_trend", 0)
        if ts_trend > 0.03:
            rpt.strengths.append(
                f"TS% trending UP: L5 {derived.get('ts_pct_l5', 0):.1%} vs "
                f"L15 {derived.get('true_shooting_pct', 0):.1%}"
            )
        elif ts_trend < -0.03:
            rpt.warnings.append(
                f"TS% trending DOWN: L5 {derived.get('ts_pct_l5', 0):.1%} vs "
                f"L15 {derived.get('true_shooting_pct', 0):.1%}"
            )

        # --- Already-fetched splits (zero API calls) ---
        if splits:
            rest_avg = extract_rest_day_split(splits, pk, rpt.rest_days)
            if is_valid(rest_avg) and rest_avg > 0:
                rpt.rest_split_avg = rest_avg
                rpt.factors["rest_day_split"] = round(rest_avg, 2)

            month_avg = extract_month_split(splits, pk)
            if is_valid(month_avg) and month_avg > 0:
                rpt.month_split_avg = month_avg
                rpt.factors["month_split"] = round(month_avg, 2)

            asb_avg = extract_pre_post_asb_split(splits, pk)
            if is_valid(asb_avg) and asb_avg > 0:
                rpt.pre_post_asb_avg = asb_avg
                rpt.factors["pre_post_asb_split"] = round(asb_avg, 2)

            starter_avg = extract_starter_split(splits, pk)
            if is_valid(starter_avg) and starter_avg > 0:
                rpt.starter_split_avg = starter_avg
                rpt.factors["starter_split"] = round(starter_avg, 2)

        # --- DEF_RATING composite (already fetched, never used) ---
        rpt.def_rating_adj = self._def_rating_adj(oid)
        if rpt.def_rating_adj != 1.0:
            rpt.factors["def_rating_adj"] = round(rpt.def_rating_adj, 4)

        # --- Schedule density (zero API calls — uses game log dates) ---
        team_abbr = rpt.team_abbr or (info.team_abbr if info else "")
        rpt.schedule_density = compute_schedule_density(
            gl, team_abbr, opp_abbr, is_home
        )
        if rpt.schedule_density.flags:
            rpt.warnings.extend(rpt.schedule_density.flags)
        if rpt.schedule_density.fatigue_factor < 1.0:
            rpt.factors["schedule_fatigue"] = rpt.schedule_density.fatigue_factor

        # Rest advantage
        rpt.rest_advantage = rpt.schedule_density.rest_advantage
        if rpt.rest_advantage >= 2:
            rpt.strengths.append(
                f"Rest advantage: +{rpt.rest_advantage} days more rest than opponent"
            )
            rpt.factors["rest_advantage"] = rpt.rest_advantage
        elif rpt.rest_advantage <= -2:
            rpt.warnings.append(
                f"Rest disadvantage: {rpt.rest_advantage} days less rest than opponent"
            )
            rpt.factors["rest_advantage"] = rpt.rest_advantage

        # --- Opponent strength of recent games ---
        # v12.5: DISABLED per backtest. Consistently 41% hit rate when active
        # vs 52% without (1045 pick sample). The logic of "expect regression after
        # tough opponents" sounds right but doesn't bear out in data.
        # self._compute_opp_strength_context(rpt, gl, pk)

        # --- New API endpoints (graceful failures) ---
        try:
            # Play type profile (1 call)
            ptp = fetch_play_type_profile(pid)
            if ptp:
                rpt.play_type_profile = ptp
                rpt.factors["self_created_pct"] = round(ptp.self_created_pct, 3)
                rpt.factors["teammate_dependent_pct"] = round(ptp.teammate_dependent_pct, 3)
                if ptp.transition_freq > 0.15:
                    rpt.strengths.append(
                        f"Transition-heavy ({ptp.transition_freq:.0%}): benefits from pace"
                    )
        except Exception:
            pass

        try:
            # Player estimated metrics (1 call, cached)
            est = fetch_player_estimated_metrics(pid)
            if est:
                rpt.usage_rate = est.get("usage_pct", 0.0)
                if rpt.usage_rate > 0:
                    rpt.factors["est_usage_pct"] = round(rpt.usage_rate, 3)
        except Exception:
            pass

        try:
            # Clutch splits (1 call)
            clutch = fetch_clutch_splits(pid, prop_key=pk)
            if clutch:
                rpt.clutch_profile = clutch
                overall = clutch.get("overall_avg", 0)
                clutch5 = clutch.get("clutch_last5min", 0)
                if overall > 0 and clutch5 > 0:
                    ratio = clutch5 / overall
                    rpt.factors["clutch_ratio"] = round(ratio, 3)
                    if ratio > 1.15:
                        rpt.strengths.append(
                            f"Clutch performer: {ratio:.0%} of normal in close games"
                        )
        except Exception:
            pass

        try:
            # Game splits (1 call)
            gsplits = fetch_game_splits(pid, prop_key=pk)
            if gsplits:
                rpt.game_splits = gsplits
                first_h = gsplits.get("first_half_avg", 0)
                second_h = gsplits.get("second_half_avg", 0)
                if first_h > 0 and second_h > 0:
                    rpt.factors["first_half_avg"] = round(first_h, 1)
                    rpt.factors["second_half_avg"] = round(second_h, 1)
        except Exception:
            pass

    def _compute_opp_strength_context(self, rpt: ChecklistReport,
                                       gl: pd.DataFrame, pk: str):
        """Weight recent performance by opponent defensive strength.
        If L3 games were against tough defenses, the 'slump' is matchup-driven."""
        if gl.empty or "MATCHUP" not in gl.columns:
            return
        matchups = gl["MATCHUP"].dropna().head(5).tolist()
        if len(matchups) < 3:
            return
        from nba_parlay.utils import get_all_teams
        all_teams = get_all_teams()
        # Build abbr -> team_id lookup
        abbr_to_id = {t["abbreviation"]: t["id"] for t in all_teams.values()}

        recent_def_adjusts = []
        for m in matchups[:3]:
            m_str = str(m)
            # Extract opponent abbreviation: "LAL vs. BOS" -> "BOS", "LAL @ BOS" -> "BOS"
            parts = m_str.replace("vs.", "@").split("@")
            if len(parts) >= 2:
                opp_a = parts[-1].strip().split()[0] if parts[-1].strip() else ""
            else:
                opp_a = ""
            if opp_a:
                opp_tid = abbr_to_id.get(opp_a, 0)
                if opp_tid > 0:
                    adj = self._opp_adj(opp_tid, pk)
                    recent_def_adjusts.append(adj)

        if len(recent_def_adjusts) >= 2:
            avg_recent_defense = statistics.mean(recent_def_adjusts)
            # If recent opponents were tough (adj < 0.96), player's stats were
            # suppressed by matchup, not by a real slump
            if avg_recent_defense < 0.96:
                # Recent games were against strong defenses — expect regression up
                opp_str_adj = 1.0 + (1.0 - avg_recent_defense) * 0.5
                rpt.opp_strength_adj = round(clamp(opp_str_adj, 1.0, 1.04), 4)
                rpt.factors["opp_strength_reversion"] = rpt.opp_strength_adj
                rpt.strengths.append(
                    f"Recent opponents were tough defenses (avg adj {avg_recent_defense:.3f}). "
                    f"Expect positive regression."
                )
            elif avg_recent_defense > 1.04:
                # Recent games were against weak defenses — stats may be inflated
                opp_str_adj = 1.0 - (avg_recent_defense - 1.0) * 0.3
                rpt.opp_strength_adj = round(clamp(opp_str_adj, 0.97, 1.0), 4)
                rpt.factors["opp_strength_reversion"] = rpt.opp_strength_adj
                rpt.warnings.append(
                    f"Recent opponents were weak defenses (avg adj {avg_recent_defense:.3f}). "
                    f"Stats may be inflated."
                )

    def _compute_projection(self, rpt: ChecklistReport, gl: pd.DataFrame,
                            pk: str, home: bool, oid: int):
        prop = PROPS[pk]
        l15 = rpt.filtered_values
        decay = prop.get("decay", 0.08)

        # Use clean values (blowouts excluded) when available
        gq = rpt.game_quality
        if gq and gq.blowout_games >= 2 and gq.clean_values:
            calc_vals = gq.clean_values
            med = gq.clean_median
            rpt.factors["clean_vals_used"] = len(gq.clean_values)
        else:
            calc_vals = l15
            med = rpt.median_l15

        # --- Extract minutes for trend projection ---
        mins_list = []
        if "MIN" in gl.columns:
            mins_raw = pd.to_numeric(
                gl["MIN"], errors="coerce"
            ).dropna().head(20).tolist()
            mins_list = [float(m) for m in mins_raw if float(m) >= self.MIN_FILTER]

        # --- v12.3: Multi-signal trend projection ---
        trend = compute_trend_projection(calc_vals, mins_list, decay)
        rpt.trend_projection = trend
        rpt.momentum = trend.get("momentum", 0.0)
        rpt.regression_r2 = trend.get("regression_r2", 0.0)
        rpt.regression_slope = trend.get("regression_slope", 0.0)

        # Store trend sub-signals as factors for transparency
        rpt.factors["trend_regression"] = trend.get("regression_proj", 0.0)
        rpt.factors["trend_ewma"] = trend.get("ewma_proj", 0.0)
        rpt.factors["trend_momentum"] = round(rpt.momentum, 1)
        rpt.factors["trend_r2"] = round(rpt.regression_r2, 4)
        weights_used = trend.get("weights_used", {})
        if weights_used:
            rpt.factors["trend_weights"] = weights_used

        # Regime change detection — store on report
        regime = trend.get("regime", {})
        if regime and regime.get("detected"):
            rpt.regime_detected = True
            rpt.regime_shift_pct = regime.get("shift_pct", 0.0)
            rpt.regime_after_avg = regime.get("after_avg", 0.0)
            rpt.factors["regime_shift_pct"] = rpt.regime_shift_pct
            rpt.factors["regime_after_avg"] = rpt.regime_after_avg
            if rpt.regime_shift_pct > 10:
                rpt.strengths.append(
                    f"Regime UP: recent avg {rpt.regime_after_avg:.1f} "
                    f"({rpt.regime_shift_pct:+.1f}% shift)"
                )
            elif rpt.regime_shift_pct < -10:
                rpt.warnings.append(
                    f"Regime DOWN: recent avg {rpt.regime_after_avg:.1f} "
                    f"({rpt.regime_shift_pct:+.1f}% shift)"
                )

        # Consistency profile — store grade
        cons = trend.get("consistency", {})
        rpt.consistency_grade = cons.get("grade", "")
        if cons.get("grade") == "ELITE":
            rpt.strengths.append(
                f"Consistency: ELITE (CV={cons.get('cv', 0):.2f}, "
                f"{cons.get('pct_within_20', 0):.0f}% within 20% of median)"
            )
        elif cons.get("grade") == "CHAOTIC":
            rpt.warnings.append(
                f"Consistency: CHAOTIC (CV={cons.get('cv', 0):.2f}) "
                f"-- high-variance, hard to predict"
            )

        # --- Use trend projection as primary base, blend with legacy signals ---
        trend_proj = trend.get("projection", 0.0)
        ea = self._ewma(calc_vals, decay)
        rpt.factors["exp_weighted"] = round(ea, 2)

        # Per-minute rate projection (still useful as a separate signal)
        rate_proj, proj_mins, proj_rate = self._per_minute_projection(
            rpt, gl, calc_vals, decay)
        if rate_proj > 0 and pk != "MIN":
            rpt.projected_minutes = round(proj_mins, 1)
            rpt.per_minute_rate = round(proj_rate, 4)
            rpt.factors["rate_proj"] = round(rate_proj, 2)

        if trend_proj > 0:
            # Primary: 55% trend projection (regression+EWMA+regime+rate+median)
            # Secondary: 25% per-minute rate (if available, else EWMA)
            # Anchor: 20% median (skew-resistant)
            rate_signal = rate_proj if rate_proj > 0 else ea
            if prop.get("volatile"):
                base = 0.45 * trend_proj + 0.25 * rate_signal + 0.30 * med
            else:
                base = 0.55 * trend_proj + 0.25 * rate_signal + 0.20 * med
        else:
            # Fallback to legacy blend
            if rate_proj > 0 and pk != "MIN":
                if prop.get("volatile"):
                    base = 0.40 * med + 0.35 * rate_proj + 0.25 * ea
                else:
                    base = 0.30 * med + 0.45 * rate_proj + 0.25 * ea
            else:
                if prop.get("volatile"):
                    base = 0.55 * med + 0.45 * ea
                else:
                    base = 0.30 * med + 0.70 * ea

        rpt.factors["base_blend"] = round(base, 2)

        # --- Efficiency model for PTS (Enhancement 2) ---
        if pk in ("PTS", "PA", "PR", "PRA"):
            eff_pts = self._efficiency_model_pts(gl, decay)
            if eff_pts > 0:
                if pk == "PTS":
                    base = 0.65 * base + 0.35 * eff_pts
                else:
                    base = 0.80 * base + 0.20 * eff_pts
                rpt.efficiency_pts = round(eff_pts, 2)
                rpt.factors["eff_pts"] = round(eff_pts, 2)

        ha = self.HOME.get(pk, 0.0)
        base *= (1 + ha) if home else (1 - ha)
        rpt.factors["home_away"] = round((1 + ha) if home else (1 - ha), 4)

        rs = rpt.home_avg if home else rpt.away_avg
        if is_valid(rs) and rpt.l15_avg > 0 and 0 < rs < rpt.l15_avg * 2.5:
            base = 0.85 * base + 0.15 * rs
            rpt.factors["split_blend"] = round(rs, 2)

        base *= (0.6 * rpt.opp_def_adj + 0.4 * rpt.opp_def_adj_l10)
        rpt.factors["opp_def"] = round(0.6 * rpt.opp_def_adj + 0.4 * rpt.opp_def_adj_l10, 4)

        pace_stats = {"PTS", "AST", "REB", "3PM", "PRA", "PA", "PR", "AR",
                      "FGM", "FGA", "FTM", "FTA", "3PA", "TOV", "STL", "STOCKS"}
        if pk in pace_stats:
            base *= rpt.pace_factor
            rpt.factors["pace"] = rpt.pace_factor

        # Minutes trend: only apply if per-minute rate was NOT used
        if rate_proj <= 0 and "MIN" in gl.columns and pk != "MIN":
            if len(mins_list) >= 5:
                rec = statistics.mean(mins_list[:3])
                ssn = statistics.mean(mins_list)
                if ssn > 0:
                    mr = clamp(rec / ssn, 0.85, 1.15)
                    base *= mr
                    rpt.factors["min_trend"] = round(mr, 4)

        if rpt.is_b2b and pk != "MIN":
            if rpt.minutes_gate.b2b_penalty == "HIGH":
                rpt.b2b_discount = 0.94
            elif rpt.minutes_gate.b2b_penalty == "MODERATE":
                rpt.b2b_discount = 0.97
            else:
                rpt.b2b_discount = 0.99
            # Only apply B2B to base if NOT already in rate projection
            if rate_proj <= 0:
                base *= rpt.b2b_discount
            rpt.factors["b2b"] = rpt.b2b_discount

        if rpt.injury_context.is_returning_from_absence:
            games_back = rpt.injury_context.games_since_return
            if games_back <= 1:
                rust = 0.92
            elif games_back <= 3:
                rust = 0.96
            else:
                rust = 0.98
            if rate_proj <= 0:
                base *= rust
            rpt.factors["rust"] = rust

        if rpt.injury_context.trade_detected:
            base *= 0.97
            rpt.factors["trade_adj"] = 0.97

        # --- Shooting trend (Enhancement 7) ---
        shoot_adj = self._shooting_trend_adj(rpt, gl, pk)
        if shoot_adj != 1.0:
            base *= shoot_adj

        # Position-based adjustment (set by _apply_tracking_adjustments)
        pos_adj = rpt.factors.get("position_adj")
        if pos_adj and pos_adj != 1.0:
            base *= pos_adj

        # On-court pace from on/off data
        ocp = rpt.factors.get("on_court_pace")
        if ocp and abs(ocp - 1.0) > 0.02:
            delta = (ocp - 1.0) * 0.30
            base *= (1.0 + delta)
            rpt.factors["on_court_pace_blend"] = round(1.0 + delta, 4)

        # V12: Vs-opponent matchup history (game-level data)
        mh = rpt.factors.get("matchup_history")
        if mh and mh != 1.0:
            base *= mh

        # V12: Teammate absence impact
        ta = rpt.factors.get("teammate_absent")
        if ta and ta != 1.0:
            base *= ta

        # V12: Opponent absence impact
        oa = rpt.factors.get("opp_absent")
        if oa and oa != 1.0:
            base *= oa

        # --- V12.4: Contextual intelligence adjustments ---
        # NOTE: Weights tuned via backtest (v12.5). Previously over-aggressive.

        # DEF_RATING composite: layered on top of per-stat defense adjustment
        # Reduced from 30% to 15% sensitivity — backtest showed minimal benefit
        if rpt.def_rating_adj != 1.0:
            delta = (rpt.def_rating_adj - 1.0) * 0.15
            base *= (1.0 + delta)
            rpt.factors["def_rating_blend"] = round(1.0 + delta, 4)

        # Schedule fatigue: DISABLED in projection per backtest
        # v12.4 original: 33% hit rate when applied. v12.5a halved: 35.6%.
        # v12.5b halved: 40%. Still harmful. Keep data on report for display
        # but do NOT adjust the projection — let it be a warning flag only.
        if (rpt.schedule_density and rpt.schedule_density.fatigue_factor < 1.0
                and pk != "MIN"):
            rpt.factors["fatigue_raw"] = rpt.schedule_density.fatigue_factor
            # NOT applied to base — flagged only

        # Rest-day split blending: reduced from 10% to 5%
        if is_valid(rpt.rest_split_avg) and rpt.rest_split_avg > 0 and rpt.l15_avg > 0:
            ratio = rpt.rest_split_avg / rpt.l15_avg
            if abs(ratio - 1.0) > 0.05:
                rest_adj = 1.0 + (ratio - 1.0) * 0.05
                base *= clamp(rest_adj, 0.97, 1.03)
                rpt.factors["rest_split_adj"] = round(rest_adj, 4)

        # Month split blending: reduced from 8% to 4%
        if is_valid(rpt.month_split_avg) and rpt.month_split_avg > 0 and rpt.l15_avg > 0:
            ratio = rpt.month_split_avg / rpt.l15_avg
            if abs(ratio - 1.0) > 0.05:
                month_adj = 1.0 + (ratio - 1.0) * 0.04
                base *= clamp(month_adj, 0.97, 1.03)
                rpt.factors["month_split_adj"] = round(month_adj, 4)

        # Opponent strength reversion: DISABLED per backtest
        # Was 40.9% hit rate when active vs 51.7% without — actively harmful
        # Keep the data on the report for display but don't adjust projection
        # if rpt.opp_strength_adj != 1.0:
        #     base *= rpt.opp_strength_adj

        # Play-type dependency + teammate absence interaction
        ptp = rpt.play_type_profile
        tc = rpt.teammate_context
        if ptp and tc and tc.absent_today:
            # If a teammate is out and this player depends heavily on teammates
            # for their scoring (high spot-up/cut/off-screen %), amplify the impact
            if ptp.teammate_dependent_pct > 0.40:
                dep_factor = 1.0 + (ptp.teammate_dependent_pct - 0.40) * 0.10
                tc_adj = rpt.factors.get("teammate_absent", 1.0)
                if tc_adj < 1.0:
                    # Amplify the negative impact
                    amplified = 1.0 + (tc_adj - 1.0) * dep_factor
                    rpt.factors["teammate_absent_amplified"] = round(amplified, 4)
                    base *= (amplified / tc_adj) if tc_adj != 0 else 1.0
            elif ptp.self_created_pct > 0.50:
                # Self-created scorers are LESS affected by teammate absence
                tc_adj = rpt.factors.get("teammate_absent", 1.0)
                if tc_adj < 1.0:
                    # Dampen the negative impact
                    dampened = 1.0 + (tc_adj - 1.0) * 0.60
                    rpt.factors["teammate_absent_dampened"] = round(dampened, 4)
                    base *= (dampened / tc_adj) if tc_adj != 0 else 1.0

        # Transition frequency × pace interaction
        if ptp and ptp.transition_freq > 0.10 and rpt.pace_factor > 1.0:
            # Transition-heavy players benefit MORE from high pace
            transition_pace_bonus = (rpt.pace_factor - 1.0) * ptp.transition_freq * 0.5
            base *= (1.0 + transition_pace_bonus)
            rpt.factors["transition_pace_bonus"] = round(1.0 + transition_pace_bonus, 4)

        # Foul trouble minutes discount (for non-MIN props)
        if rpt.foul_trouble_risk == "HIGH" and pk != "MIN":
            base *= 0.97
            rpt.factors["foul_trouble_adj"] = 0.97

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
                        f"FT floor: {rpt.fta_per_game:.1f} FTA \u00d7 {aftp:.0%} "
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
                    f"DREB heavy ({rpt.dreb_pct:.0f}%) \u2014 consistent, less effort-dependent"
                )

        if prop["mode"] == "combo" and len(prop["cols"]) >= 2:
            cvs = {}
            for c in prop["cols"]:
                if c in gl.columns:
                    cvs[c] = pd.to_numeric(
                        gl[c], errors="coerce"
                    ).dropna().head(15).tolist()

            cols = list(prop["cols"])
            if len(cvs) >= 2 and all(len(cvs.get(c, [])) >= 5 for c in cols):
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
                            pair_key = f"{c1}\u00d7{c2}"
                            rpt.combo_correlations[pair_key] = round(corr, 3)

                if rpt.combo_correlations:
                    avg_corr = statistics.mean(rpt.combo_correlations.values())
                    rpt.combo_correlation = avg_corr
                    if avg_corr > 0.3:
                        rpt.strengths.append(
                            f"Positive combo corr ({avg_corr:.2f}) \u2014 components rise/fall together"
                        )
                    elif avg_corr < -0.2:
                        rpt.warnings.append(
                            f"Negative combo corr ({avg_corr:.2f}) \u2014 components compete"
                        )

    # --- §8 Line evaluation ---

    def _evaluate_line(self, rpt: ChecklistReport, l15: List[float],
                       bline: Optional[float], risk: str, over_only: bool = False):
        sd = rpt.stdev
        if rpt.is_b2b:
            sd *= (1 + abs(rpt.b2b_discount - 1) * 0.3)

        prof = RISK_PROFILES[risk]
        skew = rpt.skewness if PROPS[rpt.prop_key].get("volatile") else 0.0

        # Use clean values for empirical hit rate when blowouts present
        gq = rpt.game_quality
        eval_l15 = (gq.clean_values if gq and gq.blowout_games >= 2
                    and gq.clean_values else l15)

        n_games = len(eval_l15)

        # --- v12.3: Enhanced probability blending ---
        # Three-signal blend: model (normal dist), empirical (raw), statistical (Wilson/Bayesian/recency)
        empirical_weight = min(n_games / 15.0, 1.0) * 0.35
        statistical_weight = min(n_games / 15.0, 1.0) * 0.25
        model_weight = 1.0 - empirical_weight - statistical_weight

        if bline is not None:
            tl = bline
            po = prob_over(rpt.projection, sd, bline, skew)
            pu = 1 - po

            # Raw empirical
            ho = sum(1 for v in eval_l15 if v > bline) / len(eval_l15) if eval_l15 else 0

            # Statistical hit-rate confidence (Wilson + Bayesian + recency-weighted)
            hrc = hit_rate_confidence(eval_l15, bline)
            rpt.hit_rate_detail = hrc

            # Blend: weighted_hit already combines recency weighting
            stat_over = hrc["weighted_hit"] / 100.0
            stat_under = 1.0 - stat_over

            blo = model_weight * po + empirical_weight * ho + statistical_weight * stat_over
            blu = model_weight * pu + empirical_weight * (1 - ho) + statistical_weight * stat_under

            # Store sub-signals for transparency
            rpt.factors["prob_model"] = round(po, 4)
            rpt.factors["prob_empirical"] = round(ho, 4)
            rpt.factors["prob_statistical"] = round(stat_over, 4)
            rpt.factors["prob_wilson_lower"] = hrc["wilson_lower"]
            rpt.factors["prob_bayesian"] = hrc["bayesian"]

            # Close-miss intelligence
            if hrc["close_misses"] >= 2 and rpt.suggested_side != "UNDER":
                rpt.warnings.append(
                    f"Close misses: {hrc['close_misses']} games missed line by <1 unit"
                )
            if hrc["streak_over"] >= 4:
                rpt.strengths.append(
                    f"Hot streak: {hrc['streak_over']} consecutive games over line"
                )
            elif hrc["streak_under"] >= 4:
                rpt.warnings.append(
                    f"Cold streak: {hrc['streak_under']} consecutive games under line"
                )

            # Margin analysis intelligence
            if hrc["margin_avg"] > 0:
                rpt.factors["margin_avg"] = hrc["margin_avg"]
            if hrc["margin_when_over"] > 3.0:
                rpt.strengths.append(
                    f"Strong clears: avg +{hrc['margin_when_over']:.1f} when over"
                )
            if hrc["margin_when_under"] < -3.0 and rpt.suggested_side == "OVER":
                rpt.warnings.append(
                    f"Hard misses: avg {hrc['margin_when_under']:.1f} when under"
                )

            # v12.5 CALIBRATION: Shrink probabilities toward 50%
            # Backtest showed massive overconfidence: 80%+ probs only hit 21%.
            # Apply Bayesian shrinkage: blend raw prob with 50% based on sample size.
            # With 15 games, shrink_factor ~ 0.30 (keep 70% of edge over 50%).
            # This maps e.g. raw 0.75 -> 0.50 + 0.70*(0.75-0.50) = 0.675
            shrink_strength = 0.55
            blo = 0.50 + (blo - 0.50) * (1.0 - shrink_strength)
            blu = 0.50 + (blu - 0.50) * (1.0 - shrink_strength)

            # v12.5: OVER preference bias.
            # Backtest (1045 picks): OVER 57.7% vs UNDER 47.8%.
            # NBA stats have positive skew (explosion games) making OVER
            # systematically undervalued. Give OVER a 3% edge.
            over_edge = 0.03
            if over_only or blo >= (blu - over_edge):
                rpt.suggested_side = "OVER"
                rpt.edge_prob = blo
            else:
                rpt.suggested_side = "UNDER"
                rpt.edge_prob = blu
            rpt.suggested_line = bline
        else:
            tl = self._find_optimal_line(rpt, eval_l15, sd, skew, prof,
                                          model_weight, empirical_weight,
                                          over_only=over_only,
                                          statistical_weight=statistical_weight)

        rpt.hit_rate_on_line = (
            sum(1 for v in eval_l15 if v > rpt.suggested_line) / len(eval_l15) * 100
            if eval_l15 else 0
        )
        if rpt.suggested_side == "UNDER":
            rpt.hit_rate_on_line = 100 - rpt.hit_rate_on_line

        # Compute hit_rate_detail for auto-line case (if not already set)
        if rpt.hit_rate_detail is None and eval_l15 and rpt.suggested_line > 0:
            rpt.hit_rate_detail = hit_rate_confidence(eval_l15, rpt.suggested_line)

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

        ctr = round(rpt.projection)
        for off in [-3, -2, -1, -0.5, 0, 0.5, 1, 2, 3]:
            ln = round(ctr + off, 1)
            if ln < 0.5:
                continue
            oc = sum(1 for v in eval_l15 if v > ln)
            rpt.all_hit_rates[f"O {ln}"] = round(oc / len(eval_l15) * 100, 1) if eval_l15 else 0

    def _find_optimal_line(self, rpt, l15, sd, skew, prof, mw, ew,
                           over_only=False, statistical_weight=0.0):
        best_line = round(rpt.projection * 2) / 2
        best_prob = 0.0
        best_side = "OVER"
        min_prob = prof["over_min_prob"]

        center = round(rpt.projection * 2) / 2

        def _blend_prob(ln):
            """Three-signal probability blend for a given line."""
            po = prob_over(rpt.projection, sd, ln, skew)
            ho = sum(1 for v in l15 if v > ln) / len(l15) if l15 else 0
            # Statistical signal from recency-weighted hit rate
            if statistical_weight > 0 and l15:
                hrc = hit_rate_confidence(l15, ln)
                stat_o = hrc["weighted_hit"] / 100.0
            else:
                stat_o = ho  # fallback to raw empirical
            blo = mw * po + ew * ho + statistical_weight * stat_o
            blu = mw * (1 - po) + ew * (1 - ho) + statistical_weight * (1 - stat_o)
            return blo, blu

        if over_only:
            found = False
            for half_steps in range(2, -17, -1):
                ln = center + half_steps * 0.5
                if ln < 0.5:
                    continue
                blo, _ = _blend_prob(ln)
                if blo >= min_prob:
                    best_line = ln
                    best_prob = blo
                    found = True
                    break

            if not found:
                safe = max(0.5, round((rpt.projection - sd * 0.5) * 2) / 2)
                blo, _ = _blend_prob(safe)
                best_line = safe
                best_prob = blo

            best_side = "OVER"
        else:
            for half_steps in range(-8, 9):
                ln = center + half_steps * 0.5
                if ln < 0.5:
                    continue
                blo, blu = _blend_prob(ln)

                if blo >= min_prob and blo > best_prob:
                    best_line = ln
                    best_side = "OVER"
                    best_prob = blo
                if blu >= min_prob and blu > best_prob:
                    best_line = ln
                    best_side = "UNDER"
                    best_prob = blu

            if best_prob == 0:
                best_line = round(rpt.projection * 2) / 2
                po = prob_over(rpt.projection, sd, best_line, skew)
                best_side = "OVER" if po >= 0.5 else "UNDER"
                best_prob = po if po >= 0.5 else 1 - po

        rpt.suggested_line = best_line
        rpt.suggested_side = best_side
        # v12.5: Apply same calibration shrinkage as bline path
        shrink_strength = 0.55
        rpt.edge_prob = 0.50 + (best_prob - 0.50) * (1.0 - shrink_strength)
        return best_line

    # --- Safety math (Wilson Score, CV, Floor) ---

    def _compute_safety_math(self, rpt: ChecklistReport, l15: List[float]):
        """Compute Wilson Score, CV, floor2, and v12.3 statistical signals."""
        # Hit count on the suggested line (from the L15 sample)
        if l15 and rpt.suggested_line > 0:
            hits = sum(1 for v in l15 if v > rpt.suggested_line)
            total = len(l15)
            rpt.wilson_score = wilson_score(hits, total, confidence=0.95)
        else:
            rpt.wilson_score = 0.0

        # Coefficient of variation
        l10 = l15[:10] if len(l15) >= 10 else l15
        rpt.cv = coeff_of_variation(l10)

        # Floor: 2nd-lowest value in last 10 games
        rpt.floor2 = floor_value(l10, nth=2)

        # --- v12.3: Additional safety signals from professional stats ---

        # Momentum-based safety flag
        if rpt.momentum < -30:
            rpt.safety_flags.append(
                f"STRONG NEGATIVE MOMENTUM ({rpt.momentum:.0f}): player trending down hard"
            )
        elif rpt.momentum < -15 and rpt.suggested_side == "OVER":
            rpt.safety_flags.append(
                f"Negative momentum ({rpt.momentum:.0f}) for OVER pick"
            )

        # Consistency-based safety flag
        if rpt.consistency_grade in ("VOLATILE", "CHAOTIC"):
            rpt.safety_flags.append(
                f"Consistency grade: {rpt.consistency_grade} -- unpredictable output"
            )

        # Regime-change safety flag
        if rpt.regime_detected and rpt.regime_shift_pct < -10 and rpt.suggested_side == "OVER":
            rpt.safety_flags.append(
                f"Regime DOWN ({rpt.regime_shift_pct:+.1f}%): recent avg {rpt.regime_after_avg:.1f} "
                f"is lower than baseline"
            )

        # Wilson lower-bound safety: use hit_rate_detail if available
        hrc = rpt.hit_rate_detail
        if hrc:
            wilson_lb = hrc.get("wilson_lower", 0.0)
            bayesian = hrc.get("bayesian", 0.5)
            # If Wilson lower bound < 40%, the line is very risky
            if wilson_lb < 0.40 and rpt.suggested_side == "OVER":
                rpt.safety_flags.append(
                    f"Wilson lower-bound {wilson_lb:.1%} < 40%: insufficient evidence for OVER"
                )
            # Recency divergence: if recent hit rate diverges a lot from overall
            recent_hr = hrc.get("recency_hit_rate", 50)
            raw_hr = hrc.get("raw_hit_rate", 50)
            if abs(recent_hr - raw_hr) > 25:
                direction = "improving" if recent_hr > raw_hr else "declining"
                rpt.safety_flags.append(
                    f"Recency divergence: L5 hit rate {recent_hr:.0f}% vs L15 {raw_hr:.0f}% ({direction})"
                )

        # R² quality: if regression is strong and slope is negative for OVER pick
        if rpt.regression_r2 > 0.30 and rpt.regression_slope < 0 and rpt.suggested_side == "OVER":
            rpt.safety_flags.append(
                f"Strong downward trend (R²={rpt.regression_r2:.2f}, slope={rpt.regression_slope:.2f})"
            )

    # --- Confidence + Grade ---

    def _compute_grade(self, rpt: ChecklistReport):
        ep = rpt.edge_prob
        cs = rpt.consistency_score

        # v12.5: Adjusted thresholds post-calibration shrinkage (0.55)
        # Raw 0.80 -> shrunk 0.635, raw 0.65 -> shrunk 0.567
        if ep >= 0.60 and cs >= 55 and not rpt.minutes_gate.flags:
            rpt.confidence = "HIGH"
        elif ep >= 0.55 and cs >= 35:
            rpt.confidence = "MEDIUM"
        else:
            rpt.confidence = "LOW"

        # --- v12.3: Enhanced scoring with momentum, consistency grade, regime, R² ---
        # Base score: edge probability + consistency + hit rate (unchanged weights)
        sc = ep * 50 + (cs / 100) * 25 + (rpt.hit_rate_on_line / 100) * 15

        # Minutes gate bonus/penalty
        if rpt.minutes_gate.passed and not rpt.minutes_gate.flags:
            sc += 5
        if rpt.minutes_gate.flags:
            sc -= 8

        # Streak bonus
        if rpt.suggested_side == "OVER" and rpt.current_streak_over >= 3:
            sc += 4

        # Low-variance bonus
        if rpt.stdev > 0 and rpt.l15_avg > 0 and (rpt.stdev / rpt.l15_avg) < 0.20:
            sc += 5

        # Situational penalties
        if rpt.recency_bias_flag:
            sc -= 3
        if rpt.is_b2b and rpt.minutes_gate.b2b_penalty == "HIGH":
            sc -= 5
        if rpt.injury_context.is_returning_from_absence:
            sc -= 4
        if rpt.injury_context.trade_detected:
            sc -= 2

        # --- NEW: Momentum bonus/penalty (up to ±4 points) ---
        if rpt.momentum > 25:
            sc += min(4, rpt.momentum / 25 * 2)    # hot: up to +4
        elif rpt.momentum < -25:
            sc -= min(4, abs(rpt.momentum) / 25 * 2)  # cold: up to -4

        # --- v12.5: Consistency grade impact (backtest-calibrated) ---
        # Backtest: SOLID=58%, MODERATE=56.9%, VOLATILE=51.3%, CHAOTIC=30.9%
        grade_bonus = {
            "ELITE": 3, "SOLID": 3, "MODERATE": 1.5,
            "VOLATILE": -3, "CHAOTIC": -6,
        }
        sc += grade_bonus.get(rpt.consistency_grade, 0)

        # --- NEW: Regime alignment (up to ±2 points) ---
        if rpt.regime_detected:
            if rpt.regime_shift_pct > 10 and rpt.suggested_side == "OVER":
                sc += 2  # regime up + over = aligned
            elif rpt.regime_shift_pct < -10 and rpt.suggested_side == "OVER":
                sc -= 2  # regime down + over = misaligned
            elif rpt.regime_shift_pct < -10 and rpt.suggested_side == "UNDER":
                sc += 1.5  # regime down + under = aligned

        # --- NEW: Regression quality (up to ±2 points) ---
        if rpt.regression_r2 > 0.30:
            # Strong trend detected: reward if aligned with pick direction
            if rpt.regression_slope > 0 and rpt.suggested_side == "OVER":
                sc += 2  # trending up + over
            elif rpt.regression_slope < 0 and rpt.suggested_side == "UNDER":
                sc += 2  # trending down + under
            elif rpt.regression_slope < 0 and rpt.suggested_side == "OVER":
                sc -= 2  # trending down + over = bad

        # --- NEW: Safety flag penalty ---
        if rpt.safety_flags:
            sc -= min(4, len(rpt.safety_flags) * 1.5)

        # v12.5: Raised thresholds — backtest showed A+ was too common (205/470)
        # and A+ hit rate (48%) was WORSE than A (60%).
        # With probability shrinkage, base scores are lower, so thresholds adjust.
        if sc >= 62:
            rpt.grade = "A+"
        elif sc >= 55:
            rpt.grade = "A"
        elif sc >= 48:
            rpt.grade = "B+"
        elif sc >= 42:
            rpt.grade = "B"
        elif sc >= 36:
            rpt.grade = "C+"
        elif sc >= 30:
            rpt.grade = "C"
        else:
            rpt.grade = "D"

    # --- §11 How this loses ---

    def _generate_gut_check(self, rpt: ChecklistReport):
        rpt.how_this_loses = []
        rpt.loss_mode_codes = []
        rpt.primary_loss_mode = ""

        def add(mode: str, text: str):
            rpt.loss_mode_codes.append(mode)
            rpt.how_this_loses.append(text)

        if rpt.is_b2b:
            add("B2B", "B2B fatigue \u2192 fewer minutes + lower efficiency")

        if rpt.minutes_gate.minutes_stdev > 4:
            add(
                "MINUTES_VAR",
                f"High min variance (\u03c3={rpt.minutes_gate.minutes_stdev:.1f}) \u2192 "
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
                f"\u2014 could have minute restriction or rust"
            )

        if rpt.injury_context.trade_detected:
            add("ROLE_SHIFT", "Recently traded \u2014 still adjusting to new system/role")

        # V12: Blowout risk from game quality analysis
        gq = rpt.game_quality
        if gq and gq.blowout_games >= 3:
            add(
                "BLOWOUT_RISK",
                f"{gq.blowout_games} recent blowouts \u2014 player pulled early, "
                f"minutes and stats depressed in blowouts"
            )

        # V12: OT inflation risk
        if (gq and gq.overtime_games >= 2
                and rpt.suggested_side == "OVER"
                and gq.overtime_avg > gq.normal_game_avg * 1.15):
            add(
                "OT_INFLATION",
                f"{gq.overtime_games} OT games inflate avg "
                f"(OT avg {gq.overtime_avg:.1f} vs normal {gq.normal_game_avg:.1f})"
            )

        # V12: Teammate absence uncertainty
        tc = rpt.teammate_context
        if tc and tc.confidence == "LOW" and abs(tc.combined_adj - 1.0) > 0.02:
            add(
                "TEAMMATE_UNCERTAINTY",
                "Key teammate absent but small sample \u2014 impact unclear"
            )

        # v12.3: Statistical-driven loss modes
        if rpt.momentum < -20 and rpt.suggested_side == "OVER":
            add(
                "MOMENTUM",
                f"Negative momentum ({rpt.momentum:.0f}): player in a slump, "
                f"recent games trending below baseline"
            )

        if rpt.regime_detected and rpt.regime_shift_pct < -8 and rpt.suggested_side == "OVER":
            add(
                "REGIME_DOWN",
                f"Regime change detected: recent avg {rpt.regime_after_avg:.1f} "
                f"({rpt.regime_shift_pct:+.0f}% from before) -- possible role/usage change"
            )

        if rpt.consistency_grade in ("VOLATILE", "CHAOTIC"):
            add(
                "VOLATILE",
                f"Consistency: {rpt.consistency_grade} -- game-to-game output is unpredictable"
            )

        if (rpt.regression_r2 > 0.30 and rpt.regression_slope < 0
                and rpt.suggested_side == "OVER"):
            add(
                "REG_TREND_DOWN",
                f"Statistical trend DOWN (R²={rpt.regression_r2:.2f}): "
                f"linear regression shows declining performance"
            )

        # v12.4: Contextual intelligence loss modes
        sd = rpt.schedule_density
        if sd and sd.games_in_last_4_days >= 3:
            add(
                "FATIGUE_3IN4",
                f"3 games in 4 nights -- cumulative fatigue reduces efficiency"
            )
        elif sd and sd.road_trip_game_number >= 4:
            add(
                "ROAD_TRIP",
                f"Game {sd.road_trip_game_number} of road trip -- accumulated travel fatigue"
            )
        if sd and sd.is_altitude and rpt.suggested_side == "OVER":
            add(
                "ALTITUDE",
                "Playing at Denver's altitude (5280 ft) as visitor -- conditioning factor"
            )

        if rpt.foul_trouble_risk == "HIGH":
            avg_pf = (rpt.derived_metrics or {}).get('avg_pf', 0)
            add(
                "FOUL_TROUBLE",
                f"High foul trouble risk (avg {avg_pf:.1f} PF) "
                f"-- may lose minutes"
            )

        if (rpt.play_type_profile and rpt.play_type_profile.teammate_dependent_pct > 0.40
                and rpt.teammate_context and rpt.teammate_context.absent_today):
            add(
                "PLAYMAKER_OUT",
                f"Teammate-dependent scorer ({rpt.play_type_profile.teammate_dependent_pct:.0%} "
                f"spot-up/cut/screen) with playmaker absent"
            )

        if not rpt.how_this_loses:
            add("BLOWOUT", "Unexpected blowout reduces starter minutes")
            add("FOUL_TWEAK", "Foul trouble or minor tweak causes early exit")

        rpt.primary_loss_mode = rpt.loss_mode_codes[0] if rpt.loss_mode_codes else ""

        if rpt.hit_rate_on_line >= 70:
            rpt.strengths.append(f"Strong hit rate: {rpt.hit_rate_on_line:.0f}% on this line")
        if rpt.consistency_score >= 70:
            rpt.strengths.append(f"High consistency: {rpt.consistency_score:.0f}/100")
        if rpt.minutes_gate.passed and not rpt.minutes_gate.flags:
            rpt.strengths.append(
                f"Clean minutes gate: {rpt.minutes_gate.season_mpg:.1f} MPG, "
                f"\u03c3={rpt.minutes_gate.minutes_stdev:.1f}"
            )
        # v12.3: Momentum/regression strengths
        if rpt.momentum > 25 and rpt.suggested_side == "OVER":
            rpt.strengths.append(
                f"Positive momentum ({rpt.momentum:.0f}): trending up"
            )
        if (rpt.regression_r2 > 0.30 and rpt.regression_slope > 0
                and rpt.suggested_side == "OVER"):
            rpt.strengths.append(
                f"Upward trend (R²={rpt.regression_r2:.2f}): regression confirms improvement"
            )

    # --- Conservative probability + tiering ---

    def _compute_conservative_prob(self, rpt: ChecklistReport):
        p = rpt.edge_prob
        tax = 0.0

        if PROPS.get(rpt.prop_key, {}).get("volatile"):
            tax += 0.02
        if rpt.recency_bias_flag:
            tax += 0.03
        if rpt.minutes_gate.tier == "BORDERLINE":
            tax += 0.03
        elif rpt.minutes_gate.tier == "LOW":
            tax += 0.06

        mg_sigma = rpt.minutes_gate.minutes_stdev
        if mg_sigma >= 5.0:
            tax += 0.05
        elif mg_sigma >= 4.0:
            tax += 0.04
        elif mg_sigma >= 3.5:
            tax += 0.03
        elif mg_sigma >= 3.0:
            tax += 0.02

        if rpt.l15_avg > 0 and rpt.stdev > 0:
            cv = rpt.stdev / max(rpt.l15_avg, 0.5)
            if cv > 0.45:
                tax += 0.05
            elif cv > 0.35:
                tax += 0.03
            elif cv > 0.28:
                tax += 0.02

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

        if rpt.suggested_side == "OVER" and rpt.opp_def_adj < 0.97:
            tax += 0.03
        if rpt.suggested_side == "OVER" and rpt.suggested_line > rpt.median_l15:
            tax += 0.02

        # V12: Game quality taxes
        gq = rpt.game_quality
        if gq:
            if gq.blowout_games >= 3:
                tax += 0.02
            if (gq.overtime_games >= 2 and rpt.suggested_side == "OVER"
                    and gq.overtime_avg > gq.normal_game_avg * 1.15):
                tax += 0.02

        # V12: Teammate absence uncertainty tax
        tc = rpt.teammate_context
        if tc and tc.confidence == "LOW" and abs(tc.combined_adj - 1.0) > 0.02:
            tax += 0.02

        n = len(rpt.filtered_values) if rpt.filtered_values else 0
        if 0 < n < 10:
            tax += 0.03

        # --- v12.3: Statistical analysis taxes ---
        # Negative momentum tax (player trending down)
        if rpt.momentum < -20:
            tax += clamp(abs(rpt.momentum) / 100 * 0.04, 0.01, 0.04)

        # Volatile/chaotic consistency tax
        # Backtest: CHAOTIC = 30.9% hit rate — aggressively penalize
        if rpt.consistency_grade == "CHAOTIC":
            tax += 0.08  # was 0.04
        elif rpt.consistency_grade == "VOLATILE":
            tax += 0.03  # was 0.02

        # Regime misalignment tax
        if rpt.regime_detected:
            if rpt.regime_shift_pct < -10 and rpt.suggested_side == "OVER":
                tax += 0.03
            elif rpt.regime_shift_pct > 10 and rpt.suggested_side == "UNDER":
                tax += 0.02

        # Strong downward regression + OVER
        if (rpt.regression_r2 > 0.30 and rpt.regression_slope < 0
                and rpt.suggested_side == "OVER"):
            tax += 0.02

        # Safety flags penalty (each flag adds a small tax)
        if rpt.safety_flags:
            tax += min(0.06, len(rpt.safety_flags) * 0.015)

        # --- v12.5: Schedule taxes REMOVED per backtest ---
        # Fatigue adjustments consistently hurt accuracy (33-40% hit rate).
        # Schedule context is kept as warning flags on the report but does
        # not affect probability or projection numerically.

        # Foul trouble tax (kept, small)
        if rpt.foul_trouble_risk == "HIGH":
            tax += 0.02  # was 0.03
        elif rpt.foul_trouble_risk == "MODERATE":
            tax += 0.005  # was 0.01

        # Teammate-dependent scorer with playmaker absent (kept)
        if (rpt.play_type_profile and rpt.play_type_profile.teammate_dependent_pct > 0.40
                and rpt.teammate_context and rpt.teammate_context.absent_today):
            tax += 0.02

        rpt.conservative_prob = clamp(p - tax, 0.01, 0.99)
        rpt.factors["p_star_tax"] = round(tax, 3)
        rpt.factors["p_star"] = round(rpt.conservative_prob, 3)

    def _assign_tier(self, rpt: ChecklistReport):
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

    # --- NEW: Tracking data integration ---

    def _fetch_tracking_data(self, rpt: ChecklistReport, pid: int, info: PlayerInfo,
                             gl: pd.DataFrame):
        """Fetch all tracking data and attach to report. Non-fatal on failure."""
        from nba_parlay.data import (
            fetch_hustle_stats, fetch_shot_profile, fetch_rebound_profile,
            fetch_on_off_impact, fetch_recent_rotation_minutes,
        )
        from nba_parlay.config import SEASON

        team_id = info.team_id or 0
        rpt.position = info.position or ""

        # Hustle stats
        try:
            rpt.hustle = fetch_hustle_stats(pid, SEASON)
        except Exception:
            rpt.hustle = None

        # Shot profile
        try:
            rpt.shot_profile = fetch_shot_profile(pid, team_id, SEASON)
        except Exception:
            rpt.shot_profile = None

        # Rebound profile
        try:
            rpt.rebound_profile = fetch_rebound_profile(pid, team_id, SEASON)
        except Exception:
            rpt.rebound_profile = None

        # On/Off impact
        try:
            rpt.on_off = fetch_on_off_impact(pid, team_id, SEASON)
        except Exception:
            rpt.on_off = None

        # Rotation data (stored in factors for projection adjustment)
        try:
            rotation = fetch_recent_rotation_minutes(pid, gl, n_games=3)
            if rotation:
                rpt.factors["rotation_stints"] = rotation["avg_stints"]
                rpt.factors["fourth_q_min"] = round(rotation["fourth_q_min_avg"], 1)
                crunch = rotation.get("crunch_time_min_avg", 0)
                if crunch > 0:
                    rpt.factors["crunch_time_min"] = round(crunch, 1)
        except Exception:
            pass

    def _apply_tracking_adjustments(self, rpt: ChecklistReport, pk: str):
        """Use tracking data to refine projection and add intel."""

        # --- Shot profile intel for PTS / 3PM props ---
        sp = rpt.shot_profile
        if sp and pk in ("PTS", "3PM", "PA", "PR", "PRA"):
            # Catch-and-shoot heavy = more dependent on teammates
            if sp.catch_shoot_fga > 0 and sp.pullup_fga > 0:
                total_fga = sp.catch_shoot_fga + sp.pullup_fga
                cs_pct = sp.catch_shoot_fga / total_fga
                if cs_pct > 0.60:
                    rpt.warnings.append(
                        f"Shot profile: {cs_pct:.0%} catch-and-shoot — dependent on playmaker availability"
                    )
                elif cs_pct < 0.30:
                    rpt.strengths.append(
                        f"Shot profile: {1 - cs_pct:.0%} self-created — less dependent on teammates"
                    )
            # Open vs tight shooting gap
            if sp.open_fg_pct > 0 and sp.tight_fg_pct > 0:
                gap = sp.open_fg_pct - sp.tight_fg_pct
                if gap > 0.15:
                    rpt.warnings.append(
                        f"Shooting drops {gap:.0%} under tight coverage — vulnerable vs elite D"
                    )

        # --- Rebound profile intel ---
        rbp = rpt.rebound_profile
        if rbp and pk in ("REB", "PR", "AR", "PRA"):
            if rbp.contested_reb_pct > 0:
                if rbp.contested_reb_pct > 0.40:
                    rpt.strengths.append(
                        f"Rebound tracking: {rbp.contested_reb_pct:.0%} contested — "
                        f"boards are effort-based, not just positioning"
                    )
                if rbp.reb_chance_pct > 0:
                    rpt.factors["reb_chance_pct"] = round(rbp.reb_chance_pct, 3)

        # --- On/Off impact ---
        oo = rpt.on_off
        if oo and oo.on_court_off_rating > 0:
            net_swing = oo.on_court_net_rating - oo.off_court_net_rating
            if net_swing > 5:
                rpt.strengths.append(
                    f"On/off: team is {net_swing:+.1f} net rating with this player on court"
                )
            elif net_swing < -3:
                rpt.warnings.append(
                    f"On/off: team is {net_swing:+.1f} net rating with this player on court"
                )
            # Pace adjustment from on-court data
            if oo.on_court_pace > 0 and pk != "MIN":
                pace_adj = oo.on_court_pace / max(oo.off_court_pace, 95.0)
                if abs(pace_adj - 1.0) > 0.02:
                    rpt.factors["on_court_pace"] = round(pace_adj, 4)

        # --- Hustle stats for STL/BLK/STOCKS ---
        hu = rpt.hustle
        if hu and pk in ("STL", "BLK", "STOCKS"):
            if pk in ("STL", "STOCKS") and hu.deflections >= 3.0:
                rpt.strengths.append(
                    f"Hustle: {hu.deflections:.1f} deflections/g — active hands create steals"
                )
            if pk in ("BLK", "STOCKS") and hu.contested_shots >= 6.0:
                rpt.strengths.append(
                    f"Hustle: {hu.contested_shots:.1f} contested shots/g — rim presence"
                )

        # --- Hustle stats for REB ---
        if hu and pk in ("REB", "PR", "AR", "PRA"):
            if hu.box_outs >= 3.0:
                rpt.strengths.append(
                    f"Hustle: {hu.box_outs:.1f} box outs/g — active on the glass"
                )

        # --- Position-aware defense adjustment ---
        if rpt.position and pk in ("PTS", "REB", "AST", "3PM", "PA", "PR", "AR", "PRA"):
            pos = rpt.position.upper().strip()
            # Position-based matchup nuance
            pos_factors = {
                # Guards face more perimeter D, less paint D
                "G": {"PTS": 1.0, "AST": 1.0, "REB": 0.98, "3PM": 1.0},
                "G-F": {"PTS": 1.0, "AST": 1.0, "REB": 0.99, "3PM": 1.0},
                "F": {"PTS": 1.0, "AST": 1.0, "REB": 1.0, "3PM": 1.0},
                "F-G": {"PTS": 1.0, "AST": 1.0, "REB": 0.99, "3PM": 1.0},
                "F-C": {"PTS": 1.0, "AST": 0.98, "REB": 1.01, "3PM": 0.98},
                "C": {"PTS": 1.0, "AST": 0.97, "REB": 1.02, "3PM": 0.96},
                "C-F": {"PTS": 1.0, "AST": 0.98, "REB": 1.01, "3PM": 0.97},
            }
            base_pk = pk if pk in ("PTS", "AST", "REB", "3PM") else (
                "PTS" if pk in ("PA", "PR", "PRA") else
                "REB" if pk == "AR" else None
            )
            if base_pk and pos in pos_factors:
                pf = pos_factors[pos].get(base_pk, 1.0)
                if pf != 1.0:
                    rpt.factors["position_adj"] = pf

    # --- Main entry point ---

    def full_analysis(self, pid, name, team, oid, opp, home, gl, pk, info,
                      splits=None, bline=None, risk="moderate", game_id="",
                      over_only=False):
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
        rpt.game_id_today = game_id or ""

        rpt.minutes_gate = run_minutes_gate(gl, info, pk, bline or 0)
        rpt.is_b2b = rpt.minutes_gate.is_b2b
        rpt.rest_days = rpt.minutes_gate.rest_days
        rpt.flags.extend(rpt.minutes_gate.flags)
        rpt.warnings.extend(rpt.minutes_gate.warnings)

        rpt.injury_context = detect_injury_context(gl)
        rpt.flags.extend(rpt.injury_context.flags)

        raw = self._extract(gl, pk, 20)
        if not raw or len(raw) < 3:
            return None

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

        # V12 §4.5: Game log quality analysis
        self._analyze_game_quality(rpt, gl, pk, raw)

        self._check_recency_bias(rpt, l15)
        self._apply_splits(rpt, splits, pk, home)

        # Store game log for vs-opponent lookup
        if not hasattr(self, '_game_log_cache'):
            self._game_log_cache = {}
        self._game_log_cache[pid] = gl

        self._apply_matchup(rpt, pid, oid, pk,
                            player_team_id=info.team_id if info else 0)

        # Fetch and apply tracking data before projection
        self._fetch_tracking_data(rpt, pid, info, gl)
        self._apply_tracking_adjustments(rpt, pk)

        # V12 §9.5: Teammate and opponent context
        self._fetch_teammate_context(rpt, pid, info, gl, pk)
        self._fetch_opponent_context(rpt, oid, opp)

        # V12.4: Contextual intelligence
        self._apply_contextual_data(rpt, pid, info, gl, splits, pk, oid, opp, home)

        self._compute_projection(rpt, gl, pk, home, oid)
        self._prop_specific(rpt, gl, pk)
        self._evaluate_line(rpt, l15, bline, risk, over_only=over_only)
        self._compute_safety_math(rpt, l15)
        self._compute_grade(rpt)
        self._generate_gut_check(rpt)
        self._compute_conservative_prob(rpt)
        self._assign_tier(rpt)

        return rpt
