"""
NBA Parlay Generator — Historical Backtesting Engine
=====================================================
Tests projection accuracy against real historical outcomes.

For each player+prop combo:
  1. Fetches full season game log (2024-25)
  2. For each game G from game 16 onward, uses prior 15 games as "history"
  3. Runs full engine pipeline with that history
  4. Compares projection vs actual, tracks suggested_side accuracy

Metrics tracked:
  - MAE (Mean Absolute Error of projections)
  - Directional accuracy (does the suggested side hit?)
  - Calibration (do 70% confidence picks hit ~70%?)
  - Grade-tier hit rates (do A+ picks actually outperform C picks?)
  - Projection bias (systematic over/under-projection)
"""

from __future__ import annotations
import sys
import time
import math
import statistics
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from unittest.mock import patch, MagicMock
from collections import defaultdict

# ---- Project imports ----
from nba_parlay.engine import ParlayEngine
from nba_parlay.models import (
    ChecklistReport, PlayerInfo, TeamDefense, ScheduleDensity, PlayTypeProfile,
)
from nba_parlay.config import PROPS, SEASON, FALLBACK_SEASON, N_GAMES
from nba_parlay.data import fetch_game_log, fetch_team_defense, safe_float


# ============================================================
# Data structures for tracking backtest results
# ============================================================

@dataclass
class SinglePick:
    """One backtested projection vs actual outcome."""
    player_name: str
    prop_key: str
    game_date: str
    projection: float
    actual: float
    suggested_line: float
    suggested_side: str     # "OVER" or "UNDER"
    edge_prob: float
    conservative_prob: float
    grade: str
    tier: str
    momentum: float
    consistency_grade: str
    hit: bool               # Did the suggested side actually hit?
    error: float            # projection - actual
    abs_error: float        # |error|
    # Context
    is_home: bool
    is_b2b: bool
    opp_abbr: str
    factors: Dict[str, float] = field(default_factory=dict)


@dataclass
class BacktestResults:
    """Aggregated backtest results."""
    picks: List[SinglePick] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    skipped: int = 0
    api_calls: int = 0

    @property
    def total(self) -> int:
        return len(self.picks)

    @property
    def hits(self) -> int:
        return sum(1 for p in self.picks if p.hit)

    @property
    def hit_rate(self) -> float:
        return self.hits / max(self.total, 1) * 100

    @property
    def mae(self) -> float:
        if not self.picks:
            return 0.0
        return statistics.mean(p.abs_error for p in self.picks)

    @property
    def mean_error(self) -> float:
        """Positive = over-projecting, negative = under-projecting."""
        if not self.picks:
            return 0.0
        return statistics.mean(p.error for p in self.picks)

    @property
    def median_error(self) -> float:
        if not self.picks:
            return 0.0
        return statistics.median(p.error for p in self.picks)

    def hit_rate_by_grade(self) -> Dict[str, Tuple[int, int, float]]:
        """Returns {grade: (hits, total, hit_rate%)}."""
        by_grade = defaultdict(list)
        for p in self.picks:
            by_grade[p.grade].append(p.hit)
        return {
            g: (sum(h), len(h), sum(h)/len(h)*100)
            for g, h in sorted(by_grade.items())
        }

    def hit_rate_by_tier(self) -> Dict[str, Tuple[int, int, float]]:
        by_tier = defaultdict(list)
        for p in self.picks:
            by_tier[p.tier].append(p.hit)
        return {
            t: (sum(h), len(h), sum(h)/len(h)*100)
            for t, h in sorted(by_tier.items())
        }

    def hit_rate_by_prop(self) -> Dict[str, Tuple[int, int, float]]:
        by_prop = defaultdict(list)
        for p in self.picks:
            by_prop[p.prop_key].append(p.hit)
        return {
            pk: (sum(h), len(h), sum(h)/len(h)*100)
            for pk, h in sorted(by_prop.items())
        }

    def hit_rate_by_prob_bucket(self) -> Dict[str, Tuple[int, int, float]]:
        """Calibration check: bucket picks by edge_prob."""
        buckets = defaultdict(list)
        for p in self.picks:
            if p.edge_prob >= 0.80:
                buckets["80-100%"].append(p.hit)
            elif p.edge_prob >= 0.70:
                buckets["70-80%"].append(p.hit)
            elif p.edge_prob >= 0.60:
                buckets["60-70%"].append(p.hit)
            elif p.edge_prob >= 0.50:
                buckets["50-60%"].append(p.hit)
            else:
                buckets["<50%"].append(p.hit)
        return {
            b: (sum(h), len(h), sum(h)/len(h)*100)
            for b, h in sorted(buckets.items())
        }

    def mae_by_prop(self) -> Dict[str, float]:
        by_prop = defaultdict(list)
        for p in self.picks:
            by_prop[p.prop_key].append(p.abs_error)
        return {pk: statistics.mean(errs) for pk, errs in sorted(by_prop.items())}

    def bias_by_prop(self) -> Dict[str, float]:
        """Positive = we over-project, negative = we under-project."""
        by_prop = defaultdict(list)
        for p in self.picks:
            by_prop[p.prop_key].append(p.error)
        return {pk: statistics.mean(errs) for pk, errs in sorted(by_prop.items())}

    def over_vs_under_hit_rate(self) -> Dict[str, Tuple[int, int, float]]:
        by_side = defaultdict(list)
        for p in self.picks:
            by_side[p.suggested_side].append(p.hit)
        return {
            s: (sum(h), len(h), sum(h)/len(h)*100)
            for s, h in sorted(by_side.items())
        }

    def hit_rate_by_player(self) -> Dict[str, Tuple[int, int, float]]:
        by_player = defaultdict(list)
        for p in self.picks:
            by_player[p.player_name].append(p.hit)
        return {
            name: (sum(h), len(h), sum(h)/len(h)*100)
            for name, h in sorted(by_player.items())
        }

    def worst_misses(self, n: int = 10) -> List[SinglePick]:
        """Top N biggest projection misses."""
        return sorted(self.picks, key=lambda p: p.abs_error, reverse=True)[:n]


# ============================================================
# Backtest runner
# ============================================================

# Well-known star players to test against (2024-25 season)
BACKTEST_PLAYERS = {
    # (player_id, name, team_id, team_abbr, position)
    1629029: ("Luka Doncic",      1610612742, "DAL", "G-F"),
    203999:  ("Nikola Jokic",     1610612743, "DEN", "C"),
    1628983: ("Shai Gilgeous-Alexander", 1610612760, "OKC", "G"),
    203507:  ("Giannis Antetokounmpo", 1610612749, "MIL", "F"),
    1629627: ("Jayson Tatum",     1610612738, "BOS", "F"),
    201142:  ("Kevin Durant",     1610612756, "PHX", "F"),
    203954:  ("Joel Embiid",      1610612755, "PHI", "C"),
    201566:  ("Derrick Rose",     1610612752, "NYK", "G"),  # fallback: swap if needed
    1629630: ("Ja Morant",        1610612763, "MEM", "G"),
    203076:  ("Anthony Davis",    1610612747, "LAL", "F-C"),
    201935:  ("James Harden",     1610612746, "LAC", "G"),
    203081:  ("Damian Lillard",   1610612749, "MIL", "G"),
    1628369: ("Jaylen Brown",     1610612738, "BOS", "G-F"),
    1630162: ("Anthony Edwards",  1610612750, "MIN", "G"),
    1629636: ("Darius Garland",   1610612739, "CLE", "G"),
}

# Props to backtest (core betting props)
BACKTEST_PROPS = ["PTS", "AST", "REB", "3PM", "PRA", "PA", "PR"]


def _parse_matchup(matchup: str) -> Tuple[str, str, bool]:
    """Parse 'LAL vs. BOS' or 'LAL @ BOS' into (team, opp, is_home)."""
    m = str(matchup)
    if " vs. " in m:
        parts = m.split(" vs. ")
        return parts[0].strip(), parts[1].strip(), True
    elif " @ " in m:
        parts = m.split(" @ ")
        return parts[0].strip(), parts[1].strip(), False
    return "", "", True


def _extract_stat(row: pd.Series, prop_key: str) -> float:
    """Extract the actual stat value for a prop from a game log row."""
    prop = PROPS[prop_key]
    cols = prop["cols"]
    if prop["mode"] == "combo":
        return sum(safe_float(row.get(c, 0)) for c in cols)
    return safe_float(row.get(cols[0], 0))


def _build_abbr_to_tid(team_defense: Dict[int, TeamDefense]) -> Dict[str, int]:
    """Build team abbreviation → team ID lookup."""
    from nba_parlay.utils import get_all_teams
    all_teams = get_all_teams()
    mapping = {t["abbreviation"]: t["id"] for t in all_teams.values()}
    # Supplement with defense data
    for tid, td in team_defense.items():
        if td.team_abbr:
            mapping[td.team_abbr] = tid
    return mapping


def run_backtest(
    player_ids: Optional[List[int]] = None,
    prop_keys: Optional[List[str]] = None,
    season: str = "2024-25",
    min_history: int = 16,
    max_games_per_player: int = 50,
    risk: str = "moderate",
    use_book_line: bool = True,
    verbose: bool = True,
) -> BacktestResults:
    """
    Run historical backtest across players and props.

    Args:
        player_ids: List of player IDs to test (default: BACKTEST_PLAYERS)
        prop_keys: List of prop keys to test (default: BACKTEST_PROPS)
        season: Season to backtest against
        min_history: Minimum games of history needed before testing
        max_games_per_player: Max games to test per player (most recent first)
        risk: Risk profile to use
        use_book_line: If True, use actual stat as hypothetical "book line" (tests OVER/UNDER accuracy)
        verbose: Print progress
    """
    results = BacktestResults()

    if player_ids is None:
        player_ids = list(BACKTEST_PLAYERS.keys())
    if prop_keys is None:
        prop_keys = list(BACKTEST_PROPS)

    # ---- Load team defense data (season-level) ----
    if verbose:
        print(f"\n{'='*60}")
        print(f"  NBA PARLAY BACKTEST ENGINE")
        print(f"  Season: {season} | Risk: {risk}")
        print(f"  Players: {len(player_ids)} | Props: {prop_keys}")
        print(f"{'='*60}\n")
        print("Loading team defense data...")

    engine = ParlayEngine()
    # Load real team defense for the backtest season
    try:
        from nba_parlay.data import fetch_team_defense as _fetch_td
        from nba_parlay.config import update_league_averages
        td = _fetch_td(season=season)
        if td:
            engine.team_defense = td
            engine.team_defense_l10 = td  # Use same as L10 for historical
            update_league_averages(td)
            if verbose:
                print(f"  Loaded {len(td)} teams' defense data", flush=True)
        else:
            if verbose:
                print("  WARNING: No team defense data -- using defaults", flush=True)
    except Exception as e:
        if verbose:
            print(f"  Defense data error: {e} -- using defaults", flush=True)

    abbr_to_tid = _build_abbr_to_tid(engine.team_defense)

    # ---- Process each player ----
    for pid in player_ids:
        player_info = BACKTEST_PLAYERS.get(pid)
        if not player_info:
            continue
        name, team_id, team_abbr, position = player_info

        if verbose:
            print(f"\n--- {name} ({team_abbr}) ---", flush=True)
            print(f"  Fetching game log for {season}...", flush=True)

        try:
            gl, season_used = fetch_game_log(pid, season=season)
        except Exception as e:
            results.errors.append(f"{name}: game log fetch failed: {e}")
            if verbose:
                print(f"  ERROR: {e}")
            continue

        if gl.empty or len(gl) < min_history + 1:
            results.errors.append(f"{name}: only {len(gl)} games (need {min_history+1})")
            if verbose:
                print(f"  SKIP: only {len(gl)} games")
            continue

        if verbose:
            print(f"  Got {len(gl)} games", flush=True)

        info = PlayerInfo(
            player_id=pid, full_name=name,
            team_id=team_id, team_abbr=team_abbr, position=position,
        )

        # Game log is sorted descending (most recent = index 0)
        # To backtest game at index i, we use games at indices i+1 ... i+15 as history
        n_games = len(gl)
        test_start = min_history  # First testable game index
        test_end = min(n_games, test_start + max_games_per_player)

        for pk in prop_keys:
            hits = 0
            total = 0

            # Build testable games: for game at index i, use i+1..i+20 as history
            # gl is sorted descending (index 0 = most recent)
            testable = []
            for i in range(0, n_games - min_history):
                target = gl.iloc[i]
                history = gl.iloc[i + 1: i + 1 + 20].copy().reset_index(drop=True)
                if len(history) < min_history:
                    continue
                testable.append((i, target, history))

            if len(testable) > max_games_per_player:
                testable = testable[:max_games_per_player]

            for i, target, history in testable:
                actual = _extract_stat(target, pk)
                matchup_str = str(target.get("MATCHUP", ""))
                game_date = str(target.get("GAME_DATE", ""))
                player_team, opp_abbr, is_home = _parse_matchup(matchup_str)

                opp_tid = abbr_to_tid.get(opp_abbr, 0)

                # Use actual stat value as "book line" to test OVER/UNDER
                # Or use median of history as a "reasonable" line
                if use_book_line:
                    # Use the player's L15 median as a proxy for where books
                    # would have set the line (we don't have real book lines)
                    hist_vals = engine._extract(history, pk, 15)
                    if len(hist_vals) >= 5:
                        book_proxy = statistics.median(hist_vals)
                    else:
                        book_proxy = None
                else:
                    book_proxy = None

                try:
                    # Mock out API-heavy functions that need live data
                    with patch.object(engine, '_fetch_tracking_data', return_value=None), \
                         patch.object(engine, '_fetch_teammate_context', return_value=None), \
                         patch.object(engine, '_fetch_opponent_context', return_value=None), \
                         patch('nba_parlay.data.fetch_play_type_profile', return_value=None), \
                         patch('nba_parlay.data.fetch_player_estimated_metrics', return_value=None), \
                         patch('nba_parlay.data.fetch_clutch_splits', return_value=None), \
                         patch('nba_parlay.data.fetch_game_splits', return_value=None):

                        rpt = engine.full_analysis(
                            pid=pid, name=name, team=team_abbr,
                            oid=opp_tid, opp=opp_abbr, home=is_home,
                            gl=history, pk=pk, info=info,
                            splits=None,  # No splits in backtest (would need per-game)
                            bline=book_proxy,
                            risk=risk,
                            game_id="",
                        )
                except Exception as e:
                    results.errors.append(f"{name}/{pk}/game{i}: {e}")
                    results.skipped += 1
                    continue

                if rpt is None:
                    results.skipped += 1
                    continue

                # Determine if the suggested side actually hit
                if rpt.suggested_side == "OVER":
                    hit = actual > rpt.suggested_line
                elif rpt.suggested_side == "UNDER":
                    hit = actual < rpt.suggested_line
                else:
                    hit = False

                error = rpt.projection - actual

                pick = SinglePick(
                    player_name=name,
                    prop_key=pk,
                    game_date=game_date,
                    projection=rpt.projection,
                    actual=actual,
                    suggested_line=rpt.suggested_line,
                    suggested_side=rpt.suggested_side,
                    edge_prob=rpt.edge_prob,
                    conservative_prob=rpt.conservative_prob,
                    grade=rpt.grade,
                    tier=rpt.tier,
                    momentum=getattr(rpt, 'momentum', 0.0),
                    consistency_grade=getattr(rpt, 'consistency_grade', ''),
                    hit=hit,
                    error=error,
                    abs_error=abs(error),
                    is_home=is_home,
                    is_b2b=rpt.is_b2b,
                    opp_abbr=opp_abbr,
                    factors=dict(rpt.factors) if rpt.factors else {},
                )
                results.picks.append(pick)
                if hit:
                    hits += 1
                total += 1

            if verbose and total > 0:
                print(f"  {pk:5s}: {hits}/{total} ({hits/total*100:.1f}%)", flush=True)
            elif verbose:
                print(f"  {pk:5s}: no testable games", flush=True)

    return results


# ============================================================
# Report formatting
# ============================================================

def print_report(r: BacktestResults):
    """Print comprehensive backtest report."""
    print(f"\n{'='*70}")
    print(f"  BACKTEST RESULTS REPORT")
    print(f"{'='*70}")
    print(f"  Total picks tested:  {r.total}")
    print(f"  Skipped:             {r.skipped}")
    print(f"  Errors:              {len(r.errors)}")
    print()

    # --- Overall Accuracy ---
    print(f"  OVERALL HIT RATE:    {r.hits}/{r.total} = {r.hit_rate:.1f}%")
    print(f"  MAE (Mean Abs Err):  {r.mae:.2f}")
    print(f"  Mean Bias:           {r.mean_error:+.2f} ({'OVER-projects' if r.mean_error > 0 else 'UNDER-projects'})")
    print(f"  Median Bias:         {r.median_error:+.2f}")
    print()

    # --- By OVER vs UNDER ---
    print("  BY SIDE:")
    for side, (h, t, pct) in r.over_vs_under_hit_rate().items():
        print(f"    {side:8s}: {h:3d}/{t:3d} = {pct:5.1f}%")
    print()

    # --- By Prop ---
    print("  BY PROP:")
    mae_by = r.mae_by_prop()
    bias_by = r.bias_by_prop()
    for pk, (h, t, pct) in r.hit_rate_by_prop().items():
        print(f"    {pk:6s}: {h:3d}/{t:3d} = {pct:5.1f}%  |  MAE={mae_by.get(pk,0):.2f}  Bias={bias_by.get(pk,0):+.2f}")
    print()

    # --- By Grade ---
    print("  BY GRADE (should increase top to bottom):")
    for grade, (h, t, pct) in r.hit_rate_by_grade().items():
        bar = "#" * int(pct / 2)
        print(f"    {grade:3s}: {h:3d}/{t:3d} = {pct:5.1f}%  {bar}")
    print()

    # --- By Tier ---
    print("  BY TIER:")
    for tier, (h, t, pct) in r.hit_rate_by_tier().items():
        print(f"    {tier:10s}: {h:3d}/{t:3d} = {pct:5.1f}%")
    print()

    # --- Calibration ---
    print("  CALIBRATION (edge_prob bucket vs actual hit rate):")
    for bucket, (h, t, pct) in r.hit_rate_by_prob_bucket().items():
        delta = ""
        # Expected midpoint of bucket
        if "80" in bucket:
            expected = 90
        elif "70" in bucket:
            expected = 75
        elif "60" in bucket:
            expected = 65
        elif "50" in bucket:
            expected = 55
        else:
            expected = 40
        diff = pct - expected
        delta = f"  ({diff:+.1f}% vs expected ~{expected}%)"
        print(f"    {bucket:8s}: {h:3d}/{t:3d} = {pct:5.1f}%{delta}")
    print()

    # --- By Player ---
    print("  BY PLAYER:")
    for name, (h, t, pct) in r.hit_rate_by_player().items():
        print(f"    {name:30s}: {h:3d}/{t:3d} = {pct:5.1f}%")
    print()

    # --- Worst Misses ---
    print("  TOP 10 WORST MISSES:")
    for p in r.worst_misses(10):
        print(f"    {p.player_name:20s} {p.prop_key:5s} {p.game_date:12s} "
              f"proj={p.projection:6.1f} actual={p.actual:5.1f} "
              f"err={p.error:+6.1f} grade={p.grade}")
    print()

    if r.errors:
        print(f"  ERRORS ({len(r.errors)}):")
        for e in r.errors[:10]:
            print(f"    - {e}")

    print(f"\n{'='*70}")


def analyze_biases(r: BacktestResults):
    """Deep analysis of systematic biases to guide tuning."""
    print(f"\n{'='*70}")
    print(f"  BIAS ANALYSIS — WHERE ARE WE WRONG?")
    print(f"{'='*70}\n")

    if not r.picks:
        print("  No picks to analyze.")
        return

    # --- Home vs Away bias ---
    home_picks = [p for p in r.picks if p.is_home]
    away_picks = [p for p in r.picks if not p.is_home]
    if home_picks:
        h_hits = sum(1 for p in home_picks if p.hit)
        h_bias = statistics.mean(p.error for p in home_picks)
        print(f"  HOME: {h_hits}/{len(home_picks)} = {h_hits/len(home_picks)*100:.1f}%  bias={h_bias:+.2f}")
    if away_picks:
        a_hits = sum(1 for p in away_picks if p.hit)
        a_bias = statistics.mean(p.error for p in away_picks)
        print(f"  AWAY: {a_hits}/{len(away_picks)} = {a_hits/len(away_picks)*100:.1f}%  bias={a_bias:+.2f}")
    print()

    # --- B2B impact ---
    b2b_picks = [p for p in r.picks if p.is_b2b]
    non_b2b = [p for p in r.picks if not p.is_b2b]
    if b2b_picks:
        b_hits = sum(1 for p in b2b_picks if p.hit)
        b_bias = statistics.mean(p.error for p in b2b_picks)
        print(f"  B2B:     {b_hits}/{len(b2b_picks)} = {b_hits/len(b2b_picks)*100:.1f}%  bias={b_bias:+.2f}")
    if non_b2b:
        n_hits = sum(1 for p in non_b2b if p.hit)
        n_bias = statistics.mean(p.error for p in non_b2b)
        print(f"  Non-B2B: {n_hits}/{len(non_b2b)} = {n_hits/len(non_b2b)*100:.1f}%  bias={n_bias:+.2f}")
    print()

    # --- Momentum correlation ---
    high_mom = [p for p in r.picks if p.momentum > 20]
    low_mom = [p for p in r.picks if p.momentum < -20]
    neutral_mom = [p for p in r.picks if -20 <= p.momentum <= 20]
    print("  MOMENTUM IMPACT:")
    for label, group in [("High (>20)", high_mom), ("Neutral", neutral_mom), ("Low (<-20)", low_mom)]:
        if group:
            h = sum(1 for p in group if p.hit)
            b = statistics.mean(p.error for p in group)
            print(f"    {label:15s}: {h}/{len(group)} = {h/len(group)*100:.1f}%  bias={b:+.2f}")
    print()

    # --- Consistency grade impact ---
    print("  CONSISTENCY GRADE IMPACT:")
    by_cg = defaultdict(list)
    for p in r.picks:
        by_cg[p.consistency_grade or "UNKNOWN"].append(p)
    for cg in ["ELITE", "SOLID", "MODERATE", "VOLATILE", "CHAOTIC", "UNKNOWN"]:
        group = by_cg.get(cg, [])
        if group:
            h = sum(1 for p in group if p.hit)
            b = statistics.mean(p.error for p in group)
            print(f"    {cg:12s}: {h}/{len(group)} = {h/len(group)*100:.1f}%  bias={b:+.2f}")
    print()

    # --- Grade score distribution for hits vs misses ---
    hit_grades = [p.grade for p in r.picks if p.hit]
    miss_grades = [p.grade for p in r.picks if not p.hit]
    grade_order = {"A+": 7, "A": 6, "B+": 5, "B": 4, "C+": 3, "C": 2, "D": 1}
    if hit_grades and miss_grades:
        avg_hit = statistics.mean(grade_order.get(g, 0) for g in hit_grades)
        avg_miss = statistics.mean(grade_order.get(g, 0) for g in miss_grades)
        print(f"  Avg grade score (hits):   {avg_hit:.2f}")
        print(f"  Avg grade score (misses): {avg_miss:.2f}")
        if avg_hit > avg_miss:
            print(f"  [OK] Grades ARE predictive (hits avg {avg_hit - avg_miss:.2f} higher)")
        else:
            print(f"  [!!] Grades are NOT predictive -- grading needs recalibration!")
    print()

    # --- Probability calibration detail ---
    print("  PROBABILITY CALIBRATION:")
    for bucket_lo, bucket_hi in [(0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.00)]:
        group = [p for p in r.picks if bucket_lo <= p.edge_prob < bucket_hi]
        if group:
            h = sum(1 for p in group if p.hit)
            actual_rate = h / len(group) * 100
            expected_mid = (bucket_lo + bucket_hi) / 2 * 100
            delta = actual_rate - expected_mid
            symbol = "OK" if abs(delta) < 10 else ("^OVERCONFIDENT" if delta < -10 else "vUNDERCONFIDENT")
            print(f"    Prob {bucket_lo:.0%}-{bucket_hi:.0%}: {h}/{len(group)} = {actual_rate:.1f}% "
                  f"(expected ~{expected_mid:.0f}%) {symbol}")
    print()

    # --- OVER/UNDER asymmetry ---
    overs = [p for p in r.picks if p.suggested_side == "OVER"]
    unders = [p for p in r.picks if p.suggested_side == "UNDER"]
    print("  OVER/UNDER ANALYSIS:")
    if overs:
        o_hit = sum(1 for p in overs if p.hit)
        o_bias = statistics.mean(p.error for p in overs)
        o_mae = statistics.mean(p.abs_error for p in overs)
        print(f"    OVER:  {o_hit}/{len(overs)} = {o_hit/len(overs)*100:.1f}%  bias={o_bias:+.2f}  MAE={o_mae:.2f}")
    if unders:
        u_hit = sum(1 for p in unders if p.hit)
        u_bias = statistics.mean(p.error for p in unders)
        u_mae = statistics.mean(p.abs_error for p in unders)
        print(f"    UNDER: {u_hit}/{len(unders)} = {u_hit/len(unders)*100:.1f}%  bias={u_bias:+.2f}  MAE={u_mae:.2f}")
    print()

    # --- Biggest systematic biases by factor presence ---
    print("  FACTOR PRESENCE ANALYSIS:")
    factor_keys = ["def_rating_blend", "fatigue_applied", "foul_trouble_adj",
                   "rest_split_adj", "month_split_adj", "opp_strength_reversion"]
    for fk in factor_keys:
        with_factor = [p for p in r.picks if fk in p.factors]
        without = [p for p in r.picks if fk not in p.factors]
        if len(with_factor) >= 5 and len(without) >= 5:
            w_hit = sum(1 for p in with_factor if p.hit)
            wo_hit = sum(1 for p in without if p.hit)
            w_rate = w_hit / len(with_factor) * 100
            wo_rate = wo_hit / len(without) * 100
            print(f"    {fk:30s}: WITH={w_rate:.1f}% ({len(with_factor)})  WITHOUT={wo_rate:.1f}% ({len(without)})  delta={w_rate-wo_rate:+.1f}%")
    print()


# ============================================================
# Main entry point
# ============================================================

def main():
    """Run backtest from command line."""
    import argparse
    parser = argparse.ArgumentParser(description="NBA Parlay Backtest Engine")
    parser.add_argument("--season", default="2024-25", help="Season to backtest")
    parser.add_argument("--risk", default="moderate", help="Risk profile")
    parser.add_argument("--players", type=int, nargs="*", help="Player IDs (default: all)")
    parser.add_argument("--props", nargs="*", help="Props to test (default: PTS AST REB 3PM PRA)")
    parser.add_argument("--max-games", type=int, default=50, help="Max games per player")
    parser.add_argument("--quick", action="store_true", help="Quick mode: fewer players")
    args = parser.parse_args()

    pids = args.players
    if args.quick:
        # Quick test: just 3 high-volume stars
        pids = [1628983, 203999, 1629627]  # SGA, Jokic, Tatum

    results = run_backtest(
        player_ids=pids,
        prop_keys=args.props,
        season=args.season,
        risk=args.risk,
        max_games_per_player=args.max_games,
    )

    print_report(results)
    analyze_biases(results)

    return results


if __name__ == "__main__":
    main()
