"""ParlayCard, ParlayLeg, auto-build logic, and EV helpers."""
from __future__ import annotations
import json
from collections import Counter
from typing import Dict, List, Optional

from nba_parlay.config import PROPS
from nba_parlay.utils import (
    implied_prob_from_decimal, prob_to_american, decimal_to_american, today_str,
)
from nba_parlay.models import ChecklistReport, ParlayLeg


def apply_book_odds_to_report(rpt: ChecklistReport, odds_decimal: float, *,
                              use_conservative: bool = True) -> None:
    if odds_decimal is None or odds_decimal <= 1.0:
        return
    rpt.book_odds_decimal = float(odds_decimal)
    rpt.book_implied_prob = implied_prob_from_decimal(rpt.book_odds_decimal)
    p = rpt.conservative_prob if (use_conservative and rpt.conservative_prob > 0) else rpt.edge_prob
    rpt.edge_vs_book = round(p - rpt.book_implied_prob, 4)
    rpt.ev_single = round(p * rpt.book_odds_decimal - 1.0, 4)


class ParlayCard:
    def __init__(self, legs=None, offered_odds_decimal=None):
        self.legs: List[ParlayLeg] = legs or []
        self.offered_odds_decimal: Optional[float] = offered_odds_decimal

    def add_leg(self, rpt: ChecklistReport, risk: str):
        self.legs.append(ParlayLeg(report=rpt, risk=risk))

    def replace_leg(self, idx: int, rpt: ChecklistReport, risk: str) -> bool:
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

    # Historical same-team stat correlations from large NBA samples.
    # Negative = competing for finite resource; positive = correlated outcomes.
    # Used to adjust parlay probabilities for same-game legs.
    # Keys are sorted tuples so lookup with tuple(sorted(...)) always works.
    SAME_TEAM_CORR = {
        # Same stat, two players on same team: negatively correlated
        ("PTS", "PTS"): -0.12,   # two scorers compete for shots
        ("AST", "AST"): -0.18,   # assists are mostly from one handler
        ("REB", "REB"): -0.22,   # finite boards per game
        ("3PM", "3PM"): -0.10,   # shared 3PA opportunities
        ("STL", "STL"): -0.05,   # steals are somewhat independent
        ("BLK", "BLK"): -0.08,   # blocks are somewhat independent
        # Cross-stat correlations (alphabetically sorted keys)
        ("AST", "PTS"):  0.15,   # high-scoring games = more assists
        ("PTS", "REB"):  0.08,   # mildly positive (fast-paced games)
        ("3PM", "PTS"):  0.35,   # 3PM is a sub-component of PTS
        ("AST", "REB"):  0.05,   # near-independent
        ("3PM", "AST"):  0.20,   # drive-and-kick creates 3s
        ("3PM", "REB"): -0.05,   # rim vs perimeter
        ("STL", "TOV"):  0.10,   # active hands = turnovers both ways
    }

    @staticmethod
    def _pair_penalty(a: ChecklistReport, b: ChecklistReport) -> float:
        same_game = ParlayCard._is_same_game(a, b)
        if not same_game:
            return 1.0
        if a.player_id and a.player_id == b.player_id:
            return 0.88  # Same player, two props: highly correlated outcomes

        same_team = (a.team_abbr == b.team_abbr)
        both_over = (a.suggested_side == "OVER" and b.suggested_side == "OVER")
        both_under = (a.suggested_side == "UNDER" and b.suggested_side == "UNDER")
        mixed = not both_over and not both_under

        if same_team:
            # Look up historical correlation
            pk_pair = tuple(sorted([a.prop_key, b.prop_key]))
            corr = ParlayCard.SAME_TEAM_CORR.get(pk_pair, 0.0)

            if both_over:
                # Positive correlation helps overs (bonus), negative hurts (penalty)
                # e.g. -0.22 REB×REB = 0.945; +0.08 PTS×REB = 1.02
                penalty = 1.0 + corr * 0.25
                return max(0.85, min(1.05, penalty))
            elif both_under:
                # For unders, negative correlation actually helps
                penalty = 1.0 - corr * 0.15
                return max(0.88, min(1.05, penalty))
            else:
                # Mixed sides (over+under): moderate penalty
                return 0.96

        # Same game, different teams: mild positive correlation (game environment)
        if both_over:
            return 0.97  # High-scoring game helps both teams' overs
        return 0.98

    def _diversification_penalty(self) -> float:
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
        if not self.legs:
            return 0.0
        p = 1.0
        for leg in self.legs:
            p *= self._p_leg(leg.report, use_conservative)

        penalty = 1.0
        for i in range(len(self.legs)):
            for j in range(i + 1, len(self.legs)):
                penalty *= self._pair_penalty(self.legs[i].report, self.legs[j].report)
        penalty *= self._diversification_penalty()

        vol = sum(1 for l in self.legs if PROPS.get(l.report.prop_key, {}).get("volatile"))
        if vol >= 2:
            penalty *= (0.98 ** (vol - 1))

        return p * penalty

    def fair_decimal(self, use_conservative: bool = True) -> float:
        cp = self.combined_prob(use_conservative=use_conservative)
        return round(1.0 / cp, 2) if cp > 0 else 0.0

    def fair_american(self, use_conservative: bool = True) -> str:
        return prob_to_american(self.combined_prob(use_conservative=use_conservative))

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
        games = Counter()
        for leg in self.legs:
            k = f"{leg.report.team_abbr}v{leg.report.opponent_abbr}"
            games[k] += 1
        for g, c in games.items():
            if c >= 3:
                warns.append(
                    f"\u00a79: {c} legs from same game ({g}) \u2014 one weird game kills entire parlay"
                )

        for i in range(len(self.legs)):
            for j in range(i + 1, len(self.legs)):
                a = self.legs[i].report
                b = self.legs[j].report
                if a.team_abbr == b.team_abbr:
                    if (a.prop_key == "REB" and b.prop_key == "REB"
                            and a.suggested_side == "OVER" and b.suggested_side == "OVER"):
                        warns.append(
                            f"\u00a79: Two REB overs on {a.team_abbr} \u2014 finite boards, negatively correlated"
                        )
                    if (a.prop_key == "PTS" and b.prop_key == "PTS"
                            and a.suggested_side == "OVER" and b.suggested_side == "OVER"):
                        warns.append(
                            f"\u00a79: Two PTS overs on {a.team_abbr} \u2014 mildly negatively correlated"
                        )
                    if (a.prop_key == "AST" and b.prop_key == "AST"
                            and a.suggested_side == "OVER" and b.suggested_side == "OVER"):
                        warns.append(
                            f"\u00a79: Two AST overs on {a.team_abbr} \u2014 shared assists, often negatively correlated"
                        )

        modes = [l.report.primary_loss_mode for l in self.legs if l.report.primary_loss_mode]
        c = Counter(modes)
        for m, k in c.items():
            if k >= 2:
                warns.append(f"\u00a711: {k} legs share the same top failure mode ({m}) \u2014 poor diversification")

        vol = sum(1 for l in self.legs if PROPS.get(l.report.prop_key, {}).get("volatile"))
        if vol >= 2:
            warns.append("\u00a77/\u00a79: 2+ volatile props (STL/BLK/3PM/TOV/etc.) \u2014 high variance parlay")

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


# --- Pool scoring + auto-build ---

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


def build_best_combo(engine, n: int, offered_odds_decimal: Optional[float]) -> List[ChecklistReport]:
    candidates = []
    for r in engine.pool_reports():
        if not r or r.suggested_line <= 0 or not r.suggested_side:
            continue
        if r.minutes_gate.grade == "FAIL":
            continue
        if getattr(r, "tier", "") == "TRASH":
            continue
        candidates.append(r)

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
        if any(x.player_id == r.player_id for x in current):
            return False
        g = key_game(r)
        if sum(1 for x in current if key_game(x) == g) >= max_same_game:
            return False
        if sum(1 for x in current if x.team_abbr == r.team_abbr) >= max_same_team:
            return False
        if PROPS.get(r.prop_key, {}).get("volatile"):
            if sum(1 for x in current if PROPS.get(x.prop_key, {}).get("volatile")) >= max_volatile:
                return False
        for x in current:
            if x.team_abbr == r.team_abbr and x.prop_key == r.prop_key:
                if x.suggested_side == "OVER" and r.suggested_side == "OVER" and r.prop_key in {"PTS", "REB", "AST"}:
                    return False
        if r.primary_loss_mode:
            if sum(1 for x in current if x.primary_loss_mode and x.primary_loss_mode == r.primary_loss_mode) >= 1:
                p_star = r.conservative_prob if getattr(r, "conservative_prob", 0.0) > 0 else r.edge_prob
                if p_star < 0.66:
                    return False
        return True

    def dfs(start_i: int, current: List[ChecklistReport]):
        nonlocal best, best_obj
        if len(current) == n:
            tmp = ParlayCard([ParlayLeg(report=x, risk="moderate") for x in current], offered_odds_decimal)
            cp = tmp.combined_prob(True)
            obj = (cp * offered_odds_decimal - 1.0) if offered_odds_decimal else cp
            obj2 = obj + (sum(_leg_quality_score(x) for x in current) / max(n, 1)) / 10000.0
            if obj2 > best_obj:
                best_obj = obj2
                best = current[:]
            return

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
