"""Season detection, prop definitions, risk profiles, and global constants."""
from __future__ import annotations
from datetime import date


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
    "PA":     {"name": "Pts+Ast",          "cols": ("PTS", "AST"),         "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "combo", "decay": 0.08,
               "combo_defense": [("opp_pts", 0.60), ("opp_ast", 0.40)]},
    "PR":     {"name": "Pts+Reb",          "cols": ("PTS", "REB"),         "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "combo", "decay": 0.08,
               "combo_defense": [("opp_pts", 0.55), ("opp_reb", 0.45)]},
    "AR":     {"name": "Ast+Reb",          "cols": ("AST", "REB"),         "volatile": False, "opp_key": "opp_reb",  "lg_avg": 44.0,  "mode": "combo", "decay": 0.08,
               "combo_defense": [("opp_ast", 0.45), ("opp_reb", 0.55)]},
    "PRA":    {"name": "Pts+Ast+Reb",      "cols": ("PTS","AST","REB"),    "volatile": False, "opp_key": "opp_pts",  "lg_avg": 114.0, "mode": "combo", "decay": 0.08,
               "combo_defense": [("opp_pts", 0.45), ("opp_ast", 0.25), ("opp_reb", 0.30)]},
    "STOCKS": {"name": "Steals+Blocks",    "cols": ("STL", "BLK"),         "volatile": True,  "opp_key": None,       "lg_avg": None,  "mode": "combo", "decay": 0.13,
               "combo_defense": [("opp_tov", 0.60)]},
    "MIN":    {"name": "Minutes",          "cols": ("MIN",),               "volatile": False, "opp_key": None,       "lg_avg": None,  "mode": "float", "decay": 0.06},
}

# Fallback league averages — replaced at startup by live data when available.
# Keys must match TeamDefense attribute names used as opp_key in PROPS.
DEFAULT_LG_AVGS = {
    "opp_pts": 114.0,
    "opp_ast": 26.0,
    "opp_reb": 44.0,
    "opp_3pm": 13.0,
    "opp_tov": 14.0,
    "opp_stl": 8.0,
}


def update_league_averages(team_defense_map: dict) -> None:
    """Compute actual league averages from fetched team defense data and
    patch the PROPS dict so opp-adj denominators use real numbers."""
    if not team_defense_map:
        return
    teams = list(team_defense_map.values())
    n = len(teams)
    if n == 0:
        return
    live = {
        "opp_pts": sum(t.opp_pts for t in teams) / n,
        "opp_ast": sum(t.opp_ast for t in teams) / n,
        "opp_reb": sum(t.opp_reb for t in teams) / n,
        "opp_3pm": sum(t.opp_3pm for t in teams) / n,
        "opp_tov": sum(t.opp_tov for t in teams) / n,
        "opp_stl": sum(t.opp_stl for t in teams) / n,
    }
    # Update the module-level defaults
    DEFAULT_LG_AVGS.update(live)
    # Patch each prop's lg_avg to match the real numbers
    for pk, p in PROPS.items():
        ok = p.get("opp_key")
        if ok and ok in live:
            p["lg_avg"] = round(live[ok], 1)


RISK_PROFILES = {
    "safest":     {"label": "Safest",      "tag": "\U0001f7e2 SAFEST",     "over_min_prob": 0.72, "under_min_prob": 0.72, "target_hit_rate": 0.75, "desc": "Lock-it-in. Only the highest-floor, most consistent plays."},
    "safe":       {"label": "Safe",        "tag": "\U0001f7e2 SAFE",       "over_min_prob": 0.65, "under_min_prob": 0.65, "target_hit_rate": 0.68, "desc": "High-confidence. Prioritizes consistency, floor games, 30+ MPG starters."},
    "moderate":   {"label": "Moderate",    "tag": "\U0001f7e1 MODERATE",   "over_min_prob": 0.57, "under_min_prob": 0.57, "target_hit_rate": 0.58, "desc": "Balanced risk/reward. Good for 3-4 leg parlays."},
    "risky":      {"label": "Risky",       "tag": "\U0001f7e0 RISKY",      "over_min_prob": 0.48, "under_min_prob": 0.48, "target_hit_rate": 0.50, "desc": "Swing plays. Targets ceiling games and matchup edges."},
    "very_risky": {"label": "Very Risky",  "tag": "\U0001f534 VERY RISKY", "over_min_prob": 0.40, "under_min_prob": 0.40, "target_hit_rate": 0.42, "desc": "Long-shot upside. High variance, big payoff potential."},
}

# Batch safety thresholds — Wilson Score / CV / floor gates per risk level.
# These are used by batch mode to filter and flag picks.
#   min_wilson: minimum Wilson lower-bound (sample-penalized hit rate)
#   max_cv: maximum coefficient of variation (stdev/mean) — consistency gate
#   floor_must_clear: if True, 2nd-lowest value in L10 must clear the line
#   min_hit_pct: minimum raw hit rate to keep a pick
BATCH_THRESHOLDS = {
    "safest":     {"min_wilson": 0.70, "max_cv": 0.35, "floor_must_clear": True,  "min_hit_pct": 75},
    "safe":       {"min_wilson": 0.60, "max_cv": 0.42, "floor_must_clear": True,  "min_hit_pct": 68},
    "moderate":   {"min_wilson": 0.50, "max_cv": 0.55, "floor_must_clear": False, "min_hit_pct": 55},
    "risky":      {"min_wilson": 0.40, "max_cv": 0.70, "floor_must_clear": False, "min_hit_pct": 45},
    "very_risky": {"min_wilson": 0.30, "max_cv": 0.90, "floor_must_clear": False, "min_hit_pct": 35},
}
