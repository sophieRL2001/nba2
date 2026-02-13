"""Math helpers, odds conversion, and small utilities."""
from __future__ import annotations
import math
import os
import statistics
from datetime import date
from typing import List, Optional

from nba_api.stats.static import teams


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
    return not (math.isnan(v) or math.isinf(v))


def normal_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _skewness(vals: List[float]) -> float:
    n = len(vals)
    if n < 3:
        return 0.0
    mean = statistics.mean(vals)
    sd = statistics.pstdev(vals)
    if sd <= 0:
        return 0.0
    return sum(((v - mean) / sd) ** 3 for v in vals) * n / ((n - 1) * (n - 2)) if n > 2 else 0.0


def wilson_score(hits: int, total: int, confidence: float = 0.95,
                  bound: str = "lower") -> float:
    """Wilson Score Interval — penalizes small samples.

    10/10 is rated higher than 2/2 because it has more evidence.
    At 95% confidence (z=1.96), this gives a conservative lower bound
    on the true hit-rate probability.
    """
    if total == 0:
        return 0.0
    z_scores = {0.99: 2.576, 0.95: 1.96, 0.90: 1.645, 0.85: 1.44, 0.80: 1.28}
    z = z_scores.get(confidence, 1.96)
    p = hits / total
    n = total
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    spread = z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    if bound == "lower":
        return max(0.0, (center - spread) / denom)
    return min(1.0, (center + spread) / denom)


def bayesian_prob(hits: int, total: int) -> float:
    """Laplace-smoothed probability. Handles small samples gracefully."""
    return (hits + 1) / (total + 2)


def coeff_of_variation(values: List[float]) -> float:
    """CV = stdev / mean. Lower = more consistent."""
    if not values or len(values) < 2:
        return 0.0
    mean = statistics.mean(values)
    if mean <= 0:
        return 0.0
    sd = statistics.pstdev(values)
    return sd / mean


def floor_value(values: List[float], nth: int = 2) -> float:
    """Get the nth-lowest value (1-indexed). Default: 2nd lowest (the 'floor').

    The 2nd lowest is more meaningful than the absolute minimum because
    it filters out a single outlier bad game.
    """
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(nth - 1, len(s) - 1)
    return s[idx]


def prob_over(mean: float, stdev: float, line: float, skew: float = 0.0) -> float:
    """Skew-adjusted probability of going OVER a line (Cornish-Fisher expansion)."""
    if stdev <= 0 or math.isnan(stdev):
        return 1.0 if mean > line else 0.0
    z = (line - mean) / stdev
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


# --- Odds / Payout utilities ---

def american_to_decimal(odds: float) -> float:
    if odds == 0 or math.isnan(odds) or math.isinf(odds):
        return 0.0
    if odds > 0:
        return 1.0 + (odds / 100.0)
    return 1.0 + (100.0 / abs(odds))


def decimal_to_american(dec: float) -> str:
    if dec <= 1.000001:
        return "-\u221e"
    p = 1.0 / dec
    return prob_to_american(p)


def implied_prob_from_decimal(dec: float) -> float:
    if dec <= 0:
        return 0.0
    return clamp(1.0 / dec, 0.0, 1.0)


def parse_odds_input(s: str) -> Optional[float]:
    """Parse odds/multiplier input into decimal odds.
    Accepts American (+120, -150), decimal (1.83), or multiplier (10x).
    Returns decimal odds (stake included) or None.
    """
    if not s:
        return None
    t = s.strip().lower().replace(" ", "")
    if not t:
        return None
    if t.endswith("x"):
        try:
            v = float(t[:-1])
            return v if v > 1.0 else None
        except ValueError:
            return None
    if t[0] in {"+", "-"}:
        try:
            v = float(t)
            return american_to_decimal(v)
        except ValueError:
            return None
    try:
        v = float(t)
        return v if v > 1.0 else None
    except ValueError:
        return None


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


# ────────────────────────────────────────────────────────────────────────
# §  PROFESSIONAL STATISTICAL ANALYSIS  (v12.3)
# ────────────────────────────────────────────────────────────────────────

def weighted_linear_regression(values: List[float],
                               weights: Optional[List[float]] = None
                               ) -> tuple:
    """Weighted OLS regression: y = a + b·x  (x = game index, most recent = 0).

    Returns (slope, intercept, r_squared, projected_next).
    Slope > 0 ⇒ trending UP in recent games.
    `projected_next` = value at x = −1 (next game).

    If *weights* is None, uses exponential recency weights
    (most recent game weighted highest).
    """
    n = len(values)
    if n < 3:
        m = statistics.mean(values) if values else 0.0
        return 0.0, m, 0.0, m

    # x-axis: 0 = most recent, n−1 = oldest  →  slope > 0 = trending up
    xs = list(range(n - 1, -1, -1))
    ys = values

    if weights is None:
        # Exponential decay: most recent gets weight 1.0
        weights = [math.exp(-0.10 * i) for i in range(n)]

    sw = sum(weights)
    sx = sum(w * x for w, x in zip(weights, xs))
    sy = sum(w * y for w, y in zip(weights, ys))
    sxx = sum(w * x * x for w, x in zip(weights, xs))
    sxy = sum(w * x * y for w, x, y in zip(weights, xs, ys))

    denom = sw * sxx - sx * sx
    if abs(denom) < 1e-12:
        m = sy / sw if sw > 0 else 0.0
        return 0.0, m, 0.0, m

    b = (sw * sxy - sx * sy) / denom        # slope
    a = (sy - b * sx) / sw                    # intercept

    # R² (coefficient of determination)
    y_hat = [a + b * x for x in xs]
    ss_res = sum(w * (y - yh) ** 2 for w, y, yh in zip(weights, ys, y_hat))
    y_mean = sy / sw
    ss_tot = sum(w * (y - y_mean) ** 2 for w, y in zip(weights, ys))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    r2 = max(0.0, min(1.0, r2))

    # Next-game projection (x = n, one step beyond most recent)
    projected_next = a + b * n

    return b, a, r2, projected_next


def momentum_score(values: List[float]) -> float:
    """Composite momentum score (−100 to +100).

    Combines:
      • Weighted linear regression slope (direction & magnitude)
      • Acceleration (L3 trend vs L10 trend — is the trend accelerating?)
      • Streak detection (consecutive games above/below median)
      • Recent vs baseline deviation

    Returns positive = hot / trending up, negative = cold / trending down.
    """
    n = len(values)
    if n < 5:
        return 0.0

    mean = statistics.mean(values)
    if mean <= 0:
        return 0.0

    # 1. Regression slope (normalized to % of mean per game)
    slope, _, r2, _ = weighted_linear_regression(values)
    slope_pct = (slope / mean) * 100  # percent change per game
    # Weight by R²: strong trend matters more
    slope_component = clamp(slope_pct * (0.5 + 0.5 * r2), -15, 15)

    # 2. Acceleration: is the trend getting stronger?
    if n >= 7:
        l3_mean = statistics.mean(values[:3])
        l7_mean = statistics.mean(values[:7])
        full_mean = statistics.mean(values)
        recent_delta = (l3_mean - l7_mean) / mean * 100
        accel = clamp(recent_delta * 0.8, -10, 10)
    else:
        accel = 0.0

    # 3. Streak: consecutive games above/below median
    median = statistics.median(values)
    streak = 0
    for v in values:
        if v > median:
            if streak >= 0:
                streak += 1
            else:
                break
        else:
            if streak <= 0:
                streak -= 1
            else:
                break
    streak_component = clamp(streak * 3.5, -15, 15)

    # 4. Recent deviation: L3 vs L15 (z-score-like)
    sd = statistics.pstdev(values)
    if sd > 0:
        l3_mean = statistics.mean(values[:3])
        z = (l3_mean - mean) / sd
        deviation = clamp(z * 10, -15, 15)
    else:
        deviation = 0.0

    raw = slope_component + accel + streak_component + deviation
    return clamp(raw, -100, 100)


def consistency_profile(values: List[float]) -> dict:
    """Deep consistency analysis.

    Returns dict with:
      cv:            coefficient of variation (lower = more consistent)
      iqr:           interquartile range
      iqr_ratio:     IQR / median  (normalized spread)
      pct_within_20: % of games within ±20% of median
      pct_within_30: % of games within ±30% of median
      outlier_count: games beyond 2σ from mean
      floor:         2nd-lowest value (robust minimum)
      ceiling:       2nd-highest value (robust maximum)
      range_ratio:   (ceiling − floor) / median
      grade:         "ELITE" / "SOLID" / "MODERATE" / "VOLATILE" / "CHAOTIC"
    """
    n = len(values)
    if n < 3:
        return {"cv": 0, "grade": "UNKNOWN"}

    mean = statistics.mean(values)
    median = statistics.median(values)
    sd = statistics.pstdev(values)
    cv = sd / mean if mean > 0 else 0

    s = sorted(values)
    q1 = s[n // 4]
    q3 = s[3 * n // 4]
    iqr = q3 - q1
    iqr_ratio = iqr / median if median > 0 else 0

    within_20 = sum(1 for v in values if abs(v - median) <= median * 0.20) / n
    within_30 = sum(1 for v in values if abs(v - median) <= median * 0.30) / n

    outliers = sum(1 for v in values if abs(v - mean) > 2 * sd) if sd > 0 else 0

    floor = s[min(1, n - 1)]    # 2nd lowest
    ceiling = s[max(0, n - 2)]  # 2nd highest
    rng = (ceiling - floor) / median if median > 0 else 0

    # Grade based on CV and within-bounds rate
    if cv < 0.15 and within_20 >= 0.65:
        grade = "ELITE"
    elif cv < 0.25 and within_20 >= 0.50:
        grade = "SOLID"
    elif cv < 0.40 and within_30 >= 0.50:
        grade = "MODERATE"
    elif cv < 0.60:
        grade = "VOLATILE"
    else:
        grade = "CHAOTIC"

    return {
        "cv": round(cv, 4),
        "iqr": round(iqr, 2),
        "iqr_ratio": round(iqr_ratio, 4),
        "pct_within_20": round(within_20 * 100, 1),
        "pct_within_30": round(within_30 * 100, 1),
        "outlier_count": outliers,
        "floor": round(floor, 1),
        "ceiling": round(ceiling, 1),
        "range_ratio": round(rng, 4),
        "grade": grade,
    }


def hit_rate_confidence(values: List[float], line: float) -> dict:
    """Comprehensive hit-rate analysis against a specific line.

    Returns dict with:
      raw_hit_rate:     simple % of games over the line
      wilson_lower:     Wilson score lower bound (sample-penalized)
      bayesian:         Laplace-smoothed probability
      recency_hit_rate: hit rate of L5 only (recent form)
      weighted_hit:     recency-weighted hit rate (exponential)
      streak_over:      current consecutive games over line
      streak_under:     current consecutive games under line
      margin_avg:       average margin above/below line (signed)
      margin_when_over: average margin in games that hit
      margin_when_under: average deficit in games that missed
      close_misses:     games within 1 unit of line but missed
    """
    n = len(values)
    if n == 0:
        return {"raw_hit_rate": 0, "wilson_lower": 0, "bayesian": 0.5}

    hits = sum(1 for v in values if v > line)

    # Recency-weighted hit rate
    weights = [math.exp(-0.12 * i) for i in range(n)]
    w_sum = sum(weights)
    w_hits = sum(w for w, v in zip(weights, values) if v > line)
    weighted = w_hits / w_sum if w_sum > 0 else 0

    # Streak
    streak_over = 0
    for v in values:
        if v > line:
            streak_over += 1
        else:
            break

    streak_under = 0
    for v in values:
        if v <= line:
            streak_under += 1
        else:
            break

    # Margins
    margins = [v - line for v in values]
    margin_avg = statistics.mean(margins) if margins else 0
    over_margins = [m for m in margins if m > 0]
    under_margins = [m for m in margins if m <= 0]
    margin_over = statistics.mean(over_margins) if over_margins else 0
    margin_under = statistics.mean(under_margins) if under_margins else 0

    # Close misses: within 1 unit but under
    close = sum(1 for v in values if 0 < (line - v) <= 1.0)

    l5_hits = sum(1 for v in values[:5] if v > line) if n >= 5 else hits
    l5_rate = l5_hits / min(n, 5) * 100

    return {
        "raw_hit_rate": round(hits / n * 100, 1),
        "wilson_lower": round(wilson_score(hits, n, 0.95), 4),
        "bayesian": round(bayesian_prob(hits, n), 4),
        "recency_hit_rate": round(l5_rate, 1),
        "weighted_hit": round(weighted * 100, 1),
        "streak_over": streak_over,
        "streak_under": streak_under,
        "margin_avg": round(margin_avg, 2),
        "margin_when_over": round(margin_over, 2),
        "margin_when_under": round(margin_under, 2),
        "close_misses": close,
    }


def detect_regime_change(values: List[float], min_segment: int = 4) -> dict:
    """Detect if a player has shifted to a new performance level.

    Uses CUSUM-like approach: finds the split point that maximizes
    the difference between the two segments' means, weighted by
    segment sizes.

    Returns dict with:
      detected:     True if significant regime change found
      split_index:  game index where the change happened (0 = most recent)
      before_avg:   average before the change
      after_avg:    average after the change (recent segment)
      shift_pct:    percentage change
      confidence:   how confident we are (0-1)
    """
    n = len(values)
    if n < min_segment * 2:
        return {"detected": False}

    overall_mean = statistics.mean(values)
    overall_var = statistics.pvariance(values)
    if overall_var < 1e-6:
        return {"detected": False}

    best_score = 0.0
    best_split = -1

    for k in range(min_segment, n - min_segment + 1):
        recent = values[:k]      # most recent k games
        older = values[k:]        # older games

        m_recent = statistics.mean(recent)
        m_older = statistics.mean(older)

        # Weighted difference score (larger segments = more reliable)
        diff = abs(m_recent - m_older)
        weight = min(len(recent), len(older)) / n
        score = diff * weight / math.sqrt(overall_var)

        if score > best_score:
            best_score = score
            best_split = k

    if best_split < 0:
        return {"detected": False}

    recent_seg = values[:best_split]
    older_seg = values[best_split:]
    m_recent = statistics.mean(recent_seg)
    m_older = statistics.mean(older_seg)
    shift_pct = (m_recent - m_older) / m_older * 100 if m_older > 0 else 0

    # Confidence: based on magnitude of score vs threshold
    # Score > 0.8 is strong, > 0.5 is moderate
    confidence = clamp(best_score / 1.2, 0.0, 1.0)
    detected = best_score > 0.50 and abs(shift_pct) > 8

    return {
        "detected": detected,
        "split_index": best_split,
        "before_avg": round(m_older, 2),
        "after_avg": round(m_recent, 2),
        "shift_pct": round(shift_pct, 1),
        "confidence": round(confidence, 3),
    }


def compute_trend_projection(values: List[float], minutes: List[float],
                             prop_decay: float = 0.08) -> dict:
    """Multi-signal trend-aware projection.

    Blends:
      1. Weighted linear regression projection
      2. EWMA (exponential weighted moving average)
      3. Regime-aware mean (if regime change detected)
      4. Per-minute rate projection
      5. Median anchor (skew resistance)

    Returns dict with:
      projection:       final blended projection
      regression_proj:  linear regression next-game estimate
      ewma_proj:        EWMA projection
      regime_proj:      regime mean (if detected) or None
      rate_proj:        per-minute rate * projected minutes
      momentum:         momentum score (-100 to +100)
      consistency:      consistency profile dict
      regime:           regime change dict
      weights_used:     dict of which signals got what weight
    """
    n = len(values)
    if n < 3:
        m = statistics.mean(values) if values else 0.0
        return {"projection": m, "momentum": 0, "consistency": {}}

    # 1. Regression projection
    slope, intercept, r2, reg_proj = weighted_linear_regression(values)
    reg_proj = max(0, reg_proj)

    # 2. EWMA
    weights_ewma = [math.exp(-prop_decay * i) for i in range(n)]
    w_sum = sum(weights_ewma)
    ewma_val = sum(v * w for v, w in zip(values, weights_ewma)) / w_sum

    # 3. Regime detection
    regime = detect_regime_change(values)
    if regime["detected"]:
        regime_proj = regime["after_avg"]
    else:
        regime_proj = None

    # 4. Per-minute rate
    rate_proj = 0.0
    if minutes and len(minutes) >= 5:
        min_count = min(n, len(minutes))
        rates = [values[i] / max(minutes[i], 1.0) for i in range(min_count)]
        rate_ewma = sum(r * w for r, w in zip(rates, weights_ewma[:min_count])) / \
                    sum(weights_ewma[:min_count])
        min_weights = [math.exp(-0.06 * i) for i in range(len(minutes))]
        min_ewma = sum(m * w for m, w in zip(minutes, min_weights)) / sum(min_weights)
        rate_proj = rate_ewma * min_ewma

    # 5. Median
    median = statistics.median(values)

    # Momentum & consistency
    mom = momentum_score(values)
    cons = consistency_profile(values)

    # --- Adaptive weighting based on data quality ---
    # Strong trend (high R²) → trust regression more
    # High consistency → trust EWMA more
    # Regime change → trust regime mean more
    # Volatile → trust median more

    w_reg = 0.15 + 0.15 * r2           # 0.15–0.30
    w_ewma = 0.30
    w_regime = 0.25 if regime_proj else 0.0
    w_rate = 0.15 if rate_proj > 0 else 0.0
    w_median = 0.10

    # Rebalance for consistency
    cv = cons.get("cv", 0.5)
    if cv > 0.40:
        # Volatile: lean on median more, regression less
        w_median += 0.10
        w_reg = max(0.05, w_reg - 0.10)
    if cv < 0.20:
        # Very consistent: EWMA is very reliable
        w_ewma += 0.10

    # Normalize to sum to 1
    total = w_reg + w_ewma + w_regime + w_rate + w_median
    w_reg /= total
    w_ewma /= total
    w_regime /= total
    w_rate /= total
    w_median /= total

    # Blend
    proj = (w_reg * reg_proj +
            w_ewma * ewma_val +
            w_regime * (regime_proj or 0) +
            w_rate * rate_proj +
            w_median * median)

    # Momentum adjustment: up to ±3% based on momentum
    mom_adj = 1.0 + (mom / 100.0) * 0.03
    proj *= mom_adj

    return {
        "projection": round(max(0, proj), 2),
        "regression_proj": round(reg_proj, 2),
        "regression_slope": round(slope, 4),
        "regression_r2": round(r2, 4),
        "ewma_proj": round(ewma_val, 2),
        "regime_proj": round(regime_proj, 2) if regime_proj else None,
        "rate_proj": round(rate_proj, 2) if rate_proj > 0 else None,
        "momentum": round(mom, 1),
        "momentum_adj": round(mom_adj, 4),
        "consistency": cons,
        "regime": regime,
        "weights_used": {
            "regression": round(w_reg, 3),
            "ewma": round(w_ewma, 3),
            "regime": round(w_regime, 3),
            "rate": round(w_rate, 3),
            "median": round(w_median, 3),
        },
    }
