"""All dataclasses used across the project."""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class PlayerCandidate:
    id: int
    full_name: str
    is_active: bool
    score: float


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


@dataclass
class InjuryContext:
    days_since_last_game: int = -1
    is_returning_from_absence: bool = False
    absence_length_days: int = 0
    games_since_return: int = 0
    minutes_ramp_detected: bool = False
    trade_detected: bool = False
    pre_trade_team: Optional[str] = None
    flags: List[str] = field(default_factory=list)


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


@dataclass
class MinutesGate:
    passed: Optional[bool] = None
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
    tier: str = ""

    @property
    def grade(self):
        if self.passed is False:
            return "FAIL"
        if len(self.flags) >= 2:
            return "RISKY"
        if self.flags:
            return "CAUTION"
        return "PASS"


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
    skewness: float = 0.0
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
    opp_def_adj_l10: float = 1.0
    pace_factor: float = 1.0
    matchup_games: int = 0
    matchup_stat_avg: float = float("nan")
    is_b2b: bool = False
    rest_days: int = -1
    b2b_discount: float = 1.0
    fga_per_game: float = 0.0
    fta_per_game: float = 0.0
    fta_floor_pts: float = 0.0
    oreb_pct: float = 0.0
    dreb_pct: float = 0.0
    combo_correlation: float = float("nan")
    combo_correlations: Dict[str, float] = field(default_factory=dict)
    projection: float = 0.0
    suggested_line: float = 0.0
    suggested_side: str = ""
    edge_prob: float = 0.0
    conservative_prob: float = 0.0
    tier: str = ""
    loss_mode_codes: List[str] = field(default_factory=list)
    primary_loss_mode: str = ""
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
    # New v11 fields
    hustle: Optional["HustleStats"] = None
    shot_profile: Optional["ShotProfile"] = None
    rebound_profile: Optional["ReboundProfile"] = None
    on_off: Optional["OnOffImpact"] = None
    position: str = ""  # G/F/C from player info
    # New v12 fields — data intelligence
    game_quality: Optional["GameLogQuality"] = None
    vs_opponent: Optional["VsOpponentStats"] = None
    teammate_context: Optional["TeammateAbsenceContext"] = None
    opponent_context: Optional["OpponentAbsenceContext"] = None
    game_id_today: str = ""  # today's game ID for box score lookups
    # v12.1 — Wilson Score / safety math
    wilson_score: float = 0.0    # Wilson lower-bound of hit rate (sample-penalized)
    cv: float = 0.0              # Coefficient of variation (stdev/mean)
    floor2: float = 0.0          # 2nd-lowest value in L10 (robust floor)
    safety_flags: List[str] = field(default_factory=list)  # batch safety gate flags
    # v12.2 — Enhanced projection math
    projected_minutes: float = 0.0   # Per-minute projection: expected minutes
    per_minute_rate: float = 0.0     # Per-minute projection: stat per minute
    efficiency_pts: float = 0.0      # Efficiency model: expected PTS from FGA×FG%+FTA×FT%
    # v12.3 — Professional statistical analysis
    trend_projection: Optional[Dict] = None    # Full trend projection result dict
    momentum: float = 0.0                      # Momentum score (-100 to +100)
    consistency_grade: str = ""                 # ELITE/SOLID/MODERATE/VOLATILE/CHAOTIC
    regime_detected: bool = False               # Whether regime change was found
    regime_shift_pct: float = 0.0              # % shift if regime detected
    regime_after_avg: float = 0.0              # Post-regime average
    hit_rate_detail: Optional[Dict] = None     # Full hit-rate confidence detail
    regression_r2: float = 0.0                 # R² from weighted linear regression
    regression_slope: float = 0.0              # Slope (per-game trend direction)
    # v12.4 — Contextual intelligence
    foul_rate: float = 0.0                     # PF per minute
    foul_trouble_risk: str = ""                # LOW/MODERATE/HIGH
    rest_split_avg: float = float("nan")       # Player avg on this rest-day count
    month_split_avg: float = float("nan")      # Player avg in current month
    pre_post_asb_avg: float = float("nan")     # Player avg pre/post all-star break
    starter_split_avg: float = float("nan")    # Player avg when starting
    def_rating_adj: float = 1.0                # Composite DEF_RATING adjustment
    opp_strength_adj: float = 1.0              # Opponent strength context for recent trend
    rest_advantage: float = 0.0                # Rest days advantage vs opponent
    schedule_density: Optional["ScheduleDensity"] = None  # 3-in-4, road trip, travel
    play_type_profile: Optional["PlayTypeProfile"] = None  # Synergy play types
    clutch_profile: Optional[Dict] = None      # Clutch performance splits
    game_splits: Optional[Dict] = None         # Half/quarter/margin splits
    usage_rate: float = 0.0                    # Estimated usage percentage
    true_shooting_pct: float = 0.0             # TS% from game log
    ast_tov_ratio: float = 0.0                 # AST/TOV ratio from game log
    ft_rate: float = 0.0                       # FTA/FGA ratio from game log
    derived_metrics: Optional[Dict] = None     # All derived metrics dict


@dataclass
class GameLogQuality:
    """Game log intelligence: blowouts, overtime, close games."""
    total_games: int = 0
    blowout_games: int = 0
    blowout_indices: List[int] = field(default_factory=list)
    blowout_avg: float = 0.0
    overtime_games: int = 0
    overtime_indices: List[int] = field(default_factory=list)
    overtime_avg: float = 0.0
    close_game_count: int = 0
    close_game_avg: float = 0.0
    normal_game_avg: float = 0.0
    clean_values: List[float] = field(default_factory=list)
    clean_avg: float = 0.0
    clean_median: float = 0.0
    flags: List[str] = field(default_factory=list)


@dataclass
class VsOpponentStats:
    """Player stats breakdown vs a specific opponent."""
    opp_abbr: str = ""
    games_played: int = 0
    games_this_season: int = 0
    games_prev_season: int = 0
    avg: float = 0.0
    median: float = 0.0
    stdev: float = 0.0
    min_val: float = 0.0
    max_val: float = 0.0
    vs_overall_ratio: float = 1.0
    game_values: List[float] = field(default_factory=list)


@dataclass
class TeammateAbsence:
    """Impact of a single absent teammate."""
    teammate_name: str = ""
    teammate_id: int = 0
    teammate_position: str = ""
    games_without: int = 0
    avg_without: float = 0.0
    avg_with: float = 0.0
    delta: float = 0.0
    delta_pct: float = 0.0


@dataclass
class TeammateAbsenceContext:
    """Aggregate teammate absence analysis."""
    absent_today: List[TeammateAbsence] = field(default_factory=list)
    combined_adj: float = 1.0
    confidence: str = ""
    flags: List[str] = field(default_factory=list)


@dataclass
class OpponentAbsenceContext:
    """Opponent roster context."""
    absent_opponents: List[str] = field(default_factory=list)
    key_absences: int = 0
    defensive_impact: str = ""
    adj: float = 1.0
    flags: List[str] = field(default_factory=list)


@dataclass
class HustleStats:
    """Per-game hustle stats from tracking data."""
    contested_shots: float = 0.0
    contested_shots_2pt: float = 0.0
    contested_shots_3pt: float = 0.0
    deflections: float = 0.0
    loose_balls_recovered: float = 0.0
    charges_drawn: float = 0.0
    screen_assists: float = 0.0
    box_outs: float = 0.0


@dataclass
class ShotProfile:
    """Player shot type breakdown from tracking data."""
    # General shot types (frequency + efficiency)
    catch_shoot_fga: float = 0.0
    catch_shoot_fg_pct: float = 0.0
    catch_shoot_fg3_pct: float = 0.0
    pullup_fga: float = 0.0
    pullup_fg_pct: float = 0.0
    pullup_fg3_pct: float = 0.0
    # Shot zone distribution
    paint_fga_freq: float = 0.0
    paint_fg_pct: float = 0.0
    midrange_fga_freq: float = 0.0
    midrange_fg_pct: float = 0.0
    three_pt_fga_freq: float = 0.0
    three_pt_fg_pct: float = 0.0
    # Contested vs open
    open_fg_pct: float = 0.0       # defender 6+ feet
    tight_fg_pct: float = 0.0      # defender 0-4 feet
    # Dribble tendencies
    zero_dribble_fg_pct: float = 0.0
    many_dribble_fg_pct: float = 0.0  # 7+ dribbles


@dataclass
class ReboundProfile:
    """Rebound tracking breakdown."""
    contested_reb_pct: float = 0.0       # % of total rebounds that were contested
    uncontested_reb_pct: float = 0.0
    contested_oreb: float = 0.0
    contested_dreb: float = 0.0
    reb_chance_pct: float = 0.0          # rebound conversion rate


@dataclass
class OnOffImpact:
    """Team stats when player is on vs off court."""
    on_court_off_rating: float = 0.0
    off_court_off_rating: float = 0.0
    on_court_def_rating: float = 0.0
    off_court_def_rating: float = 0.0
    on_court_net_rating: float = 0.0
    off_court_net_rating: float = 0.0
    on_court_pace: float = 0.0
    off_court_pace: float = 0.0


@dataclass
class ScheduleDensity:
    """Schedule context: fatigue, travel, rest patterns."""
    games_in_last_4_days: int = 0        # 3-in-4 detection
    games_in_last_6_days: int = 0        # 4-in-6 detection
    games_in_last_7_days: int = 0        # 5-in-7 detection
    road_trip_game_number: int = 0       # Nth game in current road trip (0=home or game 1)
    road_trip_length: int = 0            # Total games in this road trip stretch
    is_road_trip: bool = False           # Currently on a road trip
    is_home_stand: bool = False          # Currently on a home stand
    home_stand_game_number: int = 0      # Nth game of home stand
    travel_cross_country: bool = False   # Coast-to-coast travel detected
    is_altitude: bool = False            # Playing at Denver (5280 ft)
    rest_days_player: int = -1           # Player team rest days
    rest_days_opponent: int = -1         # Opponent rest days
    rest_advantage: int = 0              # Player rest - opponent rest
    fatigue_factor: float = 1.0          # Multiplicative fatigue adjustment
    flags: List[str] = field(default_factory=list)


@dataclass
class PlayTypeProfile:
    """Synergy play type breakdown."""
    isolation_freq: float = 0.0          # % of possessions: isolation
    isolation_ppp: float = 0.0           # Points per possession: isolation
    pnr_ball_handler_freq: float = 0.0   # % of possessions: PnR ball handler
    pnr_ball_handler_ppp: float = 0.0
    pnr_roll_man_freq: float = 0.0       # % of possessions: PnR roll man
    pnr_roll_man_ppp: float = 0.0
    spot_up_freq: float = 0.0            # % of possessions: spot-up
    spot_up_ppp: float = 0.0
    transition_freq: float = 0.0         # % of possessions: transition
    transition_ppp: float = 0.0
    post_up_freq: float = 0.0            # % of possessions: post-up
    post_up_ppp: float = 0.0
    cut_freq: float = 0.0                # % of possessions: cuts
    cut_ppp: float = 0.0
    off_screen_freq: float = 0.0         # % of possessions: off screen
    off_screen_ppp: float = 0.0
    self_created_pct: float = 0.0        # Isolation + PnR BH + Post-Up (self-created shots)
    teammate_dependent_pct: float = 0.0  # Spot-Up + Cut + Off-Screen (dependent on playmaker)


@dataclass
class ParlayLeg:
    report: ChecklistReport
    risk: str
