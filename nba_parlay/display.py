"""Display functions for reports and parlay cards."""
from __future__ import annotations

from nba_parlay.config import PROPS, RISK_PROFILES
from nba_parlay.console import (
    pr, _use_rich, _get_console, Panel, Table, box,
)
from nba_parlay.utils import (
    is_valid, prob_to_american, decimal_to_american,
)
from nba_parlay.models import ChecklistReport
from nba_parlay.parlay import ParlayCard
from nba_parlay.cache import api_counter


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
        f"[bold]{rpt.player_name}[/bold] \u2014 [cyan]{rpt.prop_name}[/cyan]\n"
        f"[dim]{rpt.team_abbr} {ctx}[/dim]   {tag}   [{gc}]MIN: {rpt.minutes_gate.grade}[/{gc}]",
        border_style="magenta", padding=(1, 2),
    ))

    # \u00a71 Minutes
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", title="\u00a71 MINUTES GATE")
    t.add_column("Check", style="bold")
    t.add_column("Value", justify="right")
    t.add_column("Status")
    mg = rpt.minutes_gate
    tier_color = "green" if mg.tier == "FULL" else "yellow" if mg.tier == "BORDERLINE" else "red"
    t.add_row("Season MPG", f"{mg.season_mpg:.1f}",
              f"[{tier_color}]{mg.tier}[/{tier_color}] (\u226530=FULL, 24-30=BORDER, <24=FAIL)")
    t.add_row("L10 Min Floor", f"{mg.l10_min_floor:.0f}",
              "[green]OK[/green]" if mg.l10_min_floor >= 26 else "[yellow]LOW[/yellow]")
    t.add_row("Minutes \u03c3", f"{mg.minutes_stdev:.1f}",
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

    if rpt.injury_context.flags:
        ic_lines = [f"  [yellow]\u26a0[/yellow] {f}" for f in rpt.injury_context.flags]
        pr(Panel("\n".join(ic_lines), title="\u00a73 INJURY / CONTEXT",
                 border_style="yellow", padding=(0, 2)))

    # \u00a72 Projection
    t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", title="\u00a72 PROJECTION")
    t.add_column("Metric", style="bold")
    t.add_column("Value", justify="right")
    t.add_row("Model Projection", f"[bold green]{rpt.projection:.1f}[/bold green]")
    t.add_row("Median (L15)", f"{rpt.median_l15:.1f}")
    t.add_row("Std Dev (\u03c3)", f"{rpt.stdev:.2f}")
    t.add_row("Skewness", f"{rpt.skewness:+.2f}" + (" [dim](adjusted)[/dim]" if abs(rpt.skewness) > 0.3 else ""))
    t.add_row("Consistency", f"{rpt.consistency_score:.0f}/100")
    t.add_row("L5 / L10 / L15 / Szn",
              f"{rpt.l5_avg:.1f} / {rpt.l10_avg:.1f} / {rpt.l15_avg:.1f} / {rpt.season_avg:.1f}")
    tr_icon = "\U0001f53c" if rpt.trend_direction == "UP" else "\U0001f53d" if rpt.trend_direction == "DOWN" else "\u27a1"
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

    fl = []
    for k, v in rpt.factors.items():
        if k in ("exp_weighted", "base_blend"):
            continue
        if isinstance(v, float) and v < 5 and abs(v - 1.0) > 0.001:
            d = "[green]\u2191[/green]" if v > 1.0 else "[red]\u2193[/red]"
            fl.append(f"  {d} {k.replace('_', ' ').title()}: \u00d7{v:.3f}")
    if fl:
        pr(Panel("\n".join(fl), title="Adjustments",
                 border_style="blue", padding=(0, 2)))

    ps = []
    if rpt.fga_per_game > 0:
        ps.append(f"FGA/game: {rpt.fga_per_game:.1f}")
    if rpt.fta_per_game > 0:
        ps.append(f"FTA/game: {rpt.fta_per_game:.1f} \u2192 ~{rpt.fta_floor_pts:.1f} pts from line")
    if rpt.dreb_pct > 0:
        ps.append(f"DREB/OREB: {rpt.dreb_pct:.0f}%/{rpt.oreb_pct:.0f}%")
    if rpt.combo_correlations:
        for pair, corr in rpt.combo_correlations.items():
            ps.append(f"Corr {pair}: {corr:.2f}")
    elif is_valid(rpt.combo_correlation):
        ps.append(f"Combo correlation: {rpt.combo_correlation:.2f}")
    if ps:
        pr(Panel("\n".join(ps), title="\u00a77 Prop Intel",
                 border_style="cyan", padding=(0, 2)))

    # --- V12: Game Log Quality ---
    gq = getattr(rpt, "game_quality", None)
    if gq and (gq.blowout_games > 0 or gq.overtime_games > 0 or gq.close_game_count >= 3):
        gq_lines = []
        if gq.blowout_games > 0:
            gq_lines.append(
                f"  Blowouts (sat early): [yellow]{gq.blowout_games}[/yellow]/{gq.total_games} games "
                f"(avg {gq.blowout_avg:.1f} in blowouts vs {gq.normal_game_avg:.1f} normal)"
            )
        if gq.overtime_games > 0:
            gq_lines.append(
                f"  Overtime games: [yellow]{gq.overtime_games}[/yellow]/{gq.total_games} "
                f"(avg {gq.overtime_avg:.1f} in OT games)"
            )
        if gq.close_game_count >= 3:
            gq_lines.append(
                f"  Close games (\u00b15): {gq.close_game_count} "
                f"(avg {gq.close_game_avg:.1f})"
            )
        if gq.clean_values and abs(gq.clean_avg - rpt.l15_avg) > 1:
            cc = "green" if gq.clean_avg > rpt.l15_avg else "red"
            gq_lines.append(
                f"  Clean avg (excl blowouts): [{cc}]{gq.clean_avg:.1f}[/{cc}] "
                f"(vs L15 avg {rpt.l15_avg:.1f})"
            )
        if gq_lines:
            pr(Panel("\n".join(gq_lines),
                     title="GAME LOG QUALITY",
                     border_style="bright_magenta", padding=(0, 2)))

    # --- V12: VS Opponent History ---
    vs = getattr(rpt, "vs_opponent", None)
    if vs and vs.games_played >= 2:
        ratio_pct = (vs.vs_overall_ratio - 1) * 100
        color = "green" if vs.vs_overall_ratio > 1.05 else "red" if vs.vs_overall_ratio < 0.95 else "white"
        vs_lines = [
            f"  Games vs {vs.opp_abbr}: [bold]{vs.games_played}[/bold] "
            f"({vs.games_this_season} this season"
            + (f", {vs.games_prev_season} prev)" if vs.games_prev_season > 0 else ")"),
            f"  Avg: [bold]{vs.avg:.1f}[/bold] | Median: {vs.median:.1f} | "
            f"\u03c3: {vs.stdev:.1f}",
            f"  Range: {vs.min_val:.0f} \u2013 {vs.max_val:.0f}",
            f"  vs Overall Avg: [{color}]{ratio_pct:+.1f}%[/{color}]",
        ]
        if vs.game_values:
            vals_str = ", ".join(f"{v:.0f}" for v in vs.game_values[:8])
            vs_lines.append(f"  Games: {vals_str}")
        pr(Panel("\n".join(vs_lines),
                 title=f"[{color}]VS {vs.opp_abbr} HISTORY[/{color}]",
                 border_style=color, padding=(0, 2)))

    # --- V12: Teammate Absence Impact ---
    tc = getattr(rpt, "teammate_context", None)
    if tc and tc.absent_today:
        tc_lines = []
        for ta in tc.absent_today:
            color = "green" if ta.delta > 0 else "red" if ta.delta < 0 else "white"
            tc_lines.append(
                f"  [{color}]{ta.teammate_name}[/{color}] OUT "
                f"({ta.teammate_position}): "
                f"{ta.games_without} games without \u2192 avg {ta.avg_without:.1f} "
                f"(vs {ta.avg_with:.1f} with) [{color}]{ta.delta:+.1f}[/{color}]"
            )
        conf_c = "green" if tc.confidence == "HIGH" else "yellow" if tc.confidence == "MEDIUM" else "red"
        tc_lines.append(
            f"  Adj: \u00d7{tc.combined_adj:.3f} | "
            f"Confidence: [{conf_c}]{tc.confidence}[/{conf_c}]"
        )
        for f in tc.flags:
            tc_lines.append(f"  [yellow]\u26a0 {f}[/yellow]")
        pr(Panel("\n".join(tc_lines),
                 title="TEAMMATE ABSENCE IMPACT",
                 border_style="bright_yellow", padding=(0, 2)))

    # --- V12: Opponent Roster Context ---
    oc = getattr(rpt, "opponent_context", None)
    if oc and oc.key_absences > 0:
        impact_c = ("green" if oc.defensive_impact == "WEAKENED"
                    else "red" if oc.defensive_impact == "STRENGTHENED"
                    else "white")
        oc_lines = [
            f"  Missing: {', '.join(oc.absent_opponents[:5])}",
            f"  Defense impact: [{impact_c}]{oc.defensive_impact}[/{impact_c}]",
        ]
        if oc.adj != 1.0:
            oc_lines.append(f"  Adj: \u00d7{oc.adj:.3f}")
        pr(Panel("\n".join(oc_lines),
                 title="OPPONENT ROSTER CONTEXT",
                 border_style="bright_green", padding=(0, 2)))

    # --- Player Tracking Intel ---
    tracking = []

    # Shot profile
    sp = getattr(rpt, "shot_profile", None)
    if sp:
        shot_lines = []
        if sp.catch_shoot_fga > 0 or sp.pullup_fga > 0:
            total = sp.catch_shoot_fga + sp.pullup_fga
            if total > 0:
                shot_lines.append(
                    f"Catch-Shoot: {sp.catch_shoot_fga:.1f} FGA ({sp.catch_shoot_fg_pct:.0%} FG) | "
                    f"Pull-Up: {sp.pullup_fga:.1f} FGA ({sp.pullup_fg_pct:.0%} FG)"
                )
        if sp.open_fg_pct > 0 and sp.tight_fg_pct > 0:
            shot_lines.append(
                f"Open (6ft+): {sp.open_fg_pct:.0%} | Tight (0-4ft): {sp.tight_fg_pct:.0%}"
            )
        if sp.zero_dribble_fg_pct > 0 and sp.many_dribble_fg_pct > 0:
            shot_lines.append(
                f"0 Dribble: {sp.zero_dribble_fg_pct:.0%} | 7+ Dribbles: {sp.many_dribble_fg_pct:.0%}"
            )
        if shot_lines:
            tracking.append(("[cyan]Shot Profile[/cyan]", "\n".join(shot_lines)))

    # Rebound profile
    rbp = getattr(rpt, "rebound_profile", None)
    if rbp and (rbp.contested_reb_pct > 0 or rbp.reb_chance_pct > 0):
        reb_lines = []
        if rbp.contested_reb_pct > 0:
            reb_lines.append(
                f"Contested: {rbp.contested_reb_pct:.0%} | Uncontested: {rbp.uncontested_reb_pct:.0%}"
            )
        if rbp.contested_oreb > 0 or rbp.contested_dreb > 0:
            reb_lines.append(
                f"Contested OREB: {rbp.contested_oreb:.1f} | Contested DREB: {rbp.contested_dreb:.1f}"
            )
        if rbp.reb_chance_pct > 0:
            reb_lines.append(f"Rebound Chance %: {rbp.reb_chance_pct:.1%}")
        if reb_lines:
            tracking.append(("[cyan]Rebound Tracking[/cyan]", "\n".join(reb_lines)))

    # On/Off court impact
    oo = getattr(rpt, "on_off", None)
    if oo and (oo.on_court_off_rating > 0 or oo.on_court_net_rating != 0):
        net_swing = oo.on_court_net_rating - oo.off_court_net_rating
        nc = "green" if net_swing > 0 else "red"
        oo_lines = [
            f"On-Court: OFF {oo.on_court_off_rating:.1f} / DEF {oo.on_court_def_rating:.1f} / "
            f"NET [{nc}]{oo.on_court_net_rating:+.1f}[/{nc}] / PACE {oo.on_court_pace:.1f}",
            f"Off-Court: OFF {oo.off_court_off_rating:.1f} / DEF {oo.off_court_def_rating:.1f} / "
            f"NET {oo.off_court_net_rating:+.1f} / PACE {oo.off_court_pace:.1f}",
            f"Impact: [{nc}]{net_swing:+.1f} net swing[/{nc}]",
        ]
        tracking.append(("[cyan]On/Off Court[/cyan]", "\n".join(oo_lines)))

    # Hustle stats
    hu = getattr(rpt, "hustle", None)
    if hu and (hu.deflections > 0 or hu.contested_shots > 0):
        hu_parts = []
        if hu.contested_shots > 0:
            hu_parts.append(f"Contested: {hu.contested_shots:.1f}")
        if hu.deflections > 0:
            hu_parts.append(f"Deflections: {hu.deflections:.1f}")
        if hu.loose_balls_recovered > 0:
            hu_parts.append(f"Loose Balls: {hu.loose_balls_recovered:.1f}")
        if hu.charges_drawn > 0:
            hu_parts.append(f"Charges: {hu.charges_drawn:.1f}")
        if hu.screen_assists > 0:
            hu_parts.append(f"Screen Ast: {hu.screen_assists:.1f}")
        if hu.box_outs > 0:
            hu_parts.append(f"Box Outs: {hu.box_outs:.1f}")
        tracking.append(("[cyan]Hustle Stats[/cyan]", " | ".join(hu_parts)))

    # Rotation intel
    rot_stints = rpt.factors.get("rotation_stints")
    fourth_q = rpt.factors.get("fourth_q_min")
    crunch = rpt.factors.get("crunch_time_min")
    if rot_stints or fourth_q:
        rot_parts = []
        if rot_stints:
            rot_parts.append(f"Avg Stints: {rot_stints:.1f}")
        if fourth_q:
            rot_parts.append(f"4th Q Min: {fourth_q:.1f}")
        if crunch:
            rot_parts.append(f"Crunch Time: {crunch:.1f} min")
        tracking.append(("[cyan]Rotation[/cyan]", " | ".join(rot_parts)))

    if tracking:
        track_lines = []
        for title, body in tracking:
            track_lines.append(f"  {title}")
            for line in body.split("\n"):
                track_lines.append(f"    {line}")
        pr(Panel(
            "\n".join(track_lines),
            title="\U0001f4ca PLAYER TRACKING INTEL",
            border_style="bright_blue", padding=(0, 2),
        ))

    sc = "green" if rpt.suggested_side == "OVER" else "red"
    grc = "green" if rpt.grade.startswith("A") else "yellow" if rpt.grade.startswith("B") else "red"
    cc = "green" if rpt.confidence == "HIGH" else "yellow" if rpt.confidence == "MEDIUM" else "red"
    p_model = rpt.edge_prob
    p_star = rpt.conservative_prob if getattr(rpt, "conservative_prob", 0.0) > 0 else p_model
    tier = getattr(rpt, "tier", "") or "\u2014"

    rec_lines = [
        f"[bold {sc}]{rpt.suggested_side} {rpt.suggested_line}[/bold {sc}]",
        "",
        f"[bold]Model Prob:[/bold] {p_model * 100:.1f}%",
        f"[bold]Conservative Prob (p*):[/bold] {p_star * 100:.1f}%",
        f"[bold]Tier:[/bold] {tier}",
        f"[bold]Fair Odds (p*):[/bold] {prob_to_american(p_star)} [dim]({(1 / p_star):.2f}x)[/dim]" if p_star > 0 else "[bold]Fair Odds (p*):[/bold] \u2014",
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
        title="\u2605 RECOMMENDATION \u2605", border_style="green", padding=(1, 2),
    ))

    if rpt.all_hit_rates:
        t = Table(box=box.SIMPLE_HEAVY, header_style="bold cyan", title="\u00a78 HIT RATES (L15)")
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
            "\n".join(f"  [green]\u2713[/green] {s}" for s in rpt.strengths),
            title="[green]STRENGTHS[/green]", border_style="green", padding=(0, 2),
        ))
    if rpt.warnings:
        pr(Panel(
            "\n".join(f"  [yellow]\u26a0[/yellow] {w}" for w in rpt.warnings),
            title="[yellow]FLAGS & WARNINGS[/yellow]", border_style="yellow", padding=(0, 2),
        ))
    if rpt.how_this_loses:
        pr(Panel(
            "\n".join(f"  [red]\u2717[/red] {h}" for h in rpt.how_this_loses),
            title="[red]\u00a711 HOW THIS LOSES[/red]", border_style="red", padding=(0, 2),
        ))


def _display_plain(rpt: ChecklistReport, risk: str):
    mg = rpt.minutes_gate
    ctx = f"{'vs' if rpt.is_home else '@'} {rpt.opponent_abbr}"
    print(f"\n{'='*72}")
    print(f" {rpt.player_name} \u2014 {rpt.prop_name}")
    print(f" {rpt.team_abbr} {ctx}   MIN GATE: {mg.grade} ({mg.tier})")
    print(f"{'='*72}")
    print(f" \u00a71 MIN: MPG={mg.season_mpg:.1f} Floor={mg.l10_min_floor:.0f} "
          f"\u03c3={mg.minutes_stdev:.1f} B2B={'Y' if mg.is_b2b else 'N'}")
    if rpt.injury_context.flags:
        for f in rpt.injury_context.flags:
            print(f"  \u26a0 {f}")
    print(f" \u00a72 PROJ: {rpt.projection:.1f} | Med={rpt.median_l15:.1f} "
          f"\u03c3={rpt.stdev:.2f} skew={rpt.skewness:+.2f} Cons={rpt.consistency_score:.0f}")
    print(f"    L5={rpt.l5_avg:.1f} L10={rpt.l10_avg:.1f} L15={rpt.l15_avg:.1f} "
          f"Szn={rpt.season_avg:.1f}")
    print(f"    Floor: {rpt.floor_games} Trend: {rpt.trend_direction}")
    vs = ", ".join(str(int(v)) if v == int(v) else f"{v:.1f}" for v in rpt.values)
    p_star = rpt.conservative_prob if getattr(rpt, 'conservative_prob', 0.0) > 0 else rpt.edge_prob
    tier = getattr(rpt, 'tier', '') or '\u2014'
    print(f"    Log: {vs}")
    print(f"\n \u2605 {rpt.suggested_side} {rpt.suggested_line} | "
          f"Model {rpt.edge_prob * 100:.1f}% | p* {p_star * 100:.1f}% | "
          f"Tier {tier} | Hit {rpt.hit_rate_on_line:.0f}% | "
          f"{rpt.grade} {rpt.confidence}")
    for s in rpt.strengths:
        print(f"  \u2713 {s}")
    for w in rpt.warnings:
        print(f"  \u26a0 {w}")
    for h in rpt.how_this_loses:
        print(f"  \u2717 {h}")

    # Plain text V12 data intelligence
    gq = getattr(rpt, "game_quality", None)
    if gq and (gq.blowout_games > 0 or gq.overtime_games > 0 or gq.close_game_count >= 3):
        print(f"\n {'─'*50}\n  GAME LOG QUALITY")
        if gq.blowout_games > 0:
            print(f"  Blowouts: {gq.blowout_games}/{gq.total_games} "
                  f"(avg {gq.blowout_avg:.1f} vs {gq.normal_game_avg:.1f} normal)")
        if gq.overtime_games > 0:
            print(f"  OT games: {gq.overtime_games}/{gq.total_games} "
                  f"(avg {gq.overtime_avg:.1f})")
        if gq.close_game_count >= 3:
            print(f"  Close games: {gq.close_game_count} (avg {gq.close_game_avg:.1f})")

    vs_opp = getattr(rpt, "vs_opponent", None)
    if vs_opp and vs_opp.games_played >= 2:
        print(f"\n {'─'*50}\n  VS {vs_opp.opp_abbr} HISTORY")
        print(f"  {vs_opp.games_played} games | avg {vs_opp.avg:.1f} | "
              f"med {vs_opp.median:.1f} | ratio {(vs_opp.vs_overall_ratio-1)*100:+.1f}%")
        if vs_opp.game_values:
            print(f"  Games: {', '.join(f'{v:.0f}' for v in vs_opp.game_values[:8])}")

    tc = getattr(rpt, "teammate_context", None)
    if tc and tc.absent_today:
        print(f"\n {'─'*50}\n  TEAMMATE ABSENCE")
        for ta in tc.absent_today:
            print(f"  {ta.teammate_name} OUT: {ta.games_without}g without -> "
                  f"avg {ta.avg_without:.1f} (vs {ta.avg_with:.1f} with) {ta.delta:+.1f}")

    oc = getattr(rpt, "opponent_context", None)
    if oc and oc.key_absences > 0:
        print(f"\n {'─'*50}\n  OPPONENT CONTEXT")
        print(f"  Missing: {', '.join(oc.absent_opponents[:5])} | "
              f"Defense: {oc.defensive_impact}")

    # Plain text tracking data
    has_tracking = False
    sp = getattr(rpt, "shot_profile", None)
    if sp and (sp.catch_shoot_fga > 0 or sp.pullup_fga > 0):
        if not has_tracking:
            print(f"\n {'─'*50}\n  TRACKING DATA")
            has_tracking = True
        total = sp.catch_shoot_fga + sp.pullup_fga
        if total > 0:
            print(f"  Shots: C&S {sp.catch_shoot_fga:.1f}fga ({sp.catch_shoot_fg_pct:.0%}) | "
                  f"PullUp {sp.pullup_fga:.1f}fga ({sp.pullup_fg_pct:.0%})")
    oo = getattr(rpt, "on_off", None)
    if oo and oo.on_court_off_rating > 0:
        if not has_tracking:
            print(f"\n {'─'*50}\n  TRACKING DATA")
            has_tracking = True
        net_swing = oo.on_court_net_rating - oo.off_court_net_rating
        print(f"  On/Off: ON net {oo.on_court_net_rating:+.1f} / OFF net {oo.off_court_net_rating:+.1f} "
              f"(swing {net_swing:+.1f})")
    hu = getattr(rpt, "hustle", None)
    if hu and (hu.deflections > 0 or hu.contested_shots > 0):
        if not has_tracking:
            print(f"\n {'─'*50}\n  TRACKING DATA")
            has_tracking = True
        print(f"  Hustle: Contested={hu.contested_shots:.1f} Defl={hu.deflections:.1f} "
              f"Loose={hu.loose_balls_recovered:.1f} BoxOut={hu.box_outs:.1f}")


def display_card(card: ParlayCard):
    if not card.legs:
        from nba_parlay.console import warn
        warn("Card empty.")
        return

    cp = card.combined_prob(use_conservative=True)
    fair_dec = card.fair_decimal(use_conservative=True)
    fair_am = card.fair_american(use_conservative=True)
    ev = card.expected_value(use_conservative=True)
    edge = card.edge_vs_offered(use_conservative=True)

    if _use_rich():
        t = Table(title="\u2605 PARLAY CARD \u2605", box=box.DOUBLE_EDGE, header_style="bold magenta")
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
            tier = getattr(r, "tier", "") or "\u2014"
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
            f"[bold]\u00a710 Stake:[/bold] {card.unit_sizing()}",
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
            summary.append("[red]\u00a79: 2-4 legs max. Each extra multiplies risk.[/red]")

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
            tier = getattr(r, "tier", "") or "\u2014"
            print(f" {i}. {r.player_name} | {r.prop_name} | "
                  f"{r.suggested_side} {r.suggested_line} | "
                  f"p* {p_star * 100:.1f}% | {tier} | {r.grade} | {r.minutes_gate.grade}")

        print(f"\n Combined (p*): {cp * 100:.1f}% | Fair {fair_dec:.2f}x | {fair_am} | Stake: {card.unit_sizing()}")
        if card.offered_odds_decimal:
            print(f" Offered: {card.offered_odds_decimal:.2f}x | EV: {ev:+.3f}" if ev is not None else "")
        for cw in card.concentration_warnings():
            print(f"  {cw}")
        print(f"  API calls: {api_counter.summary()}")


# ── V12: BATCH SUMMARY TABLE ────────────────────────────────────────

def _wilson_color(w: float) -> str:
    """Color-code Wilson score for Rich display."""
    if w >= 0.65:
        return "green"
    if w >= 0.50:
        return "yellow"
    return "red"


def _cv_color(cv: float) -> str:
    """Color-code CV for Rich display."""
    if cv <= 0.35:
        return "green"
    if cv <= 0.55:
        return "yellow"
    return "red"


def display_batch_summary(results, game_label=""):
    """Display a clean summary table for batch analysis results.

    Args:
        results: list of (ChecklistReport, PlayerInfo) tuples
        game_label: e.g. "PHX@LAL | BOS@MIA"
    """
    from nba_parlay.console import warn
    if not results:
        warn("No results to display.")
        return

    title = f"\u2605 BATCH ANALYSIS{' \u2014 ' + game_label if game_label else ''} \u2605"

    # Separate clean picks from flagged ones
    clean = [(i, rpt, info) for i, (rpt, info) in enumerate(results, 1)
             if not getattr(rpt, "safety_flags", [])]
    flagged = [(i, rpt, info) for i, (rpt, info) in enumerate(results, 1)
               if getattr(rpt, "safety_flags", [])]

    if _use_rich():
        t = Table(title=title, box=box.DOUBLE_EDGE, header_style="bold magenta")
        t.add_column("#", justify="right", style="bold")
        t.add_column("Player")
        t.add_column("Prop", style="cyan")
        t.add_column("Pick", style="bold")
        t.add_column("Proj", justify="right")
        t.add_column("Wilson", justify="right")
        t.add_column("CV", justify="right")
        t.add_column("Floor", justify="right")
        t.add_column("Hit%", justify="right")
        t.add_column("Grade", justify="center")

        for i, (rpt, info) in enumerate(results, 1):
            sc = "green" if rpt.suggested_side == "OVER" else "red"
            grc = ("green" if rpt.grade.startswith("A") else
                   "yellow" if rpt.grade.startswith("B") else "red")
            wc = _wilson_color(getattr(rpt, "wilson_score", 0))
            cc = _cv_color(getattr(rpt, "cv", 0))
            ws = getattr(rpt, "wilson_score", 0)
            cv = getattr(rpt, "cv", 0)
            fl = getattr(rpt, "floor2", 0)
            has_flags = bool(getattr(rpt, "safety_flags", []))
            row_style = "dim" if has_flags else ""

            # Floor color: green if clears line, red if not
            fc = "green" if fl > rpt.suggested_line else "red"

            t.add_row(
                str(i),
                rpt.player_name,
                rpt.prop_name,
                f"[{sc}]{rpt.suggested_side} {rpt.suggested_line}[/{sc}]",
                f"{rpt.projection:.1f}",
                f"[{wc}]{ws:.0%}[/{wc}]",
                f"[{cc}]{cv:.2f}[/{cc}]",
                f"[{fc}]{fl:.1f}[/{fc}]",
                f"{rpt.hit_rate_on_line:.0f}%",
                f"[{grc}]{rpt.grade}[/{grc}]",
                style=row_style,
            )
        pr(t)

        # Summary stats
        pr(f"  [dim]{len(results)} legs | "
           f"{len(clean)} clean | {len(flagged)} flagged[/dim]")

        # Show safety flags for flagged picks
        if flagged:
            pr("")
            pr("[bold yellow]Safety Flags:[/bold yellow]")
            for i, rpt, info in flagged:
                flags_str = ", ".join(rpt.safety_flags)
                pr(f"  [dim]#{i} {rpt.player_name} {rpt.prop_name}:[/dim] [yellow]{flags_str}[/yellow]")

    else:
        print(f"\n{title}")
        print("=" * 100)
        hdr = (f" {'#':>3s}  {'Player':20s} | {'Prop':8s} | {'Pick':12s} | "
               f"{'Proj':>5s} | {'Wil%':>5s} | {'CV':>5s} | {'Flr':>5s} | {'Hit%':>4s} | Grd")
        print(hdr)
        print("-" * 100)
        for i, (rpt, info) in enumerate(results, 1):
            ws = getattr(rpt, "wilson_score", 0)
            cv = getattr(rpt, "cv", 0)
            fl = getattr(rpt, "floor2", 0)
            pick = f"{rpt.suggested_side:5s} {rpt.suggested_line:>5}"
            flag = " *" if getattr(rpt, "safety_flags", []) else ""
            print(f" {i:3d}  {rpt.player_name:20s} | {rpt.prop_name:8s} | "
                  f"{pick:12s} | {rpt.projection:>5.1f} | {ws:>4.0%} | {cv:>5.2f} | "
                  f"{fl:>5.1f} | {rpt.hit_rate_on_line:>3.0f}% | {rpt.grade:3s}{flag}")
        print("=" * 100)
        if flagged:
            print("\n  * Safety flags:")
            for i, rpt, info in flagged:
                print(f"    #{i} {rpt.player_name} {rpt.prop_name}: "
                      f"{', '.join(rpt.safety_flags)}")
