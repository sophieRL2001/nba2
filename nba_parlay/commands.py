"""CLI command handlers, menus, and interactive helpers."""
from __future__ import annotations
from typing import List, Optional

from nba_parlay.config import PROPS, RISK_PROFILES, SEASON, BATCH_THRESHOLDS
from nba_parlay.console import (
    pr, ok, warn, err, rule, ask, _use_rich, _get_console,
    RichPrompt, Table, Panel, box, Align,
)
from nba_parlay.utils import (
    is_quit, today_display, parse_odds_input, implied_prob_from_decimal,
)
from nba_parlay.models import PlayerInfo, GameInfo, ChecklistReport, ParlayLeg, PlayerCandidate
from nba_parlay.data import (
    select_player, fetch_player_info, fetch_game_log, fetch_general_splits,
    fetch_todays_games, fetch_team_roster,
)
from nba_parlay.engine import ParlayEngine
from nba_parlay.parlay import (
    ParlayCard, apply_book_odds_to_report, _leg_quality_score, build_best_combo,
)
from nba_parlay.display import display_report, display_card, display_batch_summary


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
        t.add_row("batch", "Batch analyze multiple players \u00d7 props from today's games")
        t.add_row("edge [name] [STAT] [LINE]", "Evaluate a specific book line")
        t.add_row("compare [n1] [n2] [STAT]", "Compare two players side-by-side")
        t.add_row("card", "View parlay card")
        t.add_row("pool", "View analysis pool (all legs you've run today)")
        t.add_row("build [N]", "Auto-build best N-leg card from pool (diversified, low corr)")
        t.add_row("payout [odds]", "Set offered parlay payout (e.g. 10x, +650, 7.5)")
        t.add_row("ev", "Show EV/edge for current card (requires payout)")
        t.add_row("save [file]", "Export card to JSON")
        t.add_row("clear", "Clear card")
        t.add_row("remove [#]", "Remove leg")
        t.add_row("replace [#]", "Replace a leg")
        t.add_row("today", "Today's games")
        t.add_row("props", "List prop types")
        t.add_row("status", "API call count")
        t.add_row("help", "This menu")
        t.add_row("q", "Quit")
        pr(Panel(
            Align.left(t),
            title="[bold]NBA Parlay Leg Generator v10.0 \u2014 Leg Logic Edition[/bold]",
            subtitle=f"Season: {SEASON} \u2022 {today_display()}",
            border_style="magenta", padding=(1, 2),
        ))
        pr("[dim]Implements: \u00a71 Minutes Gate, \u00a72 Baseline, \u00a73 Injury, \u00a74 Matchup, "
           "\u00a75 Pace, \u00a76 Scheduling,\n\u00a77 Prop-Specific, \u00a78 Line Value, "
           "\u00a79 Parlay Rules, \u00a710 Bankroll, \u00a711 Gut-Check[/dim]")
    else:
        print(f"\n{'='*72}\n NBA PARLAY LEG GENERATOR v10.0 \u2014 Leg Logic Edition\n{'='*72}")
        print(f" Season: {SEASON} | {today_display()}")
        cmds = [
            ("prop", "Build leg"),
            ("batch", "Batch analyze players \u00d7 props"),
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
            print(f"  {c:26s} \u2014 {d}")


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
            print(f"  {k:8s} \u2014 {p['name']} ({'volatile' if p.get('volatile') else 'stable'}, "
                  f"decay={p.get('decay', 0.08)})")


def select_risk() -> str:
    if _use_rich():
        pr("\n[bold]Risk Level:[/bold]")
        t = Table(box=box.SIMPLE, show_header=False)
        t.add_column("", style="bold cyan")
        t.add_column("")
        for k, v in [
            ("1", "\U0001f7e2 Safest"),
            ("2", "\U0001f7e2 Safe"),
            ("3", "\U0001f7e1 Moderate"),
            ("4", "\U0001f7e0 Risky"),
            ("5", "\U0001f534 Very Risky"),
        ]:
            t.add_row(k, v)
        pr(t)
        sel = (RichPrompt.ask("[bold cyan]Choice[/bold cyan] (1-5, default=3)",
                              default="3") or "3").strip()
    else:
        print("  1) Safest  2) Safe  3) Moderate  4) Risky  5) Very Risky")
        sel = input("  (1-5, default=3): ").strip() or "3"
    return {
        "1": "safest", "2": "safe", "3": "moderate",
        "4": "risky", "5": "very_risky",
    }.get(sel, "moderate")


def get_opp(info: PlayerInfo, games: List[GameInfo]):
    for g in games:
        if info.team_id == g.home_team_id:
            return g.away_team_id, g.away_team_abbr, True, g.game_id
        if info.team_id == g.away_team_id:
            return g.home_team_id, g.home_team_abbr, False, g.game_id
    return 0, "AVG", True, ""


def _run_analysis(player, stat, engine, tg, risk, book_line=None,
                   over_only=False):
    pr(f"\n  Fetching {player.full_name}...")
    info = fetch_player_info(player.id)
    gl, szn = fetch_game_log(player.id)
    if gl.empty:
        err("No game data")
        return None, None
    ok(f"{len(gl)} games ({szn})")
    splits = fetch_general_splits(player.id, szn)
    oid, oab, hm, gid = get_opp(info, tg)
    if oid == 0:
        warn("No game today \u2014 using league averages")
    pr("  Running checklist analysis...")
    rpt = engine.full_analysis(
        player.id, player.full_name, info.team_abbr or "???",
        oid, oab, hm, gl, stat, info, splits, book_line, risk,
        game_id=gid, over_only=over_only,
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
            warn("Invalid \u2014 auto-finding")

    rpt, info = _run_analysis(player, stat, engine, tg, risk, bl)
    if not rpt:
        err("Could not project")
        return
    display_report(rpt, risk)
    if not rpt.minutes_gate.passed:
        warn("\u00a71 MINUTES GATE FAILED \u2014 high risk")
        c = ask("Add anyway? (y/n)") if _use_rich() else input("  Add anyway? (y/n): ").strip()
        if (c or "n").lower() not in ("y", "yes"):
            return
    if rpt.suggested_line > 0:
        if len(card.legs) >= 4:
            warn("\u00a79: 4+ legs \u2014 each extra multiplies risk")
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


def handle_compare(args, engine, tg):
    parts = args.strip().split() if args.strip() else []
    if len(parts) >= 3 and parts[-1].upper() in PROPS:
        stat = parts[-1].upper()
        remaining = " ".join(parts[:-1])
    else:
        remaining = " ".join(parts) if parts else ""
        stat = None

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
    rule(f"COMPARE: {rpt1.player_name} vs {rpt2.player_name} \u2014 {PROPS[stat]['name']}")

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


def handle_pool(engine: ParlayEngine):
    pool = engine.pool_reports()
    if not pool:
        warn("Pool is empty \u2014 run a few 'prop'/'edge' analyses first.")
        return

    pool = sorted(pool, key=_leg_quality_score, reverse=True)[:30]

    if _use_rich():
        t = Table(title="\u2605 ANALYSIS POOL (Top 30) \u2605", box=box.SIMPLE_HEAVY, header_style="bold cyan")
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
            tier = getattr(r, "tier", "") or "\u2014"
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
                  f"{getattr(r,'tier','\u2014'):7s} | {r.grade:2s} | flags={len(r.warnings)}")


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
    combo = build_best_combo(engine, n, offered)
    if not combo:
        warn("Could not build a card \u2014 pool too small or constraints too tight.")
        return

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


def run_batch(batch_file: str, engine, tg):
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
            ok(f"Added: {player.full_name} {stat} \u2192 "
               f"{rpt.suggested_side} {rpt.suggested_line} ({rpt.grade})")
        else:
            warn(f"Could not project: {player.full_name} {stat}")

    if card.legs:
        display_card(card)
        fp = card.save_json()
        ok(f"Batch card saved to {fp}")
    return card


# ── V12: INTERACTIVE BATCH MODE ──────────────────────────────────────

BATCH_PROP_ORDER = [
    "PTS", "AST", "REB", "3PM", "STL", "BLK",
    "PRA", "PA", "PR", "AR",
    "TOV", "STOCKS", "FGM", "FGA", "FTM", "FTA", "3PA", "MIN",
]

QUICK_PICKS = {
    "S": (["PTS", "AST", "REB"], "Standard (PTS+AST+REB)"),
    "C": (["PTS", "AST", "REB", "3PM"], "Core+ (PTS+AST+REB+3PM)"),
    "F": (["PRA", "PA", "PR", "AR"], "Fantasy Combos"),
}


def _batch_select_games(tg: List[GameInfo]) -> List[GameInfo]:
    """Display today's games and prompt user to select one or more."""
    if _use_rich():
        t = Table(title="Today's Games", box=box.SIMPLE_HEAVY, header_style="bold cyan")
        t.add_column("#", justify="right", style="bold")
        t.add_column("Matchup")
        t.add_column("Time", style="dim")
        for i, g in enumerate(tg, 1):
            t.add_row(str(i), f"{g.away_team_abbr} @ {g.home_team_abbr}", g.game_time)
        pr(t)
    else:
        print("\nToday's Games:")
        for i, g in enumerate(tg, 1):
            print(f"  [{i}] {g.away_team_abbr} @ {g.home_team_abbr}  {g.game_time}")

    sel = ask("Select game(s) (e.g. 1 or 1,2 or all)")
    if is_quit(sel):
        return []
    if sel.lower().strip() == "all":
        return list(tg)

    selected = []
    for part in sel.replace(" ", "").split(","):
        part = part.strip()
        if part.isdigit():
            idx = int(part) - 1
            if 0 <= idx < len(tg):
                selected.append(tg[idx])
            else:
                warn(f"Invalid game #{part}")
    return selected


def _batch_fetch_rosters(games: List[GameInfo]) -> List[dict]:
    """Fetch rosters for selected games, return flat list augmented with team info."""
    all_entries = []
    for g in games:
        for team_id, team_abbr in [(g.away_team_id, g.away_team_abbr),
                                    (g.home_team_id, g.home_team_abbr)]:
            roster = fetch_team_roster(team_id)
            if not roster:
                warn(f"Could not load roster for {team_abbr}")
                continue
            for entry in roster:
                all_entries.append({
                    **entry,
                    "team_id": team_id,
                    "team_abbr": team_abbr,
                    "game_label": f"{g.away_team_abbr} @ {g.home_team_abbr}",
                })
    return all_entries


def _batch_select_players(roster_entries: List[dict], games: List[GameInfo]) -> List[dict]:
    """Display rosters grouped by game/team and prompt user to select players."""
    if not roster_entries:
        err("No roster data available.")
        return []

    # Group by game label → team_abbr
    from collections import OrderedDict
    grouped: OrderedDict = OrderedDict()
    for e in roster_entries:
        key = (e["game_label"], e["team_abbr"])
        grouped.setdefault(key, []).append(e)

    # Display with sequential numbering
    numbered = []  # flat list matching 1-indexed display
    idx = 1

    if _use_rich():
        for (game_label, team_abbr), players in grouped.items():
            rule(f"{game_label} \u2014 {team_abbr}")
            # Display in rows of 3 for readability
            row_parts = []
            for p in players:
                pos = p.get("position", "") or ""
                tag = f"[bold cyan][{idx}][/bold cyan] {p['name']}"
                if pos:
                    tag += f" [dim]({pos})[/dim]"
                row_parts.append(tag)
                numbered.append(p)
                idx += 1
            # Print 3 per line
            for i in range(0, len(row_parts), 3):
                chunk = row_parts[i:i + 3]
                pr("  " + "   ".join(chunk))
    else:
        for (game_label, team_abbr), players in grouped.items():
            print(f"\n  {game_label} — {team_abbr}:")
            for p in players:
                pos = p.get("position", "") or ""
                suffix = f" ({pos})" if pos else ""
                print(f"    [{idx}] {p['name']}{suffix}")
                numbered.append(p)
                idx += 1

    pr("")
    sel = ask("Select players (e.g. 1,3,7 or all)")
    if is_quit(sel):
        return []
    if sel.lower().strip() == "all":
        if len(numbered) > 20:
            warn(f"Limiting to first 20 of {len(numbered)} players.")
            return numbered[:20]
        return numbered

    selected = []
    for part in sel.replace(" ", "").split(","):
        part = part.strip()
        if part.isdigit():
            pidx = int(part) - 1
            if 0 <= pidx < len(numbered):
                selected.append(numbered[pidx])
            else:
                warn(f"Invalid player #{part}")
    if len(selected) > 20:
        warn(f"Limiting to first 20 of {len(selected)} selections.")
        selected = selected[:20]
    return selected


def _batch_select_props() -> List[str]:
    """Display props with numbers and quick-picks, prompt user to select."""
    # Filter to props that actually exist in config
    available = [k for k in BATCH_PROP_ORDER if k in PROPS]

    if _use_rich():
        # Show numbered props in a compact grid
        parts = []
        for i, k in enumerate(available, 1):
            parts.append(f"[bold cyan][{i}][/bold cyan] {k}")
        # Display in rows of 6
        pr("\n[bold]Props:[/bold]")
        for i in range(0, len(parts), 6):
            pr("  " + "   ".join(parts[i:i + 6]))
        # Quick picks
        qp_line = " | ".join(
            f"[bold yellow]{letter}[/bold yellow] = {desc}"
            for letter, (_, desc) in QUICK_PICKS.items()
        )
        pr(f"  Quick: {qp_line}")
    else:
        print("\nProps:")
        for i, k in enumerate(available, 1):
            print(f"  [{i}] {k}", end="")
            if i % 6 == 0:
                print()
        print()
        for letter, (_, desc) in QUICK_PICKS.items():
            print(f"  {letter} = {desc}")

    sel = ask("Select props (e.g. 1,2,3 or S)")
    if is_quit(sel):
        return []

    sel = sel.strip()
    # Check for quick-pick letter
    if sel.upper() in QUICK_PICKS:
        return QUICK_PICKS[sel.upper()][0]

    # Parse comma-separated numbers
    selected = []
    for part in sel.replace(" ", "").split(","):
        part = part.strip()
        if part.upper() in QUICK_PICKS:
            selected.extend(QUICK_PICKS[part.upper()][0])
        elif part.isdigit():
            pidx = int(part) - 1
            if 0 <= pidx < len(available):
                pk = available[pidx]
                if pk not in selected:
                    selected.append(pk)
            else:
                warn(f"Invalid prop #{part}")
        elif part.upper() in PROPS:
            if part.upper() not in selected:
                selected.append(part.upper())
    return selected


def _batch_prefetch_player(pid: int, tg: List[GameInfo], retries: int = 2):
    """Fetch player info, game log, and splits ONCE. Retries on timeout."""
    import time as _time
    info, gl, szn, splits = None, None, None, None
    for attempt in range(1, retries + 2):
        try:
            if info is None:
                info = fetch_player_info(pid)
            if gl is None or (gl is not None and gl.empty):
                gl, szn = fetch_game_log(pid)
            if splits is None and szn:
                splits = fetch_general_splits(pid, szn)
            if info and gl is not None and not gl.empty:
                break  # success
        except Exception as e:
            if attempt <= retries:
                wait = 5 * attempt
                warn(f"Rate limited, waiting {wait}s... (attempt {attempt}/{retries})")
                _time.sleep(wait)
            else:
                warn(f"Failed after {retries} retries: {e}")
    return info, gl, szn or "", splits or {}


def _run_batch_analysis(pid, name, info, gl, szn, splits, stat, engine,
                        tg, risk):
    """Run analysis for one player×prop using PRE-FETCHED data (no extra API calls)."""
    oid, oab, hm, gid = get_opp(info, tg)
    rpt = engine.full_analysis(
        pid, name, info.team_abbr or "???",
        oid, oab, hm, gl, stat, info, splits, None, risk,
        game_id=gid, over_only=True,
    )
    if rpt:
        # Apply batch safety gates
        _apply_safety_flags(rpt, risk)
        try:
            engine.remember(rpt)
        except Exception:
            pass
    return rpt, info


def _apply_safety_flags(rpt: ChecklistReport, risk: str):
    """Apply Wilson / CV / floor safety gates from BATCH_THRESHOLDS."""
    thresh = BATCH_THRESHOLDS.get(risk, BATCH_THRESHOLDS["moderate"])
    rpt.safety_flags = []

    # Wilson gate
    if rpt.wilson_score < thresh["min_wilson"]:
        rpt.safety_flags.append(
            f"LOW_WILSON ({rpt.wilson_score:.0%} < {thresh['min_wilson']:.0%})"
        )

    # CV gate
    if rpt.cv > thresh["max_cv"]:
        rpt.safety_flags.append(
            f"HIGH_CV ({rpt.cv:.2f} > {thresh['max_cv']:.2f})"
        )

    # Floor gate
    if thresh["floor_must_clear"] and rpt.floor2 > 0 and rpt.suggested_line > 0:
        if rpt.floor2 <= rpt.suggested_line:
            rpt.safety_flags.append(
                f"FLOOR_FAIL (floor={rpt.floor2:.1f} <= line={rpt.suggested_line})"
            )

    # Hit rate gate
    if rpt.hit_rate_on_line < thresh["min_hit_pct"]:
        rpt.safety_flags.append(
            f"LOW_HIT ({rpt.hit_rate_on_line:.0f}% < {thresh['min_hit_pct']}%)"
        )


def handle_batch(engine: ParlayEngine, card: ParlayCard, tg: List[GameInfo]):
    """Interactive batch analysis: select games → players → props → run all combos."""
    import time as _time

    # 1. Ensure we have today's games
    if not tg:
        pr("  Refreshing schedule...")
        tg[:] = fetch_todays_games()
    if not tg:
        err("No games today \u2014 batch mode requires games on the schedule.")
        return

    # 2. Select games
    selected_games = _batch_select_games(tg)
    if not selected_games:
        return

    # 3. Fetch rosters
    pr("\n  Loading rosters...")
    roster_entries = _batch_fetch_rosters(selected_games)
    if not roster_entries:
        err("No roster data available.")
        return
    ok(f"Loaded {len(roster_entries)} players from {len(selected_games)} game(s)")

    # 4. Select players
    selected_players = _batch_select_players(roster_entries, selected_games)
    if not selected_players:
        return

    # 5. Select props
    selected_props = _batch_select_props()
    if not selected_props:
        return

    # 6. Select risk (once for all)
    risk = select_risk()

    # 7. Compute total and warn if large
    total = len(selected_players) * len(selected_props)
    est_time = len(selected_players) * 3 + total * 1  # ~3s per player fetch + ~1s per analysis
    if total > 10:
        warn(f"{total} analyses across {len(selected_players)} players "
             f"\u2014 estimated ~{est_time // 60}m {est_time % 60}s")
        c = ask("Continue? (y/n)")
        if (c or "y").lower() not in ("y", "yes"):
            return

    game_label = " | ".join(
        f"{g.away_team_abbr}@{g.home_team_abbr}" for g in selected_games
    )
    pr(f"\n  Analyzing {total} legs across {len(selected_players)} players ({game_label})...\n")

    # 8. Run all player × prop combinations
    #    Key optimization: fetch each player's data ONCE, then reuse across all props
    results = []  # list of (rpt, info) tuples
    done = 0
    for player_entry in selected_players:
        pid = player_entry["player_id"]
        pname = player_entry["name"]

        # Fetch data once per player (the expensive part)
        pr(f"  Fetching {pname}...")
        info, gl, szn, splits = _batch_prefetch_player(pid, tg)
        if info is None or gl is None or gl.empty:
            for prop_key in selected_props:
                done += 1
                warn(f"[{done}/{total}] Could not load data: {pname} {prop_key}")
            continue
        ok(f"  {len(gl)} games ({szn})")

        # Now run each prop using cached data (no extra API calls)
        for prop_key in selected_props:
            done += 1
            try:
                rpt, rinfo = _run_batch_analysis(
                    pid, pname, info, gl, szn, splits,
                    prop_key, engine, tg, risk,
                )
                if rpt:
                    results.append((rpt, rinfo))
                    ok(f"[{done}/{total}] {pname} {prop_key} \u2192 "
                       f"{rpt.suggested_side} {rpt.suggested_line} ({rpt.grade})")
                else:
                    warn(f"[{done}/{total}] Could not project: {pname} {prop_key}")
            except Exception as e:
                warn(f"[{done}/{total}] Error: {pname} {prop_key}: {e}")

        # Small delay between players to be nice to the API
        if done < total:
            _time.sleep(0.3)

    # 9. Display results
    if not results:
        err("No projections completed.")
        return

    pr("")
    display_batch_summary(results, game_label)

    # 10. Prompt to add to card
    pr("")
    choice = ask("Add to card? (y/n/select)")
    cl = (choice or "n").lower().strip()

    if cl in ("y", "yes"):
        for rpt, _ in results:
            card.add_leg(rpt, risk)
        ok(f"Added all {len(results)} legs to card ({len(card.legs)} total)")
    elif cl in ("select", "sel", "s"):
        nums = ask("Which legs? (e.g. 1,3,5)")
        added = 0
        for part in nums.replace(" ", "").split(","):
            part = part.strip()
            if part.isdigit():
                idx = int(part) - 1
                if 0 <= idx < len(results):
                    rpt, _ = results[idx]
                    card.add_leg(rpt, risk)
                    added += 1
        if added:
            ok(f"Added {added} leg(s) to card ({len(card.legs)} total)")
        else:
            warn("No valid selections.")
    else:
        ok(f"{len(results)} legs saved to pool (use 'pool' or 'build' to access)")

    if len(card.legs) >= 2:
        display_card(card)
