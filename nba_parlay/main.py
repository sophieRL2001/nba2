"""Main entry point: argument parsing and REPL loop."""
from __future__ import annotations
import argparse
import traceback

from nba_parlay.config import SEASON
from nba_parlay.console import pr, ok, warn, ask, _use_rich, set_force_plain, Table, box
from nba_parlay.cache import api_counter, set_cache_ttl
from nba_parlay.utils import is_quit, today_display
from nba_parlay.engine import ParlayEngine
from nba_parlay.parlay import ParlayCard
from nba_parlay.data import fetch_todays_games
from nba_parlay.display import display_card
from nba_parlay.commands import (
    show_menu, show_props, handle_prop, handle_edge, handle_compare,
    handle_replace, handle_pool, handle_build, handle_payout, handle_ev,
    run_batch, handle_batch,
)


def main():
    from nba_parlay import __version__
    parser = argparse.ArgumentParser(
        description=f"NBA Parlay Leg Generator v{__version__} \u2014 Tracking Intel Edition"
    )
    parser.add_argument("--no-color", action="store_true",
                        help="Disable rich console formatting")
    parser.add_argument("--batch", type=str, default=None,
                        help="Path to batch file (one leg per line: 'Player STAT LINE')")
    parser.add_argument("--version", action="version", version=f"NBA Parlay v{__version__}")
    parser.add_argument("--cache-ttl", type=int, default=None,
                        help="Cache TTL in seconds (default: 21600 = 6h)")
    args = parser.parse_args()

    if args.no_color:
        set_force_plain(True)
    if args.cache_ttl is not None:
        set_cache_ttl(args.cache_ttl)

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
                pr("\nGood luck! \U0001f3b0" if _use_rich() else "\nGood luck!")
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
                        t = Table(title=f"Today \u2014 {today_display()}", box=box.SIMPLE_HEAVY)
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
            if cl == "batch":
                handle_batch(engine, card, tg)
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
                        from nba_parlay.console import err
                        err("Invalid #")
                else:
                    from nba_parlay.console import err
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
            from nba_parlay.console import err
            err(str(e))
            traceback.print_exc()


if __name__ == "__main__":
    raise SystemExit(main())
