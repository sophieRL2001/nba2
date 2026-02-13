"""Rich / plain-text console UI wrappers."""
from __future__ import annotations
import logging
import re

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
log = logging.getLogger("nba_parlay")

_FORCE_PLAIN = False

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
    # Provide stubs so other modules can import these names without guards
    Console = Table = Panel = Text = Align = None
    RichPrompt = None
    box = None


def set_force_plain(v: bool):
    global _FORCE_PLAIN
    _FORCE_PLAIN = v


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
        text = " ".join(str(x) for x in a)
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


def ok(msg): pr(f"[green]\u2713[/green] {msg}" if _use_rich() else f"\u2713 {msg}")

def warn(msg):
    pr(f"[yellow]\u26a0[/yellow] {msg}" if _use_rich() else f"[WARN] {msg}")
    log.warning(msg)

def err(msg):
    pr(f"[red]\u2717[/red] {msg}" if _use_rich() else f"[ERROR] {msg}")
    log.error(msg)
