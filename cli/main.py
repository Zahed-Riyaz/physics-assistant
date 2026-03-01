#!/usr/bin/env python3
"""
Physics RAG Agent — Interactive CLI
Built with Rich for a beautiful terminal experience.

Commands:
  /ingest <path>            — ingest a local PDF
  /ingest arxiv:<id>        — download + ingest arXiv paper
  /mode <mode>              — switch mode (intuitive|formal|research|problem)
  /search <query>           — live arXiv search (no ingestion)
  /status                   — show index and Ollama status
  /help                     — show this help
  /quit or /exit            — exit
"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is in path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich import print as rprint
from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

from core.agent.modes import Mode
from core.agent.pipeline import ingest_arxiv, ingest_pdf, stream_query
from core.llm.ollama_client import check_ollama, list_models
from core.retrieval.vector_store import get_store
from core.tools.arxiv_tool import search_and_format

console = Console()

BANNER = r"""
[bold cyan]
 ____  _                _            ____      _    ____
|  _ \| |__  _   _ ___ (_) ___ ___  |  _ \    / \  / ___|
| |_) | '_ \| | | / __|| |/ __/ __| | |_) |  / _ \| |  _
|  __/| | | | |_| \__ \| | (__\__ \ |  _ <  / ___ \ |_| |
|_|   |_| |_|\__, |___/|_|\___|___/ |_| \_\/_/   \_\____|
              |___/
[/bold cyan]
[dim]Physics Research Assistant | RAG + Ollama + FAISS[/dim]
"""

MODE_COLORS = {
    Mode.INTUITIVE: "green",
    Mode.FORMAL: "blue",
    Mode.RESEARCH: "magenta",
    Mode.PROBLEM: "yellow",
}

MODE_DESCRIPTIONS = {
    Mode.INTUITIVE: "Physical intuition first, then formalism",
    Mode.FORMAL:    "Rigorous derivations with all steps",
    Mode.RESEARCH:  "Assumption extraction + cross-paper comparison",
    Mode.PROBLEM:   "Socratic guiding — asks questions instead of answering",
}


def print_banner():
    console.print(BANNER)


def status_table() -> Table:
    store = get_store()
    ollama_ok = check_ollama()
    models = list_models() if ollama_ok else []

    t = Table(show_header=False, box=None, padding=(0, 2))
    t.add_column("Key", style="bold")
    t.add_column("Value")

    t.add_row("Ollama", f"[green]Running[/green]" if ollama_ok else "[red]Not running[/red]")
    t.add_row("Models", ", ".join(models) if models else "[dim]none[/dim]")
    t.add_row("Index chunks", str(store.total))
    t.add_row("Sources", ", ".join(store.sources) if store.sources else "[dim]empty[/dim]")
    return t


def print_help():
    help_text = """
**Commands:**
- `/ingest <path>` — ingest a local PDF file
- `/ingest arxiv:<id>` — download + ingest an arXiv paper (e.g. `/ingest arxiv:2309.10305`)
- `/mode intuitive` — physical intuition first
- `/mode formal` — rigorous derivations
- `/mode research` — assumption extraction + comparisons
- `/mode problem` — Socratic questioning mode
- `/search <query>` — live arXiv paper search
- `/status` — show Ollama + index status
- `/help` — show this help
- `/quit` or `/exit` — exit

**Just type a question to ask the agent.**
"""
    console.print(Panel(Markdown(help_text), title="Help", border_style="dim"))


def handle_ingest(arg: str, mode: Mode) -> None:
    arg = arg.strip()
    if arg.startswith("arxiv:"):
        arxiv_id = arg[6:].strip()
        console.print(f"[cyan]Downloading arXiv:{arxiv_id}...[/cyan]")
        try:
            with console.status(f"Ingesting arXiv:{arxiv_id}..."):
                n = ingest_arxiv(arxiv_id)
            console.print(f"[green]✓ Indexed {n} chunks from arXiv:{arxiv_id}[/green]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")
    else:
        path = Path(arg)
        if not path.exists():
            console.print(f"[red]File not found: {arg}[/red]")
            return
        try:
            with console.status(f"Parsing {path.name}..."):
                n = ingest_pdf(path)
            console.print(f"[green]✓ Indexed {n} chunks from {path.name}[/green]")
        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


def handle_query(question: str, mode: Mode) -> None:
    mode_color = MODE_COLORS[mode]
    console.print(Rule(f"[{mode_color}]{mode.value.upper()} MODE[/{mode_color}]"))

    full_response = ""
    with Live(console=console, refresh_per_second=15) as live:
        for token in stream_query(question, mode=mode):
            full_response += token
            live.update(Markdown(full_response))

    console.print()  # newline after live output


def main():
    print_banner()
    console.print(Panel(status_table(), title="System Status", border_style="cyan"))
    console.print()
    console.print("[dim]Type /help for commands or just ask a physics question.[/dim]")
    console.print()

    current_mode = Mode.INTUITIVE

    while True:
        try:
            mode_color = MODE_COLORS[current_mode]
            user_input = Prompt.ask(
                f"[{mode_color}][{current_mode.value}][/{mode_color}] [bold]>[/bold]"
            ).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue

        # --- Commands ---
        if user_input.startswith("/"):
            parts = user_input[1:].split(maxsplit=1)
            cmd = parts[0].lower()
            arg = parts[1] if len(parts) > 1 else ""

            if cmd in ("quit", "exit", "q"):
                console.print("[dim]Goodbye.[/dim]")
                break

            elif cmd == "help":
                print_help()

            elif cmd == "status":
                console.print(Panel(status_table(), title="Status", border_style="cyan"))

            elif cmd == "mode":
                new_mode = Mode.from_str(arg)
                current_mode = new_mode
                color = MODE_COLORS[current_mode]
                desc = MODE_DESCRIPTIONS[current_mode]
                console.print(
                    f"[{color}]Mode → {current_mode.value}[/{color}] [dim]— {desc}[/dim]"
                )

            elif cmd == "ingest":
                if not arg:
                    console.print("[red]Usage: /ingest <path> or /ingest arxiv:<id>[/red]")
                else:
                    handle_ingest(arg, current_mode)

            elif cmd == "search":
                if not arg:
                    console.print("[red]Usage: /search <query>[/red]")
                else:
                    with console.status("Searching arXiv..."):
                        result = search_and_format(arg)
                    console.print(Panel(Markdown(result), title=f"arXiv: {arg}", border_style="magenta"))

            else:
                console.print(f"[red]Unknown command: /{cmd}[/red] — type /help")

        else:
            # Treat as a physics question
            handle_query(user_input, current_mode)


if __name__ == "__main__":
    main()
