"""CLI command for merging a collector dump into a database."""

import asyncio

import typer
from odds_lambda.merge_collected import MergeReport, merge_collected
from odds_lambda.merge_collected_context import Added, Changed
from rich.console import Console
from rich.markup import escape
from sqlalchemy.engine import make_url

app = typer.Typer()
console = Console()


@app.callback()
def callback() -> None:
    """Merge data another host collected into a database."""


@app.command("collected")
def collected(
    source: str = typer.Option(
        ..., "--source", help="URL of the scratch database the dump is restored in; only read"
    ),
    target: str = typer.Option(..., "--target", help="URL of the database to add the data to"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Count what would change; keep nothing"),
) -> None:
    """
    Add a collector dump's data to a database, replacing nothing already there.

    Exits 1 when any event was refused or failed, or a stored result differs from the collected one.

    Example:
        odds merge collected --source postgresql+asyncpg://.../collected --target postgresql+asyncpg://.../odds --dry-run
    """
    try:
        console.print(f"Source: {make_url(source).render_as_string()}", markup=False)
        console.print(f"Target: {make_url(target).render_as_string()}", markup=False)
        report = asyncio.run(merge_collected(source, target, dry_run=dry_run))
    except Exception as e:
        console.print(f"[bold red]Merge stopped: {escape(str(e))}[/bold red]")
        raise typer.Exit(code=1) from e
    _print(report, dry_run)
    if report.has_problems:
        raise typer.Exit(code=1)


def _print(report: MergeReport, dry_run: bool) -> None:
    console.print("\n[bold]Dry run: would add[/bold]" if dry_run else "\n[bold]Added[/bold]")
    for added in Added:
        console.print(f"  {added}: {report.added[added]}")
    console.print("[bold]Would change[/bold]" if dry_run else "[bold]Changed[/bold]")
    for changed in Changed:
        console.print(f"  {changed}: {report.changed[changed]}")
    console.print(f"Events already stored: {report.events_matched}")
    for heading, lines in (
        ("Ids left out, the event holds another", report.refused_ids),
        ("Kick-offs moved", report.moved_kickoffs),
        ("Finished games whose kick-off differs, the stored one is kept", report.kept_kickoffs),
        ("Events refused", report.refused_events),
        ("Results that conflict, the stored event is kept", report.conflicting_results),
        ("Failed", report.failures),
    ):
        if lines:
            console.print(f"\n[bold yellow]{heading}: {len(lines)}[/bold yellow]")
            for line in lines:
                console.print(f"  {line}", markup=False)
