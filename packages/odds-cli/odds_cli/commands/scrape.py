"""CLI commands for scraping OddsPortal odds."""

from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer()
console = Console()


@app.command("collect")
def collect() -> None:
    """Collect OddsPortal until stopped. One host may run it only once: OddsPortal counts every
    request of the host against one limit, and the odds-oddsportal service already runs it."""
    from odds_lambda.oddsportal_collector import collect as run_collector

    asyncio.run(run_collector())


@app.command("coverage")
def coverage(
    days: int = typer.Option(7, "--days", "-n", min=1, help="UTC days to show, today included"),
) -> None:
    """Show, per day, the candidate decisions with inputs by source, the Odds API units spent on
    crowded kick-offs and how OddsPortal answered."""
    asyncio.run(_coverage(days))


async def _coverage(days: int) -> None:
    from datetime import UTC, datetime

    from odds_core.database import async_session_maker
    from odds_core.vocabulary import Source
    from odds_lambda.candidate_rules.snapshot import registry_snapshot
    from odds_lambda.oddsportal_collector import RATE_LIMITED, SERVED
    from odds_lambda.oddsportal_coverage import coverage_window, daily_coverage

    since, until = coverage_window(days, datetime.now(UTC))
    async with async_session_maker() as session:
        rows = await daily_coverage(session, registry_snapshot().candidates, since, until)

    table = Table(show_header=True)
    table.add_column("Day (UTC)")
    for column in (
        "Decisions with inputs",
        "Share",
        "OddsPortal alone",
        "Odds API alone",
        "Odds API units",
        "Requests served",
        RATE_LIMITED,
        "Other failures",
    ):
        table.add_column(column, justify="right")
    for row in rows:
        served, limited = row.responses[SERVED], row.responses[RATE_LIMITED]
        share = f"{row.decisions_served / row.decisions_due:.0%}" if row.decisions_due else "-"
        table.add_row(
            row.day.isoformat(),
            f"{row.decisions_served} of {row.decisions_due}",
            share,
            str(row.served_by[Source.ODDSPORTAL]),
            str(row.served_by[Source.ODDS_API]),
            str(row.odds_api_units),
            str(served),
            str(limited),
            str(row.responses.total() - served - limited),
        )
    console.print(table)
