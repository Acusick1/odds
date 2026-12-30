"""CLI commands for system status and monitoring."""

import asyncio
from datetime import UTC, datetime, timedelta

import typer
from odds_core.config import get_settings
from odds_core.database import async_session_maker
from odds_core.models import EventStatus, OddsSnapshot, Price
from odds_core.time import CALENDAR_YEAR_SPORTS
from odds_core.vocabulary import Source
from odds_lambda.fetch_tier import FetchTier
from odds_lambda.storage.readers import BurnProjection, KeyQuota, OddsReader, SnapshotCoverage
from odds_lambda.tier_utils import tier_hours_before
from rich.console import Console
from rich.table import Table

app = typer.Typer()
console = Console()


@app.command("show")
def show_status(
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show detailed statistics"),
) -> None:
    """Show system health and statistics."""
    asyncio.run(_show_status(verbose))


async def _show_status(verbose: bool) -> None:
    """Async implementation of show status."""
    console.print("\n[bold blue]Odds Pipeline Status[/bold blue]\n")

    try:
        async with async_session_maker() as session:
            reader = OddsReader(session)

            events_by_status = await reader.count_events_by_status()
            price_rows = await reader.estimate_row_count(Price)
            snapshot_rows = await reader.estimate_row_count(OddsSnapshot)
            quota_by_key = await reader.get_latest_quota_by_key(get_settings().api)

            # Get latest fetch log
            fetch_logs = await reader.get_fetch_logs(limit=1)
            latest_fetch = fetch_logs[0] if fetch_logs else None

            # Create status table
            table = Table(show_header=False, box=None)
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="white")

            # Last fetch
            if latest_fetch:
                time_ago = datetime.now(UTC) - latest_fetch.fetch_time
                minutes_ago = int(time_ago.total_seconds() / 60)
                status_icon = "✓" if latest_fetch.success else "✗"
                status_color = "green" if latest_fetch.success else "red"

                table.add_row(
                    "Last Fetch",
                    f"[{status_color}]{status_icon}[/{status_color}] {minutes_ago} minutes ago",
                )
            else:
                table.add_row("Last Fetch", "[yellow]No fetches yet[/yellow]")

            # Events
            table.add_row(
                "Events (Scheduled)", f"{events_by_status.get(EventStatus.SCHEDULED, 0):,}"
            )
            table.add_row("Events (Total)", f"{sum(events_by_status.values()):,}")

            table.add_row("Price Rows", _estimate_text(price_rows))
            table.add_row("Snapshot Rows", _estimate_text(snapshot_rows))

            # API quota, one row per key
            for index, key_quota in quota_by_key.items():
                quota_remaining = key_quota.remaining
                quota_percent = key_quota.fraction * 100
                quota_color = (
                    "green" if quota_percent > 50 else ("yellow" if quota_percent > 20 else "red")
                )
                table.add_row(
                    f"API Quota (key {index}: {', '.join(key_quota.sports)})",
                    f"[{quota_color}]{quota_remaining:,} / {key_quota.limit:,} "
                    f"({quota_percent:.1f}%)[/{quota_color}]",
                )

            console.print(table)

            # Verbose mode
            if verbose:
                console.print("\n[bold]Events by Status:[/bold]")
                status_table = Table()
                status_table.add_column("Status", style="cyan")
                status_table.add_column("Count", justify="right")

                for status, count in events_by_status.items():
                    status_table.add_row(status.value.title(), f"{count:,}")

                console.print(status_table)

                # Recent data quality issues
                console.print("\n[bold]Recent Data Quality Issues (last 24h):[/bold]")
                day_ago = datetime.now(UTC) - timedelta(hours=24)
                quality_logs = await reader.get_data_quality_logs(start_time=day_ago, limit=10)

                if quality_logs:
                    quality_table = Table()
                    quality_table.add_column("Time")
                    quality_table.add_column("Severity")
                    quality_table.add_column("Type")
                    quality_table.add_column("Description")

                    for log in quality_logs:
                        time_ago = datetime.now(UTC) - log.created_at
                        minutes_ago = int(time_ago.total_seconds() / 60)

                        severity_color = {
                            "warning": "yellow",
                            "error": "red",
                            "critical": "bold red",
                        }.get(log.severity, "white")

                        quality_table.add_row(
                            f"{minutes_ago}m ago",
                            f"[{severity_color}]{log.severity}[/{severity_color}]",
                            log.issue_type,
                            log.description[:50] + ("..." if len(log.description) > 50 else ""),
                        )

                    console.print(quality_table)
                else:
                    console.print("[green]No issues in last 24 hours[/green]")

            console.print()

    except Exception as e:
        console.print(f"\n[bold red]✗ Failed to get status: {str(e)}[/bold red]")
        raise typer.Exit(code=1) from e


def _estimate_text(rows: int | None) -> str:
    return "unknown" if rows is None else f"≈ {rows:,}"


def _projection_text(projection: BurnProjection | None) -> str:
    if projection is None:
        return "unknown (under a day of readings since the last reset)"
    if projection.days_left is None:
        return "no spend since the last reset"
    return f"~{projection.days_left:.0f} days left at {projection.per_day:,.0f}/day"


def _print_quota(
    label: str,
    key_quota: KeyQuota,
    readings: list[tuple[datetime, int]],
    projection: BurnProjection | None,
) -> None:
    """Print one key's balance, its burn projection and its recent usage; ``readings`` are
    newest first."""
    quota_remaining = key_quota.remaining
    quota_percent = key_quota.fraction * 100

    console.print(f"[bold]{label}[/bold]")
    table = Table(show_header=False, box=None)
    table.add_column("Metric", style="cyan")
    table.add_column("Value")

    quota_color = "green" if quota_percent > 50 else ("yellow" if quota_percent > 20 else "red")

    table.add_row("Total Quota", f"{key_quota.limit:,}")
    table.add_row("Used", f"{key_quota.used:,}")
    table.add_row(
        "Remaining",
        f"[{quota_color}]{quota_remaining:,} ({quota_percent:.1f}%)[/{quota_color}]",
    )
    table.add_row("Projection", _projection_text(projection))

    console.print(table)

    console.print("\n[bold]Recent Usage:[/bold]")
    trend_table = Table()
    trend_table.add_column("Time")
    trend_table.add_column("Remaining", justify="right")
    trend_table.add_column("Used", justify="right")

    for i, (fetch_time, remaining) in enumerate(readings):
        minutes_ago = int((datetime.now(UTC) - fetch_time).total_seconds() / 60)
        if i + 1 < len(readings):
            spent = readings[i + 1][1] - remaining
            used = f"{spent}" if spent >= 0 else "reset"
        else:
            used = ""
        trend_table.add_row(f"{minutes_ago}m ago", f"{remaining:,}", used)

    console.print(trend_table)
    console.print()


@app.command("quota")
def show_quota() -> None:
    """Show API quota usage."""
    asyncio.run(_show_quota())


async def _show_quota() -> None:
    """Async implementation of show quota."""
    console.print("\n[bold blue]API Quota Status[/bold blue]\n")
    app_settings = get_settings()

    try:
        async with async_session_maker() as session:
            reader = OddsReader(session)

            quotas = await reader.get_latest_quota_by_key(app_settings.api)
            if not quotas:
                console.print("[yellow]No fetch log records an API quota[/yellow]\n")
                return

            for index, key_quota in quotas.items():
                fetch_logs = await reader.get_fetch_logs(
                    sport_keys=key_quota.sports, limit=10, with_quota=True
                )
                readings = [
                    (log.fetch_time, log.api_quota_remaining)
                    for log in fetch_logs
                    if log.api_quota_remaining is not None
                ]
                _print_quota(
                    f"key {index}: {', '.join(key_quota.sports)}",
                    key_quota,
                    readings,
                    await reader.get_quota_burn(key_quota),
                )

            console.print()

    except Exception as e:
        console.print(f"\n[bold red]✗ Failed to get quota: {str(e)}[/bold red]")
        raise typer.Exit(code=1) from e


@app.command("events")
def show_events(
    days: int = typer.Option(7, "--days", "-d", help="Number of days to look back"),
    team: str = typer.Option(None, "--team", "-t", help="Filter by team name"),
) -> None:
    """Show recent events."""
    asyncio.run(_show_events(days, team))


async def _show_events(days: int, team: str | None) -> None:
    """Async implementation of show events."""
    console.print(f"\n[bold blue]Events (last {days} days)[/bold blue]\n")

    try:
        async with async_session_maker() as session:
            reader = OddsReader(session)

            if team:
                # Filter by team
                start_date = datetime.now(UTC) - timedelta(days=days)
                events = await reader.get_events_by_team(team_name=team, start_date=start_date)
            else:
                # Get all events in range
                end_date = datetime.now(UTC) + timedelta(days=1)
                start_date = end_date - timedelta(days=days)
                events = await reader.get_events_by_date_range(
                    start_date=start_date, end_date=end_date
                )

            if not events:
                console.print("[yellow]No events found[/yellow]\n")
                return

            # Display events
            table = Table()
            table.add_column("ID", style="cyan")
            table.add_column("Date/Time")
            table.add_column("Teams")
            table.add_column("Status")
            table.add_column("Score")

            for event in events[:50]:  # Limit to 50
                # Format time
                time_str = event.commence_time.strftime("%Y-%m-%d %H:%M")

                # Format matchup
                matchup = f"{event.away_team} @ {event.home_team}"

                # Format status
                status_color = {
                    "scheduled": "blue",
                    "live": "yellow",
                    "final": "green",
                    "cancelled": "red",
                    "postponed": "red",
                }.get(event.status.value, "white")

                # Format score
                score = ""
                if event.status.value == "final" and event.home_score is not None:
                    score = f"{event.away_score} - {event.home_score}"

                table.add_row(
                    str(event.id),
                    time_str,
                    matchup,
                    f"[{status_color}]{event.status.value}[/{status_color}]",
                    score,
                )

            console.print(table)
            console.print(f"\nShowing {min(len(events), 50)} of {len(events)} events\n")

    except Exception as e:
        console.print(f"\n[bold red]✗ Failed to get events: {str(e)}[/bold red]")
        raise typer.Exit(code=1) from e


# Farthest from kick-off first, in-play last.
_COVERAGE_TIERS = tuple(reversed(FetchTier))


def _tier_header(tier: FetchTier) -> str:
    if tier is FetchTier.IN_PLAY:
        return f"{tier.value}\nafter KO"
    lower, upper = tier_hours_before(tier)
    if upper == float("inf"):
        return f"{tier.value}\n>{lower:g}h"
    if lower == 0:
        return f"{tier.value}\n<={upper:g}h"
    return f"{tier.value}\n{lower:g}-{upper:g}h"


def _season_label(start_year: int, sport_key: str) -> str:
    if sport_key in CALENDAR_YEAR_SPORTS:
        return str(start_year)
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def _count(value: int) -> str:
    return f"{value:,}" if value else "-"


def _source_label(source: Source | None) -> str:
    return source.value if source is not None else "untagged"


def coverage_table(coverage: SnapshotCoverage, sport_key: str) -> Table:
    """Distinct events with a snapshot per season, source and tier, with a total per source;
    every season lists each source the sport has a snapshot from."""
    order = list(Source)
    sources = sorted(
        {source for _, source, _ in coverage.events_by_cell},
        key=lambda source: len(order) if source is None else order.index(source),
    )

    table = Table(title=f"Snapshot coverage: {sport_key} (distinct events)")
    table.add_column("Season", style="cyan")
    table.add_column("Source")
    table.add_column("Events", justify="right")
    for tier in _COVERAGE_TIERS:
        table.add_column(_tier_header(tier), justify="right")

    def add_rows(
        label: str, events: int, cells: dict[tuple[Source | None, FetchTier], int]
    ) -> None:
        if not sources:
            table.add_row(label, "-", _count(events), *("-" for _ in _COVERAGE_TIERS))
            return
        for i, source in enumerate(sources):
            table.add_row(
                label if i == 0 else "",
                _source_label(source),
                _count(events) if i == 0 else "",
                *(_count(cells.get((source, tier), 0)) for tier in _COVERAGE_TIERS),
            )

    totals: dict[tuple[Source | None, FetchTier], int] = {}
    for season in sorted(coverage.events_by_season):
        cells = {
            (source, tier): count
            for (cell_season, source, tier), count in coverage.events_by_cell.items()
            if cell_season == season
        }
        for key, count in cells.items():
            totals[key] = totals.get(key, 0) + count
        add_rows(_season_label(season, sport_key), coverage.events_by_season[season], cells)

    table.add_section()
    add_rows("Total", sum(coverage.events_by_season.values()), totals)
    return table


@app.command("coverage")
def show_coverage(
    sport: str = typer.Option("soccer_epl", "--sport", "-s", help="Sport key"),
) -> None:
    """Show how many of a sport's events each source has a snapshot of, by season and tier."""
    asyncio.run(_show_coverage(sport))


async def _show_coverage(sport_key: str) -> None:
    try:
        async with async_session_maker() as session:
            coverage = await OddsReader(session).get_snapshot_coverage(sport_key)
    except Exception as e:
        console.print(f"\n[bold red]✗ Failed to get coverage: {str(e)}[/bold red]")
        raise typer.Exit(code=1) from e

    if not coverage.events_by_season:
        console.print(f"[yellow]No {sport_key} events[/yellow]\n")
        return
    console.print()
    console.print(coverage_table(coverage, sport_key))
    console.print()
