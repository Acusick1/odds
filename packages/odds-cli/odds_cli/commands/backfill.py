"""Historical data backfill commands."""

import asyncio
from datetime import UTC, datetime, timedelta
from pathlib import Path

import typer
from odds_analytics.backfill_checks import ResponseCheck
from odds_analytics.backfill_executor import (
    BackfillExecutor,
    BackfillResult,
    BackfillStopped,
    CallProgress,
)
from odds_analytics.backfill_plan import (
    Game,
    Manifest,
    Season,
    load_games,
    plan,
    restrict_games,
)
from odds_analytics.exchange_totals import (
    BIG_FIVE,
    DEFAULT_LEADS_MINUTES,
    EXCHANGE_BOOK,
    FIRST_SNAPSHOT,
    MARKET_KEYS,
    MAX_UNITS_PER_CALL,
    ExchangeTotalsRunner,
    TotalsResult,
    TotalsStopped,
    plan_calls,
)
from odds_analytics.exchange_totals import load_games as load_totals_games
from odds_core.backfill_models import OddsApiSnapshotGap
from odds_core.config import get_settings
from odds_core.database import async_session_maker
from odds_core.time import utc_isoformat
from odds_lambda.storage.readers import OddsReader
from rich.console import Console
from rich.progress import BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn
from rich.table import Table
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

app = typer.Typer(help="Historical data backfill operations")
console = Console()


@app.command("plan")
def plan_backfill(
    manifest_file: str = typer.Option(..., "--manifest", "-m", help="Acquisition manifest YAML"),
    season: list[str] | None = typer.Option(  # noqa: B008 — typer option idiom
        None, "--season", help="Plan only this manifest season (repeatable)"
    ),
    cost: bool = typer.Option(
        False, "--cost", help="Print calls and units per season and band instead of the calls"
    ),
    events_file: str | None = typer.Option(
        None,
        "--events-file",
        help="Plan only the calls covering the event ids in this file (one per line, # comments)",
    ),
) -> None:
    """
    Plan the Odds API historical calls an acquisition manifest needs, from stored FINAL events.

    Makes no API calls. Without --cost it prints each call's time and how many game bands it
    serves.

    Example:
        odds backfill plan --manifest backfills/odds-api-epl-2022-26.yaml --cost
    """
    manifest = Manifest.load(Path(manifest_file))
    seasons = _select_seasons(manifest, season)
    games, balance = asyncio.run(
        _load_season_games(manifest, seasons, _read_event_ids(events_file))
    )
    if cost:
        console.print(_cost_table(manifest, games, balance))
        return
    for name, season_games in games.items():
        console.print(f"[bold]{name}[/bold]")
        for call in plan(manifest, season_games):
            console.print(f"  {utc_isoformat(call.time)}  {len(call.serves)}")


def _select_seasons(manifest: Manifest, season: list[str] | None) -> dict[str, Season]:
    unknown = sorted(set(season or ()) - manifest.seasons.keys())
    if unknown:
        console.print(f"[red]Not a manifest season: {', '.join(unknown)}[/red]")
        raise typer.Exit(1)
    return {name: s for name, s in manifest.seasons.items() if not season or name in season}


def _read_event_ids(path: str | None) -> set[int] | None:
    """The event ids in ``path``, one per line with blank lines and ``#`` comments ignored,
    or None when no file is given."""
    if path is None:
        return None
    try:
        lines = Path(path).read_text().splitlines()
        ids = {int(line.split("#")[0]) for line in lines if line.split("#")[0].strip()}
    except (OSError, ValueError) as e:
        console.print(f"[red]Cannot read event ids from {path}: {e}[/red]")
        raise typer.Exit(1) from e
    if not ids:
        console.print(f"[red]No event ids in {path}[/red]")
        raise typer.Exit(1)
    return ids


async def _load_season_games(
    manifest: Manifest, seasons: dict[str, Season], event_ids: set[int] | None = None
) -> tuple[dict[str, list[Game]], int | None]:
    """The seasons' games (only those among ``event_ids`` when given), and the balance of the
    acquisition key (its newest recorded quota), or None when no recent fetch recorded one."""
    api = get_settings().api
    async with async_session_maker() as session:
        games = {name: await load_games(session, manifest.sport, s) for name, s in seasons.items()}
        quota = (await OddsReader(session).get_latest_quota_by_key(api)).get(
            api.acquisition_key_index
        )
    if event_ids is not None:
        games = {name: restrict_games(g, event_ids) for name, g in games.items()}
        found = {game.event_id for g in games.values() for game in g}
        if not found:
            console.print(
                "[red]None of the event ids is a FINAL game of the selected seasons[/red]"
            )
            raise typer.Exit(1)
        console.print(
            f"[dim]{len(found)} of {len(event_ids)} event ids are games of this manifest's "
            "selected seasons[/dim]"
        )
    return games, quota.remaining if quota else None


def _duration(delta: timedelta) -> str:
    minutes = int(delta.total_seconds() // 60)
    for size, unit in ((1440, "d"), (60, "h")):
        if minutes % size == 0:
            return f"{minutes // size}{unit}"
    return f"{minutes}m"


def _cost_table(manifest: Manifest, games: dict[str, list[Game]], balance: int | None) -> Table:
    """Calls and units per season for all bands, then the calls each band adds to the
    others."""
    table = Table(
        title=f"Calls / units, {manifest.units_per_call} units per call. A band's row is "
        "what it adds to all the others."
    )
    table.add_column("Band")
    for name, season_games in games.items():
        table.add_column(f"{name} ({len(season_games)} games)", justify="right")
    table.add_column("Total", justify="right")

    def counts(cut: Manifest | None) -> list[int]:
        calls = [len(plan(cut, f)) if cut else 0 for f in games.values()]
        return [*calls, sum(calls)]

    def cells(calls: list[int]) -> list[str]:
        return [f"{n:,} / {n * manifest.units_per_call:,}" for n in calls]

    full = counts(manifest)
    table.add_row("all", *cells(full))
    for band, rest in manifest.band_cuts():
        label = (
            f"KO-{_duration(timedelta(minutes=band.max_lead_minutes))} to "
            f"KO-{_duration(timedelta(minutes=band.min_lead_minutes))} "
            f"(max age {_duration(band.max_age)})"
        )
        table.add_row(label, *cells([a - b for a, b in zip(full, counts(rest), strict=True)]))
    key = get_settings().api.acquisition_key_index
    if key is None:
        table.caption = "No acquisition key set (ODDS_API_ACQUISITION_KEY_INDEX): balance unknown"
    elif balance is None:
        table.caption = f"Key {key} balance unknown: no recent fetch recorded a quota"
    else:
        table.caption = (
            f"Key {key} remaining after the plan: "
            f"{balance - full[-1] * manifest.units_per_call:,} of {balance:,}"
        )
    return table


@app.command("execute")
def execute_backfill(
    manifest_file: str = typer.Option(..., "--manifest", "-m", help="Acquisition manifest YAML"),
    season: list[str] | None = typer.Option(  # noqa: B008 — typer option idiom
        None, "--season", help="Execute only this manifest season (repeatable)"
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Count the calls that would be made without making any"
    ),
    skip_existing: bool = typer.Option(
        True,
        "--skip-existing/--no-skip-existing",
        help="Skip calls whose games already have the snapshot the call returns",
    ),
    max_units: int | None = typer.Option(
        None, "--max-units", help="Stop before a call that would take the run past this many units"
    ),
    max_consecutive_gaps: int = typer.Option(
        10,
        "--max-consecutive-gaps",
        min=1,
        help="Stop after this many consecutive calls with no events or a required book missing",
    ),
    max_consecutive_provider_gaps: int = typer.Option(
        5,
        "--max-consecutive-provider-gaps",
        min=1,
        help="Stop after this many consecutive provider gaps (snapshots earlier than planned)",
    ),
    pause: float = typer.Option(
        0.0, "--pause", min=0.0, help="Seconds to wait after each paid call"
    ),
    events_file: str | None = typer.Option(
        None,
        "--events-file",
        help="Plan only the calls covering the event ids in this file (one per line, # comments)",
    ),
) -> None:
    """
    Make the Odds API historical calls an acquisition manifest plans and store what they return.

    Spends paid quota on the acquisition key (ODDS_API_ACQUISITION_KEY_INDEX, required). Use --dry-run first to count the calls, and run `odds backfill probe` before the first real run.
    Stops when a call's billed units differ from the manifest's, when a call returns a snapshot
    later than its request time or stamped for the next grid time, when the next call would
    pass --max-units, after --max-consecutive-gaps consecutive sparse responses, and after
    --max-consecutive-provider-gaps consecutive provider gaps. A provider gap, a snapshot more
    than 60 s before the planned one returned because the provider has none from it to the
    request time, is stored and recorded, and a rerun skips it. The planned step's snapshot
    stamped off the grid's phase is stored and counted. A call the API rate-limits (429) is
    retried with backoff. --events-file plans only the calls covering those events, which skip
    as usual when a served event already has the snapshot, so calls stored without a game's
    prices (a team alias that landed late) are made again for it alone.

    Example:
        odds backfill execute --manifest backfills/odds-api-epl-2022-26.yaml --season 2024-25 --dry-run
    """
    manifest = Manifest.load(Path(manifest_file))
    seasons = _select_seasons(manifest, season)
    asyncio.run(
        _execute_backfill_async(
            manifest,
            seasons,
            dry_run,
            skip_existing,
            max_units,
            max_consecutive_gaps,
            max_consecutive_provider_gaps,
            pause,
            _read_event_ids(events_file),
        )
    )


async def _execute_backfill_async(
    manifest: Manifest,
    seasons: dict[str, Season],
    dry_run: bool,
    skip_existing: bool,
    max_units: int | None,
    max_consecutive_gaps: int,
    max_consecutive_provider_gaps: int,
    pause: float,
    event_ids: set[int] | None,
) -> None:
    if not dry_run:
        _require_acquisition_key()
    games, balance = await _load_season_games(manifest, seasons, event_ids)
    calls = [call for season_games in games.values() for call in plan(manifest, season_games)]
    if not calls:
        console.print("[red]No calls planned: no FINAL games in the selected seasons[/red]")
        raise typer.Exit(1)

    units = len(calls) * manifest.units_per_call
    console.print(f"[bold]Calls:[/bold] {len(calls):,}")
    console.print(f"[bold]Estimated units:[/bold] {units:,}")
    console.print(
        f"[bold]Key balance:[/bold] "
        f"{f'{balance:,}' if balance is not None else 'unknown (no recent fetch recorded a quota)'}"
    )
    if dry_run:
        console.print("\n[yellow]DRY RUN - No API calls will be made[/yellow]")
    else:
        console.print("\n[yellow]This will consume API quota. Continue?[/yellow]")
        if not typer.confirm("Proceed with backfill?"):
            console.print("[red]Aborted[/red]")
            raise typer.Exit(0)

    async with BackfillExecutor(
        manifest,
        skip_existing=skip_existing,
        dry_run=dry_run,
        max_units=max_units,
        max_consecutive_gaps=max_consecutive_gaps,
        max_consecutive_provider_gaps=max_consecutive_provider_gaps,
        pause_seconds=pause,
    ) as executor:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Executing calls...", total=len(calls))

            def on_progress(update: CallProgress) -> None:
                progress.console.print(_progress_line(update))
                progress.advance(task)

            try:
                result = await executor.execute(calls, progress_callback=on_progress)
            except BackfillStopped as stop:
                console.print(f"[red]Stopped: {stop}[/red]")
                console.print(_result_table(stop.result, dry_run, "Backfill stopped"))
                raise typer.Exit(1) from stop

    console.print(_result_table(result, dry_run, "Backfill complete"))


def _require_acquisition_key() -> None:
    try:
        get_settings().api.acquisition_key()
    except ValueError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(1) from e


def _result_table(result: BackfillResult, dry_run: bool, title: str) -> Table:
    table = Table(title=title)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    table.add_row("Calls made", f"{result.calls_made:,}")
    table.add_row("Calls skipped", f"{result.calls_skipped:,}")
    if dry_run:
        table.add_row("Calls that would be made", f"{result.would_fetch:,}")
    table.add_row("Units used", f"{result.units_used:,}")
    table.add_row("Games stored", f"{result.games_stored:,}")
    table.add_row("Snapshots stored", f"{result.snapshots_stored:,}")
    table.add_row("Provider gaps", f"{result.provider_gaps:,}")
    table.add_row("Off-phase snapshots", f"{result.off_phase_snapshots:,}")
    table.add_row("Dropped games", f"{len(result.dropped_games):,}")
    if result.quota_remaining is not None:
        table.add_row("Key quota remaining", f"{result.quota_remaining:,}")
    return table


def _progress_line(update: CallProgress) -> str:
    when = utc_isoformat(update.time)
    if update.status == "fetched":
        line = (
            f"[green]fetched[/green] {when}  {update.games_stored} games, "
            f"{update.units_used} units, quota {update.quota_remaining}"
        )
        return f"{line}  [yellow]{update.message}[/yellow]" if update.message else line
    if update.status == "skipped":
        return f"[dim]skipped[/dim] {when}  {update.message}"
    if update.status == "would_fetch":
        return f"[dim]would fetch[/dim] {when}"
    return f"[red]failed[/red] {when}  {update.message}"


@app.command("probe")
def probe_backfill(
    manifest_file: str = typer.Option(..., "--manifest", "-m", help="Acquisition manifest YAML"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="List the calls the probe would make without making any"
    ),
    pause: float = typer.Option(
        0.0, "--pause", min=0.0, help="Seconds to wait after each paid call"
    ),
) -> None:
    """
    Request a manifest's probe snapshots and check what comes back against the manifest.

    Spends paid quota on the acquisition key (ODDS_API_ACQUISITION_KEY_INDEX, required), one call
    per probe snapshot, and stores what they return as `execute` does. Prints each snapshot's
    checks and exits non-zero if any fails. A call that errors stops the probe.

    Example:
        odds backfill probe --manifest backfills/odds-api-epl-2022-26.yaml --dry-run
    """
    manifest = Manifest.load(Path(manifest_file))
    units = manifest.units_per_call
    snapshots = manifest.probe.snapshots
    console.print(f"[bold]Calls:[/bold] {len(snapshots)}")
    console.print(f"[bold]Estimated units:[/bold] {len(snapshots) * units:,}")
    if dry_run:
        for snapshot in snapshots:
            console.print(
                f"  would fetch {utc_isoformat(manifest.request_time(snapshot))} for the "
                f"{utc_isoformat(snapshot)} snapshot  {units} units"
            )
        console.print("\n[yellow]DRY RUN - No API calls will be made[/yellow]")
        return
    _require_acquisition_key()
    console.print("\n[yellow]This will consume API quota. Continue?[/yellow]")
    if not typer.confirm("Proceed with probe?"):
        console.print("[red]Aborted[/red]")
        raise typer.Exit(0)
    try:
        checks = asyncio.run(_probe_backfill_async(manifest, pause))
    except Exception as e:
        console.print(f"[red]Probe stopped: {type(e).__name__}: {e}[/red]")
        raise typer.Exit(1) from e
    console.print(_probe_table(manifest, checks))
    if not all(check.ok for check in checks):
        raise typer.Exit(1)


async def _probe_backfill_async(manifest: Manifest, pause: float) -> list[ResponseCheck]:
    async with BackfillExecutor(manifest, pause_seconds=pause) as executor:
        return await executor.probe()


def _probe_table(manifest: Manifest, checks: list[ResponseCheck]) -> Table:
    table = Table(title=f"Probe, {manifest.units_per_call} units expected per call")
    for column in (
        "Snapshot",
        "Lag",
        "Units",
        "Grid gaps",
        "Farthest game",
        "Books (events, farthest lead)",
    ):
        table.add_column(column)

    def mark(ok: bool, text: str) -> str:
        return f"[green]ok[/green] {text}" if ok else f"[red]FAIL[/red] {text}"

    for check in checks:
        books = ", ".join(
            f"{book}/{market}: {count}"
            + (
                f" at {_gap(check.book_leads[market, book])}"
                if (market, book) in check.book_leads
                else ""
            )
            for (market, book), count in check.book_events.items()
        )
        table.add_row(
            utc_isoformat(check.snapshot_time) if check.snapshot_time else "no snapshot",
            mark(check.lag_ok, _precise(check.lag)),
            mark(check.units_ok, str(check.units)),
            mark(
                check.grid_ok,
                f"{_precise(check.previous_gap)} before, {_precise(check.next_gap)} after",
            ),
            mark(check.lead_ok, _gap(check.farthest_lead)),
            mark(check.books_ok and check.horizon_ok, f"{books} of {check.events} events"),
        )
    return table


def _gap(delta: timedelta | None) -> str:
    return "none" if delta is None else _duration(delta)


def _precise(delta: timedelta | None) -> str:
    if delta is None:
        return "none"
    total = round(delta.total_seconds())
    minutes, seconds = divmod(abs(total), 60)
    return f"{'-' if total < 0 else ''}{minutes}m{seconds:02d}s"


@app.command("status")
def backfill_status() -> None:
    """
    Check status of historical data in database.

    Shows how many games have historical snapshots and date coverage, and each recorded Odds
    API provider gap: a planned snapshot the provider does not have.
    """
    console.print("\n[bold cyan]Historical Data Status[/bold cyan]\n")
    asyncio.run(_backfill_status_async())


async def _backfill_status_async() -> None:
    """Async implementation of status check."""
    from typing import Any, cast

    from odds_core.models import OddsSnapshot
    from sqlalchemy import func
    from sqlalchemy.sql.elements import ColumnElement

    async with async_session_maker() as session:
        # Count events with historical snapshots
        query = select(
            func.count(func.distinct(OddsSnapshot.event_id)),
            func.min(OddsSnapshot.snapshot_time),
            func.max(OddsSnapshot.snapshot_time),
            func.count(cast(ColumnElement[Any], OddsSnapshot.id)),
        )

        result = await session.execute(query)
        row = result.first()

        if row:
            events_count, min_date, max_date, total_snapshots = row

            table = Table(title="Historical Data Coverage")
            table.add_column("Metric", style="cyan")
            table.add_column("Value", style="green")

            table.add_row("Events with History", str(events_count))
            table.add_row("Total Snapshots", str(total_snapshots))
            if events_count > 0:
                table.add_row("Avg Snapshots/Game", f"{total_snapshots / events_count:.1f}")
            table.add_row("Earliest Snapshot", str(min_date) if min_date else "N/A")
            table.add_row("Latest Snapshot", str(max_date) if max_date else "N/A")

            console.print(table)
        else:
            console.print("[yellow]No historical data found[/yellow]")

        console.print(await _provider_gap_table(session))

    console.print()


async def _provider_gap_table(session: AsyncSession) -> Table:
    gap = OddsApiSnapshotGap
    rows = await session.execute(
        select(gap).order_by(gap.sport_key, gap.planned_snapshot, gap.market)
    )
    table = Table(title="Odds API provider gaps")
    for column in ("Sport", "Market", "Planned", "Returned", "Next"):
        table.add_column(column)
    for row in rows.scalars():
        table.add_row(
            row.sport_key,
            row.market,
            utc_isoformat(row.planned_snapshot),
            utc_isoformat(row.returned_snapshot) if row.returned_snapshot else "no snapshot",
            utc_isoformat(row.next_snapshot) if row.next_snapshot else "none",
        )
    return table


@app.command("scores")
def backfill_scores(
    start_date: str = typer.Option(..., "--start", "-s", help="Start date (YYYY-MM-DD)"),
    end_date: str = typer.Option(..., "--end", "-e", help="End date (YYYY-MM-DD)"),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be updated without making changes"
    ),
) -> None:
    """
    Backfill event scores from game log table.

    Reads scores from nba_team_game_logs (populated via `odds nba-stats fetch`)
    and updates events that are missing scores. Run `odds nba-stats fetch` first.

    Example:
        odds backfill scores --start 2023-10-01 --end 2024-04-30
        odds backfill scores --start 2023-10-01 --end 2024-04-30 --dry-run
    """
    console.print("\n[bold cyan]Score Backfill from Game Logs[/bold cyan]\n")
    asyncio.run(_backfill_scores_async(start_date, end_date, dry_run))


async def _backfill_scores_async(start_date_str: str, end_date_str: str, dry_run: bool) -> None:
    """Async implementation of score backfill using game log table."""
    try:
        start_date = datetime.fromisoformat(start_date_str).replace(tzinfo=UTC)
        end_date = datetime.fromisoformat(end_date_str).replace(tzinfo=UTC)
    except ValueError as e:
        console.print(f"[red]Error parsing dates: {e}[/red]")
        raise typer.Exit(1) from e

    console.print(f"[bold]Date range:[/bold] {start_date_str} to {end_date_str}")
    if dry_run:
        console.print("[yellow]DRY RUN - No database changes will be made[/yellow]\n")

    from odds_core.models import EventStatus
    from odds_lambda.storage.game_log_reader import GameLogReader
    from odds_lambda.storage.readers import OddsReader
    from odds_lambda.storage.writers import OddsWriter

    console.print("[cyan]Querying events without scores...[/cyan]")

    async with async_session_maker() as session:
        reader = OddsReader(session)
        gl_reader = GameLogReader(session)
        writer = OddsWriter(session)

        all_events = await reader.get_events_by_date_range(
            start_date=start_date,
            end_date=end_date,
            sport_key="basketball_nba",
        )

        events_without_scores = [
            e for e in all_events if e.home_score is None or e.away_score is None
        ]

        if not events_without_scores:
            console.print(
                "[green]No events found missing scores in the specified date range.[/green]\n"
            )
            return

        console.print(f"Found {len(events_without_scores)} events without scores\n")

        updated_count = 0
        not_found_count = 0

        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            console=console,
        ) as progress:
            task = progress.add_task("Processing events...", total=len(events_without_scores))

            for event in events_without_scores:
                game_logs = [
                    gl
                    for gl in await gl_reader.get_game_logs_for_event(event.id)
                    if gl.pts is not None
                ]

                if len(game_logs) >= 2:
                    # Determine home/away by matchup string ("vs." = home)
                    home_pts = None
                    away_pts = None
                    for gl in game_logs:
                        if "vs." in gl.matchup:
                            home_pts = gl.pts
                        elif "@" in gl.matchup:
                            away_pts = gl.pts

                    if home_pts is not None and away_pts is not None:
                        if not dry_run:
                            await writer.update_event_status(
                                event_id=event.id,
                                status=EventStatus.FINAL,
                                home_score=home_pts,
                                away_score=away_pts,
                            )

                        console.print(
                            f"[green]\u2713[/green] {event.away_team} @ {event.home_team} "
                            f"({event.commence_time.strftime('%Y-%m-%d')}): "
                            f"{away_pts}-{home_pts}"
                        )
                        updated_count += 1
                    else:
                        console.print(
                            f"[yellow]\u26a0[/yellow] {event.away_team} @ {event.home_team} "
                            f"({event.commence_time.strftime('%Y-%m-%d')}): "
                            f"Cannot determine home/away from matchup"
                        )
                        not_found_count += 1
                else:
                    console.print(
                        f"[yellow]\u26a0[/yellow] {event.away_team} @ {event.home_team} "
                        f"({event.commence_time.strftime('%Y-%m-%d')}): "
                        f"No game log data"
                    )
                    not_found_count += 1

                progress.advance(task)

        if not dry_run and updated_count > 0:
            await session.commit()
            console.print("\n[green]Changes committed to database[/green]")

    console.print("\n" + "=" * 60)
    console.print("[bold cyan]Score Backfill Complete[/bold cyan]")
    console.print("=" * 60)

    summary_table = Table()
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="green")

    summary_table.add_row("Events Processed", str(len(events_without_scores)))
    summary_table.add_row("Scores Updated", str(updated_count))
    summary_table.add_row("No Game Log Data", str(not_found_count))

    console.print("\n")
    console.print(summary_table)

    if not_found_count > 0:
        console.print(
            "\n[dim]Tip: Run 'odds nba-stats fetch --all' to populate game log data[/dim]"
        )
    console.print()


_LEAD_HELP = (
    "Minutes before kick-off to snapshot (repeatable; replaces the defaults; bought in the "
    f"order given; default {', '.join(str(m) for m in DEFAULT_LEADS_MINUTES)})"
)


@app.command("exchange-totals")
def exchange_totals(
    sport: list[str] | None = typer.Option(  # noqa: B008 — typer option idiom
        None, "--sport", help="League to buy (repeatable; default the big five)"
    ),
    lead: list[int] | None = typer.Option(  # noqa: B008 — typer option idiom
        None, "--lead", min=1, help=_LEAD_HELP
    ),
    start: datetime = typer.Option(  # noqa: B008 — typer option idiom
        FIRST_SNAPSHOT, "--start", help="Earliest snapshot, and earliest kick-off bought"
    ),
    until: datetime | None = typer.Option(  # noqa: B008 — typer option idiom
        None, "--until", help="Latest snapshot (default now); games kick off before the next day"
    ),
    dry_run: bool = typer.Option(False, "--dry-run", help="Cost the plan without any call"),
    max_units: int | None = typer.Option(
        None, "--max-units", help="Stop before a call that could take the run past this many units"
    ),
    max_consecutive_empty: int = typer.Option(
        10, "--max-consecutive-empty", min=1, help="Stop after this many empty responses in a row"
    ),
    pause: float = typer.Option(0.0, "--pause", min=0.0, help="Seconds to wait after each call"),
) -> None:
    """
    Buy Betfair Exchange totals at every line, back and lay, from the Odds API's historical
    event-odds endpoint, and store them as Odds API totals snapshots.

    One call per FINAL game and lead, at most 20 units, on the acquisition key
    (ODDS_API_ACQUISITION_KEY_INDEX, required unless --dry-run). A call whose game already
    holds an exchange totals snapshot at its time is skipped, so a rerun resumes.

    Example:
        odds backfill exchange-totals --dry-run
    """
    sports = list(sport or BIG_FIVE)
    leads = tuple(lead or DEFAULT_LEADS_MINUTES)
    start = start if start.tzinfo else start.replace(tzinfo=UTC)
    end = until or datetime.now(UTC)
    end = end if end.tzinfo else end.replace(tzinfo=UTC)
    if not dry_run:
        _require_acquisition_key()

    async def run() -> None:
        games = await load_totals_games(sports, start, end + timedelta(days=1))
        calls = plan_calls(games, leads, first=start, until=end)
        console.print(
            f"[bold]Games:[/bold] {len(games):,}  [bold]Leads:[/bold] {len(leads)}  "
            f"[bold]Calls:[/bold] {len(calls):,}, "
            f"at most {len(calls) * MAX_UNITS_PER_CALL:,} units"
        )
        console.print(f"[bold]Markets:[/bold] {', '.join(MARKET_KEYS)} for {EXCHANGE_BOOK}")
        async with ExchangeTotalsRunner(
            dry_run=dry_run,
            max_units=max_units,
            max_consecutive_empty=max_consecutive_empty,
            pause_seconds=pause,
        ) as runner:
            try:
                result = await runner.run(calls, report=console.print)
            except TotalsStopped as stop:
                console.print(f"[red]Stopped: {stop}[/red]")
                _print_totals_result(stop.result, dry_run)
                raise typer.Exit(1) from stop
        _print_totals_result(result, dry_run)

    asyncio.run(run())


def _print_totals_result(result: TotalsResult, dry_run: bool) -> None:
    if dry_run:
        console.print(
            f"already stored {result.calls_skipped:,}; would make {result.would_fetch:,} "
            f"calls, at most {result.would_fetch * MAX_UNITS_PER_CALL:,} units"
        )
        return
    console.print(
        f"made {result.calls_made:,}, skipped {result.calls_skipped:,}, "
        f"no data {result.no_data:,}, snapshots stored {result.snapshots_stored:,}, "
        f"units {result.units_used:,}, quota {result.quota_remaining}"
    )
