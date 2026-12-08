"""Unit tests for the Odds API historical backfill planner."""

import bisect
import random
from datetime import UTC, datetime, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest
from odds_analytics.backfill_plan import (
    Band,
    Game,
    Manifest,
    Season,
    load_games,
    plan,
    restrict_games,
    targets,
)
from odds_core.models import Event, EventStatus
from pydantic import ValidationError

from tests.test_helpers import add_event

REPO = Path(__file__).resolve().parents[2]
COMMITTED = sorted((REPO / "backfills").glob("*.yaml"))
REFERENCE: Manifest = Manifest.load(REPO / "backfills" / "odds-api-epl-2022-26.yaml")
# Each market's manifests request the same prices as that market's reference.
PRICE_REFERENCES: dict[tuple[str, ...], Manifest] = {
    tuple(str(m) for m in reference.markets): reference
    for reference in (
        REFERENCE,
        Manifest.load(REPO / "backfills" / "odds-api-epl-totals-2024-26.yaml"),
    )
}
# A close sample covers only the last minutes before kick-off, with a band of its own; every other
# manifest is a full grid and starts with the reference's nearest band.
CLOSE_SAMPLE_REACH_MINUTES = 10


def is_full_grid(manifest: Manifest) -> bool:
    return max(band.max_lead_minutes for band in manifest.coverage) > CLOSE_SAMPLE_REACH_MINUTES


FULL_GRIDS: list[Path] = [path for path in COMMITTED if is_full_grid(Manifest.load(path))]
FIVE_MINUTES_FROM = datetime(2022, 9, 1, 0, 0, 38, tzinfo=UTC)


def band(min_lead: int, max_lead: int, age: int) -> dict[str, int]:
    return {
        "min_lead_minutes": min_lead,
        "max_lead_minutes": max_lead,
        "max_input_age_minutes": age,
    }


def manifest_data(**overrides: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "sport": "soccer_epl",
        "seasons": {"2022-23": {"start": "2022-07-01T00:00:00Z", "end": "2023-07-01T00:00:00Z"}},
        "markets": ["h2h", "totals"],
        "bookmakers": [f"book{i}" for i in range(10)],
        "coverage": [
            band(1, 60, 10),
            band(61, 180, 30),
            band(181, 600, 120),
        ],
        "snapshot_grid": [
            {"start": "2020-06-06T00:05:00Z", "step_minutes": 10},
            {"start": "2022-09-01T00:00:38Z", "step_minutes": 5},
        ],
        "probe": {
            "snapshots": ["2022-09-17T09:55:38Z"],
            "min_game_lead_hours": 12,
            "required_bookmakers": {"h2h": ["book0"]},
        },
    }
    return data | overrides


@pytest.fixture
def manifest() -> Manifest:
    return Manifest.model_validate(manifest_data())


# The provider's switch to 5-minute snapshots replaced the 10-minute 08:15:00Z with 08:15:38Z.
LAST_TEN_MINUTE = datetime(2022, 9, 18, 8, 5, tzinfo=UTC)
SWITCH = datetime(2022, 9, 18, 8, 15, 38, tzinfo=UTC)


@pytest.fixture
def switch_grid() -> Manifest:
    return Manifest.model_validate(
        manifest_data(
            snapshot_grid=[
                {"start": "2020-06-06T10:05:00Z", "step_minutes": 10},
                {"start": "2022-09-18T08:15:38Z", "step_minutes": 5},
            ],
            probe=manifest_data()["probe"] | {"snapshots": ["2022-10-15T13:55:38Z"]},
        )
    )


def random_games(seed: int, n: int) -> list[Game]:
    """Kick-offs on any minute either side of the grid change, many sharing a slot."""
    rng = random.Random(seed)
    base = datetime(2022, 9, 1, tzinfo=UTC) - timedelta(days=20)
    slots = [base + timedelta(minutes=rng.randrange(40 * 24 * 60)) for _ in range(n // 3)]
    return [Game(i, rng.choice(slots)) for i in range(n)]


def decisions(games: list[Game], manifest: Manifest) -> list[tuple[datetime, timedelta]]:
    """Every whole-minute decision time of every game's bands, with its max age."""
    return [
        (f.kickoff - timedelta(minutes=lead), b.max_age)
        for f in games
        for b in manifest.coverage
        for lead in range(b.min_lead_minutes, b.max_lead_minutes + 1)
    ]


class TestPlan:
    @pytest.mark.parametrize("seed", range(5))
    def test_every_decision_minute_has_a_fresh_enough_call(
        self, manifest: Manifest, seed: int
    ) -> None:
        games = random_games(seed, 30)
        times = [call.time for call in plan(manifest, games)]

        for decision, age in decisions(games, manifest):
            latest = times[bisect.bisect_right(times, decision) - 1]
            assert decision - age <= latest <= decision, (decision, age, latest)

    @pytest.mark.parametrize("seed", range(5))
    def test_every_call_lies_inside_each_band_it_serves(
        self, manifest: Manifest, seed: int
    ) -> None:
        games = random_games(seed, 30)
        calls = plan(manifest, games)

        for call in calls:
            for target in call.serves:
                assert target.contains(call.time), (call.time, target)
        served = {target for call in calls for target in call.serves}
        assert served == set(targets(manifest, games))

    @pytest.mark.parametrize("seed", range(20))
    def test_no_fewer_grid_calls_cover_every_decision(self, seed: int) -> None:
        small = Manifest.model_validate(manifest_data(coverage=[band(1, 20, 10), band(21, 40, 20)]))
        rng = random.Random(seed)
        base = datetime(2022, 9, 1, tzinfo=UTC) - timedelta(minutes=45)
        games = [Game(i, base + timedelta(minutes=rng.randrange(30))) for i in range(2)]
        needs = decisions(games, small)
        lo = min(d - age for d, age in needs)
        hi = max(d for d, _ in needs)
        points = sorted(
            {
                small.floor_to_grid(lo + timedelta(minutes=m))
                for m in range(int((hi - lo).total_seconds() // 60) + 1)
            }
        )
        points = [p for p in points if p >= lo]

        def covers(chosen: tuple[datetime, ...]) -> bool:
            return all(any(d - age <= p <= d for p in chosen) for d, age in needs)

        fewest = next(
            k for k in range(1, len(points) + 1) if any(map(covers, combinations(points, k)))
        )

        assert len(plan(small, games)) == fewest

    def test_calls_fall_on_the_phased_snapshot_grid(self, manifest: Manifest) -> None:
        for call in plan(manifest, random_games(0, 30)):
            if call.time >= FIVE_MINUTES_FROM:
                assert (call.time.minute % 5, call.time.second) == (0, 38)
            else:
                assert (call.time.minute % 10, call.time.second) == (5, 0)

    @pytest.mark.parametrize("seed", range(5))
    def test_no_call_is_after_a_decision_it_is_the_input_to(
        self, manifest: Manifest, seed: int
    ) -> None:
        games = random_games(seed, 30)
        times = [call.time for call in plan(manifest, games)]

        for decision, _ in decisions(games, manifest):
            index = bisect.bisect_right(times, decision) - 1
            assert index >= 0 and times[index] <= decision

    def test_a_phased_grid_takes_the_snapshot_before_the_decision_minute(self) -> None:
        single = Manifest.model_validate(manifest_data(coverage=[band(1, 10, 10)]))
        kickoff = datetime(2022, 10, 1, 14, 0, tzinfo=UTC)

        calls = plan(single, [Game(1, kickoff)])

        assert [c.time for c in calls] == [
            datetime(2022, 10, 1, 13, 45, 38, tzinfo=UTC),
            datetime(2022, 10, 1, 13, 55, 38, tzinfo=UTC),
        ]

    def test_no_call_is_planned_at_a_grid_time_the_next_step_replaced(
        self, switch_grid: Manifest
    ) -> None:
        single = switch_grid.model_copy(update={"coverage": (Band(**band(1, 120, 10)),)})
        kickoff = SWITCH.replace(second=0) + timedelta(hours=2)

        times = [c.time for c in plan(single, [Game(1, kickoff)])]

        assert times[:2] == [LAST_TEN_MINUTE, SWITCH]

    def test_games_sharing_a_kickoff_share_calls(self, manifest: Manifest) -> None:
        kickoff = datetime(2022, 10, 1, 14, 0, tzinfo=UTC)

        calls = plan(manifest, [Game(1, kickoff), Game(2, kickoff)])

        assert len(calls) == len(plan(manifest, [Game(1, kickoff)]))
        assert all({t.game.event_id for t in call.serves} == {1, 2} for call in calls)

    def test_a_max_age_shorter_than_the_grid_raises(self) -> None:
        narrow = Manifest.model_validate(manifest_data(coverage=[band(1, 30, 3)]))

        with pytest.raises(ValueError, match="no snapshot"):
            plan(narrow, [Game(1, datetime(2021, 10, 1, 19, 45, tzinfo=UTC))])

    def test_a_kickoff_between_minutes_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="not on a whole minute"):
            Game(1, datetime(2022, 10, 1, 15, 50, 30, tzinfo=UTC))

    def test_a_decision_before_the_first_snapshot_raises(self, manifest: Manifest) -> None:
        with pytest.raises(ValueError, match="before the first snapshot"):
            plan(manifest, [Game(1, datetime(2020, 6, 6, 1, 0, tzinfo=UTC))])


class TestRestrictGames:
    def test_keeps_only_the_named_games_in_order(self) -> None:
        games = [
            Game(i, datetime(2022, 9, 17, 15, tzinfo=UTC) + timedelta(days=i)) for i in (1, 2, 3)
        ]

        assert restrict_games(games, {3, 1, 99}) == [games[0], games[2]]

    def test_the_plan_serves_only_the_named_games(self, manifest: Manifest) -> None:
        kickoff = datetime(2022, 9, 17, 15, tzinfo=UTC)
        games = [Game(1, kickoff), Game(2, kickoff + timedelta(days=3))]

        calls = plan(manifest, restrict_games(games, {2}))

        assert calls
        assert {t.game.event_id for c in calls for t in c.serves} == {2}


class TestManifest:
    @pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.stem)
    def test_every_committed_manifest_plans(self, path: Path) -> None:
        committed = Manifest.load(path)
        season = next(iter(committed.seasons.values()))
        kickoff = season.start + timedelta(days=60, hours=14)

        assert plan(committed, [Game(1, kickoff)])

    @pytest.mark.parametrize("path", COMMITTED, ids=lambda p: p.stem)
    def test_every_committed_manifest_requests_the_same_prices(self, path: Path) -> None:
        committed = Manifest.load(path)
        reference = PRICE_REFERENCES[tuple(str(m) for m in committed.markets)]

        assert (committed.bookmakers, committed.regions) == (
            reference.bookmakers,
            reference.regions,
        )
        assert committed.probe.required_bookmakers == reference.probe.required_bookmakers

    @pytest.mark.parametrize("path", FULL_GRIDS, ids=lambda p: p.stem)
    def test_a_full_grid_manifest_starts_with_the_reference_close_band(self, path: Path) -> None:
        # The 5-minute top-ups and later manifests tighten the reference's 10-minute max age to 5.
        first, reference = Manifest.load(path).coverage[0], REFERENCE.coverage[0]
        assert (first.min_lead_minutes, first.max_lead_minutes) == (
            reference.min_lead_minutes,
            reference.max_lead_minutes,
        )
        assert first.max_input_age_minutes in {5, reference.max_input_age_minutes}

    @pytest.mark.parametrize(
        ("bands", "full"),
        [
            ([band(1, 6, 5)], False),
            ([band(1, 1, 5)], False),
            ([band(1, 90, 10)], True),
            ([band(1, 120, 10), band(121, 480, 60)], True),
        ],
    )
    def test_a_manifest_is_a_full_grid_unless_it_covers_only_the_last_minutes(
        self, bands: list[dict[str, int]], full: bool
    ) -> None:
        assert is_full_grid(Manifest.model_validate(manifest_data(coverage=bands))) is full

    @pytest.mark.parametrize(
        ("books", "regions", "units"),
        [(10, (), 20), (11, (), 40), (0, ("uk",), 20), (0, ("uk", "us"), 40)],
    )
    def test_units_per_call(self, books: int, regions: tuple[str, ...], units: int) -> None:
        data = manifest_data(bookmakers=[f"book{i}" for i in range(books)], regions=list(regions))
        data["probe"]["required_bookmakers"] = {}

        assert Manifest.model_validate(data).units_per_call == units

    @pytest.mark.parametrize(("books", "regions"), [([], []), (["pinnacle"], ["uk"])])
    def test_names_either_bookmakers_or_regions(self, books: list[str], regions: list[str]) -> None:
        with pytest.raises(ValidationError, match="either bookmakers or regions|probe requires"):
            Manifest.model_validate(manifest_data(bookmakers=books, regions=regions))

    @pytest.mark.parametrize("regions", [["uk", "eu"], ["us", "eu"]])
    def test_rejects_regions_that_share_book_keys(self, regions: list[str]) -> None:
        data = manifest_data(bookmakers=[], regions=regions)
        data["probe"]["required_bookmakers"] = {}

        with pytest.raises(ValidationError, match="share bookmaker keys"):
            Manifest.model_validate(data)

    @pytest.mark.parametrize("regions", [["uk"], ["us"], ["uk", "us"]])
    def test_accepts_regions_with_distinct_book_keys(self, regions: list[str]) -> None:
        data = manifest_data(bookmakers=[], regions=regions)
        data["probe"]["required_bookmakers"] = {}

        assert Manifest.model_validate(data).regions == tuple(regions)

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            ({"markets": ["h2h", "h2h"]}, "requested once"),
            ({"markets": ["1x2"]}, "markets"),
            ({"markets": ["h2h", {"key": "totals", "line": 2.5}]}, "markets"),
            ({"regions": ["mars"], "bookmakers": []}, "regions"),
            (
                {
                    "seasons": {
                        "a": {"start": "2023-01-01T00:00:00Z", "end": "2022-01-01T00:00:00Z"}
                    }
                },
                "at or after its end",
            ),
            (
                {
                    "seasons": {
                        "a": {"start": "2022-01-01T00:00:00Z", "end": "2023-01-01T00:00:00Z"},
                        "b": {"start": "2022-06-01T00:00:00Z", "end": "2023-06-01T00:00:00Z"},
                    }
                },
                "overlap",
            ),
        ],
    )
    def test_rejects_an_invalid_request(self, overrides: dict[str, Any], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            Manifest.model_validate(manifest_data(**overrides))

    @pytest.mark.parametrize(
        ("markets", "probe", "message"),
        [
            (None, {"min_game_lead_hours": 11}, "game lead"),
            (None, {"required_bookmakers": {"h2h": ["pinnacle"]}}, "unrequested books"),
            (
                ["h2h"],
                {"required_bookmakers": {"totals": ["book0"]}},
                "unrequested market",
            ),
            (None, {"snapshots": ["2023-09-16T10:00:00Z"]}, "outside every season"),
            (None, {"snapshots": ["2020-01-01T00:00:00Z"]}, "outside every season"),
            (None, {"snapshots": ["2022-09-17T10:00:00Z"]}, "off the grid"),
            (None, {"snapshots": ["2022-09-17T09:55:37Z"]}, "off the grid"),
        ],
    )
    def test_the_probe_matches_the_request(
        self, markets: list[str] | None, probe: dict[str, Any], message: str
    ) -> None:
        data = manifest_data(**({"markets": markets} if markets else {}))
        data["probe"] = data["probe"] | probe

        with pytest.raises(ValidationError, match=message):
            Manifest.model_validate(data)

    @pytest.mark.parametrize(
        ("coverage", "message"),
        [
            ([band(1, 60, 10), band(60, 120, 30)], "overlap"),
            ([band(1, 60, 10), band(30, 40, 5)], "overlap"),
            ([band(60, 1, 10)], "after max lead"),
        ],
    )
    def test_rejects_invalid_coverage(self, coverage: list[dict[str, int]], message: str) -> None:
        with pytest.raises(ValidationError, match=message):
            Manifest.model_validate(manifest_data(coverage=coverage))

    def test_grid_step_is_the_interval_in_force(self, manifest: Manifest) -> None:
        assert manifest.grid_step_at(FIVE_MINUTES_FROM - timedelta(minutes=1)) == timedelta(
            minutes=10
        )
        assert manifest.grid_step_at(FIVE_MINUTES_FROM) == timedelta(minutes=5)

    @pytest.mark.parametrize(
        ("snapshot", "requested"),
        [
            (
                datetime(2022, 9, 17, 9, 55, 38, tzinfo=UTC),
                datetime(2022, 9, 17, 9, 58, 8, tzinfo=UTC),
            ),
            (datetime(2021, 9, 18, 9, 55, tzinfo=UTC), datetime(2021, 9, 18, 10, 0, tzinfo=UTC)),
        ],
    )
    def test_a_snapshot_is_requested_half_its_step_later(
        self, manifest: Manifest, snapshot: datetime, requested: datetime
    ) -> None:
        assert manifest.request_time(snapshot) == requested

    def test_a_grid_time_within_a_minute_of_the_next_step_is_that_steps_start(
        self, switch_grid: Manifest
    ) -> None:
        assert switch_grid.floor_to_grid(SWITCH - timedelta(seconds=1)) == LAST_TEN_MINUTE
        assert switch_grid.previous_grid_time(SWITCH) == LAST_TEN_MINUTE
        assert switch_grid.next_grid_time(LAST_TEN_MINUTE) == SWITCH
        assert switch_grid.next_grid_time(SWITCH - timedelta(seconds=30)) == SWITCH

    @pytest.mark.parametrize(
        ("step_start", "kept"),
        [("2022-09-01T00:06:00Z", True), ("2022-09-01T00:05:59Z", False)],
    )
    def test_a_grid_time_a_minute_or_more_before_the_next_step_stays(
        self, step_start: str, kept: bool
    ) -> None:
        grid_time = datetime(2022, 9, 1, 0, 5, tzinfo=UTC)
        manifest = Manifest.model_validate(
            manifest_data(
                snapshot_grid=[
                    {"start": "2020-06-06T00:05:00Z", "step_minutes": 10},
                    {"start": step_start, "step_minutes": 5},
                ],
                probe=manifest_data()["probe"] | {"snapshots": [step_start]},
            )
        )

        assert (manifest.floor_to_grid(grid_time) == grid_time) is kept

    def test_grid_step_before_the_first_snapshot_raises(self, manifest: Manifest) -> None:
        with pytest.raises(ValueError, match="before the first snapshot"):
            manifest.grid_step_at(datetime(2020, 1, 1, tzinfo=UTC))

    def test_band_cuts_drop_one_band_each(self, manifest: Manifest) -> None:
        cuts = manifest.band_cuts()

        assert [b.min_lead_minutes for b, _ in cuts] == [1, 61, 181]
        for cut_band, rest in cuts:
            assert rest is not None
            assert cut_band not in rest.coverage
            assert len(rest.coverage) == 2

    def test_the_only_band_cuts_to_none(self) -> None:
        single = Manifest.model_validate(manifest_data(coverage=[band(1, 60, 10)]))

        assert [rest for _, rest in single.band_cuts()] == [None]


class TestLoadGames:
    async def test_loads_the_seasons_final_events_of_the_sport(self, test_session) -> None:
        season = Season(
            start=datetime(2022, 7, 1, tzinfo=UTC), end=datetime(2023, 7, 1, tzinfo=UTC)
        )
        rows = [
            (1, "soccer_epl", datetime(2022, 8, 6, 14, 0, tzinfo=UTC), EventStatus.FINAL),
            (2, "soccer_epl", datetime(2022, 8, 6, 11, 30, tzinfo=UTC), EventStatus.FINAL),
            (3, "soccer_epl", datetime(2022, 8, 7, 14, 0, tzinfo=UTC), EventStatus.SCHEDULED),
            (4, "baseball_mlb", datetime(2022, 8, 6, 18, 0, tzinfo=UTC), EventStatus.FINAL),
            (5, "soccer_epl", datetime(2023, 7, 1, 0, 0, tzinfo=UTC), EventStatus.FINAL),
            (6, "soccer_epl", datetime(2022, 7, 1, 0, 0, tzinfo=UTC), EventStatus.FINAL),
        ]
        for event_id, sport, kickoff, status in rows:
            await add_event(
                test_session,
                Event(
                    id=event_id,
                    sport_key=sport,
                    sport_title=sport,
                    commence_time=kickoff,
                    home_team=f"Home {event_id}",
                    away_team=f"Away {event_id}",
                    status=status,
                ),
            )

        games = await load_games(test_session, "soccer_epl", season)

        assert [f.event_id for f in games] == [6, 2, 1]
