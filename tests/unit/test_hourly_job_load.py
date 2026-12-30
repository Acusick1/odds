"""/perf's hourly job load: busy minutes per hour of day, by job family, averaged over the days."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from odds_core.job_specs import JobFamily
from odds_lambda.scheduling.jobs import job_family
from odds_web.perf import FAMILY_LABELS, hourly_load

END = datetime(2026, 12, 2, tzinfo=UTC)
DAY = END - timedelta(days=1)


def at(hour: int, minute: int = 0, day: datetime = DAY) -> datetime:
    return day + timedelta(hours=hour, minutes=minute)


class TestJobFamily:
    @pytest.mark.parametrize(
        ("job", "family"),
        [
            ("fetch-oddsportal-epl", JobFamily.ODDSPORTAL),
            ("fetch-betfair-exchange-nba", JobFamily.BETFAIR),
            ("fetch-polymarket-odds-epl", JobFamily.POLYMARKET),
            ("check-health", JobFamily.OTHER),
            ("run-candidates-mlb", JobFamily.OTHER),
            ("a-retired-job", JobFamily.OTHER),
        ],
    )
    def test_a_job_belongs_to_the_family_of_the_resource_it_queues_on(
        self, job: str, family: JobFamily
    ) -> None:
        assert job_family(job) is family


class TestHourlyLoad:
    def test_overlapping_runs_of_one_family_count_once(self) -> None:
        load = hourly_load(
            [
                ("fetch-betfair-exchange-epl", at(10), at(10, 20)),
                ("fetch-betfair-exchange-nba", at(10, 10), at(10, 30)),
            ],
            END,
            days=1,
        )

        assert load[10].busy_minutes[JobFamily.BETFAIR] == pytest.approx(30)
        assert load[10].total_minutes == pytest.approx(30)

    def test_overlapping_runs_of_other_jobs_each_count(self) -> None:
        load = hourly_load(
            [
                ("check-health", at(10), at(10, 20)),
                ("run-candidates-epl", at(10, 10), at(10, 30)),
            ],
            END,
            days=1,
        )

        assert load[10].busy_minutes[JobFamily.OTHER] == pytest.approx(40)

    def test_hours_are_utc_whatever_the_runs_timezone(self) -> None:
        plus_two = timezone(timedelta(hours=2))

        load = hourly_load(
            [("check-health", at(10).astimezone(plus_two), at(10, 6).astimezone(plus_two))],
            END,
            days=1,
        )

        assert load[10].busy_minutes[JobFamily.OTHER] == pytest.approx(6)

    def test_overlapping_runs_of_different_families_each_count(self) -> None:
        load = hourly_load(
            [
                ("fetch-polymarket-odds-epl", at(10), at(10, 20)),
                ("fetch-betfair-exchange-epl", at(10), at(10, 20)),
            ],
            END,
            days=1,
        )

        assert load[10].busy_minutes[JobFamily.POLYMARKET] == pytest.approx(20)
        assert load[10].busy_minutes[JobFamily.BETFAIR] == pytest.approx(20)
        assert load[10].total_minutes == pytest.approx(40)

    def test_a_run_across_the_hour_is_split_between_the_hours(self) -> None:
        load = hourly_load([("check-health", at(11, 50), at(12, 10))], END, days=1)

        assert load[11].busy_minutes[JobFamily.OTHER] == pytest.approx(10)
        assert load[12].busy_minutes[JobFamily.OTHER] == pytest.approx(10)

    def test_each_hour_is_averaged_over_the_days(self) -> None:
        runs = [
            ("fetch-polymarket-odds-nba", at(3, day=day), at(3, 21, day=day))
            for day in (DAY, DAY - timedelta(days=2))
        ]

        load = hourly_load(runs, END, days=7)

        assert load[3].busy_minutes[JobFamily.POLYMARKET] == pytest.approx(42 / 7)

    def test_time_outside_the_window_is_not_counted(self) -> None:
        start = END - timedelta(days=1)

        load = hourly_load(
            [
                (
                    "fetch-betfair-exchange-epl",
                    start - timedelta(minutes=30),
                    start + timedelta(minutes=5),
                )
            ],
            END,
            days=1,
        )

        assert sum(h.total_minutes for h in load) == pytest.approx(5)

    def test_every_hour_of_the_day_is_listed_in_order_with_every_family(self) -> None:
        load = hourly_load([], END, days=7)

        assert [h.hour for h in load] == list(range(24))
        assert all(set(h.busy_minutes) == set(FAMILY_LABELS) for h in load)
        assert all(h.total_minutes == 0 for h in load)

    def test_a_retired_jobs_family_is_left_out(self) -> None:
        load = hourly_load([("fetch-oddsportal-epl", at(10), at(10, 20))], END, days=1)

        assert sum(h.total_minutes for h in load) == 0
