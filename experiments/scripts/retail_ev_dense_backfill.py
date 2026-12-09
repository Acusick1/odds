"""The retail-EV residual arm on the dense Odds API backfill of the 18 football leagues (#971).

Development data only, so nothing here is a keep-bar result. Rows are the co-timed Odds API
snapshots of each event's ``1x2`` market, each paired with the Betfair Exchange price in its
own snapshot, as `odds_analytics.candidate_model.training_rows` builds them; the label is the
ADR-0012 close (`odds_core.close.event_close`: the live Betfair close, else FDUK's), never the
backtest substitute. Each event contributes at most one snapshot per point of a fixed grid of
times before kick-off, so the backfill's five-minute steps near kick-off do not fill the rows.

Events are every development event of the 18 FDUK-closed leagues from 2024-25 on, with the
sealed windows of `odds_analytics.holdout.holdout_windows` cut out. Hyperparameters are tuned
on the events before ``TUNING_END`` on expanding walk-forward folds inside that range, then
frozen; the remaining events are scored in ``SCORING_BLOCKS`` blocks, each by a refit on every
event that kicked off at least `odds_analytics.retail_ev.DECISION_WINDOW` before the block.

Each scored row carries the martingale baseline (the exchange price at t as the close), a
constant shrinkage of it (baseline × β, β fitted by weighted least squares on the block's
training rows) and the residual arm over two seeds. The script writes the keep-bar metrics
with event-clustered bootstrap CIs by league tier, horizon and both together, by league,
season, outcome and close source, with fold diagnostics, per-event contributions, feature
importances and the trials.

Usage:
    uv run python experiments/scripts/retail_ev_dense_backfill.py
    uv run python experiments/scripts/retail_ev_dense_backfill.py --n-trials 3 --n-boot 200
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import Any, cast

import numpy as np
import optuna
import pandas as pd
import structlog
from odds_analytics.candidate_model import (
    SEARCH_SPACES,
    state_inputs,
    xgboost_params,
)
from odds_analytics.holdout import FIVE_LEAGUES, development_segments, intersecting
from odds_analytics.retail_ev import (
    DECISION_CUTOFF,
    DECISION_WINDOW,
    HORIZON_BUCKET_LABELS,
    RetailEvDataset,
    RetailEvFeatures,
    RetailEvRow,
    fit_retail_ev,
)
from odds_analytics.retail_ev_metrics import mse_gain, pick_ev_gain, weighted_mse
from odds_analytics.training.config import RetailEvArm
from odds_analytics.training.tuner import suggest_params_from_search_space
from odds_core.bookmakers import UK_RETAIL_BOOKMAKERS
from odds_core.close import (
    FDUK_CLOSED_LEAGUES,
    backtest_close,
    backtest_close_quotes,
    close_quotes,
    event_close,
)
from odds_core.database import async_session_maker
from odds_core.exchange_price import ExchangePrice
from odds_core.market_prices import market_outcomes
from odds_core.models import Event, OddsSnapshot
from odds_core.quotes import Quote, quotes
from odds_core.vocabulary import Market, Side, Source
from odds_lambda.candidate_rules import build_market_state
from odds_lambda.candidate_rules.inputs import RULE_BOOKMAKERS, SharpInput
from optuna.trial import TrialState
from retail_ev_price_only import (
    METRIC_SCALE,
    TOP_EVENTS,
    _est,
    _importances,
    _wstd,
    git_dirty,
    git_sha,
)
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import col

structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING))
optuna.logging.set_verbosity(optuna.logging.WARNING)

EXPERIMENTS_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = EXPERIMENTS_DIR / "results" / "retail_ev_dense_backfill"
CACHE_PATH = EXPERIMENTS_DIR / "cache" / "retail_ev_dense_backfill.pkl"
OPTUNA_DIR = EXPERIMENTS_DIR / "optuna"

MARKET = Market.ONE_X_TWO
# FDUK's Betfair Exchange close starts with 2024-25; July takes in the Belgian Pro League's
# early kick-offs.
START = date(2024, 7, 1)
END = date(2026, 11, 30)
TUNING_END = datetime(2024, 12, 1, tzinfo=UTC)
TUNING_BLOCKS = 4
SCORING_BLOCKS = 12
SEEDS: tuple[int, ...] = (42, 7)
EVENTS_PER_QUERY = 50

TIERS: dict[str, tuple[str, ...]] = {
    "big_six": ("soccer_epl", *FIVE_LEAGUES),
    "other_top_flights": (
        "soccer_spl",
        "soccer_netherlands_eredivisie",
        "soccer_belgium_first_div",
        "soccer_portugal_primeira_liga",
        "soccer_turkey_super_league",
        "soccer_greece_super_league",
    ),
    "second_third_tiers": (
        "soccer_england_league1",
        "soccer_england_league2",
        "soccer_germany_bundesliga2",
        "soccer_italy_serie_b",
        "soccer_spain_segunda_division",
        "soccer_france_ligue_two",
    ),
}
TIER_OF: dict[str, str] = {league: tier for tier, leagues in TIERS.items() for league in leagues}


class Drop(StrEnum):
    """Why an event gives no rows."""

    NO_CLOSE = "events_without_close"
    NO_ROWS = "events_without_rows"


@dataclass(frozen=True)
class GridPoint:
    """A decision time ``lead`` before kick-off, taking the latest co-timed snapshot at most
    ``max_age`` older than it. The ages follow the backfill manifests' coverage bands."""

    lead: timedelta
    max_age: timedelta


def _point(lead_minutes: int) -> GridPoint:
    if lead_minutes <= 120:
        max_age = 10
    elif lead_minutes <= 1440:
        max_age = 60
    else:
        max_age = 360
    return GridPoint(timedelta(minutes=lead_minutes), timedelta(minutes=max_age))


GRID: tuple[GridPoint, ...] = tuple(
    _point(m) for m in (5, 15, 30, 60, 120, 180, 360, 720, 1440, 2880, 5760, 8640)
)


@dataclass(frozen=True)
class RunData:
    X: np.ndarray
    feature_names: list[str]
    rows: pd.DataFrame
    drops: dict[str, int]

    @property
    def y(self) -> np.ndarray:
        return self.rows["y"].to_numpy()

    @property
    def event_ids(self) -> np.ndarray:
        return self.rows["event_id"].to_numpy()

    @property
    def kickoffs(self) -> np.ndarray:
        return self.rows["commence_time"].to_numpy()


async def development_events(start: date = START, end: date = END) -> list[Event]:
    """Every event of the 18 leagues kicking off on a development day in start..end."""
    events: list[Event] = []
    async with async_session_maker() as session:
        for league in FDUK_CLOSED_LEAGUES:
            for first, last in development_segments(league, start, end):
                result = await session.execute(
                    select(Event).where(
                        col(Event.sport_key) == league,
                        col(Event.commence_time)
                        >= datetime.combine(first, datetime.min.time(), UTC),
                        col(Event.commence_time)
                        < datetime.combine(last + timedelta(days=1), datetime.min.time(), UTC),
                    )
                )
                events.extend(result.scalars().all())
    events.sort(key=lambda e: (e.commence_time, e.id))
    for event in events:
        day = event.commence_time.date()
        if intersecting(event.sport_key, day, day):
            raise RuntimeError(f"event {event.id} kicks off in a sealed window")
    return events


def event_rows(
    event: Event, retail: list[Quote], label: ExchangePrice | None
) -> tuple[list[RetailEvRow], Drop | None]:
    """One event's rows at the grid points, labelled with ``label``, or none with the reason."""
    if label is None:
        return [], Drop.NO_CLOSE
    seen: set[int] = set()
    rows: list[RetailEvRow] = []
    for point in GRID:
        state = build_market_state(
            event,
            MARKET,
            retail,
            event.commence_time - point.lead,
            point.max_age,
            frozenset({SharpInput.EXCHANGE}),
            UK_RETAIL_BOOKMAKERS,
        )
        if state.snapshot_id is None or state.snapshot_id in seen:
            continue
        seen.add(state.snapshot_id)
        assert state.snapshot_time is not None
        if not (
            event.commence_time - DECISION_WINDOW
            <= state.snapshot_time
            <= event.commence_time - DECISION_CUTOFF
        ):
            continue
        rows.extend(RetailEvRow.with_close(i, label) for i in state_inputs(state))
    return rows, None if rows else Drop.NO_ROWS


def _frame(dataset: RetailEvDataset, event: Event) -> pd.DataFrame:
    rows = dataset.rows
    return pd.DataFrame(
        {
            "event_id": [r.event_id for r in rows],
            "league": event.sport_key,
            "tier": TIER_OF[event.sport_key],
            "commence_time": [r.commence_time.astimezone(UTC).replace(tzinfo=None) for r in rows],
            "season": [r.season for r in rows],
            "horizon": [r.horizon_bucket for r in rows],
            "hours_to_kickoff": [r.hours_to_kickoff for r in rows],
            "outcome": [r.outcome.value for r in rows],
            "book": [r.book for r in rows],
            "retail_decimal": [r.retail_decimal for r in rows],
            "close_source": [r.close.source.value for r in rows],
            "y": [r.target for r in rows],
            "baseline": [r.baseline for r in rows],
            "w_event": dataset.event_weights,
            "w_loss": dataset.loss_weights,
        }
    )


async def grid_snapshot_ids(session: AsyncSession, events: list[Event]) -> list[int]:
    """The Odds API snapshots of ``events`` any grid point can take: those stamped within its
    max age at or before it. Reading only these keeps the price query small."""
    result = await session.execute(
        select(
            col(OddsSnapshot.id), col(OddsSnapshot.event_id), col(OddsSnapshot.snapshot_time)
        ).where(
            col(OddsSnapshot.event_id).in_([e.id for e in events if e.id is not None]),
            col(OddsSnapshot.source) == Source.ODDS_API,
            col(OddsSnapshot.market) == MARKET,
        )
    )
    kickoffs = {e.id: e.commence_time for e in events}
    return [
        snapshot_id
        for snapshot_id, event_id, stamped in result.all()
        if any(
            kickoffs[event_id] - p.lead - p.max_age <= stamped <= kickoffs[event_id] - p.lead
            for p in GRID
        )
    ]


async def build_data(events: list[Event], substitute: bool = False) -> RunData:
    """The rows of ``events``, labelled with the ADR-0012 close, or with
    `odds_core.close.backtest_close` (the substitute where no ADR-0012 close exists) when
    ``substitute``."""
    close_rule, close_reader = (
        (backtest_close, backtest_close_quotes) if substitute else (event_close, close_quotes)
    )
    features = RetailEvFeatures(market_outcomes(MARKET))
    blocks: list[np.ndarray] = []
    frames: list[pd.DataFrame] = []
    drops = dict.fromkeys(Drop, 0)
    t0 = time.monotonic()
    for start in range(0, len(events), EVENTS_PER_QUERY):
        batch = events[start : start + EVENTS_PER_QUERY]
        async with async_session_maker() as session:
            retail_quotes = await quotes(
                session,
                [e.id for e in batch if e.id is not None],
                MARKET,
                sources=[Source.ODDS_API],
                bookmakers=RULE_BOOKMAKERS,
                sides=[Side.BACK],
                snapshot_ids=await grid_snapshot_ids(session, batch),
            )
            closes = await close_reader(session, batch, MARKET)
        by_event: dict[int, list[Quote]] = {e.id: [] for e in batch if e.id is not None}
        for q in retail_quotes:
            by_event[q.event_id].append(q)
        for event in batch:
            assert event.id is not None
            label = close_rule(closes[event.id], event.commence_time, event.sport_key, MARKET)
            rows, dropped = event_rows(event, by_event[event.id], label)
            if dropped is not None:
                drops[dropped] += 1
                continue
            blocks.append(features.matrix(rows))
            # w_event counts rows per event, so the weights of one event's rows are its own.
            frames.append(_frame(RetailEvDataset(rows=rows), event))
        if start // EVENTS_PER_QUERY % 20 == 0:
            n_rows = sum(len(b) for b in blocks)
            print(
                f"{start + len(batch)}/{len(events)} events, {n_rows:,} rows, "
                f"{time.monotonic() - t0:.0f} s",
                flush=True,
            )
    return RunData(
        X=np.concatenate(blocks),
        feature_names=features.names,
        rows=pd.concat(frames, ignore_index=True),
        drops={k.value: v for k, v in drops.items()},
    )


async def load_data(refresh: bool) -> RunData:
    if CACHE_PATH.exists() and not refresh:
        return cast(RunData, pd.read_pickle(CACHE_PATH))
    events = await development_events()
    print(f"{len(events)} development events")
    data = await build_data(events)
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(data, CACHE_PATH)
    return data


@dataclass(frozen=True)
class Fold:
    index: int
    train: np.ndarray
    val: np.ndarray
    n_train_events: int
    n_val_events: int


class EventIndex:
    """Row ranges and kick-offs of the events, in the rows' (kick-off) order."""

    def __init__(self, data: RunData) -> None:
        ids = data.event_ids
        starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
        if len(starts) != len(np.unique(ids)):
            raise ValueError("an event's rows are not contiguous")
        kickoffs = data.kickoffs[starts]
        if not (np.diff(kickoffs.astype("int64")) >= 0).all():
            raise ValueError("rows are not in kick-off order")
        self.starts = starts
        self.ends = np.r_[starts[1:], len(ids)]
        self.kickoffs = kickoffs

    def __len__(self) -> int:
        return len(self.starts)

    def rows(self, events: np.ndarray) -> np.ndarray:
        if len(events) == 0:
            return np.array([], dtype=np.int64)
        return np.concatenate([np.arange(self.starts[e], self.ends[e]) for e in events])

    def before(self, at: datetime) -> int:
        """How many events kick off before ``at``."""
        return int(np.searchsorted(self.kickoffs, np.datetime64(at.replace(tzinfo=None), "us")))


def walk_forward(index: EventIndex, first: int, stop: int, n_blocks: int) -> list[Fold]:
    """Events ``first``..``stop`` in ``n_blocks`` contiguous blocks, each trained on the earlier
    events that kicked off at least DECISION_WINDOW before the block's first event."""
    gap = np.timedelta64(int(DECISION_WINDOW.total_seconds() * 1e6), "us")
    folds: list[Fold] = []
    for i, block in enumerate(np.array_split(np.arange(first, stop), n_blocks)):
        cutoff = index.kickoffs[block[0]] - gap
        train = np.arange(block[0])[index.kickoffs[: block[0]] <= cutoff]
        folds.append(Fold(i, index.rows(train), index.rows(block), len(train), len(block)))
    return folds


def _params(trial_params: dict[str, Any], seed: int, n_jobs: int) -> dict[str, Any]:
    return {**xgboost_params(trial_params, seed), "n_jobs": n_jobs}


def _fit(data: RunData, rows: np.ndarray, params: dict[str, Any]) -> Any:
    return fit_retail_ev(
        data.X[rows],
        data.y[rows].astype(np.float32),
        data.rows["w_loss"].to_numpy()[rows],
        data.feature_names,
        params,
        RetailEvArm.RESIDUAL,
    )


def tune(
    data: RunData, folds: list[Fold], seed: int, n_trials: int, n_jobs: int, resume: bool
) -> tuple[optuna.Study, float]:
    y, w = data.y, data.rows["w_loss"].to_numpy()

    def objective(trial: optuna.Trial) -> float:
        params = _params(suggest_params_from_search_space(trial, SEARCH_SPACES), seed, n_jobs)
        scores = []
        for fold in folds:
            pred = _fit(data, fold.train, params).predict(data.X[fold.val])
            scores.append(weighted_mse(y[fold.val], pred, w[fold.val]))
        return float(np.mean(scores))

    OPTUNA_DIR.mkdir(parents=True, exist_ok=True)
    name = f"retail_ev_dense_backfill_s{seed}"
    storage = f"sqlite:///{OPTUNA_DIR / f'{name}.db'}"
    if not resume:
        try:
            optuna.delete_study(study_name=name, storage=storage)
        except KeyError:
            pass
    study = optuna.create_study(
        study_name=name,
        storage=storage,
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=seed),
        load_if_exists=resume,
    )
    # A trial left running by an interrupted run never finishes; it is failed so it is not
    # mistaken for one in progress, and the study runs only its missing trials.
    for trial in study.get_trials(deepcopy=False, states=(TrialState.RUNNING,)):
        study.tell(trial.number, state=TrialState.FAIL)
    done = len(study.get_trials(deepcopy=False, states=(TrialState.COMPLETE,)))
    t0 = time.monotonic()
    study.optimize(objective, n_trials=max(n_trials - done, 0))
    return study, time.monotonic() - t0


def fold_references(data: RunData, folds: list[Fold]) -> dict[str, float]:
    """Mean fold weighted MSE of the baseline and the shrinkage on the tuning folds."""
    y, w, b = data.y, data.rows["w_loss"].to_numpy(), data.rows["baseline"].to_numpy()
    base, shrink = [], []
    for fold in folds:
        beta = _beta(y[fold.train], b[fold.train], w[fold.train])
        base.append(weighted_mse(y[fold.val], b[fold.val], w[fold.val]))
        shrink.append(weighted_mse(y[fold.val], beta * b[fold.val], w[fold.val]))
    return {
        "n_folds": len(folds),
        "baseline_mean_fold_wmse": float(np.mean(base)),
        "shrinkage_mean_fold_wmse": float(np.mean(shrink)),
    }


def _beta(y: np.ndarray, baseline: np.ndarray, w: np.ndarray) -> float:
    return float(np.sum(w * y * baseline) / np.sum(w * baseline**2))


def score_seed(
    data: RunData,
    tuning_folds: list[Fold],
    scoring_folds: list[Fold],
    seed: int,
    n_trials: int,
    n_jobs: int,
    resume: bool,
) -> dict[str, Any]:
    """Tune on the tuning folds, then refit the best trial on every scoring fold."""
    label = f"residual_s{seed}"
    study, tune_seconds = tune(data, tuning_folds, seed, n_trials, n_jobs, resume)
    params = _params(study.best_params, seed, n_jobs)
    y, w, b = data.y, data.rows["w_loss"].to_numpy(), data.rows["baseline"].to_numpy()
    preds: list[pd.DataFrame] = []
    folds: list[dict[str, Any]] = []
    importances: list[dict[str, float]] = []
    t0 = time.monotonic()
    for fold in scoring_folds:
        strategy = _fit(data, fold.train, params)
        pred = strategy.predict(data.X[fold.val]).astype(np.float64)
        beta = _beta(y[fold.train], b[fold.train], w[fold.train])
        preds.append(
            pd.DataFrame(
                {
                    "row": fold.val,
                    "fold": fold.index,
                    "model": pred,
                    "shrinkage": beta * b[fold.val],
                }
            )
        )
        importances.append(_importances(strategy, data.feature_names))
        yv, wv, bv = y[fold.val], w[fold.val], b[fold.val]
        folds.append(
            {
                "run": label,
                "fold": fold.index,
                "n_train_events": fold.n_train_events,
                "n_train_rows": len(fold.train),
                "n_val_events": fold.n_val_events,
                "n_val_rows": len(fold.val),
                "first_val_kickoff": str(data.kickoffs[fold.val[0]]),
                "last_val_kickoff": str(data.kickoffs[fold.val[-1]]),
                "beta": beta,
                "wmse_baseline": weighted_mse(yv, bv, wv) * METRIC_SCALE,
                "wmse_shrinkage": weighted_mse(yv, beta * bv, wv) * METRIC_SCALE,
                "wmse_model": weighted_mse(yv, pred, wv) * METRIC_SCALE,
                "wstd_target": _wstd(yv, wv),
                "wstd_baseline": _wstd(bv, wv),
                "wstd_model_minus_baseline": _wstd(pred - bv, wv),
                "corr_model_baseline": float(np.corrcoef(pred, bv)[0, 1]),
            }
        )
        print(
            f"{label} fold {fold.index}: {folds[-1]['wmse_baseline']:.1f} "
            f"-> {folds[-1]['wmse_model']:.1f}",
            flush=True,
        )
    trials = study.trials_dataframe()
    trials.insert(0, "run", label)
    imp = pd.DataFrame(importances, columns=pd.Index(data.feature_names))
    return {
        "run": label,
        "best_trial": study.best_trial.number,
        "best_tuning_cv_wmse": study.best_value,
        "best_params": study.best_params,
        "tune_seconds": round(tune_seconds, 1),
        "score_seconds": round(time.monotonic() - t0, 1),
        "preds": pd.concat(preds, ignore_index=True),
        "folds": pd.DataFrame(folds),
        "trials": trials,
        "importance": pd.DataFrame(
            {
                "run": label,
                "feature": data.feature_names,
                "mean_gain_share": imp.mean().to_numpy(),
                "min_gain_share": imp.min().to_numpy(),
                "max_gain_share": imp.max().to_numpy(),
            }
        ),
    }


MODEL_LABELS: tuple[str, ...] = tuple(f"residual_s{s}" for s in SEEDS)
PREDICTIONS: tuple[str, ...] = ("baseline", "shrinkage", *MODEL_LABELS)
CHALLENGERS: tuple[str, ...] = PREDICTIONS[1:]


def slice_metrics(oof: pd.DataFrame, n_boot: int) -> dict[str, Any]:
    y, w = oof["y"].to_numpy(), oof["w_loss"].to_numpy()
    we, ev = oof["w_event"].to_numpy(), oof["event_id"].to_numpy()
    base = oof["baseline"].to_numpy()
    out: dict[str, Any] = {
        "rows": len(oof),
        "events": oof["event_id"].nunique(),
        "sum_w_event": float(we.sum()),
    }
    for p in PREDICTIONS:
        out[f"wmse_{p}"] = weighted_mse(y, oof[p].to_numpy(), w) * METRIC_SCALE
    for p in CHALLENGERS:
        pred = oof[p].to_numpy()
        out |= _est(f"mse_gain_{p}", mse_gain(y, pred, base, w, ev, n_boot), METRIC_SCALE)
        out |= _est(f"pick_gain_{p}", pick_ev_gain(y, pred, base, we, ev, n_boot), 1.0)
    for p in MODEL_LABELS:
        shrink = oof["shrinkage"].to_numpy()
        out |= _est(
            f"mse_gain_{p}_vs_shrinkage",
            mse_gain(y, oof[p].to_numpy(), shrink, w, ev, n_boot),
            METRIC_SCALE,
        )
    for p in PREDICTIONS:
        picks = oof[p].to_numpy() > 0
        out[f"picks_{p}"] = int(picks.sum())
        out[f"pick_total_ev_{p}"] = float(np.sum(we * y * picks))
    return out


def slice_table(oof: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    horizons = [h for h in HORIZON_BUCKET_LABELS if h in set(oof["horizon"])]
    records = [{"slice": "all", "value": "all", **slice_metrics(oof, n_boot)}]
    for key, values in (
        ("tier", list(TIERS)),
        ("horizon", horizons),
        ("league", sorted(oof["league"].unique())),
        ("season", sorted(oof["season"].unique())),
        ("outcome", sorted(oof["outcome"].unique())),
        ("close_source", sorted(oof["close_source"].unique())),
    ):
        for value in values:
            sub = oof[oof[key] == value]
            if len(sub):
                records.append({"slice": key, "value": value, **slice_metrics(sub, n_boot)})
    for tier in TIERS:
        for horizon in horizons:
            sub = oof[(oof["tier"] == tier) & (oof["horizon"] == horizon)]
            if len(sub):
                records.append(
                    {
                        "slice": "tier_horizon",
                        "value": f"{tier} {horizon}",
                        **slice_metrics(sub, n_boot),
                    }
                )
    return pd.DataFrame(records)


def event_contributions(oof: pd.DataFrame) -> pd.DataFrame:
    """Each event's share of the pooled weighted-MSE gain and pick-EV gain over the baseline."""
    total_w = oof["w_loss"].sum()
    se = {p: oof["w_loss"] * (oof["y"] - oof[p]) ** 2 for p in PREDICTIONS}
    frame = pd.DataFrame(
        {"event_id": oof["event_id"], "league": oof["league"], "tier": oof["tier"]}
    )
    for p in CHALLENGERS:
        frame[f"mse_gain_{p}"] = (se["baseline"] - se[p]) / total_w * METRIC_SCALE
    for p in MODEL_LABELS:
        picks = (oof[p] > 0).astype(float) - (oof["baseline"] > 0)
        frame[f"pick_gain_{p}"] = oof["w_event"] * oof["y"] * picks
    grouped = frame.groupby(["event_id", "league", "tier"], sort=False).sum()
    grouped["rows"] = oof.groupby("event_id", sort=False).size().to_numpy()
    return grouped.reset_index().sort_values(f"mse_gain_{MODEL_LABELS[0]}", ascending=False)


def concentration(contrib: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for c in [f"{kind}_{p}" for kind in ("mse_gain", "pick_gain") for p in MODEL_LABELS]:
        ranked = contrib.sort_values(c, ascending=False)
        top, bottom = ranked.head(TOP_EVENTS)[c].sum(), ranked.tail(TOP_EVENTS)[c].sum()
        total = float(ranked[c].sum())
        out[c] = {
            "total": total,
            f"top_{TOP_EVENTS}_sum": float(top),
            f"bottom_{TOP_EVENTS}_sum": float(bottom),
            f"total_without_top_and_bottom_{TOP_EVENTS}": total - float(top) - float(bottom),
            "median_event_gain": float(ranked[c].median()),
            "positive_events": int((ranked[c] > 0).sum()),
            "negative_events": int((ranked[c] < 0).sum()),
        }
    return out


def data_fingerprint(data: RunData) -> str:
    digest = hashlib.sha256()
    digest.update("\n".join(data.event_ids.astype(str).tolist()).encode())
    digest.update(np.ascontiguousarray(data.y, dtype=np.float64).tobytes())
    return digest.hexdigest()


def row_counts(data: RunData, n_tuning_rows: int) -> pd.DataFrame:
    """Events, rows and weight by range, tier and horizon, over every row."""
    rows = data.rows.assign(
        range=np.where(np.arange(len(data.rows)) < n_tuning_rows, "tuning", "scoring")
    )
    return (
        rows.groupby(["range", "tier", "season", "horizon"])
        .agg(events=("event_id", "nunique"), rows=("y", "size"), sum_w_event=("w_event", "sum"))
        .reset_index()
    )


async def main(
    n_trials: int, n_boot: int, n_jobs: int, refresh: bool, resume: bool, output_dir: Path
) -> None:
    sha, dirty = git_sha(), git_dirty()
    output_dir.mkdir(parents=True, exist_ok=True)
    data = await load_data(refresh)
    index = EventIndex(data)
    n_tuning = index.before(TUNING_END)
    tuning_folds = walk_forward(index, n_tuning // 2, n_tuning, TUNING_BLOCKS)
    scoring_folds = walk_forward(index, n_tuning, len(index), SCORING_BLOCKS)
    n_tuning_rows = int(index.starts[n_tuning])
    print(
        f"{len(data.rows):,} rows, {len(index)} events, {len(data.feature_names)} features; "
        f"tuning range {n_tuning} events, {n_tuning_rows:,} rows",
        flush=True,
    )

    results = [
        score_seed(data, tuning_folds, scoring_folds, seed, n_trials, n_jobs, resume)
        for seed in SEEDS
    ]
    oof = data.rows.copy()
    scored = results[0]["preds"]["row"].to_numpy()
    for label, r in zip(MODEL_LABELS, results, strict=True):
        if not np.array_equal(r["preds"]["row"].to_numpy(), scored):
            raise RuntimeError("the seeds scored different rows")
        oof.loc[scored, label] = r["preds"]["model"].to_numpy()
    oof.loc[scored, "shrinkage"] = results[0]["preds"]["shrinkage"].to_numpy()
    oof.loc[scored, "fold"] = results[0]["preds"]["fold"].to_numpy()
    oof = oof.loc[scored].reset_index(drop=True)

    table = slice_table(oof, n_boot)
    table.to_csv(output_dir / "results.csv", index=False)
    contrib = event_contributions(oof)
    contrib.to_csv(output_dir / "event_contributions.csv", index=False)
    row_counts(data, n_tuning_rows).to_csv(output_dir / "rows.csv", index=False)
    pd.concat([r["folds"] for r in results]).to_csv(output_dir / "folds.csv", index=False)
    pd.concat([r["trials"] for r in results]).to_csv(output_dir / "trials.csv", index=False)
    importance = pd.concat([r["importance"] for r in results])
    importance.to_csv(output_dir / "feature_importance.csv", index=False)

    seed_diff = _est(
        "gain",
        mse_gain(
            oof["y"].to_numpy(),
            oof[MODEL_LABELS[1]].to_numpy(),
            oof[MODEL_LABELS[0]].to_numpy(),
            oof["w_loss"].to_numpy(),
            oof["event_id"].to_numpy(),
            n_boot,
        ),
        METRIC_SCALE,
    )
    summary = {
        "git_sha": sha,
        "git_dirty": dirty,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": data_fingerprint(data),
        "start": START.isoformat(),
        "end": END.isoformat(),
        "grid": [
            {
                "lead_minutes": p.lead.total_seconds() / 60,
                "max_age_minutes": p.max_age.total_seconds() / 60,
            }
            for p in GRID
        ],
        "n_trials": n_trials,
        "resumed": resume,
        "n_boot": n_boot,
        "rows": len(data.rows),
        "events": len(index),
        "drops": data.drops,
        "features": data.feature_names,
        "tuning_range": {
            "end": TUNING_END.isoformat(),
            "events": n_tuning,
            "rows": n_tuning_rows,
            "folds": [
                {
                    "train_events": f.n_train_events,
                    "val_events": f.n_val_events,
                    "val_rows": len(f.val),
                }
                for f in tuning_folds
            ],
            **fold_references(data, tuning_folds),
        },
        "scored": {
            "events": int(oof["event_id"].nunique()),
            "rows": len(oof),
            "first_kickoff": str(oof["commence_time"].min()),
            "last_kickoff": str(oof["commence_time"].max()),
        },
        "runs": [
            {
                k: r[k]
                for k in (
                    "run",
                    "best_trial",
                    "best_tuning_cv_wmse",
                    "best_params",
                    "tune_seconds",
                    "score_seconds",
                )
            }
            for r in results
        ],
        f"seed_{SEEDS[1]}_minus_seed_{SEEDS[0]}_mse_gain_e6": seed_diff,
        "concentration": concentration(contrib),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(json.dumps(summary["runs"], indent=2, default=str))
    cols = ["events", "rows", *[f"wmse_{p}" for p in PREDICTIONS]]
    print(table[["slice", "value", *cols]].round(1).to_string(index=False))
    for p in CHALLENGERS:
        c = [f"mse_gain_{p}", f"mse_gain_{p}_ci_low", f"mse_gain_{p}_ci_high"]
        print(table[["slice", "value", *c]].round(2).to_string(index=False))
    for p in CHALLENGERS:
        c = [f"pick_gain_{p}", f"pick_gain_{p}_ci_low", f"pick_gain_{p}_ci_high"]
        print(table[["slice", "value", *c]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-trials", type=int, default=50)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=4)
    parser.add_argument("--refresh", action="store_true", help="rebuild the cached rows")
    parser.add_argument(
        "--resume", action="store_true", help="complete the Optuna studies of an interrupted run"
    )
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    asyncio.run(
        main(args.n_trials, args.n_boot, args.n_jobs, args.refresh, args.resume, args.output_dir)
    )
