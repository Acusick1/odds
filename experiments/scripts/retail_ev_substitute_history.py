"""Whether the 2021-24 football seasons, labelled with the backtest substitute close, help the
retail-EV residual arm of the dense-backfill run (#1037).

Development data only, so nothing here is a keep-bar result. Arm (a) is the dense-backfill run
of #971 (`retail_ev_dense_backfill`): its rows, ADR-0012 close, tuning range, scoring blocks,
seeds and martingale baseline. Arm (b) refits each of arm (a)'s scoring blocks on the same
training rows plus every row of the 18 leagues' development events kicking off from
``HISTORY_START`` to ``HISTORY_END``, built on the same grid but labelled with
`odds_core.close.backtest_close` (the ADR-0012 close, else the substitute). Arm (b) keeps each
seed's hyperparameters from arm (a)'s tuning, so the two arms differ only in their training rows.

Both arms are scored on arm (a)'s scored rows, all of which carry an ADR-0012 close; no
substitute-labelled row is ever scored. The script writes each arm's keep-bar metrics against
the baseline and the difference (b) − (a), all with event-clustered bootstrap CIs, overall, by
league tier, horizon, both together, and league, with fold diagnostics and the history's rows.

Usage:
    uv run python experiments/scripts/retail_ev_substitute_history.py
    uv run python experiments/scripts/retail_ev_substitute_history.py --n-trials 3 --n-boot 200
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd
from odds_analytics.retail_ev import DECISION_WINDOW, HORIZON_BUCKET_LABELS, fit_retail_ev
from odds_analytics.retail_ev_metrics import mse_gain, pick_ev_gain, weighted_mse
from odds_analytics.training.config import RetailEvArm
from retail_ev_dense_backfill import (
    EXPERIMENTS_DIR,
    SEEDS,
    TIERS,
    TUNING_BLOCKS,
    TUNING_END,
    EventIndex,
    Fold,
    RunData,
    _params,
    build_data,
    data_fingerprint,
    development_events,
    load_data,
    score_seed,
    walk_forward,
)
from retail_ev_dense_backfill import SCORING_BLOCKS as NATIVE_SCORING_BLOCKS
from retail_ev_price_only import METRIC_SCALE, _est, git_dirty, git_sha

OUTPUT_DIR = EXPERIMENTS_DIR / "results" / "retail_ev_substitute_history"
HISTORY_CACHE_PATH = EXPERIMENTS_DIR / "cache" / "retail_ev_substitute_history.pkl"
# Each seed's scored predictions per arm, so an interrupted run repeats no finished fits.
CHECKPOINT_DIR = EXPERIMENTS_DIR / "cache" / "retail_ev_substitute_history_runs"
NATIVE_SUMMARY = EXPERIMENTS_DIR / "results" / "retail_ev_dense_backfill" / "summary.json"

HISTORY_START = date(2021, 7, 1)
HISTORY_END = date(2024, 6, 30)

ARM_A: tuple[str, ...] = tuple(f"a_s{s}" for s in SEEDS)
ARM_B: tuple[str, ...] = tuple(f"b_s{s}" for s in SEEDS)
PREDICTIONS: tuple[str, ...] = ("baseline", "shrinkage", *ARM_A, *ARM_B)
CHALLENGERS: tuple[str, ...] = PREDICTIONS[1:]


async def load_history(refresh: bool) -> RunData:
    if HISTORY_CACHE_PATH.exists() and not refresh:
        return cast(RunData, pd.read_pickle(HISTORY_CACHE_PATH))
    events = await development_events(HISTORY_START, HISTORY_END)
    print(f"{len(events)} history events")
    data = await build_data(events, substitute=True)
    HISTORY_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(data, HISTORY_CACHE_PATH)
    return data


@dataclass(frozen=True)
class History:
    """The history rows arm (b) trains on, and what the outputs record of them."""

    X: np.ndarray
    y: np.ndarray
    w_loss: np.ndarray
    counts: pd.DataFrame
    record: dict[str, Any]


def history_arrays(data: RunData) -> History:
    rows = data.rows
    return History(
        X=data.X,
        y=data.y.astype(np.float32),
        w_loss=rows["w_loss"].to_numpy(),
        counts=history_counts(data),
        record={
            "data_sha256": data_fingerprint(data),
            "rows": len(rows),
            "events": int(rows["event_id"].nunique()),
            "drops": data.drops,
            "close_sources": rows.groupby("close_source")["event_id"].nunique().to_dict(),
            "first_kickoff": str(data.kickoffs.min()),
            "last_kickoff": str(data.kickoffs.max()),
        },
    )


def score_with_history(
    native: RunData, history: History, folds: list[Fold], params: dict[str, Any], label: str
) -> tuple[np.ndarray, pd.DataFrame]:
    """Arm (b): refit each fold on the history's rows and the fold's own training rows.

    One buffer holds the history's rows followed by a fold's; each fit takes a leading view
    of it, so no fold allocates its own copy of several million rows."""
    n_hist = len(history.y)
    size = n_hist + max(len(f.train) for f in folds)
    X = np.empty((size, native.X.shape[1]), dtype=native.X.dtype)
    y_train = np.empty(size, dtype=np.float32)
    w_train = np.empty(size, dtype=history.w_loss.dtype)
    X[:n_hist], y_train[:n_hist], w_train[:n_hist] = history.X, history.y, history.w_loss
    y, w = native.y, native.rows["w_loss"].to_numpy()
    preds: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    for fold in folds:
        end = n_hist + len(fold.train)
        X[n_hist:end] = native.X[fold.train]
        y_train[n_hist:end] = y[fold.train]
        w_train[n_hist:end] = w[fold.train]
        strategy = fit_retail_ev(
            X[:end],
            y_train[:end],
            w_train[:end],
            native.feature_names,
            params,
            RetailEvArm.RESIDUAL,
        )
        pred = strategy.predict(native.X[fold.val]).astype(np.float64)
        del strategy
        gc.collect()
        preds.append(pred)
        records.append(
            {
                "run": label,
                "fold": fold.index,
                "n_train_rows": end,
                "wmse_model": weighted_mse(y[fold.val], pred, w[fold.val]) * METRIC_SCALE,
            }
        )
        print(f"{label} fold {fold.index}: {records[-1]['wmse_model']:.1f}", flush=True)
    return np.concatenate(preds), pd.DataFrame(records)


def checkpointed(label: str, refresh: bool, run: Callable[[], Any]) -> Any:
    """``run()``'s result, read from the checkpoint of an earlier run unless ``refresh``."""
    path = CHECKPOINT_DIR / f"{label}.pkl"
    if path.exists() and not refresh:
        print(f"{label}: read from {path}", flush=True)
        return pd.read_pickle(path)
    result = run()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.to_pickle(result, path)
    return result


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
    # Both metrics are linear in the challenger's terms, so (b)'s gain over (a) is (b)'s gain
    # over the baseline minus (a)'s, resampled over the same events.
    for seed, a, b in zip(SEEDS, ARM_A, ARM_B, strict=True):
        pa, pb = oof[a].to_numpy(), oof[b].to_numpy()
        out |= _est(f"mse_diff_s{seed}", mse_gain(y, pb, pa, w, ev, n_boot), METRIC_SCALE)
        out |= _est(f"pick_diff_s{seed}", pick_ev_gain(y, pb, pa, we, ev, n_boot), 1.0)
    for p in PREDICTIONS:
        out[f"picks_{p}"] = int((oof[p].to_numpy() > 0).sum())
    return out


def slice_table(oof: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    horizons = [h for h in HORIZON_BUCKET_LABELS if h in set(oof["horizon"])]
    records = [{"slice": "all", "value": "all", **slice_metrics(oof, n_boot)}]
    for key, values in (
        ("tier", list(TIERS)),
        ("horizon", horizons),
        ("league", sorted(oof["league"].unique())),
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


def history_counts(history: RunData) -> pd.DataFrame:
    """The history's events, rows and weight by league, season, horizon and close source."""
    return (
        history.rows.groupby(["tier", "league", "season", "horizon", "close_source"])
        .agg(
            events=("event_id", "nunique"),
            rows=("y", "size"),
            sum_w_event=("w_event", "sum"),
            sum_w_loss=("w_loss", "sum"),
        )
        .reset_index()
    )


async def main(
    n_trials: int, n_boot: int, n_jobs: int, refresh: bool, resume: bool, output_dir: Path
) -> None:
    sha, dirty = git_sha(), git_dirty()
    output_dir.mkdir(parents=True, exist_ok=True)
    native = await load_data(refresh)
    history = history_arrays(await load_history(refresh))
    gc.collect()
    index = EventIndex(native)
    n_tuning = index.before(TUNING_END)
    tuning_folds = walk_forward(index, n_tuning // 2, n_tuning, TUNING_BLOCKS)
    scoring_folds = walk_forward(index, n_tuning, len(index), NATIVE_SCORING_BLOCKS)
    gap = np.timedelta64(int(DECISION_WINDOW.total_seconds() * 1e6), "us")
    last_history_kickoff = np.datetime64(history.record["last_kickoff"], "us")
    if last_history_kickoff > index.kickoffs[n_tuning] - gap:
        raise RuntimeError("a history event kicks off too close to the first scoring block")
    print(
        f"native {len(native.rows):,} rows, {len(index)} events; "
        f"history {history.record['rows']:,} rows, {history.record['events']} events",
        flush=True,
    )

    results_a = [
        checkpointed(
            label,
            refresh,
            lambda seed=seed: score_seed(
                native, tuning_folds, scoring_folds, seed, n_trials, n_jobs, resume
            ),
        )
        for seed, label in zip(SEEDS, ARM_A, strict=True)
    ]
    oof = native.rows.copy()
    scored = results_a[0]["preds"]["row"].to_numpy()
    for label, r in zip(ARM_A, results_a, strict=True):
        if not np.array_equal(r["preds"]["row"].to_numpy(), scored):
            raise RuntimeError("the seeds scored different rows")
        oof.loc[scored, label] = r["preds"]["model"].to_numpy()
    oof.loc[scored, "shrinkage"] = results_a[0]["preds"]["shrinkage"].to_numpy()
    oof.loc[scored, "fold"] = results_a[0]["preds"]["fold"].to_numpy()

    folds_a = pd.concat([r["folds"] for r in results_a]).replace(
        {"run": {f"residual_s{s}": a for s, a in zip(SEEDS, ARM_A, strict=True)}}
    )
    folds_b: list[pd.DataFrame] = []
    timings: dict[str, float] = {}
    for seed, label, r in zip(SEEDS, ARM_B, results_a, strict=True):
        t0 = time.monotonic()
        pred, folds, timings[label] = checkpointed(
            label,
            refresh,
            lambda seed=seed, label=label, r=r, t0=t0: (
                *score_with_history(
                    native, history, scoring_folds, _params(r["best_params"], seed, n_jobs), label
                ),
                round(time.monotonic() - t0, 1),
            ),
        )
        oof.loc[scored, label] = pred
        folds_b.append(folds)
    oof = oof.loc[scored].reset_index(drop=True)

    table = slice_table(oof, n_boot)
    table.to_csv(output_dir / "results.csv", index=False)
    history.counts.to_csv(output_dir / "history_rows.csv", index=False)
    folds_a.merge(
        pd.concat(folds_b)
        .assign(run=lambda f: f["run"].str.replace("b_", "a_"))
        .rename(columns={"n_train_rows": "n_train_rows_b", "wmse_model": "wmse_model_b"}),
        on=["run", "fold"],
    ).to_csv(output_dir / "folds.csv", index=False)

    native_summary = json.loads(NATIVE_SUMMARY.read_text())
    summary = {
        "git_sha": sha,
        "git_dirty": dirty,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "native_data_sha256": data_fingerprint(native),
        "native_data_sha256_of_971": native_summary["data_sha256"],
        "history_start": HISTORY_START.isoformat(),
        "history_end": HISTORY_END.isoformat(),
        "n_trials": n_trials,
        "resumed": resume,
        "n_boot": n_boot,
        "native": {"rows": len(native.rows), "events": len(index), "drops": native.drops},
        "history": history.record,
        "scored": {
            "events": int(oof["event_id"].nunique()),
            "rows": len(oof),
            "close_sources": oof.groupby("close_source")["event_id"].nunique().to_dict(),
        },
        "runs": [
            {
                "run": label,
                "best_trial": r["best_trial"],
                "best_tuning_cv_wmse": r["best_tuning_cv_wmse"],
                "best_params": r["best_params"],
                "tune_seconds": r["tune_seconds"],
                "score_seconds_a": r["score_seconds"],
                "score_seconds_b": timings[b],
            }
            for label, b, r in zip(ARM_A, ARM_B, results_a, strict=True)
        ],
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    print(json.dumps(summary, indent=2, default=str))
    key = table[table["slice"].isin(["all", "tier", "horizon"])]
    for kind in ("mse_gain", "pick_gain"):
        cols = [f"{kind}_{p}" for p in (*ARM_A, *ARM_B)]
        print(key[["slice", "value", *cols]].round(3).to_string(index=False))
    for kind in ("mse_diff", "pick_diff"):
        cols = [f"{kind}_s{s}{e}" for s in SEEDS for e in ("", "_ci_low", "_ci_high")]
        print(key[["slice", "value", *cols]].round(3).to_string(index=False))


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
