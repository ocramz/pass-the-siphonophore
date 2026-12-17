"""The three studies, and the data files they write.

``journey``
    Every member in turn refuses in each of three ways, in a chain and in free
    swimmers, in calm water and with hunters about. Time series and outcomes.
``channels``
    The same refusals with one channel at a time made blind to light, to see
    which channel carries the cost.
``danger``
    A sweep over hunter rate and leak strength: where, if anywhere, does
    darkness pay, and for whom?

A fourth study, ``colony`` (in :mod:`glowsim.colony`), has groups refuse
together, up to the whole colony.

Each study writes, under ``data/``:

* ``<study>_runs.csv.gz``: one row per run, with every member's fate;
* ``<study>_costs.csv``: the paired cost of each refusal on each outcome, with a
  95% interval, per refuser and pooled over refusers (``refuser = any``);
* ``journey_traces.csv`` (journey only): the cost over time.
"""

from __future__ import annotations

import csv
import gzip
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import partial
from itertools import product
from pathlib import Path
from typing import TypeVar

import numpy as np

from .analysis import (
    OUTCOMES,
    PairedOutcome,
    band,
    estimate,
    outcomes_for_member,
    paired_outcomes,
    pooled,
    trace_delta,
)
from .experiment import PairedBatch, position_name, run_paired, variants_for
from .params import Body, Mechanisms, Params, Role, Scenario
from .stances import REFUSALS

Row = dict[str, object]
Result = TypeVar("Result")

#: Calm water and water with hunters, as used by the journey and channels studies.
CALM = 0.0
HUNTED = 2.0  # hunter arrivals per minute

#: Trace metrics written for the journey study.
JOURNEY_METRICS = ("progress", "sheltered", "knowledge", "sync", "light", "strain", "alarm")


@dataclass(frozen=True)
class Condition:
    """One scenario of a study, as plain values that are easy to write and to pickle."""

    body: str
    leak: float
    hunter_rate: float
    blind: str = "none"  # the channel made blind to light, or "none"

    def scenario(self) -> Scenario:
        mechanisms = Mechanisms() if self.blind == "none" else Mechanisms().without(self.blind)
        return Scenario(Body(self.body), self.leak, self.hunter_rate, mechanisms)


@dataclass
class ConditionResult:
    """The rows one condition contributes to each output file."""

    runs: list[Row]
    costs: list[Row]
    traces: list[Row]


# ---------------------------------------------------------------- formatting


def _fmt(value: object) -> object:
    """Round floats to four significant figures and write flags as 1/0, to keep files small."""
    if isinstance(value, bool | np.bool_):
        return int(value)
    if isinstance(value, float | np.floating):
        return "" if not np.isfinite(value) else float(f"{float(value):.4g}")
    if isinstance(value, np.integer):
        return value.item()
    return value


def write_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    """Write rows as CSV, gzip-compressed when the name ends in ``.gz``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "wt", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: _fmt(value) for key, value in row.items()} for row in rows)


# ------------------------------------------------------------ rows per batch


def _run_rows(batch: PairedBatch, condition: Condition) -> list[Row]:
    """One row per run: the variant, the seed, colony outcomes and every member's fate."""
    roles = batch.scenario.params.roles
    colony = colony_outcomes(batch)
    rows: list[Row] = []
    for v, variant in enumerate(batch.variants):
        for s, seed in enumerate(batch.seeds):
            row: Row = {
                **asdict(condition),
                "refuser": _refuser(variant.refuser, roles),
                "stance": variant.stance.value,
                "seed": seed,
            }
            row.update({name: values[v, s] for name, values in colony.items()})
            for m in range(len(roles)):
                row[f"alive_{m}"] = batch.alive[v, s, m]
                row[f"sheltered_{m}"] = batch.sheltered[v, s, m]
                row[f"alone_{m}"] = batch.alone_time[v, s, m]
            rows.append(row)
    return rows


def colony_outcomes(batch: PairedBatch) -> dict[str, np.ndarray]:
    """Outcomes that do not depend on who refuses, for every run, as (V, S) arrays."""
    every = outcomes_for_member(batch, 0)
    keep = (
        "time_to_shelter",
        "colony_sheltered",
        "colony_alive",
        "mean_sync",
        "mean_knowledge",
        "mean_light",
        "strikes",
    )
    result = {name: every[name] for name in keep}
    result["hunters"] = batch.hunters.astype(np.float64)
    return result


def _refuser(member: int | None, roles: Sequence[Role]) -> str:
    """The refuser's readable name, or ``none`` for the all-glowing baseline."""
    return "none" if member is None else position_name(member, roles)


def _cost_rows(batch: PairedBatch, condition: Condition) -> list[Row]:
    """Paired cost of each refusal on each outcome, per refuser and pooled over refusers."""
    roles = batch.scenario.params.roles
    pairs = list(paired_outcomes(batch))
    rows: list[Row] = []

    def row(
        refuser: str,
        stance: str,
        outcome: str,
        base: np.ndarray,
        refusal: np.ndarray,
        delta: np.ndarray,
    ) -> Row:
        cost = estimate(delta)
        return {
            **asdict(condition),
            "refuser": refuser,
            "stance": stance,
            "outcome": outcome,
            "baseline": float(np.nanmean(base)),
            "refusal": float(np.nanmean(refusal)),
            "cost": cost.mean,
            "cost_low": cost.low,
            "cost_high": cost.high,
            "seeds": cost.n,
        }

    for pair in pairs:
        rows.append(
            row(
                _refuser(pair.variant.refuser, roles),
                pair.variant.stance.value,
                pair.outcome,
                pair.baseline,
                pair.refusal,
                pair.delta,
            )
        )

    # Pooled over refusers: "one member, chosen at random, refuses".
    groups: dict[tuple[str, str], list[PairedOutcome]] = {}
    for pair in pairs:
        groups.setdefault((pair.variant.stance.value, pair.outcome), []).append(pair)
    for (stance, outcome), members in groups.items():
        base = np.mean(np.stack([m.baseline for m in members]), axis=0)
        refusal = np.mean(np.stack([m.refusal for m in members]), axis=0)
        rows.append(row("any", stance, outcome, base, refusal, pooled(members)))
    return rows


def _trace_rows(batch: PairedBatch, condition: Condition) -> list[Row]:
    """The cost over time for each stance, pooled over refusers, plus the baseline itself."""
    rows: list[Row] = []
    times = batch.time
    for metric in JOURNEY_METRICS:
        base_mean, base_low, base_high = band(batch.traces[metric][0])
        for k, t in enumerate(times):
            rows.append(
                {
                    **asdict(condition),
                    "stance": "glow",
                    "metric": metric,
                    "t": t,
                    "value": base_mean[k],
                    "low": base_low[k],
                    "high": base_high[k],
                }
            )
        for stance in REFUSALS:
            chosen = [
                v
                for v, var in enumerate(batch.variants)
                if var.stance is stance and var.refuser is not None
            ]
            mean, low, high = band(trace_delta(batch, metric, chosen))
            for k, t in enumerate(times):
                rows.append(
                    {
                        **asdict(condition),
                        "stance": stance.value,
                        "metric": metric,
                        "t": t,
                        "value": mean[k],
                        "low": low[k],
                        "high": high[k],
                    }
                )
    return rows


def _run_condition(condition: Condition, seeds: int, with_traces: bool) -> ConditionResult:
    """Run one condition with every refuser and refusal, and reduce it to rows."""
    members = Params().members
    batch = run_paired(condition.scenario(), variants_for(REFUSALS, range(members)), range(seeds))
    return ConditionResult(
        runs=_run_rows(batch, condition),
        costs=_cost_rows(batch, condition),
        traces=_trace_rows(batch, condition) if with_traces else [],
    )


def run_all(
    job: Callable[[Condition], Result], conditions: Iterable[Condition], workers: int | None
) -> list[Result]:
    """Run ``job`` on every condition in parallel, one process per condition, keeping order.

    ``job`` must be picklable: a module-level function, or a ``partial`` of one.
    """
    conditions = list(conditions)
    workers = workers or min(len(conditions), os.cpu_count() or 1)
    if workers <= 1:
        return [job(c) for c in conditions]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, c) for c in conditions]
        results = []
        for condition, future in zip(conditions, futures, strict=True):
            results.append(future.result())
            print(f"  done: {condition.scenario().label()}", flush=True)
        return results


def _save(name: str, results: Sequence[ConditionResult], data: Path) -> None:
    write_rows(data / f"{name}_runs.csv.gz", [r for res in results for r in res.runs])
    write_rows(data / f"{name}_costs.csv", [r for res in results for r in res.costs])
    traces = [r for res in results for r in res.traces]
    if traces:
        write_rows(data / f"{name}_traces.csv", traces)


# ------------------------------------------------------------------ studies


def journey(data: Path, seeds: int = 300, workers: int | None = None) -> None:
    """Every refusal, in both bodies, in calm water and with hunters about."""
    conditions = [Condition(body.value, 1.0, rate) for body, rate in product(Body, (CALM, HUNTED))]
    job = partial(_run_condition, seeds=seeds, with_traces=True)
    _save("journey", run_all(job, conditions, workers), data)


#: Channels that can be made blind to light. ``alarm`` only matters with hunters.
CHANNELS = ("relay", "rhythm", "care", "alarm", "suppression")


def channels(data: Path, seeds: int = 200, workers: int | None = None) -> None:
    """The cost of refusal with each channel in turn made blind to light (chain body)."""
    conditions = [
        Condition(Body.CHAIN.value, 1.0, rate, blind)
        for rate in (CALM, HUNTED)
        for blind in ("none", *CHANNELS)
        if not (rate == CALM and blind == "alarm")
    ]
    job = partial(_run_condition, seeds=seeds, with_traces=False)
    _save("channels", run_all(job, conditions, workers), data)


#: The danger sweep's axes.
HUNTER_RATES = (0.0, 0.5, 1.0, 2.0, 4.0)
LEAKS = (0.0, 0.5, 1.0, 1.5, 2.0)


def danger(data: Path, seeds: int = 200, workers: int | None = None) -> None:
    """Sweep hunter rate and leak strength, in both bodies."""
    conditions = [
        Condition(body.value, leak, rate)
        for body in Body
        for leak in LEAKS
        for rate in HUNTER_RATES
    ]
    job = partial(_run_condition, seeds=seeds, with_traces=False)
    _save("danger", run_all(job, conditions, workers), data)


STUDIES = {"journey": journey, "channels": channels, "danger": danger}

__all__ = [
    "HUNTER_RATES",
    "LEAKS",
    "OUTCOMES",
    "STUDIES",
    "Condition",
    "channels",
    "colony_outcomes",
    "danger",
    "journey",
    "run_all",
    "write_rows",
]
