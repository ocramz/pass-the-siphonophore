"""From paired runs to costs: per-run outcomes, paired differences and their intervals.

The *cost* of a refusal on an outcome is ``variant - baseline`` on the same
seed. Outcomes about "the refuser" compare the refusing member with the same
member in the all-glowing baseline, so they say what the refusal did to that
member, not how members differ.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .experiment import PairedBatch, Variant

FloatArray = npt.NDArray[np.float64]

#: Outcomes measured on every run, with what each one means.
OUTCOMES: dict[str, str] = {
    "time_to_shelter": "s until every survivor was sheltered (the full run if never)",
    "colony_sheltered": "members alive and sheltered at the end, out of five",
    "colony_alive": "members alive at the end, out of five",
    "refuser_sheltered": "chance the refusing member ends alive and sheltered",
    "refuser_alive": "chance the refusing member is alive at the end",
    "refuser_alone_time": "s the refusing member spent strained with nobody holding it",
    "others_sheltered": "the other four members alive and sheltered at the end",
    "others_alive": "the other four members alive at the end",
    "others_alone_time": "s the other four spent strained with nobody holding them, summed",
    "mean_sync": "how in step the colony was while travelling, 0..1",
    "mean_knowledge": "Thrusters' confidence in the way while travelling, 0..1",
    "mean_light": "mean light per member while travelling",
    "strikes": "hunter strikes on the colony",
}

#: Normal quantile for a two-sided 95% interval.
Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    """A mean with a 95% confidence interval over seeds."""

    mean: float
    low: float
    high: float
    n: int


def estimate(samples: FloatArray) -> Estimate:
    """Mean and normal-approximation 95% interval of independent per-seed samples."""
    values = np.asarray(samples, dtype=np.float64)
    values = values[np.isfinite(values)]
    n = values.size
    if n == 0:
        return Estimate(np.nan, np.nan, np.nan, 0)
    mean = float(values.mean())
    half = Z95 * float(values.std(ddof=1)) / np.sqrt(n) if n > 1 else np.nan
    return Estimate(mean, mean - half, mean + half, n)


def _travelling_mean(batch: PairedBatch, metric: str) -> FloatArray:
    """Time-average of a trace over each run's journey (up to its arrival)."""
    trace = batch.traces[metric]
    on_the_way = batch.time[None, None, :] <= batch.time_to_shelter()[..., None]
    total = np.where(on_the_way & np.isfinite(trace), trace, 0.0).sum(axis=-1)
    count = (on_the_way & np.isfinite(trace)).sum(axis=-1)
    mean: FloatArray = np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
    return mean


def outcomes_for_member(batch: PairedBatch, member: int) -> dict[str, FloatArray]:
    """Every :data:`OUTCOMES` value for every run, with ``member`` as "the refuser".

    Returns ``(V, S)`` arrays. For the baseline (and any variant), the
    refuser-specific outcomes describe ``member``.
    """
    others = [m for m in range(batch.alive.shape[-1]) if m != member]
    return {
        "time_to_shelter": batch.time_to_shelter(),
        "colony_sheltered": batch.sheltered.sum(axis=-1).astype(np.float64),
        "colony_alive": batch.alive.sum(axis=-1).astype(np.float64),
        "refuser_sheltered": batch.sheltered[..., member].astype(np.float64),
        "refuser_alive": batch.alive[..., member].astype(np.float64),
        "refuser_alone_time": batch.alone_time[..., member],
        "others_sheltered": batch.sheltered[..., others].sum(axis=-1).astype(np.float64),
        "others_alive": batch.alive[..., others].sum(axis=-1).astype(np.float64),
        "others_alone_time": batch.alone_time[..., others].sum(axis=-1),
        "mean_sync": _travelling_mean(batch, "sync"),
        "mean_knowledge": _travelling_mean(batch, "knowledge"),
        "mean_light": _travelling_mean(batch, "light"),
        "strikes": batch.strikes.astype(np.float64),
    }


@dataclass(frozen=True)
class PairedOutcome:
    """One outcome of one variant next to the baseline, seed by seed."""

    variant: Variant
    outcome: str
    baseline: FloatArray  # (S,)
    refusal: FloatArray  # (S,)

    @property
    def delta(self) -> FloatArray:
        """The cost of the refusal on each seed (variant minus baseline)."""
        return self.refusal - self.baseline


def paired_outcomes(batch: PairedBatch) -> Iterator[PairedOutcome]:
    """Every outcome of every refusing variant, paired with the baseline on each seed."""
    by_member: dict[int, dict[str, FloatArray]] = {}
    for v, variant in enumerate(batch.variants):
        if variant.refuser is None:
            continue
        if variant.refuser not in by_member:
            by_member[variant.refuser] = outcomes_for_member(batch, variant.refuser)
        values = by_member[variant.refuser]
        for name in OUTCOMES:
            yield PairedOutcome(variant, name, values[name][0], values[name][v])


def pooled(pairs: Sequence[PairedOutcome]) -> FloatArray:
    """Average several paired costs seed by seed (e.g. over refusers), keeping seeds independent."""
    return np.mean(np.stack([pair.delta for pair in pairs]), axis=0)


def trace_delta(batch: PairedBatch, metric: str, variants: Sequence[int]) -> FloatArray:
    """Per-seed difference of a trace from the baseline, averaged over ``variants``.

    Returns a (seeds, samples) array.
    """
    base = batch.traces[metric][0]
    return np.mean(np.stack([batch.traces[metric][v] - base for v in variants]), axis=0)


def band(samples: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean and 95% interval over seeds (axis 0) of a (seeds, samples) array."""
    finite = np.isfinite(samples)
    n = finite.sum(axis=0)
    mean = np.divide(
        np.where(finite, samples, 0.0).sum(axis=0),
        n,
        out=np.full(samples.shape[1:], np.nan),
        where=n > 0,
    )
    centred = np.where(finite, samples - mean, 0.0)
    var = np.divide((centred**2).sum(axis=0), n - 1, out=np.full_like(mean, np.nan), where=n > 1)
    half = Z95 * np.sqrt(var) / np.sqrt(np.maximum(n, 1))
    return mean, mean - half, mean + half
