"""The colony study: what if more than one member refuses, up to the whole colony?

The single-refusal studies leave one question open. Going dark keeps the
refuser safe from hunters while the colony pays, so why wouldn't everyone go
dark? This study runs every group of members going dark together, from one
member to all five, and the whole colony carrying Lanterns or looping Echoes.
Each is paired with the all-glowing colony on the same seeds. It asks:

**How many?**
    The cost against the number of members in the dark, averaged over which
    members they are (``colony_costs.csv``; every group on its own is in
    ``colony_group_costs.csv``).
**Would each member choose it?**
    For every member and every group already dark without it, what joining
    them does to that member (its *private gain*) and to everyone else
    (``colony_choice.csv``). If joining pays for the member while it costs the
    others more, going dark is a social dilemma: each member is tempted, and a
    colony that gives in does worse than one that glows.

Both are run across the danger study's hunter rates and leaks, in both bodies.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from functools import partial
from itertools import combinations
from pathlib import Path

import numpy as np
import numpy.typing as npt

from .analysis import PairedOutcome, estimate
from .experiment import BASELINE, PairedBatch, Variant, group_name, run_paired
from .params import Body
from .stances import Stance
from .studies import HUNTER_RATES, LEAKS, Condition, Row, colony_outcomes, run_all, write_rows

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: Outcomes of the whole colony (defined in :data:`glowsim.analysis.OUTCOMES`).
COLONY_OUTCOMES = (
    "time_to_shelter",
    "colony_sheltered",
    "colony_alive",
    "strikes",
    "mean_sync",
    "mean_knowledge",
    "mean_light",
)

#: Outcomes of each part of the colony, as a chance per member, so groups of
#: different sizes compare directly.
GROUP_OUTCOMES: dict[str, str] = {
    "refusers_sheltered": "chance each refusing member ends alive and sheltered",
    "refusers_alive": "chance each refusing member is alive at the end",
    "glowers_sheltered": "chance each member still glowing ends alive and sheltered",
    "glowers_alive": "chance each member still glowing is alive at the end",
}

#: The member fates the choice analysis weighs.
CHOICE_FATES = ("sheltered", "alive")


def colony_variants(members: int) -> tuple[Variant, ...]:
    """The baseline, every group going dark (smallest first), then all on Lanterns or Echoes."""
    everyone = tuple(range(members))
    groups = [g for k in range(1, members + 1) for g in combinations(everyone, k)]
    return (
        BASELINE,
        *(Variant(group, Stance.DARK) for group in groups),
        Variant(everyone, Stance.LANTERN),
        Variant(everyone, Stance.ECHO),
    )


# ---------------------------------------------------------------- outcomes


def _share(flags: BoolArray, members: Sequence[int]) -> FloatArray:
    """Per seed, the share of ``members`` whose flag in ``flags`` (S, N) is set; NaN for nobody."""
    if not members:
        return np.full(flags.shape[0], np.nan)
    share: FloatArray = flags[:, list(members)].mean(axis=1)
    return share


def group_outcomes(batch: PairedBatch) -> Iterator[PairedOutcome]:
    """Every outcome of every group variant, paired with the baseline on each seed.

    The baseline value of a group outcome describes the same members in the
    all-glowing colony, so the difference is what refusing did to them.
    """
    colony = colony_outcomes(batch)
    n = batch.alive.shape[-1]
    fates = {"sheltered": batch.sheltered, "alive": batch.alive}
    for v, variant in enumerate(batch.variants):
        if variant.is_baseline:
            continue
        for name in COLONY_OUTCOMES:
            yield PairedOutcome(variant, name, colony[name][0], colony[name][v])
        glowers = [m for m in range(n) if m not in variant.refusers]
        for part, members in (("refusers", variant.refusers), ("glowers", glowers)):
            for fate, flags in fates.items():
                yield PairedOutcome(
                    variant, f"{part}_{fate}", _share(flags[0], members), _share(flags[v], members)
                )


def choice_effects(batch: PairedBatch, fate: str) -> dict[int, tuple[FloatArray, FloatArray]]:
    """What one more member going dark does, by how many members are dark already.

    For every member ``m`` and every group ``A`` already dark without it, ``m``
    joining them changes ``m``'s own chance of ``fate`` (its private gain) and
    the number of everyone else with that fate (its effect on the others). For
    each size of ``A``, returns those two changes per seed, averaged over every
    such ``(m, A)``. ``fate`` is ``"sheltered"`` or ``"alive"``.
    """
    flags = (batch.sheltered if fate == "sheltered" else batch.alive).astype(np.float64)
    # Variant index of the baseline and of each dark group, keyed by who is dark.
    index = {
        variant.refusers: v
        for v, variant in enumerate(batch.variants)
        if variant.is_baseline or variant.stance is Stance.DARK
    }
    n = flags.shape[-1]
    private: dict[int, list[FloatArray]] = {}
    others: dict[int, list[FloatArray]] = {}
    for m in range(n):
        rest = [j for j in range(n) if j != m]
        for k in range(n):
            for group in combinations(rest, k):
                change = flags[index[tuple(sorted((*group, m)))]] - flags[index[group]]  # (S, N)
                private.setdefault(k, []).append(change[:, m])
                others.setdefault(k, []).append(change[:, rest].sum(axis=1))
    effects: dict[int, tuple[FloatArray, FloatArray]] = {
        k: (np.mean(private[k], axis=0), np.mean(others[k], axis=0)) for k in sorted(private)
    }
    return effects


# ------------------------------------------------------------------ rows


def _mean(values: FloatArray) -> float:
    """Mean of the finite values, NaN (without a warning) if there are none."""
    finite = values[np.isfinite(values)]
    return float(finite.mean()) if finite.size else float("nan")


def _cost(condition: Condition, outcome: str, pairs: Sequence[PairedOutcome]) -> Row:
    """The paired cost on ``outcome``, averaged seed by seed over ``pairs``."""
    base = np.mean(np.stack([p.baseline for p in pairs]), axis=0)
    refusal = np.mean(np.stack([p.refusal for p in pairs]), axis=0)
    cost = estimate(refusal - base)
    return {
        **asdict(condition),
        "outcome": outcome,
        "baseline": _mean(base),
        "refusal": _mean(refusal),
        "cost": cost.mean,
        "cost_low": cost.low,
        "cost_high": cost.high,
        "seeds": cost.n,
    }


def _cost_rows(batch: PairedBatch, condition: Condition) -> tuple[list[Row], list[Row]]:
    """Costs per group, and pooled over the groups of each size and stance."""
    roles = batch.scenario.params.roles
    groups: list[Row] = []
    by_size: dict[tuple[str, int, str], list[PairedOutcome]] = {}
    for pair in group_outcomes(batch):
        variant = pair.variant
        stance, count = variant.stance.value, len(variant.refusers)
        groups.append(
            {
                "stance": stance,
                "count": count,
                "refusers": group_name(variant.refusers, roles),
                **_cost(condition, pair.outcome, [pair]),
            }
        )
        by_size.setdefault((stance, count, pair.outcome), []).append(pair)
    pooled = [
        {"stance": stance, "count": count, **_cost(condition, outcome, pairs)}
        for (stance, count, outcome), pairs in by_size.items()
    ]
    # Put the condition first in every row, as in the other studies' files.
    first = list(asdict(condition))
    return [_reorder(r, first) for r in groups], [_reorder(r, first) for r in pooled]


def _reorder(row: Row, first: Sequence[str]) -> Row:
    return {**{key: row[key] for key in first}, **row}


def _choice_rows(batch: PairedBatch, condition: Condition) -> list[Row]:
    """Private gain, effect on the others and on the colony of one more member going dark."""
    rows: list[Row] = []
    for fate in CHOICE_FATES:
        for k, (private, others) in choice_effects(batch, fate).items():
            gain, spill, net = estimate(private), estimate(others), estimate(private + others)
            rows.append(
                {
                    **asdict(condition),
                    "fate": fate,
                    "already_dark": k,
                    "private_gain": gain.mean,
                    "private_low": gain.low,
                    "private_high": gain.high,
                    "others_effect": spill.mean,
                    "others_low": spill.low,
                    "others_high": spill.high,
                    "colony_effect": net.mean,
                    "colony_low": net.low,
                    "colony_high": net.high,
                    "seeds": gain.n,
                }
            )
    return rows


def _run_rows(batch: PairedBatch, condition: Condition) -> list[Row]:
    """One row per run: who refused and how, the colony's outcomes and each member's fate."""
    roles = batch.scenario.params.roles
    colony = colony_outcomes(batch)
    rows: list[Row] = []
    for v, variant in enumerate(batch.variants):
        for s, seed in enumerate(batch.seeds):
            row: Row = {
                **asdict(condition),
                "stance": variant.stance.value,
                "count": len(variant.refusers),
                "refusers": "none" if variant.is_baseline else group_name(variant.refusers, roles),
                "seed": seed,
            }
            row.update({name: values[v, s] for name, values in colony.items()})
            for m in range(len(roles)):
                row[f"alive_{m}"] = batch.alive[v, s, m]
                row[f"sheltered_{m}"] = batch.sheltered[v, s, m]
            rows.append(row)
    return rows


# ------------------------------------------------------------------ study


@dataclass
class ColonyResult:
    """The rows one condition contributes to each of the colony study's files."""

    runs: list[Row]
    costs: list[Row]
    group_costs: list[Row]
    choice: list[Row]


def _run_condition(condition: Condition, seeds: int) -> ColonyResult:
    scenario = condition.scenario()
    batch = run_paired(scenario, colony_variants(scenario.params.members), range(seeds))
    group_costs, costs = _cost_rows(batch, condition)
    return ColonyResult(
        runs=_run_rows(batch, condition),
        costs=costs,
        group_costs=group_costs,
        choice=_choice_rows(batch, condition),
    )


def colony(data: Path, seeds: int = 200, workers: int | None = None) -> None:
    """Groups refusing together, across hunter rate and leak, in both bodies."""
    conditions = [
        Condition(body.value, leak, rate)
        for body in Body
        for leak in LEAKS
        for rate in HUNTER_RATES
    ]
    results = run_all(partial(_run_condition, seeds=seeds), conditions, workers)
    write_rows(data / "colony_runs.csv.gz", [r for res in results for r in res.runs])
    write_rows(data / "colony_costs.csv", [r for res in results for r in res.costs])
    write_rows(data / "colony_group_costs.csv", [r for res in results for r in res.group_costs])
    write_rows(data / "colony_choice.csv", [r for res in results for r in res.choice])
