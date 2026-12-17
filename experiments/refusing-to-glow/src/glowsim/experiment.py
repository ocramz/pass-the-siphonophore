"""Paired runs: the same sea, with and without members refusing to glow.

A *variant* says which members refuse and how: usually one member, but the
colony study also runs groups, up to the whole colony. Every variant is run on
every seed, and every seed is also run with the whole colony glowing (the
baseline). Because paired runs share all their random numbers, the per-seed
difference ``variant - baseline`` is the cost of that refusal in that one sea.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import numpy as np
import numpy.typing as npt

from .model import Simulation
from .noise import NoiseBank
from .params import Role, Scenario
from .record import FrameRecorder, Frames, TraceRecorder
from .stances import CODE, Stance

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]
Scalar = TypeVar("Scalar", bound=np.generic)


@dataclass(frozen=True)
class Variant:
    """Some members (``refusers``) take one ``stance``; everyone else glows.

    The baseline has no refusers. A single refusal is made with :meth:`one`.
    """

    refusers: tuple[int, ...]  # distinct members, in order
    stance: Stance

    def __post_init__(self) -> None:
        if tuple(sorted(set(self.refusers))) != self.refusers:
            raise ValueError(f"refusers must be distinct and in order, not {self.refusers}")

    @classmethod
    def one(cls, member: int, stance: Stance) -> Variant:
        """A single member refusing."""
        return cls((member,), stance)

    @property
    def is_baseline(self) -> bool:
        return not self.refusers

    @property
    def refuser(self) -> int | None:
        """The refusing member of a single refusal, or ``None`` for the baseline."""
        if len(self.refusers) > 1:
            raise ValueError(f"a group refusal has no single refuser: {self.refusers}")
        return self.refusers[0] if self.refusers else None

    def label(self, roles: Sequence[Role]) -> str:
        if self.is_baseline:
            return "all glow"
        return f"{group_name(self.refusers, roles)} {self.stance}"


#: Everyone glows.
BASELINE = Variant((), Stance.GLOW)


def position_name(member: int, roles: Sequence[Role]) -> str:
    """A readable name for a member, such as ``head flare`` or ``thruster 2``."""
    if roles[member] is Role.FLARE:
        place = "head" if member == 0 else "tail" if member == len(roles) - 1 else f"{member}"
        return f"{place} flare"
    return f"thruster {member}"


def group_name(members: Sequence[int], roles: Sequence[Role]) -> str:
    """A readable name for a group: ``everyone``, or names joined by ``+``."""
    if len(members) == len(roles):
        return "everyone"
    return " + ".join(position_name(m, roles) for m in members)


def variants_for(stances: Sequence[Stance], refusers: Sequence[int]) -> tuple[Variant, ...]:
    """The baseline followed by every (refuser, stance) combination."""
    return (BASELINE, *(Variant.one(r, s) for r in refusers for s in stances))


@dataclass
class PairedBatch:
    """Everything recorded for every variant on every seed of one scenario.

    Arrays are indexed ``[variant, seed, ...]``; variant 0 is always the baseline.
    """

    scenario: Scenario
    variants: tuple[Variant, ...]
    seeds: tuple[int, ...]
    traces: dict[str, FloatArray]  # (V, S, samples)
    arrival: FloatArray  # (V, S) time every survivor was sheltered, NaN if never
    alive: npt.NDArray[np.bool_]  # (V, S, N) alive at the end
    sheltered: npt.NDArray[np.bool_]  # (V, S, N) alive and sheltered at the end
    alone_time: FloatArray  # (V, S, N) seconds strained with nobody holding
    hunters: IntArray  # (V, S) hunters that came
    strikes: IntArray  # (V, S) strikes they made
    frames: dict[tuple[int, int], Frames] = field(default_factory=dict)  # (variant, seed) -> frames

    @property
    def time(self) -> FloatArray:
        """Sample times of the traces, s."""
        p = self.scenario.params
        return np.arange(p.samples) * p.dt * p.record_every

    def time_to_shelter(self) -> FloatArray:
        """Arrival time, counting a colony that never made it as arriving at the end."""
        return np.where(np.isfinite(self.arrival), self.arrival, self.scenario.params.duration)


def run_paired(
    scenario: Scenario,
    variants: Sequence[Variant],
    seeds: Sequence[int],
    noise: NoiseBank | None = None,
    keep_frames: Sequence[tuple[int, int]] = (),
) -> PairedBatch:
    """Run every variant on every seed of ``scenario`` in one vectorised batch.

    ``noise`` may be shared between calls that use the same seeds, to save drawing
    it again. ``keep_frames`` lists ``(variant index, seed index)`` pairs whose
    every step should be kept for rendering.
    """
    if not variants or not variants[0].is_baseline:
        raise ValueError("the first variant must be the baseline")
    p = scenario.params
    n_var, n_seed = len(variants), len(seeds)
    if noise is None:
        noise = NoiseBank.draw(seeds, p.steps, p.members)
    elif noise.seeds != tuple(seeds):
        raise ValueError("noise bank was drawn for different seeds")

    # Run r is variant r // S on seed r % S.
    codes = np.full((n_var, p.members), CODE[Stance.GLOW], dtype=np.int64)
    for v, variant in enumerate(variants):
        codes[v, list(variant.refusers)] = CODE[variant.stance]
    stances = np.repeat(codes, n_seed, axis=0)
    seed_index = np.tile(np.arange(n_seed), n_var)

    sim = Simulation(scenario, stances, seed_index, noise)
    traces = TraceRecorder(sim.runs, p.samples, p.record_every)
    film = FrameRecorder([v * n_seed + s for v, s in keep_frames])
    sim.run([traces, film] if keep_frames else [traces])

    def per_pair(array: npt.NDArray[Scalar]) -> npt.NDArray[Scalar]:
        return array.reshape(n_var, n_seed, *array.shape[1:])

    frames: dict[tuple[int, int], Frames] = {}
    if keep_frames:
        everything = film.frames()
        for k, pair in enumerate(keep_frames):
            frames[pair] = _select_run(everything, k)

    return PairedBatch(
        scenario=scenario,
        variants=tuple(variants),
        seeds=tuple(seeds),
        traces={name: per_pair(data) for name, data in traces.data.items()},
        arrival=per_pair(sim.arrival),
        alive=per_pair(sim.alive),
        sheltered=per_pair(sim.alive & sim.sheltered),
        alone_time=per_pair(sim.alone_time),
        hunters=per_pair(sim.hunters),
        strikes=per_pair(sim.strikes),
        frames=frames,
    )


def _select_run(frames: Frames, k: int) -> Frames:
    """Keep one run (as a batch of one) out of a multi-run :class:`Frames`."""
    pick = slice(k, k + 1)
    return Frames(
        time=frames.time,
        pos=frames.pos[pick],
        light=frames.light[pick],
        glow=frames.glow[pick],
        strain=frames.strain[pick],
        alarm=frames.alarm[pick],
        knowledge=frames.knowledge[pick],
        alive=frames.alive[pick],
        sheltered=frames.sheltered[pick],
        holds=frames.holds[pick],
        hunter_active=frames.hunter_active[pick],
        hunter_pos=frames.hunter_pos[pick],
    )
