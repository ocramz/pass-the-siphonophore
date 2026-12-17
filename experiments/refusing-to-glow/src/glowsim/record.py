"""Observers that record what happens during a run.

:class:`TraceRecorder` samples colony-level time series for every run, once a
second. :class:`FrameRecorder` keeps the full state of a few chosen runs at
every step, for rendering movies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .model import Simulation

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

#: Colony-level time series, with what each one means.
TRACE_METRICS: dict[str, str] = {
    "progress": "share of the way to shelter covered, averaged over surviving members",
    "sync": "how in step the surviving members' beats are (Kuramoto order parameter, 0..1)",
    "knowledge": "Thrusters' mean confidence in the way, 0..1",
    "light": "mean light surviving members give off, as eyes register it",
    "strain": "mean strain of surviving members, 0..1",
    "alarm": "mean fear of surviving members, 0..1",
    "alive": "members still alive",
    "sheltered": "members alive and sheltered",
    "hunter_distance": "distance from the hunter to the nearest member outside, u (blank if none)",
}


def _mean_over(values: FloatArray, mask: BoolArray) -> FloatArray:
    """Mean over members where ``mask`` holds, NaN for runs where it holds nowhere."""
    count = mask.sum(axis=1)
    total = np.where(mask, values, 0.0).sum(axis=1)
    mean: FloatArray = np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0)
    return mean


class TraceRecorder:
    """Samples every :data:`TRACE_METRICS` series for every run, every ``record_every`` steps."""

    def __init__(self, runs: int, samples: int, every: int) -> None:
        self.every = every
        self.data: dict[str, FloatArray] = {
            name: np.full((runs, samples), np.nan) for name in TRACE_METRICS
        }

    def observe(self, sim: Simulation) -> None:
        if sim.step_index % self.every:
            return
        k = sim.step_index // self.every
        p = sim.p
        alive = sim.alive

        distance = np.linalg.norm(sim.pos - sim.goal, axis=-1)
        progress = np.where(sim.sheltered, 1.0, np.clip(1.0 - distance / p.goal_distance, 0.0, 1.0))
        self.data["progress"][:, k] = _mean_over(progress, alive)

        beats = np.where(alive, np.exp(1j * sim.phase), 0.0).sum(axis=1)
        count = alive.sum(axis=1)
        self.data["sync"][:, k] = np.where(count > 0, np.abs(beats) / np.maximum(count, 1), np.nan)

        thrusters = alive & ~sim.is_flare
        self.data["knowledge"][:, k] = _mean_over(sim.knowledge, thrusters)
        self.data["light"][:, k] = _mean_over(sim.glow, alive)
        self.data["strain"][:, k] = _mean_over(sim.strain, alive)
        self.data["alarm"][:, k] = _mean_over(sim.alarm, alive)
        self.data["alive"][:, k] = count
        self.data["sheltered"][:, k] = (alive & sim.sheltered).sum(axis=1)

        outside = alive & ~sim.sheltered
        to_hunter = np.linalg.norm(sim.pos - sim.hunter_pos[:, None, :], axis=-1)
        nearest = np.where(outside, to_hunter, np.inf).min(axis=1)
        present = sim.hunter_active & np.isfinite(nearest)
        self.data["hunter_distance"][:, k] = np.where(present, nearest, np.nan)


@dataclass
class Frames:
    """Every step of a few runs, stacked as ``[run, step, ...]``."""

    time: FloatArray  # (steps,)
    pos: FloatArray  # (runs, steps, N, 2)
    light: FloatArray  # (runs, steps, N) light given off that instant
    glow: FloatArray  # (runs, steps, N) light as eyes register it
    strain: FloatArray  # (runs, steps, N)
    alarm: FloatArray  # (runs, steps, N)
    knowledge: FloatArray  # (runs, steps, N)
    alive: BoolArray  # (runs, steps, N)
    sheltered: BoolArray  # (runs, steps, N)
    holds: BoolArray  # (runs, steps, N, N) viewer holds seen member
    hunter_active: BoolArray  # (runs, steps)
    hunter_pos: FloatArray  # (runs, steps, 2)


class FrameRecorder:
    """Keeps the full state of the chosen runs at every step."""

    FIELDS = ("pos", "light", "glow", "strain", "alarm", "knowledge", "alive", "sheltered", "holds")

    def __init__(self, runs: Sequence[int]) -> None:
        self.runs = np.asarray(runs, dtype=np.int64)
        self.buffers: dict[str, list[npt.NDArray[np.generic]]] = {
            name: [] for name in (*self.FIELDS, "time", "hunter_active", "hunter_pos")
        }

    def observe(self, sim: Simulation) -> None:
        for name in self.FIELDS:
            self.buffers[name].append(np.array(getattr(sim, name)[self.runs]))
        self.buffers["time"].append(np.array(sim.time))
        self.buffers["hunter_active"].append(sim.hunter_active[self.runs].copy())
        self.buffers["hunter_pos"].append(sim.hunter_pos[self.runs].copy())

    def frames(self) -> Frames:
        """Stack the recorded steps."""

        def stacked(name: str) -> npt.NDArray[np.generic]:
            return np.stack(self.buffers[name], axis=1)

        return Frames(
            time=np.array(self.buffers["time"], dtype=np.float64),
            pos=stacked("pos").astype(np.float64),
            light=stacked("light").astype(np.float64),
            glow=stacked("glow").astype(np.float64),
            strain=stacked("strain").astype(np.float64),
            alarm=stacked("alarm").astype(np.float64),
            knowledge=stacked("knowledge").astype(np.float64),
            alive=stacked("alive").astype(bool),
            sheltered=stacked("sheltered").astype(bool),
            holds=stacked("holds").astype(bool),
            hunter_active=stacked("hunter_active").astype(bool),
            hunter_pos=stacked("hunter_pos").astype(np.float64),
        )
