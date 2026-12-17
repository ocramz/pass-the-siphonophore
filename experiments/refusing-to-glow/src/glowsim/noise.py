"""Common random numbers: every random draw of a batch, made up front per seed.

Runs that share a seed read exactly the same numbers at the same steps, so two
runs that differ only in one member's stance stay identical until that stance
changes something. The difference between them is then the cost of the stance,
not luck. Draws are uniforms or standard normals and do not depend on any
parameter, so a seed means the same sea in every scenario.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]

#: Mixed into every seed so these draws do not coincide with other projects' seeds.
BASE_SEED = 2026


@dataclass(frozen=True)
class NoiseBank:
    """All draws for ``S`` seeds, ``T`` steps and ``N`` members.

    Per-step arrays are laid out ``[step, seed, ...]`` so one step's draws are a
    contiguous slice that the simulation then gathers by each run's seed.
    """

    seeds: tuple[int, ...]
    frequency_offset: FloatArray  # (S, N) standard normal: each member's natural tempo
    initial_phase: FloatArray  # (S, N) uniform in [0, 2 pi)
    initial_heading: FloatArray  # (S, N) uniform in [0, 2 pi): direction of a lost member
    wander: FloatArray  # (T, S, N) standard normal: heading drift
    phase_noise: FloatArray  # (T, S, N) standard normal: beat jitter
    strain: FloatArray  # (T, S, N) uniform: compared with the strain event probability
    hunter_arrival: FloatArray  # (T, S) uniform: compared with the arrival probability
    hunter_angle: FloatArray  # (T, S) uniform in [0, 2 pi): where a hunter appears
    hunter_wander: FloatArray  # (T, S) standard normal: a searching hunter's drift
    strike: FloatArray  # (T, S) uniform: compared with the chance a strike kills

    @classmethod
    def draw(cls, seeds: Sequence[int], steps: int, members: int) -> NoiseBank:
        """Draw every number for the given seeds, one independent generator per seed."""
        per_seed = [_draw_one(seed, steps, members) for seed in seeds]

        def stack(name: str, axis: int) -> FloatArray:
            return np.stack([draws[name] for draws in per_seed], axis=axis)

        return cls(
            seeds=tuple(seeds),
            frequency_offset=stack("frequency_offset", 0),
            initial_phase=stack("initial_phase", 0),
            initial_heading=stack("initial_heading", 0),
            wander=stack("wander", 1),
            phase_noise=stack("phase_noise", 1),
            strain=stack("strain", 1),
            hunter_arrival=stack("hunter_arrival", 1),
            hunter_angle=stack("hunter_angle", 1),
            hunter_wander=stack("hunter_wander", 1),
            strike=stack("strike", 1),
        )


def _draw_one(seed: int, steps: int, members: int) -> dict[str, FloatArray]:
    """Draw one seed's numbers in a fixed order, so a seed always means the same sea."""
    rng = np.random.default_rng([BASE_SEED, seed])
    tau = 2.0 * np.pi
    return {
        "frequency_offset": rng.standard_normal(members),
        "initial_phase": rng.uniform(0.0, tau, members),
        "initial_heading": rng.uniform(0.0, tau, members),
        "wander": rng.standard_normal((steps, members)),
        "phase_noise": rng.standard_normal((steps, members)),
        "strain": rng.uniform(0.0, 1.0, (steps, members)),
        "hunter_arrival": rng.uniform(0.0, 1.0, steps),
        "hunter_angle": rng.uniform(0.0, tau, steps),
        "hunter_wander": rng.standard_normal(steps),
        "strike": rng.uniform(0.0, 1.0, steps),
    }
