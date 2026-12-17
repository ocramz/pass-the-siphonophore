"""Checks on the properties the study's conclusions lean on."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from glowsim.analysis import estimate
from glowsim.experiment import BASELINE, Variant, run_paired
from glowsim.model import Simulation
from glowsim.noise import NoiseBank
from glowsim.params import Body, Mechanisms, Params, Scenario
from glowsim.stances import CODE, SignalMasks, Stance

#: A short course keeps the tests quick.
SHORT = Params(duration=30.0, goal_distance=1200.0)


def scenario(**changes: object) -> Scenario:
    return replace(Scenario(params=SHORT), **changes)  # type: ignore[arg-type]


def simulate(scn: Scenario, stance: Stance, seeds: int = 8) -> Simulation:
    """Run ``seeds`` colonies where every member takes ``stance``."""
    p = scn.params
    noise = NoiseBank.draw(range(seeds), p.steps, p.members)
    codes = np.full((seeds, p.members), CODE[stance], dtype=np.int64)
    sim = Simulation(scn, codes, np.arange(seeds, dtype=np.int64), noise)
    sim.run()
    return sim


@pytest.mark.parametrize("body", list(Body))
def test_a_member_who_glows_anyway_changes_nothing(body: Body) -> None:
    """Common random numbers: identical stances give identical runs, step for step."""
    batch = run_paired(
        scenario(body=body, hunter_rate=3.0), [BASELINE, Variant(2, Stance.GLOW)], range(6)
    )
    for name, trace in batch.traces.items():
        np.testing.assert_array_equal(trace[0], trace[1], err_msg=name)
    np.testing.assert_array_equal(batch.alive[0], batch.alive[1])


def test_a_sea_replays_the_same_alone_or_in_a_batch() -> None:
    """Movies re-run one seed on its own; it must match that seed inside a batch."""
    scn = scenario(hunter_rate=3.0)
    variants = [BASELINE, Variant(0, Stance.DARK)]
    many = run_paired(scn, variants, [1, 2, 3])
    alone = run_paired(scn, variants, [3])
    for name in many.traces:
        np.testing.assert_array_equal(many.traces[name][:, 2], alone.traces[name][:, 0])


def test_dark_members_give_no_light_and_are_never_struck() -> None:
    sim = simulate(scenario(hunter_rate=6.0), Stance.DARK)
    assert np.all(sim.light == 0.0)
    assert sim.hunters.sum() > 0, "hunters should have come"
    assert sim.strikes.sum() == 0
    assert sim.alive.all()


def test_glowing_members_are_found_by_hunters() -> None:
    sim = simulate(scenario(hunter_rate=6.0), Stance.GLOW, seeds=16)
    assert sim.strikes.sum() > 0


def test_chain_links_keep_their_length() -> None:
    sim = simulate(scenario(body=Body.CHAIN), Stance.GLOW)
    links = np.linalg.norm(np.diff(sim.pos, axis=1), axis=-1)
    np.testing.assert_allclose(links, SHORT.spacing, rtol=0.05)


def test_a_blind_relay_means_everyone_knows_the_way() -> None:
    blind = scenario(mechanisms=Mechanisms().without("relay"))
    sim = simulate(blind, Stance.DARK)
    np.testing.assert_array_equal(sim.knowledge, 1.0)


def test_without_leak_strain_never_shows_so_nobody_is_held() -> None:
    sim = simulate(scenario(leak=0.0), Stance.GLOW)
    assert not sim.holds.any()


def test_unknown_mechanism_is_rejected() -> None:
    with pytest.raises(ValueError):
        Mechanisms().without("telepathy")


def test_signal_masks_follow_the_stance_table() -> None:
    codes = np.array([[CODE[s] for s in Stance]], dtype=np.int64)
    masks = SignalMasks.from_codes(codes)
    # Order of Stance: glow, lantern, echo, dark.
    np.testing.assert_array_equal(masks.visible, [[True, True, True, False]])
    np.testing.assert_array_equal(masks.true_beat, [[True, False, False, False]])
    np.testing.assert_array_equal(masks.stale_beat, [[False, False, True, False]])
    np.testing.assert_array_equal(masks.state, [[True, False, False, False]])
    np.testing.assert_array_equal(masks.suppressing, [[False, True, True, True]])


def test_estimate_gives_a_normal_interval() -> None:
    result = estimate(np.array([1.0, 2.0, 3.0, 4.0, np.nan]))
    assert result.n == 4
    assert result.mean == pytest.approx(2.5)
    half = 1.959963984540054 * np.std([1, 2, 3, 4], ddof=1) / 2
    assert result.high - result.mean == pytest.approx(half)
