"""Checks on the properties the study's conclusions lean on."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from glowsim.analysis import estimate, outcomes_for_member
from glowsim.colony import choice_effects, colony_variants, group_outcomes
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
        scenario(body=body, hunter_rate=3.0), [BASELINE, Variant.one(2, Stance.GLOW)], range(6)
    )
    for name, trace in batch.traces.items():
        np.testing.assert_array_equal(trace[0], trace[1], err_msg=name)
    np.testing.assert_array_equal(batch.alive[0], batch.alive[1])


def test_a_sea_replays_the_same_alone_or_in_a_batch() -> None:
    """Movies re-run one seed on its own; it must match that seed inside a batch."""
    scn = scenario(hunter_rate=3.0)
    variants = [BASELINE, Variant.one(0, Stance.DARK)]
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


# ------------------------------------------------------------ groups and the colony study


def test_variants_name_their_refusers_once_and_in_order() -> None:
    single = Variant.one(2, Stance.DARK)
    assert single.refusers == (2,)
    assert single.refuser == 2
    assert BASELINE.is_baseline
    assert BASELINE.refuser is None
    for bad in ((3, 1), (1, 1)):
        with pytest.raises(ValueError):
            Variant(bad, Stance.DARK)
    with pytest.raises(ValueError):
        _ = Variant((0, 4), Stance.DARK).refuser


def test_the_colony_study_runs_every_group_once() -> None:
    variants = colony_variants(5)
    assert variants[0] == BASELINE
    dark = [v.refusers for v in variants if v.stance is Stance.DARK]
    assert len(dark) == len(set(dark)) == 2**5 - 1
    assert [v.stance for v in variants[-2:]] == [Stance.LANTERN, Stance.ECHO]


def test_a_colony_gone_dark_loses_no_one_to_hunters() -> None:
    scn = scenario(hunter_rate=6.0)
    everyone = tuple(range(scn.params.members))
    batch = run_paired(scn, [BASELINE, Variant(everyone, Stance.DARK)], range(6))
    assert batch.hunters[1].sum() > 0, "hunters should have come"
    assert batch.strikes[1].sum() == 0
    assert batch.alive[1].all()


def test_the_choice_to_go_dark_first_is_a_single_refusal() -> None:
    """Joining an empty dark group is a single refusal: both analyses must agree, seed by seed."""
    scn = scenario(hunter_rate=3.0)
    batch = run_paired(scn, colony_variants(scn.params.members), range(6))
    own, rest = [], []
    for v, variant in enumerate(batch.variants):
        if variant.stance is Stance.DARK and len(variant.refusers) == 1:
            values = outcomes_for_member(batch, variant.refusers[0])
            own.append(values["refuser_alive"][v] - values["refuser_alive"][0])
            rest.append(values["others_alive"][v] - values["others_alive"][0])
    private, others = choice_effects(batch, "alive")[0]
    np.testing.assert_allclose(private, np.mean(own, axis=0))
    np.testing.assert_allclose(others, np.mean(rest, axis=0))


def test_nobody_is_left_glowing_when_everyone_refuses() -> None:
    scn = scenario()
    batch = run_paired(scn, colony_variants(scn.params.members), range(2))
    everyone = [
        pair for pair in group_outcomes(batch) if len(pair.variant.refusers) == scn.params.members
    ]
    glowers = [pair for pair in everyone if pair.outcome.startswith("glowers_")]
    assert glowers
    assert all(np.isnan(pair.refusal).all() for pair in glowers)
