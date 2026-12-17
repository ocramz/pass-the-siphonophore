"""The colony model: many runs stepped together with NumPy.

A run is one colony of five members swimming from the origin to a shelter
3000 u ahead. Each step, in order:

1. **Light.** Every member gives off light according to its stance. A glowing
   member's light is a voluntary part (speech) plus what leaks from its effort,
   strain and fear, all pulsing with its beat.
2. **Perception.** Each member sees each other member's light, dimmed with
   distance. Everything that follows uses only what members can see.
3. **Relay.** Flares know the way. Thrusters learn it from legible light of
   members who know it, and slowly forget it when that light goes.
4. **Alarm.** Members who see a hunter, or the fear in a neighbour's light,
   become alarmed: they swim harder and, if glowing, shine brighter.
5. **Care.** Strain arrives at random. Neighbours who can read a member's
   distress hold formation round it (giving up some push), which heals it fast.
   Unseen strain heals slowly.
6. **Rhythm.** Beats pull towards the beats members can see. Pushing in step
   with the members physically nearby is more efficient.
7. **Swimming.** Members push towards the goal if they know the way and wander
   if they do not. Chains keep their links; free swimmers follow the lights.
8. **Hunter.** A hunter may arrive, chase the brightest light it can see, and
   strike. It cannot see a dark member at all.
9. **Shelter.** Members inside the goal radius are safe for the rest of the run.

All arrays are indexed ``[run, member]``; pairwise arrays are
``[run, viewer, seen]``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import numpy.typing as npt

from .noise import NoiseBank
from .params import Body, Role, Scenario
from .stances import SignalMasks

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]

TAU = 2.0 * np.pi


def _unit(vectors: FloatArray) -> FloatArray:
    """Normalise vectors along the last axis, leaving zero vectors at zero."""
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return np.divide(vectors, length, out=np.zeros_like(vectors), where=length > 1e-9)


@dataclass
class Perception:
    """What every member sees of every other member this step."""

    offset: FloatArray  # (R, N, N, 2) position of the seen member relative to the viewer
    distance: FloatArray  # (R, N, N)
    reach: FloatArray  # (R, N, N) fraction of light that reaches the viewer; 0 for self and lost
    brightness: FloatArray  # (R, N, N) the seen member's light as the viewer registers it


class Observer(Protocol):
    """Anything that wants to look at the simulation after every step."""

    def observe(self, sim: Simulation) -> None: ...


class Simulation:
    """A batch of runs that share a scenario and differ in stances and seeds.

    Parameters
    ----------
    scenario:
        Body, leak, hunter rate, mechanisms and constants shared by every run.
    stances:
        ``(R, N)`` stance codes (see :data:`glowsim.stances.CODE`).
    seed_index:
        ``(R,)`` which seed of ``noise`` each run reads its random numbers from.
    noise:
        The common random numbers for every seed and step.
    """

    def __init__(
        self,
        scenario: Scenario,
        stances: IntArray,
        seed_index: IntArray,
        noise: NoiseBank,
    ) -> None:
        p = scenario.params
        runs, members = stances.shape
        if members != p.members:
            raise ValueError(f"stances have {members} members, params expect {p.members}")
        if noise.wander.shape[0] < p.steps:
            raise ValueError("noise bank holds fewer steps than the scenario needs")

        self.scenario = scenario
        self.p = p
        self.mech = scenario.mechanisms
        self.leak = scenario.leak
        self.noise = noise
        self.seed_index = seed_index
        self.stances = stances
        self.masks = SignalMasks.from_codes(stances)
        self.runs = runs
        self.members = members
        self.is_flare: BoolArray = np.array([role is Role.FLARE for role in p.roles])
        self.goal: FloatArray = np.array([p.goal_distance, 0.0])
        self.mean_pulse = p.pulse_floor + (1.0 - p.pulse_floor) * 0.5

        # Each member's natural tempo. The Echo replays the calm beat it recorded
        # during the first loop, so it keeps that tempo whatever the colony does.
        offset = noise.frequency_offset[seed_index] * p.frequency_spread
        self.tempo_offset: FloatArray = offset
        self.echo_tempo: FloatArray = (
            TAU * p.base_frequency * (1.0 + p.effort_frequency * p.cruise_effort) + offset
        )
        self.echo_start: FloatArray = noise.initial_phase[seed_index].copy()

        # --- Clock ---------------------------------------------------------------
        self.step_index = 0
        self.time = 0.0

        # --- Colony state ----------------------------------------------------
        # The colony starts in a line behind its head, facing the goal.
        line = np.zeros((members, 2))
        line[:, 0] = -p.spacing * np.arange(members)
        self.pos: FloatArray = np.broadcast_to(line, (runs, members, 2)).copy()
        self.vel: FloatArray = np.zeros((runs, members, 2))
        self.phase: FloatArray = noise.initial_phase[seed_index].copy()
        self.heading: FloatArray = noise.initial_heading[seed_index].copy()
        self.knowledge: FloatArray = np.where(self.is_flare, 1.0, 0.0) * np.ones((runs, 1))
        self.strain: FloatArray = np.zeros((runs, members))
        self.alarm: FloatArray = np.zeros((runs, members))
        self.alive: BoolArray = np.ones((runs, members), dtype=bool)
        self.sheltered: BoolArray = np.zeros((runs, members), dtype=bool)
        self.light: FloatArray = self._emit_light()
        # Start with eyes already adjusted to each member's average light.
        self.glow: FloatArray = self._average_light()

        # --- Per-step quantities other parts of the step read ------------------
        self.biding: BoolArray = np.zeros((runs, members), dtype=bool)
        self.holds: BoolArray = np.zeros((runs, members, members), dtype=bool)
        self.efficiency: FloatArray = np.ones((runs, members))

        # --- Hunter state (at most one per run at a time) ------------------------
        self.hunter_active: BoolArray = np.zeros(runs, dtype=bool)
        self.hunter_pos: FloatArray = np.zeros((runs, 2))
        self.hunter_heading: FloatArray = np.zeros(runs)
        self.hunter_age: FloatArray = np.zeros(runs)
        self.hunter_unseen: FloatArray = np.zeros(runs)
        self.hunter_startle: FloatArray = np.zeros(runs)
        self.hunter_target: IntArray = np.zeros(runs, dtype=np.int64)

        # --- Bookkeeping for outcomes ----------------------------------------------
        self.lost_at: FloatArray = np.full((runs, members), np.nan)
        self.alone_time: FloatArray = np.zeros((runs, members))
        self.arrival: FloatArray = np.full(runs, np.nan)
        self.hunters: IntArray = np.zeros(runs, dtype=np.int64)
        self.strikes: IntArray = np.zeros(runs, dtype=np.int64)

    # ------------------------------------------------------------------ helpers

    def _draw(self, bank: FloatArray) -> FloatArray:
        """This step's draws from a ``[step, seed, ...]`` bank, gathered per run."""
        drawn: FloatArray = bank[self.step_index][self.seed_index]
        return drawn

    def _pulse(self, phase: FloatArray) -> FloatArray:
        """Brightness over one beat: crest at phase 0, ``pulse_floor`` at the trough."""
        return self.p.pulse_floor + (1.0 - self.p.pulse_floor) * 0.5 * (1.0 + np.cos(phase))

    def _effort(self) -> FloatArray:
        """How hard each member is trying, 0..1. Fear makes members swim harder."""
        return np.clip(self.p.cruise_effort + self.p.alarm_effort * self.alarm, 0.0, 1.0)

    def _echo_phase(self) -> FloatArray:
        """The beat the Echo is replaying: its recording restarts every loop."""
        return self.echo_start + self.echo_tempo * (self.time % self.p.echo_loop)

    def _travelling(self) -> BoolArray:
        """Members still out in the open: alive and not yet sheltered."""
        return self.alive & ~self.sheltered

    # ------------------------------------------------------------------ 1. light

    def _emit_light(self) -> FloatArray:
        """Light given off this instant, by stance."""
        p, m = self.p, self.masks
        inner = p.speech + self.leak * (self._effort() + self.strain + self.alarm)
        glowing = inner * self._pulse(self.phase)
        echoing = (p.speech + self.leak * p.cruise_effort) * self._pulse(self._echo_phase())
        light = np.select(
            [m.glow, m.lantern, m.echo],
            [glowing, np.full_like(glowing, p.lantern_light), echoing],
            default=0.0,
        )
        return np.where(self.alive, light, 0.0)

    def _average_light(self) -> FloatArray:
        """Each member's light averaged over a beat, used to start the eyes adjusted."""
        p, m = self.p, self.masks
        inner = p.speech + self.leak * self._effort()
        echo_inner = p.speech + self.leak * p.cruise_effort
        light = np.select(
            [m.glow, m.lantern, m.echo],
            [
                inner * self.mean_pulse,
                np.full_like(inner, p.lantern_light),
                echo_inner * self.mean_pulse,
            ],
            default=0.0,
        )
        return np.where(self.alive, light, 0.0)

    # ------------------------------------------------------------ 2. perception

    def _perceive(self) -> Perception:
        """Pairwise geometry and the brightness each viewer registers of each member."""
        offset = self.pos[:, None, :, :] - self.pos[:, :, None, :]
        distance = np.linalg.norm(offset, axis=-1)
        others = ~np.eye(self.members, dtype=bool)
        present = self.alive[:, None, :] & self.alive[:, :, None] & others
        reach = present / (1.0 + (distance / self.p.sight_scale) ** 2)
        brightness = reach * self.glow[:, None, :]
        return Perception(offset, distance, reach, brightness)

    def _legible(self, signal: FloatArray, seen: Perception) -> FloatArray:
        """How legible a per-member light signal is to each viewer, 0..1."""
        registered = seen.reach * signal[:, None, :]
        return np.clip(registered / self.p.legible_brightness, 0.0, 1.0)

    # ----------------------------------------------------------------- 3. relay

    def _relay(self, seen: Perception) -> None:
        """Pass knowledge of the way along legible light; forget it slowly without."""
        p = self.p
        if not self.mech.relay:
            self.knowledge = self.alive.astype(np.float64)
            return
        legible = np.clip(seen.brightness / p.legible_brightness, 0.0, 1.0)
        legible *= self.masks.knowledge[:, None, :]
        passed = (legible * self.knowledge[:, None, :]).max(axis=2) * p.relay_fidelity
        kept = self.knowledge * np.exp(-p.dt / p.forget_time)
        knowledge = np.maximum(kept, passed)
        knowledge[:, self.is_flare] = 1.0
        self.knowledge = np.where(self.alive, knowledge, 0.0)

    # ----------------------------------------------------------------- 4. alarm

    def _raise_alarm(self, seen: Perception) -> None:
        """Fear from seeing the hunter, or from seeing fear in a neighbour's light."""
        p = self.p
        if not self.mech.alarm:
            return
        radius = np.where(
            self.is_flare, p.flare_sense, p.thruster_sense + p.thruster_sense_glow * self.glow
        )
        to_hunter = np.linalg.norm(self.pos - self.hunter_pos[:, None, :], axis=-1)
        sees_hunter = self.hunter_active[:, None] & (to_hunter < radius) & self._travelling()

        # Fear shows only in light that shows state (and only as much as light leaks),
        # and fades with each hop so shared fear dies out once nobody sees the hunter.
        shows_state = (self.leak * self.mean_pulse * self.masks.state).astype(np.float64)
        readable = self._legible(shows_state, seen)
        caught = p.alarm_fidelity * (readable * self.alarm[:, None, :]).max(axis=2)
        target = np.maximum(np.where(sees_hunter, 1.0, 0.0), caught)
        target = np.where(self.alive, target, 0.0)

        rising = target > self.alarm
        rate = np.where(rising, p.alarm_rise * p.dt, p.dt / p.calm_time)
        self.alarm = self.alarm + (target - self.alarm) * np.minimum(rate, 1.0)

    # ------------------------------------------------------------------ 5. care

    def _care(self, seen: Perception) -> None:
        """Random strain, and holding formation round members whose distress shows."""
        p = self.p
        travelling = self._travelling()
        events = travelling & (self._draw(self.noise.strain) < p.strain_rate * p.dt)
        self.strain = np.where(events, 1.0, self.strain)

        if self.mech.care:
            shown_distress = self.leak * self.mean_pulse * self.strain * self.masks.state
            registered = seen.reach * shown_distress[:, None, :]
            self.holds = (
                (registered > p.distress_threshold)
                & (seen.distance < p.hold_radius)
                & travelling[:, :, None]
            )
        else:
            self.holds = np.zeros_like(self.holds)
        holders = self.holds.sum(axis=1)  # per member being held
        self.biding = self.holds.any(axis=2)  # per member doing the holding

        heal = 1.0 / p.self_heal_time + holders / p.care_heal_time
        self.strain = self.strain * np.exp(-heal * p.dt)
        alone = travelling & (self.strain > p.strained_level) & (holders == 0)
        self.alone_time += p.dt * alone

    # ---------------------------------------------------------------- 6. rhythm

    def _keep_rhythm(self, seen: Perception) -> None:
        """Advance every beat, pulled towards the beats each member can see."""
        p = self.p
        tempo = TAU * p.base_frequency * (1.0 + p.effort_frequency * self._effort())
        tempo = tempo + self.tempo_offset
        if self.mech.rhythm:
            shown = np.where(self.masks.echo, self._echo_phase(), self.phase)
            carries_beat = self.masks.true_beat | self.masks.stale_beat
            weight = seen.brightness * carries_beat[:, None, :]
            pull = (weight * np.sin(shown[:, None, :] - self.phase[:, :, None])).sum(axis=2)
            tempo = tempo + p.coupling * pull
        jitter = p.phase_noise * np.sqrt(p.dt) * self._draw(self.noise.phase_noise)
        self.phase = (self.phase + tempo * p.dt + jitter) % TAU

        # Push efficiency: how well each member's beat matches its physical neighbours'.
        if not self.mech.rhythm:
            self.efficiency = np.ones_like(self.phase)
            return
        near = (seen.reach > 0) & (seen.distance < p.wake_radius)
        match = 0.5 * (1.0 + np.cos(self.phase[:, None, :] - self.phase[:, :, None]))
        count = near.sum(axis=2)
        # Alone, a member neither gains nor loses from a wake: count it as half matched.
        matched = np.where(count > 0, (near * match).sum(axis=2) / np.maximum(count, 1), 0.5)
        self.efficiency = 1.0 - p.sync_gain * (1.0 - matched)

    # -------------------------------------------------------------- 7. swimming

    def _steer(self, seen: Perception) -> FloatArray:
        """The direction each member pushes in."""
        p = self.p
        to_goal = _unit(self.goal - self.pos)
        self.heading = self.heading + p.wander_rate * np.sqrt(p.dt) * self._draw(self.noise.wander)
        wander = np.stack([np.cos(self.heading), np.sin(self.heading)], axis=-1)
        knows = self.knowledge[..., None]
        direction = knows * to_goal + (1.0 - knows) * wander

        if self.scenario.body is Body.FREE:
            # Free swimmers drift towards the lights they can see ...
            towards_light = _unit((seen.brightness[..., None] * seen.offset).sum(axis=2))
            pull = np.clip(seen.brightness.sum(axis=2), 0.0, 1.0)[..., None]
            direction = direction + p.cohesion * pull * towards_light
            # ... and holders swim to the member they are holding.
            towards_held = _unit((self.holds[..., None] * seen.offset).sum(axis=2))
            direction = direction + p.hold_pull * towards_held
        return _unit(direction)

    def _push(self) -> FloatArray:
        """How hard each member pushes this step, after every cost."""
        p = self.p
        if self.scenario.body is Body.CHAIN:
            strength = np.where(self.is_flare, p.chain_thrust_flare, p.chain_thrust_thruster)
        else:
            strength = np.full(self.members, p.free_thrust)
        effort = self._effort()
        held_in = np.zeros_like(effort)
        if self.mech.suppression:
            # Holding light in costs in proportion to how much light there is to hold.
            leaking = self.leak * (effort + self.strain + self.alarm) / 3.0
            held_in = p.suppression_cost * leaking * self.masks.suppressing
        push = (
            strength
            * effort
            * self.efficiency
            * (1.0 - self.strain)
            * (1.0 - held_in)
            * (1.0 - p.bide * self.biding)
        )
        return np.where(self.alive, push, 0.0)

    def _swim(self, direction: FloatArray) -> None:
        """Integrate thrust and drag, then keep links (chain) or spacing (free)."""
        p = self.p
        accel = self._push()[..., None] * direction - p.drag * self.vel
        predicted = self.pos + (self.vel + accel * p.dt) * p.dt
        if self.scenario.body is Body.CHAIN:
            self._keep_links(predicted)
        else:
            self._keep_apart(predicted)
        moving = self.alive[..., None]
        new_pos = np.where(moving, predicted, self.pos)
        self.vel = np.where(moving, (new_pos - self.pos) / p.dt, 0.0)
        self.pos = new_pos

    def _keep_links(self, pos: FloatArray, passes: int = 4) -> None:
        """Restore each link between two living neighbours to its rest length, in place."""
        for _ in range(passes):
            for k in range(self.members - 1):
                link = pos[:, k + 1] - pos[:, k]
                length = np.maximum(np.linalg.norm(link, axis=-1, keepdims=True), 1e-9)
                joined = (self.alive[:, k] & self.alive[:, k + 1])[:, None]
                correction = 0.5 * (length - self.p.spacing) / length * link * joined
                pos[:, k] += correction
                pos[:, k + 1] -= correction

    def _keep_apart(self, pos: FloatArray) -> None:
        """Push overlapping free swimmers apart, in place."""
        offset = pos[:, None, :, :] - pos[:, :, None, :]
        distance = np.linalg.norm(offset, axis=-1)
        others = ~np.eye(self.members, dtype=bool)
        both = self.alive[:, None, :] & self.alive[:, :, None] & others
        overlap = np.clip(2.0 * self.p.body_radius - distance, 0.0, None) * both
        pos -= 0.5 * (overlap[..., None] * _unit(offset)).sum(axis=2)

    # ---------------------------------------------------------------- 8. hunter

    def _hunt(self) -> None:
        """Arrival, pursuit of the brightest light, strikes and departure."""
        p = self.p
        rows = np.arange(self.runs)
        travelling = self._travelling()
        anyone_out = travelling.any(axis=1)

        # Arrival: a new hunter appears somewhere around the colony.
        chance = self.scenario.hunter_rate / 60.0 * p.dt
        arriving = (
            ~self.hunter_active & anyone_out & (self._draw(self.noise.hunter_arrival) < chance)
        )
        if arriving.any():
            count = np.maximum(travelling.sum(axis=1, keepdims=True), 1)
            centre = (self.pos * travelling[..., None]).sum(axis=1) / count
            angle = self._draw(self.noise.hunter_angle)
            spawn = centre + p.hunter_spawn_distance * np.stack([np.cos(angle), np.sin(angle)], -1)
            self.hunter_pos = np.where(arriving[:, None], spawn, self.hunter_pos)
            self.hunter_heading = np.where(arriving, angle + np.pi, self.hunter_heading)
            for clock in (self.hunter_age, self.hunter_unseen, self.hunter_startle):
                clock[arriving] = 0.0
            self.hunter_active = self.hunter_active | arriving
            self.hunters += arriving

        # Sight: the hunter follows the brightest light it can make out.
        relative = self.pos - self.hunter_pos[:, None, :]
        distance = np.linalg.norm(relative, axis=-1)
        lure = self.glow / (1.0 + (distance / p.hunter_eye_scale) ** 2) * travelling
        target = lure.argmax(axis=1)
        self.hunter_target = target
        sees = self.hunter_active & (lure[rows, target] >= p.hunter_threshold)
        chase = _unit(relative[rows, target])

        # Movement: chase, back off after a failed strike, or roam.
        drift = p.wander_rate * np.sqrt(p.dt) * self._draw(self.noise.hunter_wander)
        self.hunter_heading = self.hunter_heading + drift
        roam = np.stack([np.cos(self.hunter_heading), np.sin(self.hunter_heading)], axis=-1)
        startled = (self.hunter_startle > 0)[:, None]
        velocity = np.where(
            startled,
            -chase * p.hunter_wander_speed,
            np.where(sees[:, None], chase * p.hunter_speed, roam * p.hunter_wander_speed),
        )
        self.hunter_pos = self.hunter_pos + velocity * p.dt * self.hunter_active[:, None]

        # Strike: close enough to its target, and not still backing off.
        reach = np.linalg.norm(self.pos[rows, target] - self.hunter_pos, axis=-1)
        striking = sees & (self.hunter_startle <= 0) & (reach < p.strike_distance)
        lethal = p.kill_chance + p.kill_chance_strained * self.strain[rows, target]
        killed = striking & (self._draw(self.noise.strike) < lethal)
        wounded = striking & ~killed
        self.strikes += striking
        hit_rows, hit_members = rows[killed], target[killed]
        self.alive[hit_rows, hit_members] = False
        self.lost_at[hit_rows, hit_members] = self.time
        hurt_rows, hurt_members = rows[wounded], target[wounded]
        self.strain[hurt_rows, hurt_members] = 1.0
        if self.mech.alarm:
            self.alarm[hurt_rows, hurt_members] = 1.0

        # Clocks, and departure: fed, bored, old, or nobody left outside.
        self.hunter_startle = np.where(
            wounded, p.startle_time, np.maximum(self.hunter_startle - p.dt, 0.0)
        )
        self.hunter_unseen = np.where(sees, 0.0, self.hunter_unseen + p.dt)
        self.hunter_age = self.hunter_age + p.dt
        leaving = (
            killed
            | (self.hunter_unseen > p.hunter_give_up)
            | (self.hunter_age > p.hunter_lifetime)
            | ~self._travelling().any(axis=1)
        )
        self.hunter_active = self.hunter_active & ~leaving

    # --------------------------------------------------------------- 9. shelter

    def _shelter(self) -> None:
        """Mark members who reached the goal, and when the whole colony got there."""
        inside = self.alive & (np.linalg.norm(self.pos - self.goal, axis=-1) < self.p.goal_radius)
        self.sheltered = self.sheltered | inside
        done = self.alive.any(axis=1) & (self.sheltered | ~self.alive).all(axis=1)
        self.arrival = np.where(np.isnan(self.arrival) & done, self.time, self.arrival)

    # ----------------------------------------------------------------- stepping

    def step(self) -> None:
        """Advance every run by one time step."""
        p = self.p
        self.light = self._emit_light()
        self.glow = self.glow + (self.light - self.glow) * min(1.0, p.dt / p.eye_time)
        seen = self._perceive()
        self._relay(seen)
        self._raise_alarm(seen)
        self._care(seen)
        self._keep_rhythm(seen)
        self._swim(self._steer(seen))
        self._hunt()
        self.step_index += 1
        self.time = self.step_index * p.dt
        self._shelter()

    def run(self, observers: Sequence[Observer] = ()) -> None:
        """Run every step of the scenario, showing each observer the start and every step."""
        for observer in observers:
            observer.observe(self)
        for _ in range(self.p.steps):
            self.step()
            for observer in observers:
                observer.observe(self)
