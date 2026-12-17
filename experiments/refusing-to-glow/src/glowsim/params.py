"""Every number the colony model uses, grouped by the mechanism it belongs to.

Units: world units (u) are roughly the game's logical pixels, time is in seconds.
A :class:`Scenario` bundles one body type, one leak strength, one hunter rate and
the mechanism switches, so an experiment is fully described by the scenarios it
runs and the seeds it draws.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from enum import StrEnum


class Body(StrEnum):
    """How the members of the colony are joined."""

    CHAIN = "chain"  # links of one long body: nobody can be left behind
    FREE = "free"  # separate swimmers who stay together only by following lights


class Role(StrEnum):
    """The two roles the game's dedicated server hands out (see ``sim/puzzle.gd``)."""

    THRUSTER = "thruster"  # strong push, short sight
    FLARE = "flare"  # weak push in a chain, long sight, knows the way


@dataclass(frozen=True)
class Mechanisms:
    """Switches for each channel through which light matters.

    Switching a channel off makes it *blind to light* rather than deleting it:
    with ``relay`` off everyone simply knows the way, with ``care`` off strain
    heals at the same slow rate for everyone. Comparing the cost of a refusal
    with a channel on and off measures how much of that cost flows through it.
    """

    relay: bool = True  # knowledge of the way passes from Flares along visible light
    rhythm: bool = True  # members fall into step with beats they see; in step pushes harder
    care: bool = True  # visible distress draws neighbours into holding formation
    alarm: bool = True  # fear leaks as light, spreads through light and speeds flight
    suppression: bool = True  # holding your own light in costs push

    def without(self, name: str) -> Mechanisms:
        """Return a copy with the named channel switched off."""
        if name not in {"relay", "rhythm", "care", "alarm", "suppression"}:
            raise ValueError(f"unknown mechanism {name!r}")
        return replace(self, **{name: False})


@dataclass(frozen=True)
class Params:
    """Physical and behavioural constants. The defaults are the model used in the README."""

    # --- Colony layout -------------------------------------------------------
    # Five members, assigned the way the game's role picker assigns them
    # (two Flares for five players), placed at the head and the tail.
    roles: tuple[Role, ...] = (
        Role.FLARE,
        Role.THRUSTER,
        Role.THRUSTER,
        Role.THRUSTER,
        Role.FLARE,
    )
    spacing: float = 70.0  # chain link length, u
    body_radius: float = 28.0  # free swimmers are pushed apart closer than two radii, u

    # --- Time ----------------------------------------------------------------
    dt: float = 0.1  # s
    duration: float = 150.0  # s; the calm all-glowing chain arrives after about 75 s
    record_every: int = 10  # steps between trace samples (one sample per second)

    # --- Course --------------------------------------------------------------
    goal_distance: float = 3000.0  # u, shelter straight ahead along +x
    goal_radius: float = 300.0  # u; members inside are sheltered and safe

    # --- Swimming ------------------------------------------------------------
    drag: float = 0.5  # 1/s; terminal speed = thrust / drag
    chain_thrust_thruster: float = 60.0  # u/s^2 at full effort
    chain_thrust_flare: float = 12.0  # Flares are light organs, not swimming bells
    free_thrust: float = 40.0  # every free swimmer is a whole animal
    cruise_effort: float = 0.6  # effort when calm, 0..1
    alarm_effort: float = 0.4  # extra effort at full alarm (flight)
    wander_rate: float = 1.2  # rad/sqrt(s); heading drift of a member who has lost the way

    # --- Light ---------------------------------------------------------------
    speech: float = 0.5  # the voluntary part of a glowing member's light
    pulse_floor: float = 0.35  # light at the trough of the beat, as a fraction of the crest
    lantern_light: float = 0.5  # the borrowed Lantern's steady output
    echo_loop: float = 3.0  # s, the Echo's loop length (LOOP_SECONDS in sim/segments.gd)
    eye_time: float = 1.0  # s, eyes integrate light over about one beat

    # --- Perception between members -------------------------------------------
    sight_scale: float = 90.0  # u; perceived brightness = light / (1 + (d / sight_scale)^2)
    legible_brightness: float = 0.25  # brightness at which a signal is fully legible
    relay_fidelity: float = 0.97  # knowledge kept per hop along the colony
    forget_time: float = 5.0  # s; how long a member holds the way after losing its source
    flare_sense: float = 700.0  # u; Flares see a hunter this far away
    thruster_sense: float = 250.0  # u; a dark Thruster sees this far ...
    thruster_sense_glow: float = 200.0  # ... plus this much per unit of its own light

    # --- Rhythm ----------------------------------------------------------------
    base_frequency: float = 0.8  # Hz, calm beat
    effort_frequency: float = 0.5  # fractional speed-up of the beat at full effort
    frequency_spread: float = 0.3  # rad/s, sd of each member's natural tempo
    coupling: float = 1.5  # rad/s per unit of perceived brightness
    phase_noise: float = 0.3  # rad/sqrt(s)
    sync_gain: float = 0.5  # fraction of push that depends on being in step
    wake_radius: float = 300.0  # u; whose beat you share physically

    # --- Care --------------------------------------------------------------------
    strain_rate: float = 1.0 / 90.0  # strain events per member per second while travelling
    self_heal_time: float = 30.0  # s, recovery time constant alone
    care_heal_time: float = 6.0  # s, recovery time constant per holder
    distress_threshold: float = 0.08  # perceived distress light that draws a holder
    hold_radius: float = 160.0  # u, about two links
    bide: float = 0.5  # fraction of its push a holder gives up while holding
    hold_pull: float = 1.5  # steering weight towards a distressed neighbour (free bodies)
    strained_level: float = 0.5  # above this a member counts as strained

    # --- Alarm -------------------------------------------------------------------
    alarm_rise: float = 3.0  # 1/s, how fast fear sets in
    calm_time: float = 6.0  # s, how fast it fades
    alarm_fidelity: float = 0.8  # fear passed on per hop; below 1 so shared fear dies out

    # --- Suppression ---------------------------------------------------------------
    suppression_cost: float = 0.5  # push lost per unit of light held in (averaged over sources)

    # --- Free swimmers ---------------------------------------------------------------
    cohesion: float = 0.6  # steering weight towards the lights a swimmer can see

    # --- Hunter --------------------------------------------------------------------
    hunter_spawn_distance: float = 850.0  # u from the colony's centre
    hunter_speed: float = 80.0  # u/s when it has a light to chase
    hunter_wander_speed: float = 35.0  # u/s when it sees nothing
    hunter_eye_scale: float = 200.0  # u; hunters have better eyes than zooids
    hunter_threshold: float = 0.05  # the faintest light a hunter will follow
    hunter_give_up: float = 10.0  # s without seeing light before it leaves
    hunter_lifetime: float = 60.0  # s before it leaves regardless
    strike_distance: float = 45.0  # u
    kill_chance: float = 0.3  # chance a strike is fatal ...
    kill_chance_strained: float = 0.4  # ... plus this much times the target's strain
    startle_time: float = 4.0  # s a hunter backs off after a failed strike

    @property
    def members(self) -> int:
        """Number of members in the colony."""
        return len(self.roles)

    @property
    def steps(self) -> int:
        """Number of simulation steps in one run."""
        return round(self.duration / self.dt)

    @property
    def samples(self) -> int:
        """Number of trace samples recorded in one run."""
        return self.steps // self.record_every + 1


@dataclass(frozen=True)
class Scenario:
    """One set of conditions: body, leak, danger and the channels in play."""

    body: Body = Body.CHAIN
    leak: float = 1.0  # how much effort, strain and fear show as light (lambda in the README)
    hunter_rate: float = 0.0  # hunter arrivals per minute while no hunter is present
    mechanisms: Mechanisms = field(default_factory=Mechanisms)
    params: Params = field(default_factory=Params)

    def label(self) -> str:
        """A short human-readable description, used in logs and file names."""
        off = [
            name
            for name in ("relay", "rhythm", "care", "alarm", "suppression")
            if not getattr(self.mechanisms, name)
        ]
        knocked = f", without {'+'.join(off)}" if off else ""
        return f"{self.body} body, leak {self.leak:g}, hunters {self.hunter_rate:g}/min{knocked}"
