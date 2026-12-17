"""The four stances a member can take, and what each one's light carries.

Glowing lets your light out: it shows where you are, keeps the colony's beat,
says how you are and passes on the way. Each refusal hides some of that. The
Lantern and the Echo are the two cells already in the game (``sim/segments.gd``):
the Lantern is steady borrowed light, the Echo replays three seconds of you.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum, StrEnum

import numpy as np
import numpy.typing as npt


class Stance(StrEnum):
    """How a member treats its own light."""

    GLOW = "glow"
    LANTERN = "lantern"
    ECHO = "echo"
    DARK = "dark"


class Beat(IntEnum):
    """Which beat, if any, a member's light shows."""

    NONE = 0  # steady or absent light: nothing to fall into step with
    TRUE = 1  # the member's real, current beat
    STALE = 2  # a recording: the beat it had when the loop was made


@dataclass(frozen=True)
class Signals:
    """What one stance's light carries to the rest of the colony (and to hunters)."""

    visible: bool  # gives off any light: friends and hunters can find it
    beat: Beat  # which beat the light shows
    state: bool  # strain and fear show in the light
    knowledge: bool  # passes on the way to the goal
    suppressing: bool  # holds its own leaking light in, which costs push
    summary: str  # one line for tables and legends


SIGNALS: dict[Stance, Signals] = {
    Stance.GLOW: Signals(
        visible=True,
        beat=Beat.TRUE,
        state=True,
        knowledge=True,
        suppressing=False,
        summary="findable, readable, true",
    ),
    Stance.LANTERN: Signals(
        visible=True,
        beat=Beat.NONE,
        state=False,
        knowledge=False,
        suppressing=True,
        summary="findable, unreadable",
    ),
    Stance.ECHO: Signals(
        visible=True,
        beat=Beat.STALE,
        state=False,
        knowledge=False,
        suppressing=True,
        summary="findable, readable but stale",
    ),
    Stance.DARK: Signals(
        visible=False,
        beat=Beat.NONE,
        state=False,
        knowledge=False,
        suppressing=True,
        summary="unfindable, unreadable",
    ),
}

#: The three ways of refusing to glow, in the order they appear in every figure.
REFUSALS: tuple[Stance, ...] = (Stance.DARK, Stance.LANTERN, Stance.ECHO)

#: Integer code of each stance, used in the simulation's (runs, members) arrays.
CODE: dict[Stance, int] = {stance: index for index, stance in enumerate(Stance)}


@dataclass(frozen=True)
class SignalMasks:
    """Boolean (runs, members) arrays derived from a stance array, one per signal."""

    glow: npt.NDArray[np.bool_]
    lantern: npt.NDArray[np.bool_]
    echo: npt.NDArray[np.bool_]
    visible: npt.NDArray[np.bool_]
    true_beat: npt.NDArray[np.bool_]
    stale_beat: npt.NDArray[np.bool_]
    state: npt.NDArray[np.bool_]
    knowledge: npt.NDArray[np.bool_]
    suppressing: npt.NDArray[np.bool_]

    @classmethod
    def from_codes(cls, codes: npt.NDArray[np.int64]) -> SignalMasks:
        """Look up every signal for every member of every run."""

        def matching(**wanted: object) -> npt.NDArray[np.bool_]:
            # The members whose stance has every requested signal value.
            chosen = [
                CODE[stance]
                for stance, signals in SIGNALS.items()
                if all(getattr(signals, key) == value for key, value in wanted.items())
            ]
            return np.isin(codes, chosen)

        return cls(
            glow=codes == CODE[Stance.GLOW],
            lantern=codes == CODE[Stance.LANTERN],
            echo=codes == CODE[Stance.ECHO],
            visible=matching(visible=True),
            true_beat=matching(beat=Beat.TRUE),
            stale_beat=matching(beat=Beat.STALE),
            state=matching(state=True),
            knowledge=matching(knowledge=True),
            suppressing=matching(suppressing=True),
        )
