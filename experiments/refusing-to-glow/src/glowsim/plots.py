"""Figures, drawn from the CSV files the studies write (no simulation happens here).

Colours: the three refusals take the first three slots of a colour-blind-safe
categorical palette (dark, Lantern, Echo), the all-glowing baseline is grey,
and cost maps use a blue (gain) to red (loss) scale with a grey zero.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

Row = dict[str, str]
FloatArray = npt.NDArray[np.float64]

# ------------------------------------------------------------------- palette

INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
BASELINE = "#8a8a8a"
STANCE_COLOUR = {"dark": "#257de0", "lantern": "#f47230", "echo": "#00b894"}
STANCE_NAME = {"dark": "goes dark", "lantern": "carries the Lantern", "echo": "loops the Echo"}
STANCES = ("dark", "lantern", "echo")
# Negative costs (worse off than if everyone glowed) are red, positive (better off) blue.
COST_MAP = LinearSegmentedColormap.from_list(
    "loss_gain", ["#b3261e", "#f08a8a", "#efefef", "#519ced", "#0f4a96"]
)

#: The four journey conditions, in the order of every figure's columns.
CONDITIONS: tuple[tuple[str, str, str], ...] = (
    ("chain", "0.0", "Chain, calm water"),
    ("chain", "2.0", "Chain, hunters about"),
    ("free", "0.0", "Free swimmers, calm water"),
    ("free", "2.0", "Free swimmers, hunters about"),
)
POSITIONS = ("head flare", "thruster 1", "thruster 2", "thruster 3", "tail flare")

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
    }
)

# ---------------------------------------------------------------- data access


def load(path: Path) -> list[Row]:
    """Read a CSV (optionally gzip-compressed) into a list of string dicts."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as handle:
        return list(csv.DictReader(handle))


def select(rows: Iterable[Row], **match: str) -> list[Row]:
    """Rows whose fields equal every given value."""
    return [row for row in rows if all(row[key] == value for key, value in match.items())]


def one(rows: Iterable[Row], **match: str) -> Row:
    """The single row matching the given values."""
    found = select(rows, **match)
    if len(found) != 1:
        raise LookupError(f"expected one row for {match}, found {len(found)}")
    return found[0]


def num(row: Row, key: str) -> float:
    """A numeric field, NaN when blank."""
    return float(row[key]) if row[key] != "" else float("nan")


# ------------------------------------------------------------------- helpers


def _header(
    fig: Figure, title: str, subtitle: str, legend: bool = True, with_baseline: bool = False
) -> float:
    """Title, subtitle and (optionally) the stance legend, placed in inches from the top.

    Returns the figure fraction below which the panels should sit.
    """
    height = float(fig.get_figheight())

    def below_top(inches: float) -> float:
        return 1.0 - inches / height

    fig.text(
        0.01, below_top(0.12), title, ha="left", va="top", fontsize=13, weight="bold", color=INK
    )
    fig.text(0.01, below_top(0.42), subtitle, ha="left", va="top", fontsize=9.5, color=INK_2)
    if legend:
        handles = [Line2D([], [], color=STANCE_COLOUR[s], lw=2, marker="o", ms=5) for s in STANCES]
        labels = [f"one member {STANCE_NAME[s]}" for s in STANCES]
        if with_baseline:
            handles.insert(0, Line2D([], [], color=BASELINE, lw=2))
            labels.insert(0, "everyone glows")
        fig.legend(
            handles,
            labels,
            loc="upper left",
            bbox_to_anchor=(0.005, below_top(0.62)),
            ncol=len(labels),
            fontsize=9,
            handlelength=1.8,
            columnspacing=1.6,
            labelcolor=INK,
        )
    return below_top(1.0 if legend else 0.7)


def _signed(value: float, digits: int) -> str:
    """A signed number for a cell label, writing values that round to zero as plain 0."""
    text = f"{value:+.{digits}f}"
    return f"{0:.{digits}f}" if float(text) == 0 else text


def _zero(ax: Axes, vertical: bool = False) -> None:
    (ax.axvline if vertical else ax.axhline)(0.0, color=AXIS, lw=0.9, zorder=1)


def _dots(ax: Axes, rows: Sequence[Row | None], labels: Sequence[str], scale: float = 1.0) -> None:
    """Horizontal dot-and-interval plot: one group per label, one dot per stance.

    ``rows`` holds one cost row per (label, stance), label-major, or None where
    nothing was measured.
    """
    offsets = {"dark": -0.22, "lantern": 0.0, "echo": 0.22}
    for g in range(len(labels)):
        for k, stance in enumerate(STANCES):
            row = rows[g * len(STANCES) + k]
            if row is None:
                continue
            y = g + offsets[stance]
            mean, low, high = (num(row, key) * scale for key in ("cost", "cost_low", "cost_high"))
            ax.plot([low, high], [y, y], color=STANCE_COLOUR[stance], lw=2, solid_capstyle="round")
            ax.plot(mean, y, "o", color=STANCE_COLOUR[stance], ms=6, mec="white", mew=1.2, zorder=3)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.grid(axis="y", visible=False)
    _zero(ax, vertical=True)


# ------------------------------------------------------------ journey traces


TRACE_ROWS: tuple[tuple[str, str, float], ...] = (
    # (metric, row label, scale)
    ("progress", "Way covered, everyone glowing\n(share of the journey)", 1.0),
    ("progress", "Way covered\n(percentage points vs all glowing)", 100.0),
    ("knowledge", "Thrusters' knowledge of the way\n(change, 0..1 scale)", 1.0),
    ("alarm", "Fear in the colony\n(change, 0..1 scale)", 1.0),
    ("sheltered", "Members safe in shelter\n(change, members)", 1.0),
)


def journey_timeseries(data: Path, out: Path) -> None:
    """The cost of one refusal over the journey, in four conditions."""
    rows = load(data / "journey_traces.csv")
    fig, axes = plt.subplots(
        len(TRACE_ROWS), len(CONDITIONS), figsize=(13, 12.5), sharex=True, sharey="row"
    )
    for c, (body, rate, label) in enumerate(CONDITIONS):
        here = select(rows, body=body, hunter_rate=rate)
        for r, (metric, ylabel, scale) in enumerate(TRACE_ROWS):
            ax = axes[r, c]
            series = select(here, metric=metric)
            if r == 0:
                base = select(series, stance="glow")
                t = np.array([num(x, "t") for x in base])
                ax.fill_between(
                    t,
                    [num(x, "low") for x in base],
                    [num(x, "high") for x in base],
                    color=BASELINE,
                    alpha=0.2,
                    lw=0,
                )
                ax.plot(t, [num(x, "value") for x in base], color=BASELINE, lw=2)
                ax.set_ylim(0, 1.02)
                ax.set_title(label, loc="left")
            else:
                for stance in STANCES:
                    line = select(series, stance=stance)
                    t = np.array([num(x, "t") for x in line])
                    mean = np.array([num(x, "value") for x in line]) * scale
                    low = np.array([num(x, "low") for x in line]) * scale
                    high = np.array([num(x, "high") for x in line]) * scale
                    ax.fill_between(t, low, high, color=STANCE_COLOUR[stance], alpha=0.15, lw=0)
                    ax.plot(t, mean, color=STANCE_COLOUR[stance], lw=2)
                _zero(ax)
            if c == 0:
                ax.set_ylabel(ylabel, fontsize=8.5)
            if r == len(TRACE_ROWS) - 1:
                ax.set_xlabel("time (s)")
    top = _header(
        fig,
        "What one refusal costs, second by second",
        "Same seas, paired: each line is (one member refusing) minus (everyone glowing), "
        "averaged over 300 seas and over which member refuses. Bands: 95% intervals.",
        with_baseline=True,
    )
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------- who pays


def journey_who_pays(data: Path, out: Path) -> None:
    """The refuser's gain or loss next to the others', and the delay, per condition."""
    rows = select(load(data / "journey_costs.csv"), refuser="any")
    panels = (
        ("refuser_alive", "The refuser: chance of surviving\n(percentage points)", 100.0),
        (
            "refuser_sheltered",
            "The refuser: chance of reaching shelter\n(percentage points)",
            100.0,
        ),
        ("others_sheltered", "The other four: members reaching\nshelter alive (members)", 1.0),
        ("time_to_shelter", "The colony: time until every\nsurvivor is sheltered (s)", 1.0),
    )
    labels = [label for _, _, label in CONDITIONS]
    fig, axes = plt.subplots(1, len(panels), figsize=(14, 4.8), sharey=True)
    for ax, (outcome, title, scale) in zip(axes, panels, strict=True):
        cells: list[Row | None] = [
            one(rows, body=body, hunter_rate=rate, stance=stance, outcome=outcome)
            for body, rate, _ in CONDITIONS
            for stance in STANCES
        ]
        _dots(ax, cells, labels, scale)
        ax.set_title(title, loc="left", fontsize=9.5)
    top = _header(
        fig,
        "Who pays when one member refuses to glow",
        "Paired cost (refusing minus all glowing), one member chosen at random. "
        "Dots: mean over 300 seas; lines: 95% intervals.",
    )
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out)
    plt.close(fig)


def journey_positions(data: Path, out: Path) -> None:
    """How the cost depends on which member refuses."""
    rows = load(data / "journey_costs.csv")
    panels = (
        ("chain", "0.0", "time_to_shelter", "Chain, calm: delay (s)", 1.0),
        ("free", "0.0", "time_to_shelter", "Free swimmers, calm: delay (s)", 1.0),
        ("chain", "2.0", "colony_sheltered", "Chain, hunters: members sheltered", 1.0),
        ("free", "2.0", "colony_sheltered", "Free swimmers, hunters: members sheltered", 1.0),
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.4), sharey=True)
    for ax, (body, rate, outcome, title, scale) in zip(axes, panels, strict=True):
        cells: list[Row | None] = [
            one(rows, body=body, hunter_rate=rate, refuser=position, stance=stance, outcome=outcome)
            for position in POSITIONS
            for stance in STANCES
        ]
        _dots(ax, cells, POSITIONS, scale)
        ax.set_title(title, loc="left", fontsize=9.5)
    top = _header(
        fig,
        "Who refuses matters",
        "Paired cost to the whole colony by the refuser's place in the colony "
        "(Flares at head and tail). 300 seas; lines: 95% intervals.",
    )
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out)
    plt.close(fig)


# ------------------------------------------------------------------ channels


CHANNEL_LABELS = {
    "none": "every channel reads light",
    "relay": "the way is known without light",
    "rhythm": "push does not depend on keeping in step",
    "care": "strain heals the same, seen or not",
    "alarm": "fear neither shows nor spreads",
    "suppression": "holding light in is free",
}


def channels(data: Path, out: Path) -> None:
    """How much of the cost flows through each channel: make it blind to light and compare."""
    rows = select(load(data / "channels_costs.csv"), refuser="any")
    panels = (
        ("0.0", "time_to_shelter", "Calm water: delay (s)", 1.0),
        ("2.0", "others_sheltered", "Hunters: the other four sheltered (members)", 1.0),
        ("2.0", "refuser_sheltered", "Hunters: the refuser sheltered (points)", 100.0),
    )
    fig, axes = plt.subplots(1, len(panels), figsize=(13, 4.8), sharey=True)
    blinds = list(CHANNEL_LABELS)
    for ax, (rate, outcome, title, scale) in zip(axes, panels, strict=True):
        cells: list[Row | None] = []
        for blind in blinds:
            for stance in STANCES:
                found = select(rows, hunter_rate=rate, blind=blind, stance=stance, outcome=outcome)
                cells.append(found[0] if found else None)
        _dots(ax, cells, [CHANNEL_LABELS[b] for b in blinds], scale)
        ax.set_title(title, loc="left", fontsize=9.5)
    top = _header(
        fig,
        "Where the cost flows",
        "Chain body. Each row makes one channel blind to light; where a refusal's cost shrinks "
        "towards zero, that channel was carrying it. 200 seas; lines: 95% intervals.",
    )
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out)
    plt.close(fig)


# --------------------------------------------------------------- danger map


def danger_map(data: Path, out: Path) -> None:
    """Cost to the others and gain to the refuser over hunter rate and leak strength."""
    rows = select(load(data / "danger_costs.csv"), refuser="any")
    rates = sorted({num(r, "hunter_rate") for r in rows})
    leaks = sorted({num(r, "leak") for r in rows})
    # The two "other four" columns share one colour scale, the two "refuser" columns another.
    columns = (
        ("chain", "others_sheltered", "Chain: the other four\n(members sheltered)", 1.0),
        ("free", "others_sheltered", "Free swimmers: the other four\n(members sheltered)", 1.0),
        ("chain", "refuser_sheltered", "Chain: the refuser\n(chance sheltered, points)", 100.0),
        (
            "free",
            "refuser_sheltered",
            "Free swimmers: the refuser\n(chance sheltered, points)",
            100.0,
        ),
    )

    def grid(body: str, stance: str, outcome: str, scale: float) -> FloatArray:
        values = np.full((len(leaks), len(rates)), np.nan)
        for row in select(rows, body=body, stance=stance, outcome=outcome):
            i, j = leaks.index(num(row, "leak")), rates.index(num(row, "hunter_rate"))
            values[i, j] = num(row, "cost") * scale
        return values

    # One symmetric colour scale per kind of outcome, so equal colours mean equal amounts.
    limits = {}
    for outcome, scale in (("others_sheltered", 1.0), ("refuser_sheltered", 100.0)):
        biggest = max(
            np.nanmax(np.abs(grid(body, stance, outcome, scale)))
            for body in ("chain", "free")
            for stance in STANCES
        )
        limits[outcome] = biggest

    fig, axes = plt.subplots(len(STANCES), len(columns), figsize=(13, 11.5))
    fig.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.14, wspace=0.25, hspace=0.3)
    images = {}
    for r, stance in enumerate(STANCES):
        for c, (body, outcome, title, scale) in enumerate(columns):
            ax = axes[r, c]
            values = grid(body, stance, outcome, scale)
            limit = limits[outcome]
            image = ax.imshow(
                values,
                origin="lower",
                cmap=COST_MAP,
                aspect="auto",
                norm=TwoSlopeNorm(0.0, -limit, limit),
            )
            for i in range(len(leaks)):
                for j in range(len(rates)):
                    v = values[i, j]
                    shade = abs(v) / limit > 0.55
                    ax.text(
                        j,
                        i,
                        _signed(v, 2 if scale == 1.0 else 0),
                        ha="center",
                        va="center",
                        fontsize=7.5,
                        color="white" if shade else INK,
                    )
            ax.set_xticks(range(len(rates)), [f"{x:g}" for x in rates])
            ax.set_yticks(range(len(leaks)), [f"{x:g}" for x in leaks])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if r == 0:
                ax.set_title(title, loc="left", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f"one member {STANCE_NAME[stance]}\n\nleak strength", color=INK)
            if r == len(STANCES) - 1:
                ax.set_xlabel("hunters per minute")
            images[outcome] = image

    # One colour bar under each pair of columns that shares a scale.
    for (outcome, label), (left, right) in zip(
        (
            ("others_sheltered", "the other four: change in members sheltered"),
            ("refuser_sheltered", "the refuser: change in chance sheltered (points)"),
        ),
        ((axes[-1, 0], axes[-1, 1]), (axes[-1, 2], axes[-1, 3])),
        strict=True,
    ):
        x0, x1 = left.get_position().x0, right.get_position().x1
        cax = fig.add_axes((x0, 0.055, x1 - x0, 0.012))
        bar = fig.colorbar(images[outcome], cax=cax, orientation="horizontal")
        bar.outline.set_visible(False)
        bar.set_label(
            f"{label}\nred: worse off than if everyone glowed  ·  blue: better off", color=INK_2
        )
    _header(
        fig,
        "Where darkness pays, and for whom",
        "Paired cost of one refusal (one member at random), by hunter rate and how much light "
        "leaks. 200 seas per cell.",
        legend=False,
    )
    fig.savefig(out)
    plt.close(fig)


FIGURES: dict[str, Callable[[Path, Path], None]] = {
    "journey_timeseries.png": journey_timeseries,
    "journey_who_pays.png": journey_who_pays,
    "journey_positions.png": journey_positions,
    "channels.png": channels,
    "danger_map.png": danger_map,
}


def draw_all(data: Path, figures: Path) -> None:
    """Draw every figure whose data exists."""
    figures.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        try:
            draw(data, figures / name)
            print(f"  drew {name}", flush=True)
        except FileNotFoundError as missing:
            print(f"  skipped {name}: {missing.filename} not found", flush=True)
