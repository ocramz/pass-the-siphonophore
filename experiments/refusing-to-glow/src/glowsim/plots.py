"""Figures, drawn from the CSV files the studies write (no simulation happens here).

Colours: the three refusals take the first three slots of a colour-blind-safe
categorical palette (dark, Lantern, Echo), the all-glowing baseline is grey,
and cost maps use a blue (gain) to red (loss) scale with a grey zero.
"""

from __future__ import annotations

import csv
import gzip
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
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


@dataclass(frozen=True)
class MapColumn:
    """One column of a grid of cost maps."""

    title: str
    scale: str  # columns with the same scale share one colour scale and one colour bar
    digits: int  # decimals in the cell labels


def _cost_maps(
    values: Sequence[Sequence[FloatArray]],
    row_labels: Sequence[str],
    columns: Sequence[MapColumn],
    bars: Mapping[str, str],
    rates: Sequence[float],
    leaks: Sequence[float],
    title: str,
    subtitle: str,
    out: Path,
) -> None:
    """A grid of leak-by-hunter-rate maps, coloured red (worse) to blue (better).

    ``values[r][c]`` is the (leak, rate) grid of row ``r``, column ``c``. ``bars``
    labels the colour bar of each scale; the columns of one scale must be adjacent.
    """
    # One symmetric colour scale per kind of outcome, so equal colours mean equal amounts.
    limits: dict[str, float] = {}
    for c, column in enumerate(columns):
        biggest = max(float(np.nanmax(np.abs(grid))) for grid in (row[c] for row in values))
        limits[column.scale] = max(limits.get(column.scale, 0.0), biggest, 1e-9)

    fig, axes = plt.subplots(
        len(row_labels), len(columns), figsize=(13, 0.6 + 3.65 * len(row_labels)), squeeze=False
    )
    top = 1.0 - 1.35 / fig.get_figheight()
    # Room at the bottom for the colour bars and their two-line labels, in inches.
    bottom = 1.6 / fig.get_figheight()
    fig.subplots_adjust(left=0.1, right=0.98, top=top, bottom=bottom, wspace=0.25, hspace=0.3)
    images = {}
    for r, label in enumerate(row_labels):
        for c, column in enumerate(columns):
            ax, grid, limit = axes[r, c], values[r][c], limits[column.scale]
            image = ax.imshow(
                grid,
                origin="lower",
                cmap=COST_MAP,
                aspect="auto",
                norm=TwoSlopeNorm(0.0, -limit, limit),
            )
            for i in range(len(leaks)):
                for j in range(len(rates)):
                    v = grid[i, j]
                    shade = abs(v) / limit > 0.55
                    ax.text(
                        j,
                        i,
                        _signed(v, column.digits),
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
                ax.set_title(column.title, loc="left", fontsize=9.5)
            if c == 0:
                ax.set_ylabel(f"{label}\n\nleak strength", color=INK)
            if r == len(row_labels) - 1:
                ax.set_xlabel("hunters per minute")
            images[column.scale] = image

    # One colour bar under each run of columns that shares a scale.
    for scale, bar_label in bars.items():
        shared = [c for c, column in enumerate(columns) if column.scale == scale]
        left, right = axes[-1, shared[0]], axes[-1, shared[-1]]
        x0, x1 = left.get_position().x0, right.get_position().x1
        height = fig.get_figheight()
        cax = fig.add_axes((x0, 0.72 / height, x1 - x0, 0.14 / height))
        bar = fig.colorbar(images[scale], cax=cax, orientation="horizontal")
        bar.outline.set_visible(False)
        bar.set_label(
            f"{bar_label}\nred: worse off than if everyone glowed  ·  blue: better off", color=INK_2
        )
    _header(fig, title, subtitle, legend=False)
    fig.savefig(out)
    plt.close(fig)


def _grid(
    rows: Sequence[Row], leaks: Sequence[float], rates: Sequence[float], scale: float
) -> FloatArray:
    """Cost rows of one series laid out as a (leak, rate) grid."""
    values = np.full((len(leaks), len(rates)), np.nan)
    for row in rows:
        i, j = leaks.index(num(row, "leak")), rates.index(num(row, "hunter_rate"))
        values[i, j] = num(row, "cost") * scale
    return values


def danger_map(data: Path, out: Path) -> None:
    """Cost to the others and gain to the refuser over hunter rate and leak strength."""
    rows = select(load(data / "danger_costs.csv"), refuser="any")
    rates = sorted({num(r, "hunter_rate") for r in rows})
    leaks = sorted({num(r, "leak") for r in rows})
    # The two "other four" columns share one colour scale, the two "refuser" columns another.
    plan = (
        ("chain", "others_sheltered", 1.0, "Chain: the other four\n(members sheltered)"),
        ("free", "others_sheltered", 1.0, "Free swimmers: the other four\n(members sheltered)"),
        ("chain", "refuser_sheltered", 100.0, "Chain: the refuser\n(chance sheltered, points)"),
        (
            "free",
            "refuser_sheltered",
            100.0,
            "Free swimmers: the refuser\n(chance sheltered, points)",
        ),
    )
    values = [
        [
            _grid(select(rows, body=body, stance=stance, outcome=outcome), leaks, rates, scale)
            for body, outcome, scale, _ in plan
        ]
        for stance in STANCES
    ]
    columns = [
        MapColumn(title, outcome, 2 if scale == 1.0 else 0) for _, outcome, scale, title in plan
    ]
    _cost_maps(
        values,
        [f"one member {STANCE_NAME[s]}" for s in STANCES],
        columns,
        {
            "others_sheltered": "the other four: change in members sheltered",
            "refuser_sheltered": "the refuser: change in chance sheltered (points)",
        },
        rates,
        leaks,
        "Where darkness pays, and for whom",
        "Paired cost of one refusal (one member at random), by hunter rate and how much light "
        "leaks. 200 seas per cell.",
        out,
    )


# ------------------------------------------------------------- colony study

#: Hunter rates as a light-to-deep red ramp; calm water is grey.
RATE_COLOUR = {
    "0.0": "#8a8a8a",
    "0.5": "#f2a59e",
    "1.0": "#e46a61",
    "2.0": "#c2352d",
    "4.0": "#7d1a15",
}
RATE_NAME = {"0.0": "calm water", "0.5": "0.5 hunters a minute", "1.0": "1", "2.0": "2", "4.0": "4"}
BODY_NAME = {"chain": "A chain", "free": "Free swimmers"}


def colony_how_many(data: Path, out: Path) -> None:
    """Members sheltered and alive against how many members are dark, by hunter rate."""
    rows = select(load(data / "colony_costs.csv"), leak="1.0", stance="dark")
    plan = (
        ("colony_sheltered", "Members alive and sheltered at the end"),
        ("colony_alive", "Members alive at the end"),
    )
    fig, axes = plt.subplots(len(plan), 2, figsize=(11, 7.6), sharex=True)
    for r, (outcome, label) in enumerate(plan):
        for c, body in enumerate(("chain", "free")):
            ax = axes[r, c]
            for rate, colour in RATE_COLOUR.items():
                series = sorted(
                    select(rows, body=body, hunter_rate=rate, outcome=outcome),
                    key=lambda row: int(row["count"]),
                )
                base = num(series[0], "baseline")
                counts = [0, *(int(row["count"]) for row in series)]
                level = [base, *(num(row, "refusal") for row in series)]
                low = [base, *(base + num(row, "cost_low") for row in series)]
                high = [base, *(base + num(row, "cost_high") for row in series)]
                ax.fill_between(counts, low, high, color=colour, alpha=0.18, lw=0)
                ax.plot(counts, level, color=colour, lw=2, marker="o", ms=4.5, mec="white", mew=1)
            ax.set_ylim(-0.2, 5.2)
            ax.set_xticks(range(6))
            if r == 0:
                ax.set_title(BODY_NAME[body], loc="left")
            if c == 0:
                ax.set_ylabel(label)
            if r == len(plan) - 1:
                ax.set_xlabel("members who go dark (averaged over which ones)")
    handles = [
        Line2D([], [], color=colour, lw=2, marker="o", ms=4.5) for colour in RATE_COLOUR.values()
    ]
    top = _header(
        fig,
        "When everyone goes dark, nobody is struck, and few get home",
        "Paired with the all-glowing colony on the same 200 seas, at the default leak. "
        "Bands: 95% intervals of the change.",
        legend=False,
    )
    fig.legend(
        handles,
        [
            RATE_NAME[rate] if rate in ("0.0", "0.5") else f"{RATE_NAME[rate]} a minute"
            for rate in RATE_COLOUR
        ],
        loc="upper left",
        bbox_to_anchor=(0.005, top + 0.08 / fig.get_figheight()),
        ncol=len(handles),
        handlelength=1.8,
        columnspacing=1.6,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, top - 0.25 / fig.get_figheight()))
    fig.savefig(out)
    plt.close(fig)


#: The three parties to one member's choice, and their colours.
PARTIES = (
    ("private", "the member who goes dark", "#6a4ce2"),
    ("others", "everyone else", "#8a8a8a"),
    ("colony", "the colony as a whole", INK),
)


def colony_choice(data: Path, out: Path, hunter_rate: str = "2.0") -> None:
    """What one more member going dark does, for itself and for the rest, by how many are dark."""
    rows = select(load(data / "colony_choice.csv"), leak="1.0", hunter_rate=hunter_rate)
    columns = {"private": "private_gain", "others": "others_effect", "colony": "colony_effect"}
    plan = (("alive", "Change in members alive"), ("sheltered", "Change in members sheltered"))
    fig, axes = plt.subplots(len(plan), 2, figsize=(11, 7.6), sharex=True)
    for r, (fate, label) in enumerate(plan):
        for c, body in enumerate(("chain", "free")):
            ax = axes[r, c]
            series = sorted(
                select(rows, body=body, fate=fate), key=lambda row: int(row["already_dark"])
            )
            already = [int(row["already_dark"]) for row in series]
            for party, _, colour in PARTIES:
                key = columns[party]
                prefix = key.split("_")[0]
                mean = [num(row, key) for row in series]
                low = [num(row, f"{prefix}_low") for row in series]
                high = [num(row, f"{prefix}_high") for row in series]
                ax.fill_between(already, low, high, color=colour, alpha=0.15, lw=0)
                ax.plot(already, mean, color=colour, lw=2, marker="o", ms=4.5, mec="white", mew=1)
            _zero(ax)
            ax.set_xticks(range(5))
            if r == 0:
                ax.set_title(BODY_NAME[body], loc="left")
            if c == 0:
                ax.set_ylabel(label)
            if r == len(plan) - 1:
                ax.set_xlabel("members already dark when one more joins them")
    top = _header(
        fig,
        "Going dark always tempts a member to survive, and rarely to get home",
        f"What one more member going dark changes, at {hunter_rate.rstrip('0').rstrip('.')} "
        "hunters a minute and the default leak, averaged over who joins whom. 200 seas; "
        "bands: 95% intervals.",
        legend=False,
    )
    fig.legend(
        [Line2D([], [], color=colour, lw=2, marker="o", ms=4.5) for _, _, colour in PARTIES],
        [f"for {name}" for _, name, _ in PARTIES],
        loc="upper left",
        bbox_to_anchor=(0.005, top + 0.08 / fig.get_figheight()),
        ncol=len(PARTIES),
        handlelength=1.8,
        columnspacing=1.6,
        labelcolor=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, top - 0.25 / fig.get_figheight()))
    fig.savefig(out)
    plt.close(fig)


def colony_map(data: Path, out: Path) -> None:
    """The whole colony refusing, against the whole colony glowing, over hunter rate and leak."""
    rows = select(load(data / "colony_costs.csv"), count="5")
    rates = sorted({num(r, "hunter_rate") for r in rows})
    leaks = sorted({num(r, "leak") for r in rows})
    plan = (
        ("chain", "colony_sheltered", "Chain: members sheltered"),
        ("free", "colony_sheltered", "Free swimmers: members sheltered"),
        ("chain", "colony_alive", "Chain: members alive"),
        ("free", "colony_alive", "Free swimmers: members alive"),
    )
    values = [
        [
            _grid(select(rows, body=body, stance=stance, outcome=outcome), leaks, rates, 1.0)
            for body, outcome, _ in plan
        ]
        for stance in STANCES
    ]
    _cost_maps(
        values,
        ["everyone goes dark", "everyone carries a Lantern", "everyone loops an Echo"],
        [MapColumn(title, outcome, 2) for _, outcome, title in plan],
        {
            "colony_sheltered": "change in members alive and sheltered at the end",
            "colony_alive": "change in members alive at the end",
        },
        rates,
        leaks,
        "No sea where the whole colony refusing gets more of it home",
        "The whole colony refusing, paired with the whole colony glowing on the same 200 seas.",
        out,
    )


FIGURES: dict[str, Callable[[Path, Path], None]] = {
    "journey_timeseries.png": journey_timeseries,
    "journey_who_pays.png": journey_who_pays,
    "journey_positions.png": journey_positions,
    "channels.png": channels,
    "danger_map.png": danger_map,
    "colony_how_many.png": colony_how_many,
    "colony_choice.png": colony_choice,
    "colony_map.png": colony_map,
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
