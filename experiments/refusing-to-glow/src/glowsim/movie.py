"""Movies: the same sea, side by side, with and without one member refusing.

Each movie runs the all-glowing baseline and one or more refusals on one sea.
Paired runs share every random number, so the panels are identical until the
refusal changes something, and every difference you see is its doing.

The sea is chosen to be representative rather than dramatic: among the seas
where the refusal changed the chosen outcome in its usual direction, the one
whose change is closest to the median. The caption says how often that
happens.

Rendering is plain NumPy (the light field) and Pillow (everything drawn),
piped into ffmpeg as raw frames.
"""

from __future__ import annotations

import math
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFont

from .analysis import paired_outcomes
from .experiment import BASELINE, Variant, position_name, run_paired
from .params import Body, Params, Role, Scenario
from .record import Frames
from .stances import Stance

FloatArray = npt.NDArray[np.float64]
RGB = tuple[int, int, int]

# ------------------------------------------------------------------ settings

FPS = 24
STRIDE = 2  # simulation steps per video frame: 24 frames/s x 0.2 s = 4.8x real time
PANEL_W, PANEL_H = 640, 400  # pixels per panel
HEADER_H = 70
STRIP_H = 150
GAP = 8
SCALE = 0.5  # pixels per world unit
FIELD_DOWNSAMPLE = 4  # the light field is computed at a quarter of the panel resolution
SNOW_TILE = 1600.0  # world units; marine snow repeats on this tile

BACKGROUND: RGB = (3, 10, 22)
THRUSTER_LIGHT: RGB = (94, 242, 230)  # the game's Thruster ping colour (5ef2e6)
FLARE_LIGHT: RGB = (255, 217, 106)  # the game's Flare ping colour (ffd96a)
LANTERN_LIGHT: RGB = (255, 176, 96)
LINK: RGB = (60, 96, 124)
SNOW: RGB = (34, 52, 70)
TEXT: RGB = (232, 244, 250)
TEXT_DIM: RGB = (140, 160, 175)
STRAIN: RGB = (255, 92, 80)
GOAL: RGB = (110, 220, 200)
# Panel identity on a dark background (the dark-mode steps of the figures' palette).
PANEL_COLOUR: dict[Stance, RGB] = {
    Stance.GLOW: (156, 156, 156),
    Stance.DARK: (51, 140, 237),
    Stance.LANTERN: (231, 102, 36),
    Stance.ECHO: (0, 168, 136),
}
#: How each panel's title describes its refuser.
STANCE_PHRASE: dict[Stance, str] = {
    Stance.GLOW: "glows",
    Stance.DARK: "goes dark",
    Stance.LANTERN: "carries the Lantern",
    Stance.ECHO: "loops the Echo",
}

FONT_FILE = Path(__file__).resolve().parents[4] / "fonts" / "Manrope.ttf"


@cache
def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """The game's own typeface when available, Pillow's default otherwise."""
    try:
        return ImageFont.truetype(str(FONT_FILE), size)
    except OSError:
        return ImageFont.load_default(size)


# -------------------------------------------------------------------- specs


@dataclass(frozen=True)
class MovieSpec:
    """One movie: a condition, the variants to show side by side, and how to pick the sea."""

    name: str
    title: str
    body: Body
    hunter_rate: float
    variants: tuple[Variant, ...]  # the first is the baseline; the second picks the sea
    choose_by: str  # the outcome whose typical change the chosen sea should show
    leak: float = 1.0
    candidates: int = 200  # seas to choose from

    def scenario(self) -> Scenario:
        return Scenario(self.body, self.leak, self.hunter_rate)


MOVIES: tuple[MovieSpec, ...] = (
    MovieSpec(
        name="chain_calm_middle_dark",
        title="A chain in calm water: the middle Thruster goes dark",
        body=Body.CHAIN,
        hunter_rate=0.0,
        variants=(BASELINE, Variant.one(2, Stance.DARK)),
        choose_by="time_to_shelter",
    ),
    MovieSpec(
        name="chain_hunted_head_dark",
        title="A chain with hunters about: the head Flare goes dark",
        body=Body.CHAIN,
        hunter_rate=2.0,
        variants=(BASELINE, Variant.one(0, Stance.DARK)),
        choose_by="others_sheltered",
    ),
    MovieSpec(
        name="free_calm_tail_dark",
        title="Free swimmers in calm water: the tail Flare goes dark",
        body=Body.FREE,
        hunter_rate=0.0,
        variants=(BASELINE, Variant.one(4, Stance.DARK)),
        choose_by="others_sheltered",
    ),
    MovieSpec(
        name="free_hunted_stances",
        title="Free swimmers with hunters about: three ways for Thruster 2 to refuse",
        body=Body.FREE,
        hunter_rate=2.0,
        variants=(
            BASELINE,
            Variant.one(2, Stance.DARK),
            Variant.one(2, Stance.LANTERN),
            Variant.one(2, Stance.ECHO),
        ),
        choose_by="refuser_sheltered",
    ),
)


# ------------------------------------------------------------- choosing a sea


def choose_sea(spec: MovieSpec) -> tuple[int, str]:
    """Pick a representative sea for ``spec`` and describe how typical it is."""
    batch = run_paired(spec.scenario(), spec.variants[:2], range(spec.candidates))
    pair = next(p for p in paired_outcomes(batch) if p.outcome == spec.choose_by)
    delta = pair.delta
    direction = np.sign(np.nanmean(delta))
    changed = (np.sign(delta) == direction) & (delta != 0)
    if spec.hunter_rate > 0:
        changed &= batch.hunters[0] > 0  # a sea where a hunter actually came
    if not changed.any():
        changed = np.ones_like(changed)
    candidates = np.flatnonzero(changed)
    target = np.median(delta[candidates])
    seed = int(candidates[np.argmin(np.abs(delta[candidates] - target))])
    share = changed.mean()
    note = (
        f"Sea {seed}: one of the {share:.0%} of {spec.candidates} seas where the refusal changed "
        f"'{spec.choose_by.replace('_', ' ')}' in its usual direction, near the median change."
    )
    return seed, note


# ---------------------------------------------------------------- rendering


@dataclass
class Panel:
    """One run to draw, with what is needed to draw it."""

    label: str
    colour: RGB
    variant: Variant
    frames: Frames
    camera: FloatArray  # (steps, 2) smoothed centre of view
    progress: FloatArray  # (steps,) share of the way covered by surviving members
    losses: list[int]  # steps at which a member was lost


def _camera(frames: Frames) -> FloatArray:
    """Follow the surviving members' centre, smoothed so the view glides."""
    alive = frames.alive[0]
    pos = frames.pos[0]
    count = np.maximum(alive.sum(axis=1, keepdims=True), 1)
    centre = (pos * alive[..., None]).sum(axis=1) / count
    smooth: FloatArray = np.empty_like(centre)
    smooth[0] = centre[0]
    for k in range(1, len(centre)):
        smooth[k] = smooth[k - 1] + 0.08 * (centre[k] - smooth[k - 1])
    return smooth


def _progress(frames: Frames, params: Params) -> FloatArray:
    goal = np.array([params.goal_distance, 0.0])
    distance = np.linalg.norm(frames.pos[0] - goal, axis=-1)
    share = np.where(frames.sheltered[0], 1.0, np.clip(1 - distance / params.goal_distance, 0, 1))
    alive = frames.alive[0]
    progress: FloatArray = np.where(alive, share, 0.0).sum(axis=1) / np.maximum(
        alive.sum(axis=1), 1
    )
    return progress


def _light_colours(variant: Variant, roles: Sequence[Role]) -> FloatArray:
    """The colour of each member's light: its role's, or the Lantern's."""
    colours = np.array(
        [FLARE_LIGHT if role is Role.FLARE else THRUSTER_LIGHT for role in roles], dtype=float
    )
    if variant.refuser is not None and variant.stance is Stance.LANTERN:
        colours[variant.refuser] = LANTERN_LIGHT
    scaled: FloatArray = colours / 255.0
    return scaled


class Painter:
    """Draws panels, the header and the strip for one movie."""

    def __init__(self, spec: MovieSpec, panels: list[Panel], caption: str, end: int) -> None:
        self.spec = spec
        self.panels = panels
        self.caption = caption
        self.end = end  # last step drawn
        self.params = spec.scenario().params
        self.cols = 2
        self.rows = math.ceil(len(panels) / self.cols)
        width = self.cols * PANEL_W + (self.cols - 1) * GAP
        height = HEADER_H + self.rows * PANEL_H + (self.rows - 1) * GAP + STRIP_H
        self.size = (width + width % 2, height + height % 2)
        rng = np.random.default_rng(7)
        self.snow = rng.uniform(0, SNOW_TILE, (700, 2))
        self.snow_size = rng.choice([1, 1, 1, 2], 700)
        # The light field is evaluated on this grid of panel pixels.
        gx = (np.arange(PANEL_W // FIELD_DOWNSAMPLE) + 0.5) * FIELD_DOWNSAMPLE - PANEL_W / 2
        gy = (np.arange(PANEL_H // FIELD_DOWNSAMPLE) + 0.5) * FIELD_DOWNSAMPLE - PANEL_H / 2
        self.grid_x, self.grid_y = np.meshgrid(gx / SCALE, gy / SCALE)

    # --- one panel ------------------------------------------------------------

    def _to_screen(self, world: FloatArray, camera: FloatArray) -> FloatArray:
        screen: FloatArray = (world - camera) * SCALE + np.array([PANEL_W / 2, PANEL_H / 2])
        return screen

    def _light_field(self, panel: Panel, k: int) -> Image.Image:
        """Additive glow of every member's light, tone-mapped onto the background.

        The field uses light as eyes register it (smoothed over a beat), so the
        water does not flash; each member's own dot still pulses with its beat.
        """
        f = panel.frames
        colours = _light_colours(panel.variant, self.params.roles)
        field = np.zeros((*self.grid_x.shape, 3))
        rel = f.pos[0, k] - panel.camera[k]
        for i in range(len(self.params.roles)):
            glow = f.glow[0, k, i]
            if not f.alive[0, k, i] or glow <= 0:
                continue
            d2 = (self.grid_x - rel[i, 0]) ** 2 + (self.grid_y - rel[i, 1]) ** 2
            reach = 22.0 + 28.0 * glow
            core = np.exp(-d2 / (2 * reach**2)) + 0.08 * np.exp(-d2 / (2 * (4 * reach) ** 2))
            field += glow * core[..., None] * colours[i]
        shine = 1.0 - np.exp(-0.9 * field)
        base = np.array(BACKGROUND, dtype=float) / 255.0
        rgb = base + (1.0 - base) * shine
        small = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8), "RGB")
        return small.resize((PANEL_W, PANEL_H), Image.Resampling.BILINEAR)

    def _panel(self, panel: Panel, k: int) -> Image.Image:
        f, p = panel.frames, self.params
        camera = panel.camera[k]
        image = self._light_field(panel, k)
        draw = ImageDraw.Draw(image, "RGBA")

        # Marine snow, fixed in the water, so motion is visible.
        snow = (self.snow - camera + SNOW_TILE / 2) % SNOW_TILE - SNOW_TILE / 2
        for (x, y), size in zip(
            snow * SCALE + [PANEL_W / 2, PANEL_H / 2], self.snow_size, strict=True
        ):
            if 0 <= x < PANEL_W and 0 <= y < PANEL_H:
                draw.rectangle((x, y, x + size - 1, y + size - 1), fill=SNOW)

        # The shelter, or an arrow towards it.
        goal = np.array([p.goal_distance, 0.0])
        g = self._to_screen(goal, camera)
        radius = p.goal_radius * SCALE
        if -radius < g[0] < PANEL_W + radius and -radius < g[1] < PANEL_H + radius:
            draw.ellipse(
                (g[0] - radius, g[1] - radius, g[0] + radius, g[1] + radius),
                outline=(*GOAL, 150),
                width=2,
            )
            # Label the ring above its top, kept inside the panel (and below the
            # panel's title and clock) when the ring is cut off.
            half_width = font(13).getlength("shelter") / 2 + 8
            label_x = min(max(g[0], half_width), PANEL_W - half_width)
            label_y = max(g[1] - radius - 16, 44)
            draw.text((label_x, label_y), "shelter", font=font(13), fill=(*GOAL, 200), anchor="mm")
        else:
            self._edge_marker(draw, g, GOAL, f"shelter {np.linalg.norm(goal - camera):.0f} u")

        pos = self._to_screen(f.pos[0, k], camera)
        alive, members = f.alive[0, k], len(p.roles)

        # Links of the chain, and holding formation.
        if self.spec.body is Body.CHAIN:
            for i in range(members - 1):
                if alive[i] and alive[i + 1]:
                    draw.line([tuple(pos[i]), tuple(pos[i + 1])], fill=LINK, width=3)
        for i, j in zip(*np.nonzero(f.holds[0, k]), strict=True):
            draw.line([tuple(pos[i]), tuple(pos[j])], fill=(255, 255, 255, 110), width=1)

        # Members.
        for i in range(members):
            x, y = pos[i]
            if not alive[i]:
                draw.line([(x - 6, y - 6), (x + 6, y + 6)], fill=(110, 110, 120), width=2)
                draw.line([(x - 6, y + 6), (x + 6, y - 6)], fill=(110, 110, 120), width=2)
                continue
            role_light = FLARE_LIGHT if p.roles[i] is Role.FLARE else THRUSTER_LIGHT
            brightness = 0.3 + 0.7 * min(1.0, f.light[0, k, i] / 1.2)
            fill = tuple(int(c * brightness) for c in role_light)
            if panel.variant.refuser == i and panel.variant.stance is Stance.DARK:
                fill = (18, 24, 34)
            draw.ellipse((x - 9, y - 9, x + 9, y + 9), fill=fill, outline=(200, 215, 225, 160))
            strain = f.strain[0, k, i]
            if strain > 0.15:
                r = 13
                draw.ellipse(
                    (x - r, y - r, x + r, y + r), outline=(*STRAIN, int(255 * strain)), width=2
                )
            if panel.variant.refuser == i:
                r = 17
                draw.arc((x - r, y - r, x + r, y + r), 20, 160, fill=panel.colour, width=2)
                draw.text(
                    (x, y + 30),
                    panel.variant.stance.value,
                    font=font(12),
                    fill=panel.colour,
                    anchor="mm",
                )

        # The hunter: a dark body with a red eye, or an arrow if it is out of view.
        if f.hunter_active[0, k]:
            h = self._to_screen(f.hunter_pos[0, k], camera)
            previous = f.hunter_pos[0, max(k - 1, 0)]
            heading = f.hunter_pos[0, k] - previous
            angle = math.atan2(heading[1], heading[0]) if np.any(heading) else 0.0
            if 0 <= h[0] < PANEL_W and 0 <= h[1] < PANEL_H:
                self._hunter(draw, h, angle)
            else:
                self._edge_marker(draw, h, STRAIN, "hunter")

        # Labels: whose panel this is, the clock, the count, the way covered.
        draw.rectangle((0, 0, PANEL_W, 4), fill=panel.colour)
        draw.text((12, 12), panel.label, font=font(17), fill=TEXT)
        draw.text(
            (PANEL_W - 12, 12), f"{f.time[k]:5.1f} s", font=font(15), fill=TEXT_DIM, anchor="ra"
        )
        safe = int((f.alive[0, k] & f.sheltered[0, k]).sum())
        lost = int((~f.alive[0, k]).sum())
        status = f"sheltered {safe}/{members}" + (f"   lost {lost}" if lost else "")
        draw.text((12, PANEL_H - 30), status, font=font(14), fill=TEXT_DIM)
        bar = int((PANEL_W - 24) * panel.progress[k])
        draw.rectangle((12, PANEL_H - 10, PANEL_W - 12, PANEL_H - 7), fill=(30, 44, 58))
        draw.rectangle((12, PANEL_H - 10, 12 + bar, PANEL_H - 7), fill=panel.colour)
        return image

    def _hunter(self, draw: ImageDraw.ImageDraw, at: FloatArray, angle: float) -> None:
        ca, sa = math.cos(angle), math.sin(angle)
        outline = []
        for t in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            ex, ey = 20 * math.cos(t), 9 * math.sin(t)
            outline.append((at[0] + ex * ca - ey * sa, at[1] + ex * sa + ey * ca))
        draw.polygon(outline, fill=(8, 10, 14), outline=(150, 50, 44))
        eye = (at[0] + 12 * ca, at[1] + 12 * sa)
        draw.ellipse((eye[0] - 3, eye[1] - 3, eye[0] + 3, eye[1] + 3), fill=(255, 70, 60))

    def _edge_marker(
        self, draw: ImageDraw.ImageDraw, target: FloatArray, colour: RGB, text: str
    ) -> None:
        """A small triangle on the panel edge pointing at something out of view."""
        centre = np.array([PANEL_W / 2, PANEL_H / 2])
        direction = target - centre
        direction /= max(float(np.linalg.norm(direction)), 1e-9)
        reach = min(
            (PANEL_W / 2 - 28) / max(abs(direction[0]), 1e-9),
            (PANEL_H / 2 - 40) / max(abs(direction[1]), 1e-9),
        )
        tip = centre + direction * reach
        normal = np.array([-direction[1], direction[0]])
        triangle = [
            tuple(tip + direction * 9),
            tuple(tip - direction * 5 + normal * 7),
            tuple(tip - direction * 5 - normal * 7),
        ]
        draw.polygon(triangle, fill=(*colour, 220))
        # Set the label back from the arrow by half its own width, so they never overlap.
        half_width = font(12).getlength(text) / 2
        back = 16 + half_width * abs(direction[0]) + 8 * abs(direction[1])
        draw.text(
            tuple(tip - direction * back), text, font=font(12), fill=(*colour, 220), anchor="mm"
        )

    # --- the whole frame ----------------------------------------------------------

    def frame(self, k: int) -> Image.Image:
        canvas = Image.new("RGB", self.size, (0, 0, 0))
        draw = ImageDraw.Draw(canvas)
        draw.text((14, 12), self.spec.title, font=font(20), fill=TEXT)
        draw.text((14, 42), self.caption, font=font(13), fill=TEXT_DIM)
        for n, panel in enumerate(self.panels):
            row, col = divmod(n, self.cols)
            x = col * (PANEL_W + GAP)
            y = HEADER_H + row * (PANEL_H + GAP)
            canvas.paste(self._panel(panel, k), (x, y))
        self._strip(draw, k)
        return canvas

    def _strip(self, draw: ImageDraw.ImageDraw, k: int) -> None:
        """Way covered over time for every panel, up to now, with losses marked."""
        top = self.size[1] - STRIP_H + 14
        left, right, bottom = 120, self.size[0] - 20, self.size[1] - 30
        frames = self.panels[0].frames
        t_end = frames.time[self.end]
        draw.text((14, top - 6), "way\ncovered", font=font(12), fill=TEXT_DIM)
        draw.text((left - 8, top), "100%", font=font(11), fill=TEXT_DIM, anchor="rm")
        draw.text((left - 8, bottom), "0", font=font(11), fill=TEXT_DIM, anchor="rm")
        draw.line([(left, bottom), (right, bottom)], fill=(60, 70, 80))
        for t in range(0, int(t_end) + 1, 25):
            x = left + (right - left) * t / t_end
            draw.text((x, bottom + 6), f"{t} s", font=font(11), fill=TEXT_DIM, anchor="ma")

        def point(step: int, value: float) -> tuple[float, float]:
            return (
                left + (right - left) * frames.time[step] / t_end,
                bottom - (bottom - top) * value,
            )

        for panel in self.panels:
            steps = range(0, k + 1, 2)
            line = [point(s, panel.progress[s]) for s in steps]
            if len(line) > 1:
                draw.line(line, fill=panel.colour, width=2)
            for s in panel.losses:
                if s > k:
                    break
                x, y = point(s, panel.progress[s])
                draw.line([(x - 5, y - 5), (x + 5, y + 5)], fill=panel.colour, width=2)
                draw.line([(x - 5, y + 5), (x + 5, y - 5)], fill=panel.colour, width=2)
        cursor = point(k, 0.0)[0]
        draw.line([(cursor, top), (cursor, bottom)], fill=(90, 100, 110))


def render(spec: MovieSpec, out: Path, seed: int | None = None) -> Path:
    """Choose a sea (unless given), run it, and write ``<name>.mp4`` and a poster ``.png``."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is needed to render movies")
    note = f"Sea {seed}."
    if seed is None:
        seed, note = choose_sea(spec)
    scenario = spec.scenario()
    keep = [(v, 0) for v in range(len(spec.variants))]
    batch = run_paired(scenario, spec.variants, [seed], keep_frames=keep)
    roles = scenario.params.roles

    panels = []
    for v, variant in enumerate(spec.variants):
        frames = batch.frames[(v, 0)]
        if variant.refuser is None:
            label = "Everyone glows"
        else:
            who = position_name(variant.refuser, roles).capitalize()
            label = f"{who} {STANCE_PHRASE[variant.stance]}"
        alive = frames.alive[0]
        losses = [int(s) for s in np.flatnonzero((alive[:-1] & ~alive[1:]).any(axis=1)) + 1]
        panels.append(
            Panel(
                label,
                PANEL_COLOUR[variant.stance],
                variant,
                frames,
                _camera(frames),
                _progress(frames, scenario.params),
                losses,
            )
        )

    # Stop a few seconds after the last panel's colony is sheltered (or at the end).
    arrivals = batch.arrival[:, 0]
    last = float(np.max(np.where(np.isfinite(arrivals), arrivals, scenario.params.duration)))
    end = min(scenario.params.steps, round((last + 6.0) / scenario.params.dt))

    caption = f"Same sea, same random numbers in every panel. {note}"
    painter = Painter(spec, panels, caption, end)
    out.mkdir(parents=True, exist_ok=True)
    movie = out / f"{spec.name}.mp4"
    width, height = painter.size
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "28",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(movie),
    ]
    steps = list(range(0, end + 1, STRIDE))
    poster_step = steps[int(len(steps) * 0.6)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        assert encoder.stdin is not None
        for k in steps:
            image = painter.frame(k)
            encoder.stdin.write(image.tobytes())
            if k == poster_step:
                image.save(out / f"{spec.name}.png", optimize=True)
        for _ in range(FPS):  # hold the last frame for a second
            encoder.stdin.write(image.tobytes())
        encoder.stdin.close()
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed on {movie}")
    return movie


def render_all(out: Path) -> None:
    """Render every movie in :data:`MOVIES`."""
    for spec in MOVIES:
        path = render(spec, out)
        print(f"  rendered {path.name}", flush=True)
