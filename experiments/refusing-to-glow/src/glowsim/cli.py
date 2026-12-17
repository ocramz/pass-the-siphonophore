"""Command line: ``uv run glowsim <command>``.

Commands
--------
``journey``, ``channels``, ``danger``, ``colony``
    Run one study and write its data under ``data/``.
``figures``
    Draw every figure from the data files into ``figures/``.
``movies``
    Re-run a few representative seeds and render them into ``movies/``.
``all``
    Everything above, in order.
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable
from pathlib import Path

#: The project folder (the one holding ``pyproject.toml``).
ROOT = Path(__file__).resolve().parents[2]


def _timed(label: str, action: Callable[[], None]) -> None:
    print(f"{label} ...", flush=True)
    start = time.perf_counter()
    action()
    print(f"{label}: done in {time.perf_counter() - start:.0f} s", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="glowsim",
        description="What does it cost a colony when one member refuses to glow?",
    )
    parser.add_argument(
        "command",
        choices=["journey", "channels", "danger", "colony", "figures", "movies", "all"],
    )
    parser.add_argument("--seeds", type=int, default=None, help="seeds per condition")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes")
    parser.add_argument("--root", type=Path, default=ROOT, help="where data/, figures/, movies/ go")
    args = parser.parse_args(argv)

    data, figures, movies = args.root / "data", args.root / "figures", args.root / "movies"
    extra = {} if args.seeds is None else {"seeds": args.seeds}

    # Each command imports only what it needs, so `glowsim --help` stays instant.
    def study(name: str) -> Callable[[], None]:
        def run() -> None:
            from .colony import colony
            from .studies import STUDIES

            everything = {**STUDIES, "colony": colony}
            everything[name](data, workers=args.workers, **extra)

        return run

    def draw_figures() -> None:
        from .plots import draw_all

        draw_all(data, figures)

    def render_movies() -> None:
        from .movie import render_all

        render_all(movies)

    steps: dict[str, Callable[[], None]] = {
        "journey": study("journey"),
        "channels": study("channels"),
        "danger": study("danger"),
        "colony": study("colony"),
        "figures": draw_figures,
        "movies": render_movies,
    }
    chosen = list(steps) if args.command == "all" else [args.command]
    for name in chosen:
        _timed(name, steps[name])


if __name__ == "__main__":
    main()
