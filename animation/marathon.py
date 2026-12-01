"""Render the complete Boston route film or preview chapters independently."""

import json
import os
from pathlib import Path

from manim import Scene, config

from graph_scene import play_graph_chapter
from map_scenes import play_boston_course, play_boston_network, play_boston_rounds
from solver_scene import play_solver_chapter
from theme import BACKGROUND

DATA_ROOT = Path(__file__).resolve().parent / "output" / "data"
config.background_color = BACKGROUND


def _load_data(*, require_course=False, demo=False):
    name = "boston.json" if require_course else "boston_network.json"
    folder = DATA_ROOT / "demo" if demo else DATA_ROOT
    variable = "MARATHON_ANIMATION_DEMO" if demo else "MARATHON_ANIMATION_DATA"
    path = Path(os.getenv(variable, str(folder / name)))
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}. Run animation/build_animation_data.py first.")
    with path.open(encoding="utf-8") as source:
        data = json.load(source)
    if require_course and not (data.get("route") and data.get("solver", {}).get("rounds")):
        raise ValueError(f"{path} does not contain a solved course and its cut-round trace.")
    return data


class BostonNetwork(Scene):
    def construct(self):
        play_boston_network(self, _load_data())


class TurnEncoding(Scene):
    def construct(self):
        play_graph_chapter(self, _load_data())


class MarathonModel(Scene):
    def construct(self):
        play_solver_chapter(self)


class BostonCourse(Scene):
    def construct(self):
        play_boston_rounds(self, _load_data(require_course=True, demo=True))
        play_boston_course(self, _load_data(require_course=True))


class MarathonExplained(Scene):
    def construct(self):
        data = _load_data(require_course=True)
        demo = _load_data(require_course=True, demo=True)
        chapters = (
            ("Boston street network", play_boston_network, data),
            ("Direction and turn costs", play_graph_chapter, data),
            ("How the optimization works", play_solver_chapter, data),
            ("A real 5 km solve", play_boston_rounds, demo),
            ("The marathon course", play_boston_course, data),
        )
        for name, play_chapter, chapter_data in chapters:
            self.next_section(name)
            play_chapter(self, chapter_data)
