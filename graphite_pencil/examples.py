"""Site files to start from. ``blank`` is for a job of your own. The others name the readings
and presets that the shipped model was taught with, in its order: keep both, and set the ranges
to your site's."""
from __future__ import annotations

from typing import Dict, List

from graphite_pencil.jobs.nudges import NUDGES
from graphite_pencil.jobs.presets import SHAPES, SHOP_PRESETS
from graphite_pencil.jobs.shop import COVER

MODEL = "graphite-pencil.npz"
ANY = [-1000, 100_000]


def _pumps() -> Dict[str, object]:
    readings = {"tank level, m": [47, 57], "demand, m3/h": [0, 5000],
                "demand over the last day, m3/h": [0, 5000], "sine of the time of day": [-1, 1],
                "cosine of the time of day": [-1, 1], "weekend, 0 or 1": [0, 1],
                "price of a kWh": [0, 5], "a pump is on, 0 or 1": [0, 1]}
    readings.update({f"kWh per m3 of pump {pump}": [0, 1] for pump in (1, 2, 3, 4)})
    habits = ("fill at night, low by day", "fill at night, higher by day")
    return {"job": "pumps", "brain": "my-site.npz", "start_from": MODEL,
            "readings": {**readings, "tank comfort, 0 to 1": [0, 1]}, "vitals": 1,
            "presets": [f"pump {pump}, {habit}" for habit in habits[:len(SHAPES)]
                        for pump in (1, 2, 3, 4)],
            "default": "pump 2, fill at night, low by day",
            "tariff": {"cheap": 0.10, "dear": 0.20, "start": 22, "stop": 6}, "advise_only": True}


def _shop() -> Dict[str, object]:
    names: List[str] = ["sold yesterday", "usual sales a day", *(
        f"arriving in {day} days" for day in (1, 2, 3, 4)), "on the shelf and coming",
        "on the shelf", "days of stock", "sine of the time of year", "cosine of the time of year"]
    presets = [f"below {below:g} days, order up to {COVER[to]:g}" for below, to in SHOP_PRESETS]
    return {"job": "shop", "brain": "my-site.npz", "start_from": MODEL,
            "readings": {name: ANY for name in names}, "presets": presets,
            "default": presets[1], "advise_only": True}


def _machine() -> Dict[str, object]:
    now = ("load", "velocity", "gain", "shift", "fatigue", "consumption")
    back = [f"{name}, {ago} back" for ago in ("one", "two", "three")
            for name in ("load", "shift", "consumption")]
    presets = ["the rule"] + [", ".join(
        f"{lever} {by:+g}" for lever, by in zip(("velocity", "gain", "shift"), nudge) if by)
        for nudge in NUDGES[1:]]
    return {"job": "machine", "brain": "my-site.npz", "start_from": MODEL,
            "readings": {f"{name}, / 100": [-1, 50] for name in (*now, *back)},
            "presets": presets, "default": "the rule", "learning": 1.0, "advise_only": True}


EXAMPLES: Dict[str, Dict[str, object]] = {
    "blank": {"job": "my job", "brain": "my-site.npz",
              "readings": {"tank level": [0, 10], "flow out": [0, 2000], "price": [0, 5]},
              "presets": ["as today", "fill at night", "small pump first"], "default": "as today",
              "advise_only": True},
    "pumps": _pumps(), "shop": _shop(), "machine": _machine()}
