"""Lasting: a brain that lives for a long time has to survive being switched off.

Everything a brain has become is numbers held somewhere inside its parts: its
synapses, its memories, its age, and the state of its own sources of chance.
This walks through the parts and gathers all of it under the path that leads
there, and later walks a newly grown brain the same way and puts it all back.
Nothing is listed by hand, so a part added tomorrow is kept without being asked.

What is in flight at the moment of saving, the half-finished thought between one
tick and the next, is not kept. A woken brain loses that one moment and no more.
"""
from __future__ import annotations

import json
from dataclasses import is_dataclass
from pathlib import Path
from typing import Dict, Iterator, Set, Tuple, Union

import numpy as np

Leaf = Tuple[object, Union[str, int], object]  # holder, where in it, what is held
NUMBERS = (bool, int, float, np.integer, np.floating)
CHANCE = "chance:"


def _settled(thing: object) -> bool:
    """Settings are given at birth and never change, so they are not kept."""
    return is_dataclass(thing) and type(thing).__dataclass_params__.frozen


def _ours(thing: object) -> bool:
    return type(thing).__module__.split(".")[0] == __name__.split(".")[0] and not _settled(thing)


def _within(holder: object) -> Iterator[Tuple[Union[str, int], object]]:
    if isinstance(holder, list):
        yield from enumerate(holder)
    elif isinstance(holder, dict):
        yield from holder.items()
    else:
        yield from holder.__dict__.items()


def _leaves(holder: object, path: str, seen: Set[int]) -> Iterator[Tuple[str, Leaf]]:
    """Every number, array and source of chance inside ``holder``, with its path."""
    if id(holder) in seen:
        return
    seen.add(id(holder))
    for where, held in _within(holder):
        here = f"{path}/{where}"
        if isinstance(held, (np.ndarray, np.random.Generator, *NUMBERS)):
            yield here, (holder, where, held)
        elif isinstance(held, (list, dict)) or (hasattr(held, "__dict__") and _ours(held)):
            yield from _leaves(held, here, seen)


def _put(holder: object, where: Union[str, int], value: object) -> None:
    if isinstance(holder, (list, dict)):
        holder[where] = value
    else:
        holder.__dict__[where] = value


def kept(thing: object) -> Dict[str, np.ndarray]:
    """All that ``thing`` has become, as arrays under the paths that lead to them."""
    out: Dict[str, np.ndarray] = {}
    for path, (_, _, held) in _leaves(thing, "", set()):
        if isinstance(held, np.random.Generator):
            out[CHANCE + path] = np.array(json.dumps(held.bit_generator.state))
        else:
            out[path] = np.array(held)
    return out


def restore(thing: object, saved: Dict[str, np.ndarray]) -> None:
    """Put back what ``kept`` gathered. ``thing`` must be built the same way."""
    for path, (holder, where, held) in list(_leaves(thing, "", set())):
        if isinstance(held, np.random.Generator):
            if CHANCE + path in saved:
                held.bit_generator.state = json.loads(str(saved[CHANCE + path]))
        elif path not in saved:
            continue  # grown since the brain was saved: it starts as newly born
        elif isinstance(held, np.ndarray):
            grows = hasattr(holder, "START")  # a memory takes up room only as it fills
            same = held.shape[1:] == saved[path].shape[1:] if grows else (
                held.shape == saved[path].shape or not held.size)  # empty until first used
            if not same:
                raise ValueError(f"{path} has a different shape: this is another body or brain")
            _put(holder, where, np.array(saved[path], dtype=held.dtype))
        else:
            now = saved[path]  # a lone number at birth may since have become several
            _put(holder, where, np.array(now) if now.ndim else type(held)(now))


def save(thing: object, path: Union[str, Path]) -> None:
    with open(path, "wb") as file:
        np.savez_compressed(file, **kept(thing))


def load(thing: object, path: Union[str, Path]) -> None:
    with np.load(path) as saved:  # numpy refuses anything but plain arrays here
        restore(thing, {name: saved[name] for name in saved.files})
