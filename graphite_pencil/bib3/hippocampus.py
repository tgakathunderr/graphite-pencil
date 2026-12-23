"""Hippocampus: one-shot memory, recalled by similarity to the present.

Each moment is stored at once, as a pattern of what was happening (the key)
paired with what came next (the value). The current moment then cues whichever
stored keys it resembles, and competition between them lets the closest win, as
in a modern Hopfield network. Nothing here is trained: a memory is written in a
single Hebbian step, which is what lets the brain use something it has seen
only once.

Memory comes in two spans, each answering with what it recalls and how familiar
the moment feels, so the cortex can tell when a memory is worth trusting. Recent
memory is small and covers the episode being lived, so old look-alikes cannot
drown it out. Lasting memory keeps what was lived while learning. A brain that
is not learning still has recent memory, as it has working memory, but nothing
it lives through then reaches lasting memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

SEED_OFFSET = 3701


@dataclass(frozen=True)
class HippocampusConfig:
    slots: int = 131_072  # lasting memories, oldest overwritten first
    recent: int = 32  # memories of the last few moments
    code: int = 64  # size of a key
    sharpness: float = 30.0  # how strongly the closest memory wins
    certainty: float = 20.0  # how quickly familiarity falls as a match weakens
    rivals: int = 32  # closest memories that compete to be recalled


class Store:
    """A ring of key and value patterns that takes up room only as it fills.

    A large store is searched through landmarks: a few hundred of its own keys,
    spread across its life, each standing for the memories that resemble it most.
    A cue visits only the memories of the landmarks it resembles most, as recall
    starts from a rough sense of where to look. Memories are filed under their
    landmark in batches, and those written since the last filing are all visited.
    """

    START = 1024
    DIRECT = 16_384  # up to this many memories, a cue visits every one
    LANDMARKS = 256
    VISITS = 16  # landmarks whose memories a cue visits
    FILING = 4_096  # memories written between one filing and the next
    CHUNK = 16_384  # memories placed under landmarks at a time, to bound the room it takes

    def __init__(self, slots: int, code: int, size: int, scene: int = 0) -> None:
        self.slots = slots
        room = min(slots, self.START)
        self.keys = np.zeros((room, code), dtype=np.float32)
        self.values = np.zeros((room, size), dtype=np.float32)
        self.scenes = np.zeros((room, scene), dtype=np.float32)  # the moment itself, for replay
        self.written = np.zeros(room, dtype=np.int64)  # when each slot was last written
        self.under = np.zeros(room, dtype=np.int64)  # each slot's landmark
        self.count = 0
        self.landmarks = np.zeros((0, code), dtype=np.float32)
        self.marked = 0  # memories written when the landmarks were chosen
        self.filed = np.zeros((0, code), dtype=np.float32)  # keys in landmark order
        self.filed_slots = np.zeros(0, dtype=np.int64)
        self.filed_when = np.zeros(0, dtype=np.int64)
        self.bounds = np.zeros(0, dtype=np.int64)  # where each landmark's memories start
        self.since = 0  # memories written at the last filing

    @staticmethod
    def _roomier(old: np.ndarray, room: int) -> np.ndarray:
        new = np.zeros((room, *old.shape[1:]), dtype=old.dtype)
        new[:len(old)] = old
        return new

    def _grow(self) -> None:
        room = min(self.slots, 2 * len(self.keys))
        for name in ("keys", "values", "scenes", "written", "under"):
            self.__dict__[name] = self._roomier(self.__dict__[name], room)

    def write(self, key: np.ndarray, value: np.ndarray, scene: np.ndarray = np.zeros(0)) -> None:
        if self.count >= len(self.keys) and len(self.keys) < self.slots:
            self._grow()
        slot = self.count % self.slots
        self.keys[slot] = key
        self.values[slot] = value
        self.scenes[slot] = scene[:self.scenes.shape[1]]
        self.written[slot] = self.count
        if len(self.landmarks):
            self.under[slot] = int(np.argmax(self.landmarks @ self.keys[slot]))
        self.count += 1
        if self.filled() > self.DIRECT and self.count >= self.marked + min(
                max(self.marked, self.DIRECT), self.slots):
            self._mark()
        elif len(self.landmarks) and self.count - self.since >= self.FILING:
            self._file()

    def filled(self) -> int:
        return min(self.count, self.slots)

    def _mark(self) -> None:
        """Choose landmarks spread across the store, and place every memory under one."""
        filled = self.filled()
        chosen = np.linspace(0, filled - 1, min(self.LANDMARKS, filled)).astype(np.int64)
        self.landmarks = np.unique(self.keys[chosen], axis=0)  # a moment lived twice marks one place
        for start in range(0, filled, self.CHUNK):
            block = self.keys[start:start + self.CHUNK]
            self.under[start:start + len(block)] = np.argmax(block @ self.landmarks.T, axis=1)
        self.marked = self.count
        self._file()

    def _file(self) -> None:
        """Gather each landmark's memories together, so a cue visits them in one sweep."""
        filled = self.filled()
        order = np.argsort(self.under[:filled], kind="stable")
        self.filed = self.keys[order]
        self.filed_slots = order
        self.filed_when = self.written[order]
        self.bounds = np.searchsorted(self.under[order], np.arange(len(self.landmarks) + 1))
        self.since = self.count

    def _unfiled(self) -> List[slice]:
        """Where the memories written since the last filing are kept."""
        start, end = self.since % self.slots, self.count % self.slots
        if self.count == self.since:
            return []
        return [slice(start, end)] if start < end else [slice(start, self.slots), slice(0, end)]

    def nearest(self, key: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """The memories a cue visits: where each is kept, and how well it matches."""
        filled = self.filled()
        if not len(self.landmarks):
            return np.arange(filled), self.keys[:filled] @ key
        visits = min(self.VISITS, len(self.landmarks))
        near = np.argpartition(self.landmarks @ key, -visits)[-visits:]
        spans = [slice(self.bounds[j], self.bounds[j + 1]) for j in near]
        slots = np.concatenate([self.filed_slots[s] for s in spans])
        match = np.concatenate([self.filed[s] @ key for s in spans])
        current = np.concatenate([self.filed_when[s] for s in spans]) == self.written[slots]
        unfiled = self._unfiled()
        slots = np.concatenate([slots[current], *(np.arange(s.start, s.stop) for s in unfiled)])
        if not len(slots):  # every memory near those landmarks has given way: look everywhere
            return np.arange(filled), self.keys[:filled] @ key
        return slots, np.concatenate([match[current], *(self.keys[s] @ key for s in unfiled)])


class Hippocampus:
    def __init__(self, cue: int, size: int, seed: int, cfg: HippocampusConfig,
                 scene: int = 0) -> None:
        rng = np.random.default_rng(seed + SEED_OFFSET)
        self.size = size
        self.cfg = cfg
        self.project = rng.normal(size=(cfg.code, cue)) / np.sqrt(cue)
        self.lasting = Store(cfg.slots, cfg.code, size, scene)
        self.fresh = Store(cfg.recent, cfg.code, size)

    def key(self, cue: np.ndarray) -> np.ndarray:
        code = self.project @ cue
        return code / (np.linalg.norm(code) + 1e-9)

    def store(self, cue: np.ndarray, value: np.ndarray, lasting: bool,
              scene: np.ndarray = np.zeros(0)) -> None:
        """``scene`` is the moment in full, kept only by a memory that can live it again."""
        key = self.key(cue)
        self.fresh.write(key, value)
        if lasting:
            self.lasting.write(key, value, scene)

    def _closest(self, store: Store, key: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        """The closest memories: how much each counts, what each holds, and the best match."""
        slots, match = store.nearest(key.astype(np.float32))
        if len(match) > self.cfg.rivals:  # only the closest memories compete
            close = np.argpartition(match, -self.cfg.rivals)[-self.cfg.rivals:]
            slots, match = slots[close], match[close]
        best = float(match.max())
        weights = np.exp(self.cfg.sharpness * (match - best))
        return (weights / weights.sum()).astype(np.float32), store.values[slots], best

    def read(self, store: Store, key: np.ndarray) -> Tuple[np.ndarray, float]:
        """What one span of memory recalls, and how familiar the moment feels."""
        if store.filled() == 0:
            return np.zeros(self.size), 0.0
        weights, values, best = self._closest(store, key)
        return weights @ values, float(np.exp(-self.cfg.certainty * (1.0 - best)))

    def advise(self, cue: np.ndarray) -> np.ndarray:
        """What lasting memories of moments like this one say, spoken more softly
        the less familiar the moment is and the less those memories agree."""
        if self.lasting.filled() == 0:
            return np.zeros(self.size)
        weights, values, best = self._closest(self.lasting, self.key(cue))
        recalled = weights @ values
        spoken = float(weights @ np.linalg.norm(values, axis=1))
        agreement = float(np.linalg.norm(recalled)) / (spoken + 1e-12)
        return recalled * agreement * float(np.exp(-self.cfg.certainty * (1.0 - best)))

    def moment(self, slot: int) -> np.ndarray:
        """The moment a lasting memory keeps."""
        return self.lasting.scenes[slot].astype(np.float64)

    def moments(self, slots: np.ndarray) -> np.ndarray:
        """The moments that many lasting memories keep, one per row."""
        return self.lasting.scenes[slots].astype(np.float64)

    def followed(self, rng: np.random.Generator, many: int) -> np.ndarray:
        """Where some lasting memories are kept, any as likely as any other, except that
        the newest is never one of them: what followed it is not yet known."""
        filled = self.lasting.filled()
        if filled < 2:
            return np.zeros(0, dtype=np.int64)
        ages = rng.integers(1, filled, size=many)
        return (self.lasting.count - 1 - ages) % self.lasting.slots

    def earlier(self, slot: int) -> Optional[int]:
        """Where the moment before this one is kept, unless this is the oldest kept."""
        oldest = self.lasting.count % self.lasting.slots if self.lasting.count > self.lasting.slots else 0
        return None if slot == oldest else (slot - 1) % self.lasting.slots

    def dream(self, rng: np.random.Generator, vivid: int = 1) -> Tuple[int, np.ndarray]:
        """A lasting memory chosen to be lived again: where it is kept, and the moment.
        Any memory may come back, but recent ones come back most. Of ``vivid`` that come
        to mind, the one that taught the most is lived: replay favours the moments that
        mattered (Mattar & Daw 2018)."""
        ages = (self.lasting.filled() * rng.random(vivid) ** 2).astype(int)
        slots = (self.lasting.count - 1 - ages) % self.lasting.slots
        taught = np.linalg.norm(self.lasting.values[slots], axis=1)
        slot = int(slots[taught.argmax()])
        return slot, self.lasting.scenes[slot].astype(np.float64)

    def after(self, slot: int) -> Optional[np.ndarray]:
        """The moment that followed this one, unless this one is the newest."""
        if slot == (self.lasting.count - 1) % self.lasting.slots:
            return None
        return self.lasting.scenes[(slot + 1) % self.lasting.slots].astype(np.float64)

    def rewrite(self, slot: int, value: np.ndarray) -> None:
        """A memory lived again is kept as it is now understood."""
        self.lasting.values[slot] = value

    def recall(self, cue: np.ndarray) -> np.ndarray:
        key = self.key(cue)
        recent, near = self.read(self.fresh, key)
        lasting, known = self.read(self.lasting, key)
        return np.concatenate([recent, [near], lasting, [known]])

    def rest(self) -> None:
        self.fresh.count = 0
