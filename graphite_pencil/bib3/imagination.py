"""Imagination: trying actions in the head before the body commits to one.

The cerebellum says what each action would lead to, and the critic says how
good that would be. Looking a few steps ahead this way finds a route to a goal
that no habit has yet learned, and notices when a usual route is closed. The
result only leans on what the cortex already wants; it never replaces it.

Imagination has to earn its say twice over. The cerebellum must guess the
senses well. And its advice must be borne out by dopamine (``Standing``).
"""
from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np

from graphite_pencil.bib3.cerebellum import Cerebellum
from graphite_pencil.bib3.motor import Motor, Move
from graphite_pencil.bib3.standing import Standing

IMAGINED = 256  # futures held in mind at once
WANDER = 0.5  # how far rehearsed courses of movement stray from the one planned
FOCUS = 2.0  # how sharply the courses that turn out better outweigh the rest


class Imagination:
    def __init__(self, model: Cerebellum, value: Callable[[np.ndarray], float],
                 intent: Callable[[np.ndarray, List[np.ndarray]], List[np.ndarray]],
                 motor: Motor, gamma: float, depth: int, seed: int, beyond: float = 1.0,
                 course: int = 0, paths: int = 64, size: int = 1) -> None:
        """``value`` is the critic's judgement of a scene. ``intent`` is what the actor
        would want in each of many imagined scenes (one per row), given what it wanted in
        the scene before each. ``course`` is how many ticks of movement are rehearsed
        ahead when movements vary continuously, over ``paths`` courses at a time, for a
        body of ``size`` movements."""
        self.model, self.value, self.intent = model, value, intent
        self.motor, self.gamma, self.depth = motor, gamma, depth
        self.beyond = beyond  # how much the critic's view counts past the last imagined step
        self.rng = np.random.default_rng(seed)
        self.standing = Standing()
        self.course, self.paths = course, paths
        self.plan = np.zeros((course, size))  # the course of movement it means to follow

    @property
    def rehearses(self) -> bool:
        """Whether it plans whole courses of movement rather than growing a tree of choices."""
        return bool(self.course) and self.motor.smooth

    def rehearse(self, x: np.ndarray, intended: np.ndarray) -> np.ndarray:
        """The movement to make now, found by rehearsing whole courses of movement.

        A choice among a few actions can be imagined branch by branch, but a movement can
        be anything within reach, and what it is worth often shows only after many ticks
        of the right movements in a row. So courses are rehearsed instead: the course
        planned a tick ago, moved on by a tick, the same course begun with what the cortex
        intends now, and many more that stray from it. Each is followed through the
        cerebellum, and the plan becomes their blend, weighted towards those that turned
        out best (as in model-predictive path integral control, Williams et al. 2017)."""
        ahead = np.vstack([self.plan[1:], self.plan[-1:]])
        courses = ahead[None] + WANDER * self.rng.normal(size=(self.paths, *ahead.shape))
        courses = np.clip(courses, -1.0, 1.0)
        courses[0], courses[1] = ahead, ahead
        courses[1, 0] = intended
        scenes = np.repeat(x[None, :], self.paths, axis=0)
        worth, still = np.zeros(self.paths), np.ones(self.paths)
        for tick in range(self.course):
            senses, reward, ending = self.model.fan(scenes, courses[:, tick, None, :])
            worth += still * reward[:, 0]
            still = still * self.gamma * (1.0 - ending[:, 0])
            scenes = senses[:, 0]
        if self.beyond:
            worth += self.beyond * still * np.array([self.value(scene) for scene in scenes])
        pull = np.exp(FOCUS * (worth - worth.max()) / (worth.std() + 1e-12))
        self.plan = np.einsum("p,phm->hm", pull / pull.sum(), courses)
        return self.plan[0].copy()

    def rest(self) -> None:
        """What follows a pause does not follow from the course that was planned."""
        self.plan = np.zeros_like(self.plan)

    @staticmethod
    def _deepest(breadth: int, depth: int) -> int:
        """How far ahead this many open actions can be followed with every future in mind."""
        while depth > 1 and breadth ** depth > IMAGINED:
            depth -= 1
        return depth

    def _worth(self, x: np.ndarray, output: np.ndarray,
               depth: int) -> Tuple[List[Move], np.ndarray]:
        """Each action open from here, and what taking it is expected to be worth. The
        whole tree of imagined futures is grown a level at a time, then read back. With
        many actions open it would soon outgrow what can be held in mind, so it stays shallow."""
        scenes, wants, levels = x[None, :], [output], []
        for level in range(depth):
            options = [self.motor.options(want, self.rng) for want in wants]
            if level == 0:
                depth = self._deepest(len(options[0]), depth)
            commands = np.array([[self.motor.command(want, action) for action in open_]
                                 for want, open_ in zip(wants, options)])
            senses, reward, ending = self.model.fan(scenes, commands)
            levels.append((options, reward, ending))
            scenes = senses.reshape(-1, senses.shape[-1])
            if level == depth - 1:
                break  # no action is imagined from the last scenes
            wants = self.intent(scenes, [w for w, open_ in zip(wants, options) for _ in open_])
        later = np.array([self.beyond * self.value(scene) for scene in scenes]) if self.beyond             else np.zeros(len(scenes))
        for options, reward, ending in reversed(levels):
            # Each imagined step is a guess built on a guess, so what lies further off
            # counts for less: a reward within reach now beats the same reward later.
            worth = reward + self.gamma * self.model.trust * (1.0 - ending) * later.reshape(
                reward.shape)
            later = worth.max(axis=1)
        return options[0], worth[0]

    def lean(self, x: np.ndarray, output: np.ndarray) -> np.ndarray:
        """How imagination would shift what the cortex wants, in the cortex's own terms."""
        options, worth = self._worth(x, output, self.depth)
        self.standing.advice = self.motor.lean(output, options, worth)
        return self.skill * self.model.trust * self.standing.advice

    @property
    def skill(self) -> float:
        """How far dopamine has borne out what imagination promised."""
        return self.standing.skill
