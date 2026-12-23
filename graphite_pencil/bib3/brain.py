"""The brain: wiring only. One tick = sense, feel, learn, choose."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from graphite_pencil.bib3 import lasting
from graphite_pencil.bib3.basal_ganglia import BasalGanglia, GangliaConfig
from graphite_pencil.bib3.cerebellum import Cerebellum, CerebellumConfig
from graphite_pencil.bib3.cortex.pc import Activity, Core, PredictiveCortex
from graphite_pencil.bib3.curiosity import BlindNovelty, Novelty
from graphite_pencil.bib3.drives import Drives, Vitality
from graphite_pencil.bib3.forecast import Forecast, ForecastConfig
from graphite_pencil.bib3.hippocampus import Hippocampus
from graphite_pencil.bib3.imagination import Imagination
from graphite_pencil.bib3.memory import MemoryConfig, WorkingMemory
from graphite_pencil.bib3.motor import Move, motor_for
from graphite_pencil.bib3.socket import SensoryNorm
from graphite_pencil.bib3.standing import Standing
from graphite_pencil.bib3.striatum import Striatum, StriatumConfig


LESSON_SEED = 17
OVERDUE = 2  # times its usual waking span a brain goes on before sleeping without a pause
DREAM_SEED = 29
IMAGINING_SEED = 41


@dataclass(frozen=True)
class BrainConfig:
    hidden: Tuple[int, ...] = (128, 128)
    ganglia: GangliaConfig = field(default_factory=GangliaConfig)
    blind_curiosity: bool = False  # control: random signal in place of novelty
    memory: int = 4  # recent inputs the forecast can see; lesion: 1
    forecast: ForecastConfig = field(default_factory=ForecastConfig)
    held: MemoryConfig = field(default_factory=MemoryConfig)
    habit: float = 3.0  # how strongly remembered lessons speak to action; lesion: 0
    lessons: int = 131_072  # lessons kept; older ones give way, so stale advice passes
    sleep: int = 2_000  # waking ticks before the brain sleeps at the next pause; lesion: 0
    dreams: int = 1_000  # moments lived again in one sleep
    vivid: int = 1  # memories that come to mind for each dream, of which the most telling is lived; 1: recency alone
    thread: int = 1  # moments a dream goes back over, latest first; 1: a moment alone
    foresight: float = 10.0  # how strongly imagined outcomes speak to action; lesion: 0
    depth: int = 3  # actions imagined ahead
    course: int = 20  # ticks of continuous movement rehearsed ahead; 0: a tree of options instead
    paths: int = 64  # courses of movement rehearsed at once
    beyond: float = 0.0  # weight of the critic's value past the last imagined step; the far view is the cortex's
    cerebellum: CerebellumConfig = field(default_factory=CerebellumConfig)
    striatum: StriatumConfig = field(default_factory=StriatumConfig)
    vitals: bool = True  # heed the senses a body marks as its own state; lesion: False
    will: float = 0.0  # what each further moment of life is worth in itself
    vitality: float = 0.0  # how fast the sense of life left is learned; lesion: 0
    felt: int = 4  # how many of the last commands sent are felt exactly, as a sense; lesion: 0


@dataclass(frozen=True)
class _Senses:
    """What a body senses, once the commands it last sent are felt alongside."""

    size: int
    kind: str
    intero: int


class Brain:
    """One brain plugged into one body."""

    def __init__(self, nerves, motor, seed: int, cfg: BrainConfig,
                 cores: Optional[Tuple[Optional[Core], ...]] = None) -> None:
        self.rng = np.random.default_rng(seed)
        # A push may land some ticks after it is sent, so the body feels the last few it sent,
        # ahead of what it senses: the body's own state stays at the end, where drives read it.
        width = 0 if nerves.kind == "categorical" else cfg.felt * motor.size
        self.felt = np.zeros(width)  # the commands last sent, newest first
        nerves = _Senses(nerves.size + width, nerves.kind, nerves.intero)
        self.norm = SensoryNorm(nerves.size)
        self.drives = Drives(nerves.intero if cfg.vitals else 0)
        self.vitality = Vitality(nerves.size, cfg.will, cfg.ganglia.gamma, cfg.vitality)
        # A frozen cortex could never grow input wiring, so that lesion keeps random wiring.
        empty = not cfg.ganglia.frozen_cortex
        acting, valuing, guessing, weighing = cores or (None, None, None, None)
        self.categorical = nerves.kind == "categorical"
        self.working = WorkingMemory(nerves.size, seed, cfg.held)
        self.actor = PredictiveCortex(nerves.size, cfg.hidden, motor.size, self.rng,
                                      empty_input=empty, core=acting, aside=cfg.held.width)
        self.critic = PredictiveCortex(nerves.size, cfg.hidden, 1, self.rng, empty_input=empty,
                                       core=valuing, aside=cfg.held.width)
        self.motor = motor_for(motor.kind)
        self.ganglia = BasalGanglia(self.actor, self.critic, cfg.ganglia, self.motor)
        self.novelty = (BlindNovelty if cfg.blind_curiosity else Novelty)(seed)
        self.foresight = Forecast(nerves.size, cfg.memory, seed, cfg.forecast, self.categorical,
                                  cfg.held.width, guessing)
        # What dopamine taught in each moment, kept so that one experience can guide the next
        # similar one at once, long before the cortex has slowly learned it.
        self.habit = cfg.habit
        self.lessons = Hippocampus(nerves.size + 1, motor.size, seed + LESSON_SEED,
                                   replace(cfg.forecast.episodes, slots=cfg.lessons),
                                   self._moment_size(nerves, motor, cfg) if cfg.sleep else 0)
        self.discrete = motor.kind != "continuous"
        # A list of open actions can be weighed one by one. Reading symbols needs no actions.
        self.striatum = Striatum(nerves.size - self.felt.size, motor.size, cfg.held.width, seed,
                                 cfg.striatum, cfg.ganglia.gamma, weighing, self.felt.size) if (
            self.discrete and not self.categorical and cfg.sleep and cfg.habit
            and cfg.striatum.say) else None  # it learns from the moments that lessons keep
        self.held = np.zeros(cfg.held.width)  # working memory as it was when the cue was sensed
        self.cfg = cfg
        # Imagining needs actions that change what is sensed, which reading symbols does not.
        self.planning = 0.0 if self.categorical else cfg.foresight
        self.cerebellum = Cerebellum(nerves.size, motor.size, seed, cfg.cerebellum)
        self.imagination = Imagination(self.cerebellum, self._value, self._would, self.motor,
                                       cfg.ganglia.gamma, cfg.depth, seed + IMAGINING_SEED,
                                       cfg.beyond, cfg.course, cfg.paths, motor.size)
        self.dreamer = np.random.default_rng(seed + DREAM_SEED)
        # The advisers that dopamine holds to what they promise.
        self.voices: List[Standing] = [part.standing for part in (
            self.imagination if self.planning else None, self.striatum) if part]
        self.awake = 0  # ticks of learning since the last sleep
        self.slept = 0
        self.cue = np.zeros(nerves.size + 1)
        self.sensed = np.zeros(nerves.size)  # what the cue was made of, as it came in
        self.before: Optional[Tuple[Activity, Activity]] = None
        self.action = 0

    def _scaled(self, obs: np.ndarray, learn: bool) -> np.ndarray:
        x = np.asarray(obs, dtype=np.float64)
        if learn:
            self.norm.observe(x)
        return self.norm(x)

    def _value(self, x: np.ndarray) -> float:
        return float(self.critic.sweep(x, self.working.reading).output[0])

    def _reinforce(self, felt: float, value: float, terminal: bool, over: bool,
                   novel: float) -> None:
        dopamine = self.ganglia.reinforce(self.before, self.action, felt, value, terminal, over,
                                          novel)
        self.awake += 1
        for voice in self.voices:
            voice.check(dopamine)
        if self.habit:
            lesson = dopamine * self.motor.credit(self.before[0].output, self.action)
            self.lessons.store(self.cue, lesson, True, self._moment(terminal, over))

    def _would(self, scenes: np.ndarray, outputs: List[np.ndarray]) -> List[np.ndarray]:
        """What the actor would want in each imagined scene. A choice among fixed actions
        needs no new answer, since the same ones are open everywhere."""
        if self.discrete:
            return outputs
        return list(self.actor.many(scenes, self.working.reading))

    def _foresee(self, after: np.ndarray, ended: bool) -> None:
        """The cerebellum learns what the last action led to."""
        if self.planning:
            command = self.motor.command(self.before[0].output, self.action)
            self.cerebellum.learn(self.cue[:-1], command, after, self.ganglia.felt, ended)

    def _intend(self, x: np.ndarray, held: np.ndarray) -> Activity:
        """What the cortex wants to do, plus what similar moments taught and what each action
        is thought to be worth."""
        acted = self.actor.sweep(x, held)
        if self.habit:
            acted.output = acted.output + self.habit * self.lessons.advise(self._cue(x))
        if self.striatum:
            acted.output = acted.output + self.striatum.advice(x[self.felt.size:], held)
        return acted

    def _plan(self, x: np.ndarray, acted: Activity, learn: bool) -> Activity:
        """Lean towards the actions imagination expects to turn out best. A rehearsed course
        of movement is followed as far as the cerebellum is trusted."""
        trust = self.cerebellum.trust
        if not self.planning or trust <= 0:
            return acted
        if self.imagination.rehearses:
            intended = self.motor.intend(acted.output)
            planned = self.imagination.rehearse(x, intended)
            acted.output = self.motor.drive(intended + trust * (planned - intended))
        elif learn or self.imagination.skill > 0:
            acted.output = acted.output + self.planning * self.imagination.lean(x, acted.output)
        return acted

    @staticmethod
    def _cue(x: np.ndarray) -> np.ndarray:
        return np.append(x, 1.0)  # the constant lets strength of sensation count, not only its pattern

    @staticmethod
    def _moment_size(nerves, motor, cfg: BrainConfig) -> int:
        did = motor.size if motor.kind == "continuous" else 1
        return nerves.size + 1 + cfg.held.width + did + 4

    def tick(self, obs: Optional[np.ndarray], reward: float = 0.0, learn: bool = True,
             pause: bool = False, final: bool = False) -> Optional[Move]:
        """One moment of life: sense, feel, learn from the last moment, choose.

        Life is one stream of these and needs nothing else. ``pause`` says that what is
        sensed next will not follow from this, and ``final`` that nothing more was to come
        of it; either closes the thought in flight, and then there is nothing to choose."""
        if obs is not None and self.felt.size:
            obs = np.concatenate([self.felt, np.asarray(obs, dtype=np.float64)])
        felt = reward + self.drives.feel(obs) + self._alive(obs, final, learn)
        if pause or final:
            self._close(obs, felt, final, learn)
            self.felt = np.zeros_like(self.felt)  # what follows a pause was not set going here
            return None
        x = self._scaled(obs, learn)
        sensed = np.asarray(obs, dtype=np.float64) if self.categorical else x
        held = self.working.sense(sensed)
        novel = self.novelty(self.foresight.miss(sensed)) if learn else 0.0
        self.foresight.sense(sensed, learn, self.working.state)
        if learn and self.before is not None:
            self._reinforce(felt, self._value(x), False, False, novel)
            self._foresee(x, False)
            if self.cfg.sleep and self.awake >= OVERDUE * self.cfg.sleep:
                self.sleep()  # no pause has come for a long time, so it sleeps where it is
        acted, valued = self._plan(x, self._intend(x, held), learn), self.critic.sweep(x, held)
        self.cue, self.held, self.sensed = self._cue(x), held, np.asarray(obs, dtype=np.float64)
        self.action = self.motor.choose(acted.output, learn, self.rng)
        if self.felt.size:
            sent = np.asarray(self.motor.command(acted.output, self.action), dtype=np.float64)
            self.felt = np.concatenate([sent, self.felt[:-sent.size]])
        if learn:
            credit = self.motor.credit(acted.output, self.action)
            for voice in self.voices:
                voice.commit(credit)
        self.before = (acted, valued)
        return self.action

    def _alive(self, obs: Optional[np.ndarray], final: bool, learn: bool) -> float:
        """What being alive, and likely to stay so, is worth at this moment."""
        if self.categorical or not self.cfg.will:
            return 0.0 if final else self.cfg.will
        x = None if obs is None else self.norm(np.asarray(obs, dtype=np.float64))
        return self.vitality.feel(x, final, learn)

    def _close(self, obs: Optional[np.ndarray], felt: float, final: bool, learn: bool) -> None:
        """The last moment before a pause is learned from, and the brain rests."""
        if learn and self.before is not None:
            value, novel = 0.0, 0.0
            if obs is not None and not final:
                x = self._scaled(obs, learn)
                sensed = np.asarray(obs, dtype=np.float64) if self.categorical else x
                value, novel = self._value(x), self.novelty(self.foresight.miss(sensed))
            self._reinforce(felt, value, final, True, novel)
            if obs is not None:
                self._foresee(self.norm(np.asarray(obs, dtype=np.float64)), final)
        self.before = None
        self.imagination.rest()
        self.drives.rest()
        self.vitality.rest()
        self.foresight.rest()
        if learn and self.cfg.sleep and self.awake >= self.cfg.sleep:
            self.sleep()

    def act(self, obs: np.ndarray, reward: float, learn: bool) -> Move:
        """A tick in which life goes on."""
        return self.tick(obs, reward, learn)

    def end(self, obs: Optional[np.ndarray], reward: float, terminal: bool, learn: bool) -> None:
        """A tick at which a stretch of life stops."""
        self.tick(obs, reward, learn, pause=True, final=terminal)

    def _moment(self, terminal: bool, over: bool) -> np.ndarray:
        """Everything needed to live the last moment again. The senses are kept as they came
        in, so that whenever it is lived again they are seen as the senses are then adapted,
        and every memory, however old, is seen the same way as what is sensed that day."""
        if not self.cfg.sleep:
            return np.zeros(0)
        did = np.atleast_1d(np.asarray(self.action, dtype=np.float64))
        likely = self.motor.likelihood(self.before[0].output, self.action)
        return np.concatenate([self._cue(self.sensed), self.held, did,
                               [self.ganglia.felt, float(terminal), float(over), likely]])

    def _relived(self, moment: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Move, np.ndarray]:
        """What was sensed, what was held in mind, what was done, and how it turned out."""
        senses, memory = self.cue.size, self.held.size
        did = moment[senses + memory:-4]
        action = int(did[0]) if self.discrete else did
        return (self.norm(moment[:senses - 1]), moment[senses:senses + memory], action,
                moment[-4:])

    def sleep(self) -> None:
        """Consolidation. Remembered moments are lived again. The reward is the one felt
        then, but the surprise is today's, so the cortex learns from old experience what it
        could not see at the time, and each lesson is kept as it is now understood.

        A dream may run backwards through the moments that led up to it, as replay does in
        a sleeping hippocampus (Foster & Wilson 2006), so what came of them is carried back
        to each, as far as this self would still have acted that way (``kinship``)."""
        left = min(self.cfg.dreams, self.lessons.lasting.filled())
        while left > 0:
            slot, moment = self.lessons.dream(self.dreamer, self.cfg.vivid)
            came = 0.0  # how much better than expected what followed this moment turned out
            for _ in range(min(self.cfg.thread, left)):
                left -= 1
                carried = self._dream(slot, moment, came)
                if carried is None:
                    break
                came = carried
                slot = self.lessons.earlier(slot)
                if slot is None:
                    break
                moment = self.lessons.moment(slot)
                if self._relived(moment)[3][2]:  # that stretch of life ended before this one began
                    break
        if self.striatum:
            self.striatum.sleep(self.lessons, self.awake, self.norm)
        self.awake = 0
        self.slept += 1

    def _dream(self, slot: int, moment: np.ndarray, came: float) -> Optional[float]:
        """Live one remembered moment again. ``came`` is how much better than expected
        what followed it turned out. Returns the same for this moment, or None if what
        came next was never kept."""
        x, held, action, (felt, terminal, over, likely) = self._relived(moment)
        later = None if terminal else self.lessons.after(slot)
        if not terminal and (over or later is None):
            return None
        value = 0.0
        if later is not None:
            after, holding = self._relived(later)[:2]
            value = float(self.critic.sweep(after, holding).output[0])
        acted = self._intend(x, held)
        kinship = float(np.exp(min(self.motor.likelihood(acted.output, action) - likely, 0.0)))
        dopamine = self.ganglia.relive((acted, self.critic.sweep(x, held)), action, float(felt),
                                       value + self.cfg.ganglia.trace_decay * came, bool(terminal),
                                       kinship)
        if self.habit:
            # Kept only as far as this self would still act that way, like the actor's share.
            credit = self.motor.credit(acted.output, action)
            self.lessons.rewrite(slot, kinship * dopamine * credit)
        return kinship * dopamine

    def save(self, path: Union[str, Path]) -> None:
        """Write everything this brain has become to one file."""
        lasting.save(self, path)

    def load(self, path: Union[str, Path]) -> None:
        """Become the brain that was saved. It must have been grown for the same body."""
        self.before = None  # what is in flight belongs to the life being left
        self.foresight.wake()
        for voice in self.voices:
            voice.wake()
        lasting.load(self, path)

    def predict(self) -> np.ndarray:
        guess = self.foresight.expected()
        # what the body last sent is known, not foretold: only what the world will show is
        return guess if self.categorical else self.norm.restore(guess)[self.felt.size:]


class BIB:
    """One brain. Each ``plug`` grows nerves and muscles for that body and joins
    them to the same core, so learning in one body carries to the others."""

    name = "bib3"

    def __init__(self, cfg: BrainConfig = BrainConfig()) -> None:
        self.cfg = cfg
        self.cores: Optional[Tuple[Optional[Core], ...]] = None

    def plug(self, nerves, motor, seed: int) -> Brain:
        body = Brain(nerves, motor, seed, self.cfg, self.cores)
        weighing = body.striatum.cortex.core if body.striatum else (self.cores or (None,))[-1]
        self.cores = (body.actor.core, body.critic.core, body.foresight.cortex.core, weighing)
        return body
