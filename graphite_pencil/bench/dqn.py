"""The backprop rival: DQN as in CleanRL's dqn.py (Huang et al. 2022), with its inputs
scaled as they come. Needs torch, which Graphite Pencil itself does not."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class Settings:
    lr: float = 2.5e-4
    gamma: float = 0.99
    buffer: int = 50_000
    batch: int = 128
    wait: int = 1_000
    every: int = 4
    copy: int = 500
    chance: float = 0.05  # of a random move, once it has settled
    settle: int = 10_000  # ticks over which that falls from 1
    hidden: int = 128


class DQN:
    def __init__(self, senses: int, actions: int, seed: int, cfg: Settings = Settings()) -> None:
        torch.manual_seed(seed)
        torch.set_num_threads(1)
        self.cfg, self.actions, self.rng = cfg, actions, np.random.default_rng(seed)
        self.net, self.old = self._net(senses), self._net(senses)
        self.old.load_state_dict(self.net.state_dict())
        self.steer = torch.optim.Adam(self.net.parameters(), lr=cfg.lr)
        self.seen = np.zeros((cfg.buffer, senses), np.float32)
        self.after = np.zeros((cfg.buffer, senses), np.float32)
        self.did, self.paid = np.zeros(cfg.buffer, np.int64), np.zeros(cfg.buffer, np.float32)
        self.last = np.zeros(cfg.buffer, np.float32)
        self.ticks, self.count = 0, 0
        self.mean, self.spread = np.zeros(senses), np.ones(senses)
        self.before: Optional[np.ndarray] = None
        self.action = 0

    def _net(self, senses: int) -> nn.Module:
        wide = self.cfg.hidden
        return nn.Sequential(nn.Linear(senses, wide), nn.ReLU(), nn.Linear(wide, wide), nn.ReLU(),
                             nn.Linear(wide, self.actions))

    def _scaled(self, seen: np.ndarray, learn: bool) -> np.ndarray:
        if learn:
            self.count += 1
            rate = 1.0 / min(self.count, 10_000)
            off = seen - self.mean
            self.mean = self.mean + rate * off
            self.spread = self.spread + rate * (off ** 2 - self.spread)
        return ((seen - self.mean) / np.sqrt(self.spread + 1e-8)).clip(-10, 10).astype(np.float32)

    def act(self, seen: np.ndarray, reward: float, learn: bool) -> int:
        x = self._scaled(np.asarray(seen, float), learn)
        if learn:
            self._keep(x, reward, False)
        chance = max(self.cfg.chance, 1.0 - self.ticks / self.cfg.settle) if learn else 0.0
        if self.rng.random() < chance:
            self.action = int(self.rng.integers(self.actions))
        else:
            with torch.no_grad():
                self.action = int(self.net(torch.from_numpy(x)).argmax())
        self.before = x
        return self.action

    def end(self, seen: np.ndarray, reward: float, final: bool, learn: bool) -> None:
        if learn:
            self._keep(self._scaled(np.asarray(seen, float), learn), reward, final)
        self.before = None

    def _keep(self, x: np.ndarray, reward: float, final: bool) -> None:
        if self.before is None:
            return
        i = self.ticks % self.cfg.buffer
        self.seen[i], self.after[i], self.did[i] = self.before, x, self.action
        self.paid[i], self.last[i] = reward, float(final)
        self.ticks += 1
        if self.ticks >= self.cfg.wait and self.ticks % self.cfg.every == 0:
            self._learn()
        if self.ticks % self.cfg.copy == 0:
            self.old.load_state_dict(self.net.state_dict())

    def _learn(self) -> None:
        pick = self.rng.integers(0, min(self.ticks, self.cfg.buffer), self.cfg.batch)
        seen, after, did, paid, last = (torch.from_numpy(kept[pick]) for kept in (
            self.seen, self.after, self.did, self.paid, self.last))
        with torch.no_grad():
            aim = paid + self.cfg.gamma * self.old(after).max(1).values * (1.0 - last)
        guess = self.net(seen).gather(1, did.unsqueeze(1)).squeeze(1)
        loss = nn.functional.mse_loss(guess, aim)
        self.steer.zero_grad()
        loss.backward()
        self.steer.step()
