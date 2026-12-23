"""One brain on many jobs at once, taking turns as a plant's days would have it."""
from __future__ import annotations

from typing import Callable, Dict, Iterable, List, NamedTuple, Sequence

from graphite_pencil.jobs.base import Job
from graphite_pencil.pencil import Pencil

TURN = 100  # decisions on one job before the next has its turn


class Post(NamedTuple):
    """One job for the crew. ``stretches`` are worked in order."""

    name: str
    stretches: Sequence[Callable[[], Job]]


class Shift:
    """Works through a post's stretches a few decisions at a time."""

    def __init__(self, post: Post, pencil: Pencil, learn: bool = True) -> None:
        first = post.stretches[0]()
        self.hand = pencil.job(post.name, first.nerves.size, first.muscles.size,
                               first.nerves.intero)
        self.left, self.learn = [lambda: first, *post.stretches[1:]], learn
        self.bills: List[float] = []
        self._begin()

    def _begin(self) -> None:
        self.job = self.left[0]()
        self.left = self.left[1:]
        self.seen, self.reward = self.job.start(), 0.0

    def work(self, decisions: int) -> bool:
        """Work on, and say whether anything is left."""
        for _ in range(decisions):
            setting = self.hand.act(self.seen, self.reward, self.learn)
            self.seen, self.reward, final, over = self.job.step(setting)
            if not (final or over):
                continue
            self.hand.end(self.seen, self.reward, final, self.learn)
            self.bills.append(self.job.report()["bill"])
            if not self.left:
                return False
            self._begin()
        return True


def together(posts: Iterable[Post], pencil: Pencil,
             tell: Callable[[str, float], None] = lambda name, bill: None) -> Dict[str, List[float]]:
    """Work every post to its end, in turns. Returns the bill of each stretch, by post."""
    shifts = {post.name: Shift(post, pencil) for post in posts}
    busy = dict(shifts)
    while busy:
        for name, shift in list(busy.items()):
            told = len(shift.bills)
            if not shift.work(TURN):
                busy.pop(name)
            for bill in shift.bills[told:]:
                tell(name, bill)
    return {name: shift.bills for name, shift in shifts.items()}
