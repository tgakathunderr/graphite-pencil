"""Could a rule with no learning do what the brain does? Every constant nudge, and swinging the
shift up and down by the clock. Tuned on practice loads, checked on others.

    python scripts/next_jobs/swings.py"""
import numpy as np

from graphite_pencil.jobs import nudges
from graphite_pencil.jobs.machine import loads

fit, check = loads(48, 100), loads(32, 101)
bill = lambda choose, load: np.mean([nudges.run(choose, load, s).mean() for s in (1, 2)])
always = lambda k: lambda m, seen, t: np.full(len(seen), k)


def swing(up: int, down: int, period: int):
    return lambda m, seen, t: np.full(len(seen), up if (t // period) % 2 == 0 else down)


if __name__ == "__main__":
    print("the rule itself", round(bill(always(0), check), 1))
    for k in range(1, 8):
        print("always", nudges.NUDGES[k], round(bill(always(k), fit), 1), round(bill(always(k), check), 1))
    tried = {(a, b, p): bill(swing(a, b, p), fit) for a, b in ((1, 2), (3, 4), (3, 0), (0, 4), (3, 2), (1, 4))
             for p in (1, 2, 3, 4, 6)}
    for key in sorted(tried, key=tried.get)[:6]:
        print("swing", nudges.NUDGES[key[0]][2], nudges.NUDGES[key[1]][2], "every", key[2],
              round(tried[key], 1), "check", round(bill(swing(*key), check), 1))
