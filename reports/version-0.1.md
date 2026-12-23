# Version 0.1

The first version drove the machines directly, and also did two sensor jobs. The new model does
not include those two. These are its results.

### What it was tested on

One brain learned the first three jobs together; the fourth was added to it afterwards. The
first three were examined on work they had never seen, averaged over three brains, with every
choice [written down first](SETTLED.md). Lower is better.

**On an ordinary day**

| Job | Pencil | Best simple rule | DQN (backprop, one network per job) | Chance |
|---|---|---|---|---|
| Water pumps, money a day | 568 (the plant's own operators: 568) | **552** | 591 | 818 |
| Restocking, loss a day | -13.3 | **-13.8** | -8.5 | -8.5 |
| Aging gas sensors, % wrong, still learning | 25.8 | **11.1** (nearest neighbours) | 17.7 | 83.3 |
| Compressor, leaks caught / false-alarm days a month | 4 of 4 / 0.8 | 4 of 4 / 1.0 | not run | |

**When something changes for good**

| Change | Pencil, frozen | Pencil, after learning on the job | DQN, after learning on the job | Rule left alone | Rule re-tuned by hand |
|---|---|---|---|---|---|
| Favourite pump loses 15% | 623 | 571 | 585 | 731 to 739 | **555** to 569 |
| Cheap power moves to midday | 522 | 524 | 813 | 520 to 523 | **519** to 527 |
| Shop demand falls by 60% | -3.7 | -3.6 | -0.7 | -3.6 | **-4.1** |
| Gas sensors age further | 33.0 | 25.8 | **17.7** | | |

The pump rule shown is the best kind, which knows the price of power, at two paces: every
two hours like the pencil, and every 15 minutes. [All tables](RESULTS.md).

### What that means

**Good at**
- **Coping when a machine wears.** With nobody re-tuning anything, its bill was about 15%
  below the rule's while frozen, and about 22% below after half a year of learning on the job.
- **Holding several jobs in one brain.** Adding a fourth left the other three as they were.
  After living through every change in a row, the pumps went from 568 to 571.
- **Being steady at the pumps and the shop.** Its three brains came out alike. DQN's varied
  widely, and one never learned the shop.

**Not good at**
- **Beating a well-tuned rule on an ordinary day.** It does not. It matched the pump operators
  and came close to the shop's rule.
- **Aging sensors.** DQN and nearest neighbours both do better, and its three brains differed a
  lot when frozen (29% to 41% wrong).
- **Learning for free.** It tries things while it learns, which cost 3% at the pumps and 4% at
  the shop when nothing had changed.

**Watch out for**
- **Freezing it after a big change.** After ten simulated years of a shrunken shop, one brain of
  the three, once frozen, almost stopped ordering, and another got worse. Both were
  [back to normal](after_lifetime.txt) once they were learning again. Leave learning
  on, or test a frozen brain before trusting it.
- **Safety.** It let the tank slip just under its safe level for 1 to 4 minutes a day frozen, and
  6 to 12 while learning. On the same year the rules never did. Keep your own hard limits
  around it.
- **Old skills fade a little.** On the oldest gas batches it went from 1.2% wrong to 8.3% after
  learning the newest.

### Small print

- The pump plant is a simulator built on the plant's own curves and three years of real demand.
  Its power is within 5% of the real meters. The operators' score is their real log replayed in
  it. The power prices are made up.
- "Loses 15%" means 15% of head and efficiency, a severe fault: that pump's flow falls by about
  30%.
- The shop is the `gym-invmgmt` simulator.
- On the job, the gas rivals in the table hear only right or wrong, as the pencil does. In
  training, nearest neighbours was told the true gas.
- The compressor is not a fair test. Its alarm levels were set with all four leaks in view, for
  the brain and for the rule. It shows the job can be done, not how often it will be.
- A fifth job, air for sewage treatment, was tried and dropped: neither the brain nor DQN beat
  one well-chosen fixed setting.
- Weights that hold the gas job are **for research only** for now: that data's page excludes
  commercial use. `weights/final-0-no-gas.npz` is a brain without it. It did about as well,
  except that it gained less from living with the worn pump (599). See [NOTICE](../NOTICE).

## Do it again

```bash
pip install ".[bench,test]"
python scripts/get_pumps.py
python scripts/get_sensors.py
python scripts/train.py dev --seed 900 --out weights/mine.npz    # about 15 minutes
python scripts/exam.py dev weights/mine.npz
python scripts/rivals.py dev rules shop
python scripts/show.py dev
pytest
```
