# Tuning a machine: the exam

64 stretches of load never used before, three brains, on Kaggle, 23 December 2026. Lower is better.
Brackets are 95% ranges. What was [settled first](SETTLED.md). Every score is in `exam.jsonl`.

**It earned its place.** It costs 4.9 a step less than the best rival that is not a neural network, and
the whole range is below zero. **It is level with DQN,** which was 0.4 cheaper, within the noise.

- By brain: 146.1 (the one that ships), 145.7 and 146.2. The shipped file gave the same 64 scores again
  on another computer.
- "perfect" is a planner that sees every hidden number and the load to come. "swing" is a clockwork
  rule. "lines" and "trees" are statistics from a log of random nudges.

## After 24,000 decisions

| Who | Cost a step | Pencil minus them |
|---|---|---|
| **pencil** | **146.0** | |
| perfect | 145.4 | +0.6 (-1.3 to +2.4) |
| dqn | 145.6 | +0.4 (-0.4 to +1.2) |
| dqn-paced | 147.8 | -1.8 (-2.4 to -1.1) |
| swing | 150.9 | -4.9 (-6.0 to -4.0) |
| lines | 153.4 | -7.5 (-10.5 to -4.8) |
| trees | 153.6 | -7.6 (-10.1 to -5.4) |
| rule | 158.7 | -12.7 (-13.8 to -11.8) |

dqn, 24,000: while learning it cost -8.5 a step against the rule; by fifths -2.8, -8.5, -9.8, -10.7, -10.8

dqn-paced, 24,000: while learning it cost -7.2 a step against the rule; by fifths -3.4, -6.9, -7.1, -9.0, -9.4

pencil, 24,000: while learning it cost -6.7 a step against the rule; by fifths -4.6, -5.9, -6.9, -8.3, -7.7
