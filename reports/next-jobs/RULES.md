# Which job comes next: rules written before any result (23 December 2026)

On pumps, a known model of the plant did as well as the brain. So a new job has to show that
a brain is *needed*. Each job is tried on public data or a public simulator.

## The jobs

| Job | Public test | Why nobody has a good model |
|---|---|---|
| **Tuning a machine** as its load changes | Siemens Industrial Benchmark (Apache-2.0) | hidden wear and delayed cost, made to be like real turbines |
| **When to service a truck** | Scania Component X, 5,045 real test trucks (CC BY 4.0) | the maker hides what the part is; failures are rare |
| **Dosing a water works** (coagulant and chlorine) | NAIADES dosing data (CC BY 4.0) | river chemistry; done by jar tests today |
| **Ordering fresh food** | real restaurant and bakery sales, `ddop` (BSD-3) | customers |

## Who competes

1. **Fixed**: the one setting that did best on practice data.
2. **Simple rule**: a rule with at most three numbers, tuned on practice data.
3. **No-brain learner**: ordinary statistics (straight-line fit, or a tree model) that learns
   what each setting costs and picks the cheapest. No planning, no neural network.
4. **Perfect**: knows what can't be known, such as tomorrow's sales. Only marks the room left.
5. **Pencil**, only on jobs that pass the first two gates, with a DQN beside it.

All learners get the same readings and the same amount of experience.

## The gates

1. **Room:** perfect costs at least 10% less than the better of fixed and simple rule.
2. **No shortcut:** the best no-brain learner still costs at least 5% more than perfect.
3. **The brain earns its place:** on data not opened before, Pencil costs less than the best of
   1 to 3, and the whole 95% range of the difference is below zero.

A job that fails gate 1 or 2 is dropped and not trained. Gate 2 is weak when "perfect" knows
the future, because part of that gap can never be closed; gate 3 is the one that counts.
Practice data chooses everything. Final data is opened once per job.
