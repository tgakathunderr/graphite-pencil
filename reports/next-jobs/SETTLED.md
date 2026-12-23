# Settled before the machine's final exam was opened (23 December 2026)

- **Job:** Siemens' Industrial Benchmark with a drifting load. The site's own rule runs it; every
  five steps the brain picks one of eight nudges to that rule. It is paid by its real bills only,
  against what the rule usually costs at that load. No simulator teaches it.
- **Brains:** seeds 10, 11 and 12, none used in practice, 24,000 decisions each, in the settings of
  the shipped model. The shipped one is seed 10, whatever it scores. The exam is sat frozen, by the
  saved file.
- **Rivals, same experience:** a plain DQN and one paced for this budget; no-brain straight lines
  and trees, from a log of random nudges. **With no learning:** the site's rule, and a swing of the
  shift by the clock (+30 and -12, two decisions each), the best of 30 tried on practice loads.
- **Exam:** 64 stretches of load from seed 777000, 400 steps each. Opened once.
- **It earns its place if** it costs less than the best rival that is not a neural network, with
  the whole 95% range below zero. DQN is reported beside it, whoever wins.
- **Left out of this release:** water dosing (failed gate 2: no-brain within 2% of perfect at all
  16 prices tried), and trucks and fresh food, where the brain's trial was cut short.
