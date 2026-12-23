# Graphite Pencil

**One small brain for the boring jobs industry runs on.** It steers the controller a site already
has: at each decision it picks which of the site's own settings to run. One file holds three
trained jobs, and it can go on learning at work.

- **No backprop, no text, no cloud.** It runs on a CPU, and needs only numpy.
- **It cannot invent a setting.** It only chooses among those your site already allows.
- **It proves itself.** A tenth of the time goes to your usual setting, so the saving is measured
  on your own site. If it does clearly worse, your usual setting takes over.

It is [BIB-3](graphite_pencil/bib3/PINNED.txt), by UnikAI Lab. The model file and installers are on
[Hugging Face](https://huggingface.co/UnikAILab/graphite-pencil), and the source is on
[GitHub](https://github.com/tgakathunderr/graphite-pencil).

> **Tested only on simulators, never on a real plant.** Start with `advise_only`, and keep your own
> safety limits.

## How good it is

Every score is from an exam on cases the brain had never seen, sat by saved brains with learning
off. Costs: lower is better.

| Job | Pencil | The site's tuned rule | Best without a neural network | DQN (backprop) |
|---|---|---|---|---|
| **Water pumps**, money a day | **563** | 603 | 600 | **565** |
| **Tuning a machine**, cost a step | **146.0** | 158.7 | 150.9 | **145.6** |
| **Restocking a shop**, money a day (below zero is profit) | **-9.6** | -9.3 | -9.3 | **-9.6** |

It beats the tuned rule on all three jobs: by about 7% on pumps, 8% on the machine and 3% on the shop.
Scores are means over three brains; the file that ships is the first of them.

**It is not better than DQN, the standard neural network.** The two are level on all three jobs. What
it offers instead is one file for several jobs, no backprop, and guards made for a working site.

### Water pumps
About 7% cheaper than the tuned rule on 16 new plants, and cheaper on 14 of them. The plants are a
simulator built from a real plant's pump curves and its real demand.
[Report](reports/kaggle-2/REPORT.md).

If you give the tariff, it also builds a small model of your plant, its *twin*, from your own
readings, and practises on that instead of trying things on your pumps. Over a year on 12 new plants
that cost 502 a day, against 506 frozen and 572 for the tuned rule. **The twin with no brain does as
well (500):** where pump curves are known, you may not need a brain.
[Report](reports/on-the-job/REPORT.md).

### Tuning a machine
Siemens' [Industrial Benchmark](https://github.com/siemens/industrialbenchmark), made to be as
awkward as a real turbine: hidden wear, delayed costs, a load that drifts. The brain learned from
its own bills alone, with no simulator to practise on.

- **On 64 new stretches of load it cost 8% less than the site's rule,** and less on 63 of them.
- **A clockwork rule with no learning** got 150.9. The brain is 4.9 cheaper (95% range 4.0 to 6.0).
- **A planner that sees every hidden number** got 145.4, so there is little left to gain.
- **Learning paid for itself.** While it was still learning, it already cost about 6.5 a step less than
  the rule.

[Report](reports/next-jobs/MACHINE.md), and [what was settled first](reports/next-jobs/SETTLED.md).

### Restocking
A small gain, about 3% more profit than the tuned rule, on 10 new shops in the `gym-invmgmt`
simulator.

## Start

Download `graphite-pencil.npz` and one installer from
[Hugging Face](https://huggingface.co/UnikAILab/graphite-pencil/tree/main), then:

```bash
pip install graphite_pencil-1.0.0-cp310-abi3-win_amd64.whl     # Windows
pip install graphite_pencil-1.0.0-py3-none-any.whl             # Mac and Linux
graphite-pencil new site.json --job pumps                      # or shop, or machine
graphite-pencil run site.json                                  # one JSON line in, one out
graphite-pencil serve site.json                                # the same over http, on this computer only
```

Put `graphite-pencil.npz` beside `site.json`. The file lists every reading the model expects, in
order; set the ranges to your site's. A line in is `{"readings": {"tank level, m": 53.1, ...}}`, and
a line out is `{"preset": "...", "by": "brain", "brain_says": "..."}`. If a reading is missing or out
of range, your default runs. It starts by only giving advice: set `advise_only` to `false` once you
trust it.

After a practice on the twin, about half a minute, the next answer waits until it is done.

**Your site is not the one it was trained on?** Then leave out `start_from`: it starts blank and
learns yours. Send a `reward` with each line, one number for how much better than usual the last
decision went.

## From Python

```python
from graphite_pencil import Pencil

pencil = Pencil.load("graphite-pencil.npz")
print(pencil.jobs)                              # ('pumps', 'shop', 'machine')
machine = pencil.job("machine")
setting = machine.act(readings, learn=False)    # its best guess, learning nothing

fan = pencil.job("fan", readings=4, settings=3) # teach the same file a new job
setting = fan.act(readings, reward)             # each decision, with the last one's reward
pencil.save("mine.npz")
```

The Windows wheel carries a faster Rust version of the brain. The other one is plain numpy, about
three times slower.

## Limits

- **Simulators only.** No real pump, shop or machine has been run by it.
- **The machine job knows one machine,** Siemens' simulated one. Yours needs its own learning.
- **Pumps:** the tank left its safe range for 0.27 minutes a day in the worst frozen test. The tuned
  rule never did. It cannot make up for a worn safety pump.
- **The pump exam's demand year, 2012, was also used to examine earlier versions.** The plants are new.
- **Prices in the pump job are made up,** so read the savings as shares, not as money.
- **Tried and left out:** water dosing, where simple statistics already do nearly as well as
  possible, and [the jobs of version 0.1](reports/version-0.1.md).

## Make it again

From the [source](https://github.com/tgakathunderr/graphite-pencil):

```bash
python examples/new_job.py        # teaches a blank brain to run a heater, in under a minute
python rust/build.py              # builds the fast brain on Mac or Linux
python kaggle/pack.py             # the notebook that makes pumps and shop: 4.5 hours on free Kaggle
python kaggle/pack.py machine     # the one that makes the machine job: 15 minutes
pip install ".[bench,test]" && pytest
```

`python scripts/release.py <pumps and shop file> <machine file>` then joins the two into the one
that ships.

## Licence

The code is Apache-2.0. The weights are CC BY-SA 4.0, like the pump data they were taught with: use
them for anything, business included, but credit the sources in [NOTICE](NOTICE) and share changed
weights the same way.
