import json
import threading
from http.client import HTTPConnection
from http.server import HTTPServer

import numpy as np
import pytest

from graphite_pencil.careful import Careful
from graphite_pencil.cli import answer, handler
from graphite_pencil.examples import EXAMPLES
from graphite_pencil.jobs.presets import World
from graphite_pencil.jobs.pumps import DAY, Tariff
from graphite_pencil.site import BRAIN, DEFAULT, TRIPPED, Site, SiteConfig

GOOD = {"level": 5.0, "price": 0.2}


def config(tmp_path, **changed) -> SiteConfig:
    return SiteConfig(**{**dict(job="pumps", readings={"level": (0.0, 10.0), "price": (0.0, 1.0)},
                                presets=("today", "night", "day"), default="today",
                                brain=str(tmp_path / "b.npz"), block=4, save_every=10_000), **changed})


class Fixed:
    """Stands in for the brain: always the same preset."""

    def __init__(self, setting):
        self.setting, self.heard, self.ended = setting, [], 0

    def act(self, x, reward=0.0, learn=True):
        self.heard.append((reward, learn))
        return self.setting

    def end(self, x=None, reward=0.0, final=False, learn=True):
        self.ended += 1


def live(site, worth, ticks):
    """Run the site in a world where each preset is worth a fixed reward, with noise."""
    rng, reward, log = np.random.default_rng(0), None, []
    for _ in range(ticks):
        said = site.decide(GOOD, reward)
        reward = worth[said["preset"]] + rng.normal(0, 0.1)
        log.append(said)
    return log


@pytest.mark.parametrize("bad", [None, float("nan"), 11.0, -1.0, "5", True])
def test_a_bad_reading_always_runs_the_sites_own_preset(tmp_path, bad):
    site = Site(config(tmp_path, proof=0.01))
    site.hand = Fixed(1)
    live(site, dict(today=0, night=0, day=0), 6)
    said = site.decide({**GOOD, "level": bad}, 0.0)
    assert said == {"preset": "today", "by": TRIPPED, "brain_says": None}
    assert site.trips == 1 and site.decide({"price": 0.2})["by"] == TRIPPED


def test_a_brain_that_loses_steps_back_and_one_that_wins_does_not(tmp_path):
    loser, winner = Site(config(tmp_path, proof=0.3)), Site(config(tmp_path, proof=0.3))
    loser.hand, winner.hand = Fixed(1), Fixed(2)
    worth = dict(today=0.0, night=-1.0, day=1.0)
    live(loser, worth, 800)
    live(winner, worth, 800)
    assert loser.stepped_back >= 1 and winner.stepped_back == 0
    status = winner.status()
    assert status["gain_per_decision"] == pytest.approx(1.0, abs=0.1)
    assert status["give_or_take"] < 0.2


def test_the_default_gets_its_share_so_the_gain_can_be_measured(tmp_path):
    site = Site(config(tmp_path, proof=0.25))
    site.hand = Fixed(2)
    by = [said["by"] for said in live(site, dict(today=0, night=0, day=1), 4_000)]
    assert by.count(DEFAULT) / len(by) == pytest.approx(0.25, abs=0.06)


def test_advice_never_touches_the_plant(tmp_path):
    site = Site(config(tmp_path, advise_only=True))
    site.hand = Fixed(1)
    log = live(site, dict(today=0, night=1, day=1), 200)
    assert {said["preset"] for said in log} == {"today"}
    assert "night" in {said["brain_says"] for said in log}
    assert not any(learn for _, learn in site.hand.heard)


def test_the_brain_is_never_paid_for_the_defaults_work(tmp_path):
    site = Site(config(tmp_path, proof=0.5))
    site.hand = Fixed(2)
    live(site, dict(today=-50.0, night=0.0, day=1.0), 400)
    assert min(reward for reward, _ in site.hand.heard) > -5


def test_it_learns_the_better_preset_and_carries_on_after_a_restart(tmp_path):
    cfg = config(tmp_path, learning=1.0, proof=0.1)
    site = Site(cfg)
    live(site, dict(today=0.0, night=-1.0, day=1.0), 1_200)
    site.save()
    woken = Site(cfg)
    assert woken.count == 1_200 and woken.status() == {**site.status(), "now": woken.who}
    late = [s["brain_says"] for s in live(woken, dict(today=0.0, night=-1.0, day=1.0), 200)
            if s["by"] == BRAIN]
    assert late.count("day") / len(late) > 0.6


def test_careful_learning_tries_things_in_only_some_blocks():
    hand = Fixed(0)
    careful = Careful(hand, share=0.25, block=10, seed=0)
    for _ in range(4_000):
        careful.act([0.0])
    learned = [learn for _, learn in hand.heard]
    assert np.mean(learned) == pytest.approx(0.25, abs=0.06)
    assert all(len(set(learned[i:i + 10])) == 1 for i in range(0, 4_000, 10))
    with pytest.raises(ValueError):
        Careful(hand, share=2)


@pytest.mark.parametrize("changed", [dict(default="none"), dict(presets=("today",)),
                                     dict(readings={"level": (1.0, 1.0)}), dict(proof=0.0),
                                     dict(block=0), dict(presets=("today", "today"))])
def test_a_site_that_makes_no_sense_is_refused(tmp_path, changed):
    with pytest.raises(ValueError):
        config(tmp_path, **changed)


def test_the_example_can_be_read_and_a_typo_is_caught(tmp_path):
    path = tmp_path / "site.json"
    path.write_text(json.dumps(EXAMPLES["blank"]))
    cfg = SiteConfig.read(path)
    assert cfg.advise_only and cfg.brain == str(tmp_path / "my-site.npz")
    path.write_text(json.dumps({**EXAMPLES["blank"], "prooof": 0.2}))
    with pytest.raises(ValueError, match="prooof"):
        SiteConfig.read(path)


@pytest.mark.parametrize("text", ["not json", "[]", '{"readings": 3}',
                                  '{"readings": {}, "reward": "a lot"}', '{"readings": {}, "reward": NaN}'])
def test_nonsense_is_answered_and_not_crashed_on(tmp_path, text):
    status, body = answer(Site(config(tmp_path)), text)
    assert status == 400 and "error" in body


def test_it_answers_over_http(tmp_path):
    ready, held = threading.Event(), {}

    def serve():  # a brain lives on one thread, as it does under the real command
        held["server"] = HTTPServer(("127.0.0.1", 0), handler(Site(config(tmp_path))))
        ready.set()
        held["server"].serve_forever()

    threading.Thread(target=serve, daemon=True).start()
    assert ready.wait(20)
    server = held["server"]

    def ask(method, path, body=None, kind="application/json"):
        line = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        line.request(method, path, body, {"Content-Type": kind})
        reply = line.getresponse()
        return reply.status, json.loads(reply.read())

    try:
        body = json.dumps({"readings": GOOD})
        assert ask("POST", "/decide", body)[1]["preset"] in ("today", "night", "day")
        assert ask("GET", "/status")[1]["decisions"] == 1
        assert ask("GET", "/")[0] == 404
        assert ask("POST", "/decide", "{}", "text/plain")[0] == 415
    finally:
        server.shutdown()
        server.server_close()


def test_a_live_save_does_not_keep_the_plant_waiting(tmp_path, monkeypatch):
    site, asked = Site(config(tmp_path)), []
    monkeypatch.setattr(site.pencil, "save", lambda path, small=True: asked.append(small))
    site.save()
    assert asked == [False]


def pump_site(tmp_path, **changed):
    names = [f"r{n}" for n in range(13)]
    return config(tmp_path, **{**dict(
        readings={name: (-1e5, 1e5) for name in names}, presets=tuple(f"p{n}" for n in range(8)),
        default="p1", vitals=1, tariff=Tariff()), **changed})


def run_pumps(site, days=8):
    """A town of steady days, with its worn favourite pump, steered by the site."""
    job = World(worn=(0.0, 0.1, 0.0, 0.0)).job(np.full(days * DAY, 800.0), 0, 8, 16)
    seen, over = job.start(), False
    while not over:
        said = site.decide(dict(zip(site.cfg.readings, map(float, seen))))  # no reward is sent
        seen, _, _, over = job.step(int(said["preset"][1:]))


def test_a_trained_brain_does_not_learn_from_the_bill_unless_told_to(tmp_path):
    trained = dict(start_from="trained.npz")
    assert config(tmp_path, **trained).share == 0.0
    assert pump_site(tmp_path, **trained).share > 0.0  # it has a twin to practise on
    assert config(tmp_path).share > 0.0  # a blank brain has to learn from something
    assert config(tmp_path, learning=0.5, **trained).share == 0.5


def test_a_pump_site_with_a_tariff_practises_between_decisions(tmp_path):
    site, hand = Site(pump_site(tmp_path)), Fixed(1)
    site.practised.hand, site.practised.days, site.practised.settle = hand, 2, 30
    run_pumps(site)
    assert not any(learn for _, learn in hand.heard)  # never on the plant itself
    assert site.rest() and not site.rest() and any(learn for _, learn in hand.heard)
    status = site.status()
    assert status["practised"] == 1
    assert status["pump_wear"][1] == pytest.approx(0.1, abs=0.03)


def test_no_practice_when_learning_is_switched_off_or_there_is_no_twin(tmp_path):
    for cfg in (pump_site(tmp_path, learning=0.0), config(tmp_path)):
        site = Site(cfg)
        if site.practised:
            site.practised.settle = 0
        site.decide(dict.fromkeys(cfg.readings, 0.5))
        assert not site.rest()


def test_what_the_twin_learned_outlives_a_restart(tmp_path):
    site = Site(pump_site(tmp_path))
    run_pumps(site)
    site.save()
    assert Site(pump_site(tmp_path)).practised.kept() == site.practised.kept()


@pytest.mark.parametrize("wrong", [dict(job="shop"), dict(presets=("p0", "p1")),
                                   dict(readings={"r0": (0.0, 1.0)}, vitals=0)])
def test_a_tariff_needs_the_pump_job_it_was_made_for(tmp_path, wrong):
    with pytest.raises(ValueError):
        pump_site(tmp_path, **wrong)


def test_the_tariff_is_read_from_the_file(tmp_path):
    cfg = pump_site(tmp_path)
    raw = {"job": "pumps", "brain": "b.npz", "readings": {k: list(v) for k, v in cfg.readings.items()},
           "presets": list(cfg.presets), "default": "p1", "vitals": 1,
           "tariff": {"cheap": 0.08, "dear": 0.2, "start": 22, "stop": 6}}
    (tmp_path / "site.json").write_text(json.dumps(raw), encoding="utf-8")
    assert SiteConfig.read(tmp_path / "site.json").tariff == Tariff(0.08, 0.2, 22, 6)
