"""What ships: the site files, and the step that puts several brains in one file."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from graphite_pencil import Pencil
from graphite_pencil.examples import EXAMPLES
from graphite_pencil.jobs.nudges import NUDGES
from graphite_pencil.jobs.presets import SHOP_PRESETS, World
from graphite_pencil.pencil import SMALL
from graphite_pencil.site import SiteConfig

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
from release import merged  # noqa: E402


@pytest.mark.parametrize("job", sorted(EXAMPLES))
def test_every_site_file_can_be_read_and_starts_by_only_advising(tmp_path, job):
    path = tmp_path / "site.json"
    path.write_text(json.dumps(EXAMPLES[job]))
    assert SiteConfig.read(path).advise_only


def test_site_files_fit_what_the_model_was_taught():
    pump = World().job(np.full(1440, 900.0), 0, 8, 16)
    sizes = {job: (len(EXAMPLES[job]["readings"]), len(EXAMPLES[job]["presets"]))
             for job in ("pumps", "shop", "machine")}
    assert sizes == {"pumps": (pump.start().size, 8), "shop": (11, len(SHOP_PRESETS)),
                     "machine": (15, len(NUDGES))}


def grown(path, name, seed, settings=SMALL):
    pencil, rng = Pencil(seed, settings=settings), np.random.default_rng(seed)
    hand = pencil.job(name, 4, 3)
    for _ in range(60):
        hand.act(rng.standard_normal(4), rng.standard_normal())
    pencil.save(path)
    return path


def test_merged_brains_each_answer_as_they_did_alone(tmp_path):
    paths = [grown(tmp_path / f"{name}.npz", name, seed) for seed, name in enumerate("ab")]
    merged(paths, tmp_path / "both.npz")
    both, seen = Pencil.load(tmp_path / "both.npz"), np.random.default_rng(9).standard_normal((20, 4))
    assert both.jobs == ("a", "b")
    for name, path in zip("ab", paths):
        alone = Pencil.load(path).job(name)
        assert [both.job(name).act(x, 0.0, False) for x in seen] == [
            alone.act(x, 0.0, False) for x in seen]


def test_merging_refuses_the_same_job_twice_or_other_settings(tmp_path):
    one = grown(tmp_path / "one.npz", "a", 0)
    with pytest.raises(ValueError, match="there already"):
        merged([one, one], tmp_path / "x.npz")
    with pytest.raises(ValueError, match="other settings"):
        merged([one, grown(tmp_path / "big.npz", "b", 1, Pencil().settings)], tmp_path / "x.npz")
