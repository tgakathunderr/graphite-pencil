"""Fetch the six files of Siemens' Industrial Benchmark that the machine job is read off (Hein
et al. 2017, MIT and Apache-2.0), at one fixed version, and check that they are the right ones.

    python scripts/get_machine.py"""
from __future__ import annotations

import hashlib
import urllib.request

from graphite_pencil.jobs.data import cache_dir

VERSION = "afeed6933ed1aff760a350f6300ae963bfc7bc04"
SITE = f"https://raw.githubusercontent.com/siemens/industrialbenchmark/{VERSION}"
PACKAGE = "industrial_benchmark_python"
FILES = {
    "EffectiveAction.py":
        "e2c7d730ec01c8e1a57e0732059f46d17550b76672d00f358568476a76742d52",
    "IDS.py":
        "4bf0bbba7593a697a7c3f2c9902b12ad3a339226c253790482ca14a8146c3232",
    "goldstone/dynamics.py":
        "2a707184cb5e7ff324ded4817ed1a352bf2fe6aec979c86ac8f13e7ca212d5f9",
    "goldstone/environment.py":
        "d4da897378808011a0c8b3dd749c0029a980a78f33189e0b825575027d449396",
    "goldstone/nlgp.py":
        "c45b5f88efcbd02a28a8e0c8cef12c34f74c234c60863c813b6ee63fb6098a12",
    "goldstone/reward_function.py":
        "0e09c9c4e72184c035b78979d7ae028340f41792075806915baddceab7ccab73",
}


def main() -> None:
    for name, digest in FILES.items():
        with urllib.request.urlopen(f"{SITE}/{PACKAGE}/{name}", timeout=60) as reply:
            body = reply.read()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError(f"{name} is not the file this was built on")
        path = cache_dir() / "machine" / PACKAGE / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body)
    print(f"{len(FILES)} files in {cache_dir() / 'machine'}")


if __name__ == "__main__":
    main()
