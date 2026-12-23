"""Check that the fetched pump logs are the very ones the settings were built on.

    python scripts/check_data.py"""
from __future__ import annotations

import hashlib

from graphite_pencil.jobs.pumps import demand_of

KNOWN = {
    2012: "cc36e1ac58cea64ccf31f956331cf19cbdb0bea7a8b82ab1055a94e4185c127d",
    2013: "e8634c0b9d6d0a99540883ef1a1ac99186cc374272309a63c628140931dc8f8a",
    2014: "5df9306bc89d6a3395c6031428fb6305a66ac7998f4dc54df722ed3708a8050e",
}


def digest(year: int) -> str:
    return hashlib.sha256(demand_of(year).astype("<f4").tobytes()).hexdigest()


def main() -> None:
    wrong = [year for year, known in KNOWN.items() if digest(year) != known]
    if wrong:
        raise SystemExit(f"the pump logs of {wrong} are not the ones used before")
    print("the pump data is the same as before")


if __name__ == "__main__":
    main()
