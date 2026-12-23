"""Check the pump simulator against the plant's own meters.

For every minute in which exactly one pump ran, compare the power its meter read with what
the simulator gives for the same tank level and demand, and with the testbed's own formula.

    python scripts/check_pumps.py
"""
from __future__ import annotations

import numpy as np

from graphite_pencil.jobs.data import load
from graphite_pencil.jobs.pumps import FLOOR, HEAD_CURVES, WEIGHT, WORTH_CURVES, running

ON = 200.0  # cubic metres an hour: below this a pump is starting, stopping or off


def main() -> None:
    print("pump  minutes  flow meter/sim   kW meter/sim/testbed formula   kWh per m3 meter/sim")
    logs = [load(f"pumps_{year}.npz", "get_pumps.py") for year in (2012, 2013, 2014)]
    joined = {k: np.concatenate([log[k] for log in logs]).astype(float) for k in logs[0]}
    flows = np.stack([np.nan_to_num(joined[f"flow{n}"]) for n in range(1, 5)])
    alone = (flows > ON).sum(axis=0) == 1
    for pump in range(4):
        power = joined[f"power{pump + 1}"]
        ok = (alone & (flows[pump] > ON) & (power > 20) & (joined["demand"] > 0)
              & (joined["level"] > 0) & (joined["level"] < 10))
        if ok.sum() < 100:
            print(f"NP{pump + 1}: only {ok.sum()} usable minutes")
            continue
        flow, kw = running(pump, FLOOR + joined["level"][ok], joined["demand"][ok])
        head = np.polyval(HEAD_CURVES[pump], flow)
        testbed = WEIGHT * flow * head / 55 * np.polyval(WORTH_CURVES[pump], flow)
        measured, metered = flows[pump][ok], power[ok]
        print(f"NP{pump + 1}  {ok.sum():8d}  {measured.mean():6.0f} / {flow.mean():6.0f}   "
              f"{metered.mean():6.1f} / {kw.mean():6.1f} / {testbed.mean():6.1f}   "
              f"{(metered / measured).mean():.4f} / {(kw / flow).mean():.4f}")
    whole = sum(np.nansum(joined[f"power{n}"]) for n in range(1, 5)) / flows.sum()
    print(f"the plant over three years: {whole:.4f} kWh per m3")


if __name__ == "__main__":
    main()
