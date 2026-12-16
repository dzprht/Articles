"""Verify v630 indexing, pulse timing on an isolated cell and saved controls."""
import csv
import subprocess

import brian2 as b
import numpy as np
import pandas as pd

import controls as c


def check_pulses(rhythm):
    b.start_scope()
    b.defaultclock.dt = 0.1 * b.ms
    b.prefs.codegen.target = "cython"
    b.prefs.codegen.runtime.cython.cache_dir = str(c.ROOT / ".local/cython")
    cell = b.NeuronGroup(1, "v : volt\nrfc : second")
    params = dict(c.model.default_params, r_poi=10000 * b.Hz)
    inputs, cell = c.model.poi(cell, [0], [], params)
    monitor = b.StateMonitor(cell, "v", record=True, when="end")
    c.stimulate(b.Network(cell, monitor, *inputs), inputs, rhythm)
    # One external event per enabled tick. No threshold, reset or recurrent input.
    step = params["w_syn"] * params["f_poi"]
    actual = np.diff(monitor.v[0] / step, prepend=0)
    expected = np.zeros(10000)
    for start, end in c.PULSES[rhythm]:
        expected[10*start:10*end] = 1
    assert expected.sum() == 6000 and np.allclose(actual, expected)


def main():
    if not __debug__:
        raise RuntimeError("Checks require assertions")
    git = ["git", "-C", str(c.SRC)]
    commit = subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip()
    assert commit == "91bdd1e7dcf193f3e7ca5a8933497fcef63b7960"
    subprocess.run(git + ["diff", "--exit-code", "HEAD", "--", c.COMP.name,
                          c.CON.name, "model.py", "figures.ipynb"], check=True)
    ids = pd.read_csv(c.COMP, index_col=0).index
    for side in ["Presynaptic", "Postsynaptic"]:
        key, pos = side + "_ID", side + "_Index"
        edges = pd.read_parquet(c.CON, columns=[key, pos])
        assert edges[pos].min() >= 0
        assert np.array_equal(ids.to_numpy()[edges[pos].to_numpy()], edges[key])
        print(side, len(edges), "matches")
        del edges
    for rhythm in ["P1", "P2", "P3"]:
        check_pulses(rhythm)
        print(rhythm, "6000 active ticks verified")

    channel_ids = ids.to_numpy()[np.concatenate(list(c.channels(ids).values()))]
    with (c.ROOT / "controls.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 21
    for row, (name, rhythm, rates, seed) in zip(rows, c.controls(), strict=True):
        assert (row["name"], row["rhythm"], int(row["seed"])) == (name, rhythm, seed)
        path = c.OUT / f"{name}.npz"
        assert path.stat().st_size == int(row["bytes"])
        with np.load(path) as data:
            ticks, neurons = data["tick"], data["flywire_id"]
            assert neurons.dtype == np.int64 and len(ticks) == len(neurons) == int(row["spikes"])
            assert (ticks < 10000).all() and (ticks[1:] >= ticks[:-1]).all()
            assert (ids.get_indexer(neurons) >= 0).all()
            counts = np.column_stack([np.bincount(ticks[neurons == i] // 50, minlength=200)
                                      for i in channel_ids])
            assert np.array_equal(counts[:, :78], data["X"])
            assert np.array_equal(counts[:, 78:], data["Y"])
            assert counts[:, 78:].sum(axis=0).tolist() == [int(row["MN9_1"]), int(row["MN9_2"])]
            assert all(int(row[g + "_Hz"]) == rates.get(g, 0) for g in "SWBI")
    assert int(rows[0]["spikes"]) == 0
    assert int(rows[1]["MN9_1"]) + int(rows[1]["MN9_2"]) > 0
    for a, b_ref in [("original", "adapter"), ("SW_137_173_P3", "repeat")]:
        assert (c.OUT / f"{a}.npz").read_bytes() == (c.OUT / f"{b_ref}.npz").read_bytes()
    print("All 21 controls verified")


if __name__ == "__main__":
    main()
