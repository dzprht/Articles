"""Only technical controls for Shiu v630. No experimental trials or folds."""
import ast
import csv
import multiprocessing as mp
import json
import resource
from pathlib import Path
from time import perf_counter

import brian2 as b
import numpy as np
import pandas as pd
import model


ROOT = Path(__file__).resolve().parent
SRC = ROOT / ".local/shiu"
OUT = ROOT / ".local/controls"
COMP = SRC / "2023_03_23_completeness_630_final.csv"
CON = SRC / "2023_03_23_connectivity_630_final.parquet"
PULSES = {
    "DC": [(0, 1000)],
    "P1": [(200, 800)],
    "P2": [(100, 400), (600, 900)],
    "P3": [(100, 300), (400, 600), (700, 900)],
}


def channels(ids):
    names = dict(S="neu_sugar", W="neu_water", B="neu_bitter", I="neu_ir94e", MN9="ids_mn9")
    values = {}
    for cell in json.loads((SRC / "figures.ipynb").read_text())["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        if not any(name + " =" in src for name in names.values()):
            continue
        for node in ast.parse(src).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in names.values():
                    group = ast.literal_eval(node.value)
                    assert group == values.setdefault(name, group)
    assert ids.is_unique and ids.dtype == np.int64
    groups = {g: ids.get_indexer(values[name]) for g, name in names.items()}
    ix = np.concatenate(list(groups.values()))
    assert [len(v) for v in groups.values()] == [21, 18, 21, 18, 2]
    assert ix.min() >= 0 and len(set(ix)) == 80
    return groups


def controls():
    yield "baseline", "DC", {}, 7000
    yield "original", "DC", {"S": 200}, 7001
    yield "adapter", "DC", {"S": 200}, 7001
    for i, g in enumerate("SWBI"):
        for j, rate in enumerate([113, 193]):
            yield f"{g}_{rate}", "P1", {g: rate}, 7010 + 2*i + j
    for i, (s, w) in enumerate([(53, 97), (137, 173), (197, 233)]):
        for j, rhythm in enumerate(["P1", "P2", "P3"]):
            yield f"SW_{s}_{w}_{rhythm}", rhythm, {"S": s, "W": w}, 7020 + 3*i + j
    yield "repeat", "P3", {"S": 137, "W": 173}, 7025


def stimulate(net, inputs, rhythm):
    last = 0
    for start, end in PULSES[rhythm]:
        if start > last:
            for p in inputs:
                p.active = False
            net.run((start - last) * b.ms)
        for p in inputs:
            p.active = True
        net.run((end - start) * b.ms)
        last = end
    if last < 1000:
        for p in inputs:
            p.active = False
        net.run((1000 - last) * b.ms)
    assert abs(net.t / b.defaultclock.dt - 10000) < 1e-6


def run(name, rhythm, rates, seed, groups):
    b.start_scope()
    b.seed(seed)
    params = model.default_params.copy()
    exc = [[], []]
    for k, (group, rate) in enumerate(rates.items()):
        params[("r_poi", "r_poi2")[k]] = rate * b.Hz
        exc[k] = groups[group].tolist()
    if name == "original":
        trains = model.run_trial(*exc, [], COMP, CON, params)
        idx = np.concatenate([np.full(len(t), i) for i, t in trains.items()])
        times = np.concatenate([np.asarray(t / b.second) for t in trains.values()])
    else:
        neurons, syn, monitor = model.create_model(COMP, CON, params)
        inputs, neurons = model.poi(neurons, *exc, params)
        net = b.Network(neurons, syn, monitor, *inputs)
        stimulate(net, inputs, rhythm)
        idx, times = monitor.i[:], monitor.t[:] / b.second
    ticks = np.rint(times * 10000).astype(np.int32)
    assert np.allclose(ticks, times * 10000, rtol=0, atol=1e-6)
    assert np.all((ticks >= PULSES[rhythm][0][0]*10) & (ticks < 10000))
    order = np.lexsort((idx, ticks))
    return ticks[order], idx[order]


def measure(case):
    start = perf_counter()
    name, rhythm, rates, seed = case
    b.defaultclock.dt = 0.1 * b.ms
    b.prefs.codegen.target = "cython"
    b.prefs.codegen.runtime.cython.cache_dir = str(ROOT / ".local/cython")
    ids = pd.read_csv(COMP, index_col=0).index
    groups = channels(ids)
    cols = np.full(len(ids), -1, dtype=int)
    cols[np.concatenate(list(groups.values()))] = np.arange(80)
    tick, idx = run(name, rhythm, rates, seed, groups)
    flywire_id = ids.to_numpy()[idx]
    bins = np.zeros((200, 80), dtype=np.int16)
    keep = cols[idx] >= 0
    np.add.at(bins, (tick[keep] // 50, cols[idx[keep]]), 1)
    assert bins.sum() == keep.sum()
    x, y = bins[:, :78], bins[:, 78:]
    if name == "baseline":
        assert len(tick) == 0
    if name in ("original", "adapter"):
        assert y.sum() > 0
    path = OUT / f"{name}.npz"
    np.savez_compressed(path, tick=tick.astype(np.uint16), flywire_id=flywire_id, X=x, Y=y)
    row = dict(name=name, rhythm=rhythm, seed=seed, spikes=len(idx),
               MN9_1=int(y[:, 0].sum()), MN9_2=int(y[:, 1].sum()))
    counts = np.bincount(idx, minlength=len(ids))
    for g in "SWBI":
        row[g + "_Hz"] = rates.get(g, 0)
        row[g + "_spikes_per_cell"] = round(counts[groups[g]].mean(), 3)
        if g in rates:
            assert counts[groups[g]].min() > 0
    row["bytes"] = path.stat().st_size
    row["seconds"] = round(perf_counter() - start, 3)
    row["peak_rss_bytes_macos"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return row


def main():
    if not __debug__:
        raise RuntimeError("Controls require assertions")
    OUT.mkdir(exist_ok=True, parents=True)
    # Fresh Brian2 object names and clocks for each trial, shared Cython disk cache.
    with mp.get_context("spawn").Pool(2, maxtasksperchild=1) as pool:
        with (ROOT / "controls.csv").open("w", newline="") as stream:
            for n, row in enumerate(pool.imap(measure, controls()), 1):
                if n == 1:
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(f"{n}/21", row, flush=True)
    for name, ref in [("adapter", "original"), ("repeat", "SW_137_173_P3")]:
        with np.load(OUT / f"{name}.npz") as a, np.load(OUT / f"{ref}.npz") as b_ref:
            assert all(np.array_equal(a[key], b_ref[key]) for key in ("tick", "flywire_id", "X", "Y"))
        print(name, "matches", ref)


if __name__ == "__main__":
    main()
