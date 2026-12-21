"""Verify and summarize the ten frozen-policy MineRL development runs."""
import argparse
import itertools
import json
import shutil
from pathlib import Path

import numpy as np

ROOT = Path("results/stage_b")
NEW = ROOT / "dev8"
FIELDS = ("log1", "log3", "pickaxe", "sealed", "timely", "chain")


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def collect(paths):
    NEW.mkdir(exist_ok=True)
    rows = []
    seen = set()
    for d in paths:
        records = read_rows(d / "attempts.jsonl")
        for p in (d / "replays").glob("student_*.npz"):
            seed = int(p.stem.split("_")[-1])
            assert seed in range(2002, 2010) and seed not in seen
            seen.add(seed)
            rows.extend(r for r in records if r["seed"] == seed)
            shutil.copyfile(p, NEW / p.name)
    assert seen == set(range(2002, 2010))
    rows.sort(key=lambda r: (r["seed"], r["start_tick"]))
    (NEW / "attempts_dev.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows), encoding="utf8")


def longest(seq, condition):
    return max((len(list(g)) for match, g in itertools.groupby(seq, condition) if match), default=0)


def summarize(seed, rows):
    folder = ROOT / "recovery2" if seed < 2002 else NEW
    rows = [r for r in rows if r["seed"] == seed]
    with np.load(folder / f"student_{seed}.npz", allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        tr, ep = meta["trace"], meta["episode"]
        assert len(tr) == len(z["frames"]) == ep["decisions"]+1
    assert seed == meta["seed"] == ep["seed"]
    assert len({r["run_id"] for r in rows}) <= 1
    pos = 0
    for r in rows:
        assert r["start_tick"] == tr[pos]["ticks"]
        pos += r["decisions"]
        assert r["end_tick"] == tr[pos]["ticks"]
    assert pos == ep["decisions"] and tr[-1]["ticks"] == ep["survival_steps"]
    logs = np.maximum(0, np.diff([0]+[r["log"] for r in tr])).cumsum()
    assert logs[-1] == ep["collected"].get("log", 0)
    pick = next((r["ticks"] for r in tr if r["wooden_pickaxe"] > 0), None)
    assert bool(pick) == bool(ep["collected"].get("wooden_pickaxe"))
    seal = next((r["end_tick"] for r in rows if r["sealed"]), None)
    timely = ep["milestones"].get("shelter")
    assert bool(timely) == any(r["timely"] for r in rows)
    wood = [r for r in rows if r["goal"] == "wood" and r["valid"]]
    a = [r["macro"] for r in tr[1:]]
    stop = rows[-1]["end_reason"] if rows else "unsafe_spawn"
    if seal:
        stop = "sealed"
    return dict(seed=seed, logs=int(logs[-1]), log1=bool(logs[-1]), log3=bool(logs[-1]>=3),
                pickaxe=bool(pick), sealed=bool(seal), timely=bool(timely),
                chain=bool(logs[-1]>=3 and pick and seal), pick_tick=pick, seal_tick=seal,
                wood_ok=sum(r["success"] for r in wood), wood_n=len(wood),
                first_tick=next((t["ticks"] for t in tr if t["log"]>0), None),
                turn=longest(a, lambda x:x.startswith("turn_")),
                jump=longest(a, lambda x:x=="forward_jump"),
                death=ep["died"], life=ep["life"], stop=stop,
                decisions=ep["decisions"], ticks=ep["survival_steps"],
                min_air=min((r["min_air"] for r in rows), default=None),
                depth=ep["shaft_depth"])


def aggregate(runs):
    return dict(n=len(runs), **{k:sum(r[k] for r in runs) for k in
                                 (*FIELDS,"wood_ok","wood_n","ticks","decisions")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("paths", type=Path, nargs="*")
    args = parser.parse_args()
    if args.paths:
        collect(args.paths)
    rows = read_rows(ROOT/"recovery2"/"attempts_dev.jsonl")+read_rows(NEW/"attempts_dev.jsonl")
    versions = {r["controller_version"] for r in rows}
    assert len(versions)==1 and all(r["source"]=="student" and r["split"]=="dev" for r in rows)
    runs = [summarize(s, rows) for s in range(2000,2010)]
    summary = dict(version=versions.pop(), new=aggregate(runs[2:]), all=aggregate(runs), runs=runs)
    (NEW/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(summary["new"], summary["all"])
    for r in runs:
        print(r["seed"], r["logs"], r["pick_tick"], r["seal_tick"], r["stop"], r["wood_ok"], r["wood_n"])
