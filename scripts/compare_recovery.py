"""Render time-aligned, real, closed-loop student trajectories from the three variants."""
import base64
import itertools
import json
from pathlib import Path

import numpy as np
from mc_rl.render import _png

ROOT = Path("results/stage_b")


def longest(actions, match):
    return max((len(list(g)) for value, g in itertools.groupby(actions, match) if value), default=0)


def load(folder, seed):
    with np.load(folder / f"student_{seed}.npz", allow_pickle=False) as data:
        frames = data["frames"]
        trace = json.loads(str(data["meta"]))["trace"]
    rows = [r for r in map(json.loads, (folder / "attempts_dev.jsonl").read_text().splitlines())
            if r["seed"] == seed]
    assert len(trace) == len(frames) == 1 + sum(r["decisions"] for r in rows)
    assert all(r["source"] == "student" and r["split"] == "dev" for r in rows)
    wood = [r for r in rows if r["goal"] == "wood" and r["valid"]]
    macros = [r["macro"] for r in trace[1:]]
    earned = np.maximum(0, np.diff([0] + [r["log"] for r in trace])).cumsum().astype(int)
    metrics = dict(start=[trace[0][k] for k in ("x", "y", "z")],
                   decisions=len(macros), ticks=int(trace[-1]["ticks"]),
                   wood_ok=sum(r["success"] for r in wood), wood_n=len(wood),
                   logs=int(earned[-1]), first=next((int(r["ticks"]) for r in trace if r["log"]), None),
                   right=longest(macros, lambda a: a=="turn_right_big"),
                   turn=longest(macros, lambda a: a.startswith("turn_")),
                   jump=longest(macros, lambda a: a=="forward_jump"),
                   milestones={r["goal"]: r["end_tick"] for r in rows if r["success"] and r["goal"]!="wood"},
                   stop=rows[-1]["end_reason"])
    print(seed, folder.name, metrics)
    return dict(m=metrics, frames=[
        [int(r["ticks"]), r["macro"], int(n), int(r["life"]), round(r["x"], 1),
         round(r["z"], 1), base64.b64encode(_png(frame)).decode()]
        for frame, r, n in zip(frames, trace, earned)])


if __name__ == "__main__":
    data = {str(seed): [load(d, seed) for d in (ROOT, ROOT/"recovery1", ROOT/"recovery2")]
            for seed in (2000, 2001)}
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    (ROOT/"compare.html").write_text(page.replace("/*DATA*/", json.dumps(data)), encoding="utf8")
    (ROOT/"metrics.json").write_text(json.dumps({k: [d["m"] for d in v]
                                                for k,v in data.items()}, indent=2))
