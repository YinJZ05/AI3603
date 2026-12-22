"""Compare safety and navigation on real, time-aligned development trajectories."""
import json
import shutil
import sys
from pathlib import Path
import numpy as np
from scripts.compare_recovery import load

ROOT = Path("results/stage_b")
OUT = ROOT / "safety"
SEEDS = (2006, 2009)


def import_round(src, dest):
    dest.mkdir(parents=True, exist_ok=True)
    lines = []
    for seed in SEEDS:
        folder = src / str(seed)
        rows = (folder / "attempts.jsonl").read_text().splitlines()
        assert rows and all(json.loads(line)["seed"] == seed for line in rows)
        lines.extend(rows)
        shutil.copyfile(folder / "replays" / f"student_{seed}.npz", dest / f"student_{seed}.npz")
    (dest / "attempts_dev.jsonl").write_text("\n".join(lines)+"\n")


def measure(folder, seed):
    run = load(folder, seed)
    m = run["m"]
    with np.load(folder/f"student_{seed}.npz") as z:
        meta = json.loads(str(z["meta"]))
    tr = meta["trace"]
    assert meta["seed"] == seed and meta["episode"]["survival_steps"] == m["ticks"]
    rows = [r for r in map(json.loads,(folder/"attempts_dev.jsonl").read_text().splitlines())
            if r["seed"] == seed]
    assert len({r["controller_version"] for r in rows}) == 1
    end = max(r["end_tick"] for r in rows if r["goal"] == "wood")
    assert tr[-1]["ticks"] == rows[-1]["end_tick"]
    # Longest wood-search window without new logs in a 12 x 12 horizontal box.
    left = 0
    best = (0,0,0)
    for i, r in enumerate(tr):
        if r["ticks"] > end:
            break
        if i and r["log"] > tr[i-1]["log"]:
            left = i
        while any(max(a[k] for a in tr[left:i+1])-min(a[k] for a in tr[left:i+1]) > 12
                  for k in ("x","z")):
            left += 1
        best = max(best, (int(r["ticks"]-tr[left]["ticks"]),int(tr[left]["ticks"]),int(r["ticks"])))
    hits = [dict(tick=int(r["ticks"]), life=r["life"], next=tr[i+1]["macro"] if i+1<len(tr) else None)
            for i,r in enumerate(tr) if i and r["life"] < tr[i-1]["life"]]
    m.update(version=rows[0]["controller_version"], life_min=min(r["life"] for r in tr),
             life_end=tr[-1]["life"], hits=hits, local_ticks=best[0], local_start=best[1],
             local_end=best[2], wood_ticks=end, events={})
    if OUT.name in ("terrain","probe"):
        m["wood_min_y"] = round(min(r["y"] for r in tr if r["ticks"]<=end),1)
        m["first_dirt"] = next((int(r["ticks"]) for r in tr if r["dirt"]),None)
        m["first_dig"] = next((int(r["ticks"]) for r in tr if r["macro"]=="dig_down"),None)
        m["dig_count"] = sum(r["macro"]=="dig_down" for r in tr)
    if OUT.name == "probe":
        wood = [r for r in tr[1:] if r["ticks"]<=end]
        m["wood_actions"] = len(wood)
        m["wood_turns"] = sum(r["macro"].startswith("turn_") for r in wood)
        m["wood_chops"] = sum(r["macro"]=="chop" for r in wood)
        m["log_ticks"] = [int(r["ticks"]) for prev,r in zip(tr,tr[1:]) if r["log"]>prev["log"]]
        m["moves"] = sum(r.get("override")=="relocate" and r["macro"]=="look_level" for r in tr)
        m["probe_chops"] = sum(r.get("override")=="probe" and r["macro"]=="chop" for r in tr)
        m["depth"] = 0
        for i,r in enumerate(tr):
            if r["macro"]=="dig_down":
                start = tr[i-1]
                depth = [start["y"]-q["y"] for q in tr[i:]
                         if (q["x"]-start["x"])**2+(q["z"]-start["z"])**2<=2.25]
                m["depth"] = round(max([0]+depth),2)
                break
    for r,f in zip(tr,run["frames"]):
        if OUT.name == "probe":
            f[3] = round(r["life"],1)
        reason=r.get("override")
        f.extend([reason, round(r["y"],1), int(r["dirt"])])
        if reason:
            m["events"].setdefault(reason,[]).append(int(r["ticks"]))
    return run


if __name__ == "__main__":
    terrain = "--terrain" in sys.argv
    baseline = OUT/"round2" if terrain else ROOT/"dev8"
    if terrain:
        sys.argv.remove("--terrain")
        OUT = ROOT/"terrain"
    probe = "--probe" in sys.argv
    if probe:
        sys.argv.remove("--probe")
        baseline = ROOT/"terrain"/"round2"
        OUT = ROOT/"probe"
    if len(sys.argv) == 3:
        folder = OUT/sys.argv[2]
        import_round(Path(sys.argv[1]),folder)
        metrics = {seed:measure(folder,seed)["m"] for seed in SEEDS}
        (folder/"metrics.json").write_text(json.dumps(metrics,indent=2))
    else:
        folders = (baseline,OUT/"latest") if probe else (baseline,OUT/"round1",OUT/"round2")
        data = {seed:[measure(folder,seed) for folder in folders]
                for seed in SEEDS}
        page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
        if terrain:
            page = page.replace("/*TERRAIN*/false", "true")
        if probe:
            page = page.replace("/*PROBE*/false", "true").replace("三段录像","两段录像")
        (OUT/"compare.html").write_text(page.replace("/*DATA*/",json.dumps(data)),encoding="utf8")
        (OUT/"metrics.json").write_text(json.dumps({s:[r["m"] for r in a] for s,a in data.items()},indent=2))
