"""Same-seed comparison and filtered exports, regenerated from complete episodes only."""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import io
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.macros import MACRO_INDEX

OUT = ROOT / "runs/paired_v2"
RAW = OUT / "raw"
A1 = ROOT / "runs/a1_reference"


def readlines(path):
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()] if path.exists() else []


def save(filename, content):
    temp = OUT / (filename + ".tmp")
    temp.write_text(content, encoding="utf-8")
    temp.replace(OUT / filename)


def write_rows(name, records):
    save(name, "".join(json.dumps(r, ensure_ascii=False)+"\n" for r in records))


def clean_choices(rows):
    # Give each map equal mass, then each distinct selection equal mass within it.
    seen = set()
    for row in rows:
        row["raw_multi"] = row["use_for_planner"]
        s = row["state"]
        key = (row["seed"], row["expert_goal"], tuple(row["feasible"]),
               int(s["ticks"]//2400), min(3, int(s["log"])), int(s["planks"]),
               bool(row["table_pos"]), int(s["wooden_pickaxe"]), s["life"]<=8, s["food"]<=5)
        if not row["raw_multi"] or key in seen:
            row["use_for_planner"] = False
        else:
            seen.add(key)
    counts = Counter(r["seed"] for r in rows if r["use_for_planner"])
    for row in rows:
        row["map_weight"] = 1/counts[row["seed"]] if row["use_for_planner"] else 0


def label_stats(rows, clean):
    raw = [r for r in rows if r.get("raw_multi",r["use_for_planner"])]
    accepted = [r for r in rows if r["use_for_planner"]] if clean else raw
    seeds = Counter(r["seed"] for r in accepted)
    return dict(events=len(rows), raw_multi=len(raw), selected=len(accepted),
                escapes=sum(r["rule"]=="escape" for r in rows),
                top_map_share=round(max(seeds.values())/len(accepted),4) if accepted else None,
                by_map=seeds, labels=Counter(r["expert_goal"] for r in accepted))


def quality(episodes, arrays):
    ids = arrays["episode_id"]
    labels = arrays["labels"]
    mask = np.isin(ids,[e["episode_id"] for e in episodes])
    failed = np.isin(ids,[e["episode_id"] for e in episodes if not e["success"]])
    seal = mask & (labels==MACRO_INDEX["seal_above"])
    keep = mask & arrays["use_for_bc"]
    return dict(raw=int(mask.sum()), raw_failed=int(failed.sum()), seal_attempts=int(seal.sum()),
                failed_episode_seals=int((seal & failed).sum()),
                kept=int(keep.sum()), kept_failed=int((keep & failed).sum()),
                kept_seals=int((seal & keep).sum()), kept_val=int((keep & (arrays["split"]=="val")).sum()))


def results(ep):
    milestones = ep["milestones"]
    if ep["task"]=="wood":
        return {"log3":ep["success"], "log3_alive":ep["success"] and not ep["died"],
                "log5":"log5" in milestones,"log1_1200":milestones.get("log1",99999)<=1200}
    if ep["task"]=="shelter":
        return {"sealed":ep["success"],"safe_stay":"stay" in milestones and not ep["died"],
                "survived":not ep["died"]}
    tool = ep["collected"].get("wooden_pickaxe",0)>0 and ep["events"].get("table_placed",0)>0
    return {"survived_day":ep["success"], "timely":"shelter" in milestones, "tool":tool,
            "tool_and_timely":tool and "shelter" in milestones}


def pack(episodes):
    pieces = defaultdict(list)
    for ep in episodes:
        with np.load(RAW / (ep["task"]+"_"+str(ep["seed"])+".npz")) as z:
            for k in z.files:
                pieces[k].append(z[k])
    return {k:np.concatenate(parts) for k,parts in pieces.items()}


def publish_actions(arrays):
    for split in ("all","train","val"):
        name = "actions.npz" if split=="all" else f"actions_{split}.npz"
        take = slice(None) if split=="all" else (arrays["split"]==split)&arrays["use_for_bc"]
        temp = OUT / "packed.tmp.npz"
        np.savez_compressed(temp,**{k:v[take] for k,v in arrays.items()})
        temp.replace(OUT / name)

def main():
    old = readlines(A1/"action_episodes.jsonl") + readlines(A1/"choice_episodes.jsonl")
    ref = {(r["task"], r["seed"]):r for r in old if not r.get("cut_short")}
    records = [json.loads(f.read_text()) for f in sorted(RAW.glob("*.json"))]
    actions = [ep for ep in records if ep["task"]!="survive_day"]
    days = [ep for ep in records if ep["task"]=="survive_day"]
    have = {(ep["task"],ep["seed"]):ep for ep in records if ep["cohort"]=="paired"}
    labels = []
    for ep in days:
        labels.extend(json.loads((RAW/f"survive_day_{ep['seed']}.choices").read_text()))
    clean_choices(labels)
    write_rows("choices.jsonl",labels)
    for split in ("train","val"):
        write_rows("choices_"+split+".jsonl",[r for r in labels if r["split"]==split and r["use_for_planner"]])
    write_rows("choice_episodes.jsonl",days)
    write_rows("action_episodes.jsonl",actions)
    with np.load(A1/"action_metrics.npz") as data:
        baseline = {k:data[k] for k in ("episode_id","labels","use_for_bc","split")}
    if actions:
        new = pack(actions)
        if not days or not (OUT/"actions.npz").exists():
            publish_actions(new)
    report = dict(completed=len(records), planned=len(json.loads((OUT/"plan.json").read_text())["worlds"]),
                  cohorts=Counter(ep["cohort"] for ep in records))
    pairs = io.StringIO()
    table = csv.writer(pairs)
    table.writerow(["task","seed","metric","A1","A2","difference"])
    summary = []
    for task in ("wood","shelter","survive_day"):
        keys = sorted(k for k in ref.keys() & have.keys() if k[0]==task and
                      ref[k].get("warmup_ticks",0)==have[k].get("warmup_ticks",0))
        if not keys:
            continue
        first,second = [ref[k] for k in keys],[have[k] for k in keys]
        metrics = {}
        for m in results(first[0]):
            v = [(int(results(a)[m]),int(results(b)[m])) for a,b in zip(first,second)]
            for key,(x,y) in zip(keys,v):
                table.writerow([task,key[1],m,x,y,y-x])
            n=len(v)
            s1,s2=map(sum,zip(*v))
            metrics[m]=dict(n=n,A1=s1,A2=s2,A1_pct=round(s1*100/n,2),A2_pct=round(s2*100/n,2),
                            delta_pp=round((s2-s1)*100/n,2),wins=v.count((0,1)),losses=v.count((1,0)))
            summary.append(f"{task} {m}: {s1}/{n} -> {s2}/{n}")
        seeds = [s for _,s in keys]
        if task=="survive_day":
            old_rows = [r for r in readlines(A1/"choice_metrics.jsonl") if r["seed"] in seeds]
            new_rows = [r for r in labels if r["seed"] in seeds]
            q = dict(A1=label_stats(old_rows,False), A2_raw=label_stats(new_rows,False),
                     A2_filtered=label_stats(new_rows,True))
        else:
            q = dict(A1=quality(first,baseline), A2=quality(second,new))
        report[task]=dict(seeds=seeds,metrics=metrics,quality=q)
    if actions:
        report["exported_bc"] = {split:{str(g):int(((new["goal"]==g)&(new["split"]==split)&new["use_for_bc"]).sum())
                                         for g in (0,3)} for split in ("train","val")}
    save("paired.csv",pairs.getvalue())
    save("comparison.json", json.dumps(report,ensure_ascii=False,indent=2))
    from paired_view import render
    save("comparison.html", render(report))
    print("PAIRED", "; ".join(summary),flush=True)


if __name__=="__main__":
    main()
