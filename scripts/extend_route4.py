"""Collect additional A2 demonstrations. Paired experiments are read-only inputs."""
import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from recollect import ROOT, play, put, TaskEnv, ExpertV2, make_base_factory, GOAL_ID
from compare_paired import clean_choices, readlines

BASE = ROOT / "runs/paired_v2"
OUT = ROOT / "runs/route4_extended"
RAW = OUT / "raw"
TARGET = {"wood": 5000, "shelter": 2000, "choices": 500}
SPLITS = ("train", "val")
# Different periods for map splitting (20) and delayed takeover (11).
STARTS = (0, 0, 0, 0, 9152, 0, 0, 0, 0, 9904, 0)


def rows_to(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    tmp.replace(path)


def read_episode_files(task):
    return [json.loads(p.read_text()) for p in sorted(RAW.glob(task+"_*.json"))]


def store_actions(parts, episodes):
    for split in SPLITS:
        blocks = parts[split]
        tmp = OUT / ("actions_"+split+".tmp.npz")
        np.savez_compressed(tmp, **{k:np.concatenate([part[k] for part in blocks]) for k in blocks[0]})
        tmp.replace(OUT / ("actions_"+split+".npz"))
    rows_to(OUT/"action_episodes.jsonl", episodes)


def keep_episode(ep, parts):
    if not ep["active"]:
        return
    with np.load(RAW / (ep["task"]+"_"+str(ep["seed"])+".npz")) as z:
        keep = z["use_for_bc"]
        parts[ep["split"]].append({k:z[k][keep] for k in parts[ep["split"]][0]})


def action_progress(parts, episodes, published):
    by_split = {}
    for split in SPLITS:
        counts = Counter(int(g) for block in parts[split] for g in block["goal"])
        by_split[split] = {t:counts[GOAL_ID[t]] for t in ("wood", "shelter")}
    total = {t:sum(by_split[s][t] for s in SPLITS) for t in ("wood","shelter")}
    progress = dict(target={t: TARGET[t] for t in total}, effective=total, split=by_split,
                    complete=all(total[t]>=TARGET[t] for t in total),
                    episodes=len(episodes), published_episodes=published)
    put(OUT/"actions_progress.json",progress)
    print("ACTIONS",total,"episodes",len(episodes),flush=True)
    return total


def actions(env):
    parts = {}
    for split in SPLITS:
        with np.load(BASE / ("actions_"+split+".npz")) as z:
            parts[split] = [{k:z[k] for k in z.files}]
    episodes = readlines(BASE/"action_episodes.jsonl")
    extra = sorted(read_episode_files("wood")+read_episode_files("shelter"),key=lambda r:r["episode_id"])
    for ep in extra:
        keep_episode(ep, parts)
    episodes += extra
    seen = {(ep["task"],ep["seed"]) for ep in episodes}
    store_actions(parts,episodes)
    published = len(episodes)
    total = action_progress(parts,episodes,published)
    # Give both tasks new training and held-out terrain immediately.
    for seed in range(1040,2000):
        for i,task in enumerate(("shelter","wood")):
            if (task,seed) in seen or total[task]>=TARGET[task]:
                continue
            ep = play(env,task,seed,2000+seed*2+i,"extension",destination=RAW)
            keep_episode(ep,parts)
            episodes.append(ep)
            total[task]+=ep["active"]
            if len(episodes)-published>=10 or len(episodes)<=62 or total[task]>=TARGET[task]:
                store_actions(parts,episodes)
                published=len(episodes)
            total = action_progress(parts,episodes,published)
        if all(total[t]>=TARGET[t] for t in total):
            return
    store_actions(parts,episodes)
    raise SystemExit("Training seed pool exhausted before action targets were reached")


def publish_choices(episodes, rows):
    clean_choices(rows)
    valid = [r for r in rows if r["use_for_planner"]]
    rows_to(OUT/"choice_episodes.jsonl",episodes)
    rows_to(OUT/"choices.jsonl",rows)
    counts = {}
    for split in SPLITS:
        subset = [r for r in valid if r["split"]==split]
        counts[split] = Counter(r["expert_goal"] for r in subset)
        rows_to(OUT/("choices_"+split+".jsonl"),subset)
    put(OUT/"choices_progress.json",dict(target=TARGET["choices"], effective=len(valid),
        split=counts,episodes=len(episodes), complete=len(valid)>=TARGET["choices"]))
    print("CHOICES", len(valid), "episodes",len(episodes),flush=True)
    return len(valid)


def choices(env):
    episodes = readlines(BASE/"choice_episodes.jsonl") + read_episode_files("survive_day")
    rows = []
    for ep in episodes:
        path = RAW if ep["cohort"]=="extension" else BASE/"raw"
        rows.extend(json.loads((path / f"survive_day_{ep['seed']}.choices").read_text()))
    used = {ep["seed"] for ep in episodes}
    n = publish_choices(episodes,rows)
    for seed in range(1040,2000):
        if n>=TARGET["choices"]:
            return
        if seed in used:
            continue
        ep = play(env,"survive_day",seed,seed,"extension",destination=RAW,
                  start_tick=STARTS[(seed-1040)%len(STARTS)])
        episodes.append(ep)
        rows.extend(json.loads((RAW / f"survive_day_{seed}.choices").read_text()))
        # Rebuild flags from unfiltered decisions before map-level weighting.
        for r in rows:
            r["use_for_planner"] = r.get("raw_multi",r["use_for_planner"])
        n = publish_choices(episodes,rows)
    if n<TARGET["choices"]:
        raise SystemExit("Training seed pool exhausted before choice target was reached")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("actions","choices"))
    stage=parser.parse_args().stage
    RAW.mkdir(parents=True,exist_ok=True)
    env=TaskEnv(make_base_factory("minerl",privileged=True,action_repeat=8),
                action_repeat=8,expert=ExpertV2(),pov_size=64)
    try:
        (actions if stage=="actions" else choices)(env)
        print(stage,"COMPLETE",flush=True)
    finally:
        env.close()
