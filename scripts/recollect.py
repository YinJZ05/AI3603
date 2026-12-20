"""Paired real-map replay. One atomic checkpoint per completed world."""
import json
import os
import subprocess
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.expert_v2 import ExpertV2
from mc_rl.hierarchy import GOAL_ID, split_for
from mc_rl.macros import MACRO_INDEX
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import sealed, sealed_before_sunset

A1 = ROOT / "runs/a1_reference"
OUT = ROOT / "runs/paired_v2"
RAW = OUT / "raw"
STARTS = (0, 0, 0, 9152, 9904)


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def jobs():
    old = [json.loads(line) for line in (A1 / "action_episodes.jsonl").read_text().splitlines()]
    # Replay prior failures and some controls early. All complete maps count equally.
    pairs = {(r["task"], r["seed"]): r for r in old}
    order = [("shelter", s) for s in (1009, 1001, 1011, 1013, 1000, 1006)]
    order += [("wood", s) for s in (1000, 1001, 1006, 1013, 1027)]
    for key in dict.fromkeys(order + list(pairs)):
        r = pairs[key]
        yield (*key, r["episode_id"], "v1_cut" if r["cut_short"] else "paired")
    # Extra held-out and training terrain from the same wood maps, outside the comparison.
    for seed in sorted({s for t,s in pairs if t=="wood"} - {s for t,s in pairs if t=="shelter"}):
        yield ("shelter", seed, len(old) + seed - 1000, "supplement")
    for i in range(20):
        yield ("survive_day", 1000+i, i, "paired")


def play(env, task, seed, eid, group, *, destination=RAW, start_tick=None):
    extra = group == "extension"
    path = destination / f"{task}_{seed}"
    day = task == "survive_day"
    env.expert = ExpertV2(seed=0)
    obs = env.reset(task, seed)
    warmup = STARTS[eid % len(STARTS)] if day else 0
    if start_tick is not None:
        warmup = start_tick
    meta = dict(run_id="minerl-A2-extension" if extra else "minerl-A2-paired",
                worker_id=int(extra and day), episode_id=eid, seed=seed,
                split=split_for(seed), controller_version="A2", source="expert", cohort=group)
    print("START", task, seed, group, flush=True)
    done = False
    while not done and env.mem.ticks < warmup:
        obs, _, done, info = env.step(MACRO_INDEX["noop"])
    if extra:
        meta["warmup_decisions"] = env.mem.decisions
        meta["warmup_ticks"] = env.mem.ticks
    rows, choices = defaultdict(list), []
    first_seal = None
    stable_from = None
    while not done:
        action = env.expert_action()
        tick, did = env.mem.ticks, env.mem.decisions
        choice = env.expert.decision
        if day and choice is not None:
            choices.append(dict(**meta, **choice, decision_id=len(choices), macro_id=did,
                                start_tick=tick, state=env.state.copy(), vec=obs["vec"].tolist(),
                                collected=dict(env.tracker.collected), dig_anchor=env.tracker.dig_anchor,
                                shaft_depth=env.tracker.shaft_depth, table_pos=env.mem.table_pos,
                                covered=env.state["sky"]<.5, sealed=sealed(env.tracker),
                                timely=sealed_before_sunset(env.tracker)))
        before = env.state
        nxt, _, done, info = env.step(action)
        if sealed(env.tracker):
            if first_seal is None:
                first_seal = env.mem.ticks
            if stable_from is None:
                stable_from = env.mem.ticks
        else:
            stable_from = None
        if not day:
            row = dict(**obs, **meta, labels=action, groups=seed, goal=GOAL_ID[task],
                       decision_id=did, start_tick=tick, end_tick=env.mem.ticks,
                       reason=env.expert.reason_detail or "skill",
                       progress=(env.state["log"]>before["log"] if task=="wood" else
                                 env.state["sealed"]>before["sealed"]))
            for k,v in row.items():
                rows[k].append(v)
        obs = nxt
        # Supplemental demonstrations end after confirmed shelter. Do not
        # count these shorter trajectories as full-day evaluation results.
        if extra and stable_from is not None and env.mem.ticks - stable_from >= 400:
            break
        if did % 500 == 499:
            print("TICK", task, seed, env.mem.ticks, flush=True)
    summary = info["episode"] if done else env.episode_summary(False)
    ep = dict(summary, **meta, first_seal=first_seal, cut_short=not done)
    ep.setdefault("warmup_ticks", warmup)
    if extra:
        ep["end_reason"] = "environment_end" if done else "safe_shelter_400"
        if day and not done:
            ep["success"] = None
    if day:
        put(path.with_suffix(".choices"), choices)
    else:
        labels = np.array(rows["labels"])
        times = np.array(rows["start_tick"])
        keep = np.zeros(len(times), dtype=bool)
        if task == "wood" and ep["success"] and not (extra and ep["died"]):
            gains = np.flatnonzero(rows["progress"])
            start = 0
            for end in gains:
                keep[start:end+1] = times[start:end+1] >= rows["end_tick"][end]-1200
                start = end+1
        if task == "shelter" and "stay" in ep["milestones"] and not ep["died"] and (
                not extra or stable_from is not None and env.mem.ticks - stable_from >= 400):
            keep = times < first_seal
            keep &= (labels != MACRO_INDEX["seal_above"]) | np.array(rows["progress"])
        rows["use_for_bc"] = keep
        ep["active"] = int(keep.sum())
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **rows)
        tmp.replace(path.with_suffix(".npz"))
    put(path.with_suffix(".json"), ep)
    print("DONE",task,seed,ep["success"],ep["milestones"],ep["death_cause"],flush=True)
    return ep


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    plan = list(jobs())
    put(OUT / "plan.json", dict(worlds=plan, starts=STARTS, reference="../a1_reference", action_repeat=8, env="minerl"))
    env = TaskEnv(make_base_factory("minerl", privileged=True, action_repeat=8),
                  action_repeat=8, expert=ExpertV2(), pov_size=64)
    report = ROOT / "scripts/compare_paired.py"
    try:
        for job in plan:
            if (RAW / f"{job[0]}_{job[1]}.json").exists():
                continue
            play(env, *job)
            if report.is_file():
                subprocess.run([sys.executable, str(report)])
    finally:
        env.close()
    print("COLLECTION_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
