"""A 阶段纯专家采集。默认真实环境，mock 只生成独立的接口样例。"""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from uuid import uuid4

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mc_rl.expert import Expert
from mc_rl.hierarchy import GOALS, GOAL_ID, HORIZON, split_for
from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import sealed, sealed_before_sunset


def dump_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)


def collect_actions(env, root, run_id, steps):
    """One Minecraft instance, alternating tasks by episode to limit peak RAM."""
    data = defaultdict(list)
    counts = Counter()
    episodes = []
    episode_id = 0
    while min(counts["wood"], counts["shelter"]) < steps:
        goal = min(("wood", "shelter"), key=lambda g: counts[g])
        # Each skill starts on a training map, then a held-out map.
        n = sum(ep["task"] == goal for ep in episodes)
        seed = 1000 + n % 1000
        obs = env.reset(goal, seed)
        done = False
        while not done and counts[goal] < steps:
            active = not (goal == "shelter" and sealed(env.tracker))
            action = env.expert_action()
            tick, decision = env.mem.ticks, env.mem.decisions
            nxt, _, done, info = env.step(action)
            row = dict(**obs, labels=action, groups=seed, goal=GOAL_ID[goal],
                       run_id=run_id, worker_id=0, episode_id=episode_id,
                       decision_id=decision, start_tick=tick, end_tick=env.mem.ticks,
                       split=split_for(seed), source="expert", controller_version="A1",
                       use_for_bc=active)
            for key, value in row.items():
                data[key].append(value)
            counts[goal] += 1
            obs = nxt
        ep = info.get("episode", dict(task=goal, seed=seed, decisions=env.mem.decisions,
                                      survival_steps=env.mem.ticks, success=None))
        episodes.append(dict(ep, episode_id=episode_id, run_id=run_id, worker_id=0,
                             split=split_for(seed), cut_short=not done))
        episode_id += 1
        print("actions", dict(counts), "seed", seed, flush=True)
        if episode_id == 2 or episode_id % 10 == 0:
            save_actions(root, data, episodes)
    save_actions(root, data, episodes)


def save_actions(root, data, episodes):
    arrays = {k: np.asarray(v) for k, v in data.items()}
    for split in ("all", "train", "val"):
        output = "actions.npz" if split == "all" else "actions_" + split + ".npz"
        idx = slice(None) if split == "all" else (arrays["split"] == split) & arrays["use_for_bc"]
        tmp = root / "partial.npz"
        np.savez_compressed(tmp, **{k: v[idx] for k, v in arrays.items()})
        tmp.replace(root / output)
    write_rows(root / "action_episodes.jsonl", episodes)
    report = {}
    for goal in ("wood", "shelter"):
        for split in ("train", "val"):
            idx = (arrays["goal"] == GOAL_ID[goal]) & (arrays["split"] == split)
            full = [e for e in episodes if e["task"] == goal and e["split"] == split and not e["cut_short"]]
            report[goal + "/" + split] = dict(
                samples=int(idx.sum()), active=int((idx & arrays["use_for_bc"]).sum()),
                episodes=len(full), successes=sum(int(e["success"]) for e in full),
                macros=Counter(MACROS[a] for a in arrays["labels"][idx]))
    dump_json(root / "actions_summary.json", report)


def collect_choices(env, root, run_id, episodes, starts):
    rows, summaries = [], []
    for episode_id in range(episodes):
        seed = 1000 + episode_id
        obs = env.reset("survive_day", seed)
        # 用真实等待形成不同剩余时间，不改时钟、物资或环境状态。
        start = starts[episode_id % len(starts)]
        done = False
        while env.mem.ticks < start and not done:
            obs, _, done, info = env.step(MACRO_INDEX["noop"])
        meta = dict(run_id=run_id, worker_id=0, episode_id=episode_id, seed=seed,
                    warmup_ticks=env.mem.ticks, warmup_decisions=env.mem.decisions,
                    split=split_for(seed), controller_version="A1", source="expert")
        current = []
        first_seal = None
        while not done:
            action = env.expert_action()
            choice = env.expert.decision
            if choice is not None:
                # Snapshot before step. State has no privileged ray/grid or reward.
                current.append(dict(
                    **meta, **choice, decision_id=len(current), macro_id=env.mem.decisions,
                    start_tick=env.mem.ticks, state=env.state.copy(), vec=obs["vec"].tolist(),
                    collected=dict(env.tracker.collected), dig_anchor=env.tracker.dig_anchor,
                    shaft_depth=env.tracker.shaft_depth, table_pos=env.mem.table_pos,
                    covered=env.state["sky"] < 0.5, sealed=sealed(env.tracker),
                    timely=sealed_before_sunset(env.tracker)))
            obs, _, done, info = env.step(action)
            if first_seal is None and sealed(env.tracker):
                first_seal = env.mem.ticks
        # Commit only completed episodes. Incomplete trajectories cannot become labels.
        rows.extend(current)
        summaries.append(dict(info["episode"], **meta, first_seal=first_seal))
        write_rows(root / "choices.jsonl", rows)
        write_rows(root / "choice_episodes.jsonl", summaries)
        usable = [r for r in rows if r["use_for_planner"]]
        stats = dict(episodes=len(summaries), records=len(rows), multi_choice=len(usable),
                     labels=Counter(r["split"] + "/" + r["expert_goal"] for r in usable),
                     paths=Counter(",".join(r["expert_goal"] for r in rows
                                            if r["episode_id"] == i and r["expert_goal"])
                                   for i in range(len(summaries))))
        dump_json(root / "choices_summary.json", stats)
        print("choices", episode_id + 1, "seed", seed, "usable", len(usable), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", choices=("minerl", "mock"), default="minerl")
    parser.add_argument("--stage", choices=("actions", "choices", "both"), default="both")
    parser.add_argument("--run", type=Path, default=Path("runs/stage_a"))
    parser.add_argument("--steps", type=int, default=3000, help="decisions per skill")
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--starts", type=int, nargs="+", default=[0, 0, 0, 9152, 9904],
                        help="Cycle of actual waiting times before expert takeover, in ticks")
    args = parser.parse_args()
    if args.steps < 1 or not 1 <= args.episodes <= 1000 or not all(0 <= s < 24000 for s in args.starts):
        parser.error("steps must be positive, episodes in 1..1000 and starts in 0..23999")
    if args.env == "minerl":
        from mc_rl.display import ensure_display
        from survive_day.survive_specs import require_java8
        require_java8()
        ensure_display()
    root = args.run / args.env
    root.mkdir(parents=True, exist_ok=True)
    run_id = args.env + "-" + uuid4().hex[:12]
    dump_json(root / ("manifest_" + run_id + ".json"), dict(
        run_id=run_id, env=args.env, stage=args.stage, goals=GOAL_ID, horizons=HORIZON,
        macros=MACROS, action_repeat=8, pov_size=64, steps_per_skill=args.steps,
        episodes=args.episodes, starts=args.starts, validation="seed % 20 == 1",
        training_allowed=args.env == "minerl"))
    env = TaskEnv(make_base_factory(args.env, privileged=True, action_repeat=8),
                  action_repeat=8, expert=Expert(), pov_size=64)
    try:
        if args.stage in ("actions", "both"):
            collect_actions(env, root, run_id, args.steps)
        if args.stage in ("choices", "both"):
            collect_choices(env, root, run_id, args.episodes, args.starts)
    finally:
        env.close()


if __name__ == "__main__":
    main()
