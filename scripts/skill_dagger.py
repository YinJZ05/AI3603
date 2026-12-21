"""Run one budgeted correction round and retrain on all earlier labels."""
import argparse
import random
from pathlib import Path
import numpy as np
import torch
from mc_rl.expert_v2 import ExpertV2
from mc_rl.hierarchy import GOAL_ID, HORIZON
from mc_rl.macros import MACRO_INDEX
from mc_rl.skill_budget import Budget
from mc_rl.skill_policy import SkillPolicy
from mc_rl.task_env import TaskEnv, make_base_factory
from mc_rl.tasks import sealed
from scripts.train_skills import train


def run(args):
    if not args.mock:
        from survive_day.survive_specs import require_java8
        require_java8()
    root = Path("runs/b_mock" if args.mock else "runs/b")
    k = args.round
    out = root / ("dagger%d" % k)
    files = [root / ("dagger%d" % j) / "labels.npz" for j in range(1, k+1)]
    initial = Path("runs/b/bc/skills.pt") if k == 1 else files[0].parent/"skills.pt"
    policy = SkillPolicy(initial)
    beta = .5 ** k
    budget = Budget(root/"budget.sqlite", "dagger")
    env = TaskEnv(make_base_factory("mock" if args.mock else "minerl", privileged=True),
                  expert=ExpertV2())
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    if not files[-1].exists():
        rng = random.Random(k)
        try:
            for ep in range(min(10, args.episodes)):
                if len(rows) >= args.steps or not budget.reserve(episode=True):
                    break
                goal = ("wood", "shelter")[ep % 2]
                seed = 1200 + (k-1)*20 + ep
                obs = env.reset(goal, seed)
                logs = env.state["log"]
                while len(rows) < args.steps and env.mem.ticks < HORIZON[goal]:
                    label = env.expert_action()
                    teacher = rng.random() < beta
                    action = label if teacher else MACRO_INDEX[policy.choose(obs, env.state, goal)]
                    if not budget.reserve():
                        break
                    tick = env.mem.ticks
                    nxt, _, done, info = env.step(action)
                    budget.record(info["ticks"] - tick, int(tick == 0))
                    rows.append(dict(obs, labels=label, goal=GOAL_ID[goal], groups=seed,
                                     teacher=teacher, action=action, episode_id=ep,
                                     start_tick=tick, end_tick=info["ticks"], beta=beta))
                    obs = nxt
                    if done or (goal == "wood" and env.state["log"] > logs) or (
                            goal == "shelter" and sealed(env.tracker)):
                        break
        finally:
            env.close()
            if rows:
                np.savez_compressed(files[-1], **{key: np.stack([r[key] for r in rows])
                                                  for key in rows[0]})
            print("stage, steps, episodes, ticks, choices", budget.totals())
    if not files[-1].exists():
        raise RuntimeError("No new labels. Check budget and environment.")
    train(out, args.epochs, args.device, files, initial, mock=args.mock)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--round", type=int, choices=[1, 2], required=True)
    p.add_argument("--mock", action="store_true")
    p.add_argument("--episodes", type=int, default=10)
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--device", default="cpu")
    torch.set_num_threads(4)
    run(p.parse_args())

