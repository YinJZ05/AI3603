"""Frozen student rollouts. Single environment per process, no auto-reset."""
import argparse
import json
import os
import random
import uuid
from pathlib import Path
import torch
from mc_rl.features import INVENTORY_ITEMS
from mc_rl.hierarchy import (GOALS, HORIZON, SEAL_DEADLINE, choose_goal,
                             feasible_goals, split_for)
from mc_rl.macros import MACRO_INDEX
from mc_rl.skill_budget import Budget
from mc_rl.skill_policy import SkillPolicy, Shaft, achieved
from mc_rl.stage_a import planner_input
from mc_rl.task_env import TaskEnv, make_base_factory


class ShelterGuard:
    """Latch the shelter goal after repeated failed searches or recent damage."""
    def __init__(self):
        self.failures = 0
        self.hits = []
        self.forced = False

    def observe(self, prev, state):
        tick = state["ticks"]
        self.hits = [t for t in self.hits if tick-t<=240]
        if state["life"] < prev["life"]:
            self.hits.append(tick)
        self.forced |= len(self.hits)>=2 or state["life"]<=10

    def finish(self, goal, reason):
        if goal=="wood":
            self.failures = self.failures+1 if reason in ("timeout","failed") else 0
            self.forced |= self.failures>=3


def select(state, mem, previous, result, rng, epsilon, forced=False):
    available = feasible_goals(state, mem, False)
    if forced:
        return "shelter", 1., "shelter", [g=="shelter" for g in GOALS]
    remaining = SEAL_DEADLINE - HORIZON["shelter"] - mem.ticks
    mask = [bool(ok and (g == "shelter" or
                 (state["life"] > 8 and state["food"] > 5 and HORIZON[g] <= remaining)))
            for g, ok in zip(GOALS, available)]
    preferred = choose_goal(state, mem, mask, previous=previous, reason=result)
    others = [g for g, ok in zip(GOALS, mask) if ok and g != preferred]
    if others and rng.random() < epsilon:
        return rng.choice(others), epsilon / len(others), preferred, mask
    return preferred, 1 - epsilon if others else 1., preferred, mask


def danger(s):
    return s["life"] <= 4 or s["air"] < 30 or s["alive"] < .5


def attempt(env, obs, policy, shaft, budget, row, remaining, guard=None):
    start = env.state.copy()
    goal, limit = row["goal"], row["H"]
    low = dict(life=start["life"], air=start["air"], died=False)

    def observe(s, info):
        low["life"] = min(low["life"], s["life"])
        low["air"] = min(low["air"], s["air"])
        low["died"] |= bool(s["alive"] < .5 or not info.get("alive", True))

    env.step_observer = observe
    done = sealed = placed = False
    steps = 0
    reason = "failed"
    while True:
        prev = env.state
        macro = policy.choose(obs, prev, goal, steps)
        if macro is None:
            break
        if steps >= remaining or not budget.reserve():
            reason = "cut_short"
            break
        before = env.mem.ticks
        obs, _, done, info = env.step(MACRO_INDEX[macro])
        if env.record and env.trace:
            env.trace[-1]["override"] = getattr(policy, "override", None)
        steps += 1
        budget.record(info["ticks"] - before, int(steps == 1))
        s = env.state
        if guard is not None and goal=="wood":
            guard.observe(prev,s)
        sealed = shaft.update(prev, info["macro"], s)
        placed |= info["macro"] == "place_table" and env.mem.table_pos is not None
        elapsed = info["ticks"] - row["start_tick"]
        if low["died"] or s["alive"] < .5:
            reason = "death"
        elif elapsed <= limit and achieved(goal, start, s, sealed, placed):
            reason = "success"
        elif danger(s) or low["air"] < 30 or low["life"] <= 4:
            reason = "interrupted"
        elif goal=="wood" and guard is not None and guard.forced:
            reason = "interrupted"
            row["emergency_shelter"] = True
        elif elapsed >= limit:
            reason = "timeout"
        elif done:
            reason = "episode_end"
        else:
            continue
        break
    s = env.state
    drop = start["life"] - low["life"]
    valid = steps > 0 and reason != "cut_short"
    risk = low["died"] or drop >= 4 or low["air"] < 30 or low["life"] <= 4
    row.update(end_tick=env.mem.ticks, elapsed=env.mem.ticks-row["start_tick"],
               decisions=steps, end_reason=reason, valid=valid,
               success=(reason == "success") if valid else None,
               risk=bool(risk) if valid else None, max_health_drop=drop,
               min_air=low["air"], died=low["died"], covered=bool(s["sky"] < .5),
               sealed=sealed, timely=shaft.timely, table_pos=env.mem.table_pos,
               dig_anchor=shaft.anchor, shaft_depth=shaft.depth,
               inventory_delta={k: int(s[k] - start[k]) for k in INVENTORY_ITEMS})
    return obs, done or sealed or not valid or reason=="death" or (
        reason=="interrupted" and not row.get("emergency_shelter"))


class TickRecorder:
    """Tap the renderer inside action repeat without changing observations or actions."""
    def __init__(self, base, path):
        import cv2
        self.cv = cv2
        self.base = base
        self.step = base.env.step
        self.count = 0
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 20, (256,256))
        if not self.writer.isOpened():
            raise RuntimeError("FFV1 writer unavailable")
        base.env.step = self.capture

    def capture(self, action):
        result = self.step(action)
        rgb = result[0]["pov"]
        if rgb.shape != (256,256,3):
            raise ValueError(rgb.shape)
        self.writer.write(self.cv.cvtColor(rgb,self.cv.COLOR_RGB2BGR))
        self.count += 1
        return result

    def close(self):
        self.base.env.step = self.step
        self.writer.release()


def collect(args):
    dev = args.dev
    stage = "dev" if dev else "attempts"
    if not args.mock:
        from survive_day.survive_specs import require_java8
        require_java8()
    root = Path("runs/b_mock" if args.mock else "runs/b")
    run = uuid.uuid4().hex
    out = root/stage/run
    seeds = range(args.seed, args.seed + args.episodes)
    if not all((2000 <= x <= 2009 if dev else 1000 <= x <= 1999) for x in seeds):
        raise ValueError("Check seed range and --dev")
    policy = SkillPolicy(args.weights)
    if policy.mock and not args.mock:
        raise ValueError("Mock weights are excluded from real collection")
    budget = Budget(root/"budget.sqlite", stage)
    size = 256 if args.video else 64
    recorder = None
    env = TaskEnv(make_base_factory("mock" if args.mock else "minerl", privileged=False,
                                    resolution=(size,size)), record=args.replay)
    out.mkdir(parents=True)
    print(out)
    remaining = args.steps
    try:
        with (out/"attempts.jsonl").open("x", encoding="utf8") as f:
            for ep, seed in enumerate(seeds):
                if remaining <= 0 or not budget.reserve(episode=True):
                    break
                if args.video:
                    env._ensure_base(seed)
                    recorder = TickRecorder(env.base,out/f"ticks_{seed}.avi")
                guard = ShelterGuard()
                rng = random.Random(seed)
                obs = env.reset("survive_day", seed)
                previous, result, shaft, i = None, "spawn", Shaft(), 0
                while remaining > 0 and not danger(env.state):
                    goal, prob, preferred, mask = select(env.state, env.mem, previous,
                                                        result, rng, 0 if dev else .2, guard.forced)
                    x, _ = planner_input(env.state, mask, previous, result)
                    row = dict(run_id=run, worker_id=os.getpid(), episode_id=ep,
                               decision_id=i, seed=seed, split="dev" if dev else split_for(seed),
                               controller_version=policy.version,
                               source="mock" if args.mock else "student",
                               start_tick=env.mem.ticks, goal=goal, H=HORIZON[goal],
                               features=x.tolist(), feasible=mask, expert_goal=preferred,
                               previous_goal=previous, previous_result=result,
                               selection_probability=prob)
                    pending = out/"pending.json"
                    pending.write_text(json.dumps(dict(row, valid=False, end_reason="incomplete")))
                    try:
                        obs, stop = attempt(env, obs, policy, shaft, budget, row, remaining, guard)
                        guard.finish(goal,row["end_reason"])
                    except BaseException:
                        row.update(valid=False, end_reason="crash", success=None, risk=None,
                                   end_tick=env.mem.ticks)
                        raise
                    finally:
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                        pending.unlink()
                    remaining -= row["decisions"]
                    if stop:
                        break
                    previous, result = goal, row["end_reason"]
                    i += 1
                if recorder:
                    recorder.close()
                    assert recorder.count == env.mem.ticks
                    recorder = None
                if args.replay:
                    from mc_rl.render import save_replay, render_replay
                    tag = ("mock" if args.mock else "student") + "_" + str(seed)
                    replay = dict(frames=env.frames, trace=env.trace, seed=seed,
                                  episode=env.episode_summary(env.state["alive"] < .5))
                    path = save_replay(str(out), tag, replay)
                    render_replay(path, str(out/(tag + ".html")))
    finally:
        if recorder:
            recorder.close()
        env.close()
        print("stage, steps, episodes, ticks, choices", budget.totals())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="runs/b/revised/skills.pt")
    p.add_argument("--mock", action="store_true")
    p.add_argument("--video", action="store_true", help="Save 256px MineRL frames at 20 fps")
    p.add_argument("--replay", action="store_true")
    p.add_argument("--dev", action="store_true")
    p.add_argument("--seed", type=int, default=1100)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--steps", type=int, default=60000)
    torch.set_num_threads(1)
    collect(p.parse_args())

