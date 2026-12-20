"""Offline Stage A readers and shared inference encoders. NumPy only."""
import json
from pathlib import Path

import numpy as np

from mc_rl.features import pov_array, vectorize
from mc_rl.hierarchy import GOALS, GOAL_ID
from mc_rl.macros import MACROS, action_mask
from mc_rl.tasks import TASK_INDEX

DATA = Path(__file__).resolve().parents[1] / "runs" / "route4_extended"
RESULTS = ("spawn", "success", "failed", "timeout", "interrupted")


def _file(root, kind, split, suffix):
    if split not in ("train", "val"):
        raise ValueError("split must be train or val")
    return Path(root) / f"{kind}_{split}.{suffix}"


def load_actions(split="train", root=DATA):
    """Return (obs, macro_indices, skill_ids, map_groups). Only obs enters ActorCritic."""
    with np.load(_file(root, "actions", split, "npz"), allow_pickle=False) as z:
        obs = {k: z[k] for k in ("vec", "pov", "mask")}
        return obs, z["labels"], z["goal"], z["groups"]


def action_input(observation, state, goal):
    """Unbatched visual policy input for the skill selected by the planner."""
    if goal not in ("wood", "shelter"):
        raise ValueError("Use recipe_action for table and pickaxe")
    return {"vec": vectorize(state, TASK_INDEX[goal]),
            "pov": pov_array(observation, size=64), "mask": action_mask(state)}


def _planner_input(vec, feasible, previous_goal, previous_result):
    previous = np.zeros(len(GOALS) + 1, np.float32)
    previous[0 if previous_goal is None else 1 + GOAL_ID[previous_goal]] = 1
    result = np.zeros(len(RESULTS), np.float32)
    result[RESULTS.index(previous_result)] = 1
    mask = np.asarray(feasible, dtype=bool)
    return np.concatenate((np.asarray(vec, np.float32), mask, previous, result)), mask


def planner_input(state, feasible, previous_goal=None, previous_result="spawn"):
    """Unbatched features and valid-goal mask. Run only at a decision boundary."""
    return _planner_input(vectorize(state, TASK_INDEX["survive_day"]),
                          feasible, previous_goal, previous_result)


def load_choices(split="train", root=DATA):
    """Return (features, feasible, goal_indices, map_weights) in file order."""
    path = _file(root, "choices", split, "jsonl")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    inputs, masks = zip(*(_planner_input(r["vec"], r["feasible"],
                                         r["previous_goal"], r["previous_result"])
                          for r in rows))
    targets = np.array([GOAL_ID[r["expert_goal"]] for r in rows], np.int64)
    weights = np.array([r["map_weight"] for r in rows], np.float32)
    return np.stack(inputs), np.stack(masks), targets, weights


if __name__ == "__main__":
    for split_name in ("train", "val"):
        obs, actions, skills, groups = load_actions(split_name)
        x, legal, goals, weights = load_choices(split_name)
        print(split_name, "actions", len(actions), "choices", x.shape,
              "macros", len(MACROS), "goals", GOALS)
