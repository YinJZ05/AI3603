"""Stage B. Public observations only. One call returns one macro name."""
import hashlib
import math
from pathlib import Path
import torch
from mc_rl.hierarchy import GOALS, HORIZON, recipe_action, SEAL_DEADLINE
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.stage_a import action_input



class SkillPolicy:
    def __init__(self, path, device="cpu"):
        self.device = device
        self.model, cfg = load_checkpoint(path, device)
        if (cfg.get("macros") != list(MACROS) or cfg.get("horizons") != HORIZON
                or cfg.get("repeat") != 8 or self.model.pov_size != 64):
            raise ValueError("Incompatible stage B checkpoint")
        self.mock = cfg.get("mock", False)
        self.model.eval().requires_grad_(False)
        digest = hashlib.sha256(Path(path).read_bytes())
        for name in ("skill_policy", "hierarchy", "macros", "features", "stage_a", "models"):
            digest.update(Path(__file__).with_name(name + ".py").read_bytes().replace(b"\r\n", b"\n"))
        self.version = digest.hexdigest()

    @torch.no_grad()
    def choose(self, observation, state, goal, tries=0):
        if goal not in GOALS:
            raise ValueError(goal)
        if goal in ("table", "pickaxe"):
            name = recipe_action(goal, state, tries)
            return name if action_mask(state)[MACRO_INDEX[name]] else None
        x = action_input(observation, state, goal)
        logits, _ = self.model(to_tensors({k: v[None] for k, v in x.items()}, self.device))
        return MACROS[int(logits.argmax(-1).item())]


class Shaft:
    """Keep across attempts. Call update after each executed macro."""
    def __init__(self):
        self.anchor = None
        self.depth = 0.
        self.timely = False

    def update(self, prev, macro, state):
        if macro == "dig_down" and self.anchor is None:
            self.anchor = tuple(prev[k] for k in ("x", "y", "z"))
        if self.anchor is None:
            return False
        x, y, z = self.anchor
        if math.hypot(state["x"] - x, state["z"] - z) > 1.5:
            return False
        self.depth = max(self.depth, y - state["y"])
        ok = (self.depth >= 2 and y - state["y"] >= 1
              and state["sealed"] >= 1 and state["sky"] < .5)
        self.timely |= bool(ok and state["ticks"] <= SEAL_DEADLINE)
        return bool(ok)


def achieved(goal, start, state, sealed, table_placed=False):
    if goal == "table":
        # EpisodeMemory sets table position only after confirmed consumption.
        return bool(table_placed)
    if goal == "shelter":
        return sealed
    key = {"wood": "log", "pickaxe": "wooden_pickaxe"}[goal]
    return state[key] >= start[key] + 1

