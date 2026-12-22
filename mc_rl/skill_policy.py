"""Stage B. Public observations only. One call returns one macro name."""
import copy
import hashlib
import math
from pathlib import Path
import torch
from mc_rl.hierarchy import GOALS, HORIZON, recipe_action, SEAL_DEADLINE
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.stage_a import action_input
from mc_rl.features import pov_array
from mc_rl.tree_net import TreeNet, ACTIONS
from mc_rl.recovery import WoodFocus
from mc_rl.recovery import Recovery, Safety, SpatialMemory, ShaftProgress, Terrain



class SkillPolicy:
    def __init__(self, path, device="cpu"):
        self.device = device
        self.reset_episode()
        self.model, cfg = load_checkpoint(path, device)
        if (cfg.get("macros") != list(MACROS) or cfg.get("horizons") != HORIZON
                or cfg.get("repeat") != 8 or self.model.pov_size != 64):
            raise ValueError("Incompatible stage B checkpoint")
        self.mock = cfg.get("mock", False)
        self.model.eval().requires_grad_(False)
        self.wood_model = None
        if "wood_weights" in cfg:
            self.wood_model = copy.deepcopy(self.model)
            self.wood_model.load_state_dict(cfg["wood_weights"])
        self.shelter_aux = None
        if "shelter_aux" in cfg:
            self.shelter_aux = copy.deepcopy(self.model)
            self.shelter_aux.load_state_dict(cfg["shelter_aux"])
        digest = hashlib.sha256(Path(path).read_bytes())
        self.tree = None
        if not self.mock:
            weights = Path(__file__).resolve().parents[1]/"runs/b/tree/tree.pt"
            self.tree = TreeNet().to(device)
            self.tree.load_state_dict(torch.load(weights,map_location=device,weights_only=True))
            self.tree.eval().requires_grad_(False)
            digest.update(weights.read_bytes())
        for name in ("tree_net","skill_policy", "recovery", "hierarchy", "macros", "features", "stage_a", "models"):
            digest.update(Path(__file__).with_name(name + ".py").read_bytes().replace(b"\r\n", b"\n"))
        self.version = digest.hexdigest()

    def reset_episode(self):
        self.recovery = Recovery()
        self.safety = Safety()
        self.focus = WoodFocus()
        self.spatial = SpatialMemory()
        self.terrain = Terrain()
        self.shaft_progress = ShaftProgress()
        self.override = None

    @torch.no_grad()
    def logits(self, batch, goal):
        if goal == "wood" and self.wood_model is not None:
            return self.wood_model(batch)[0]
        scores, _ = self.model(batch)
        if goal == "shelter" and self.shelter_aux is not None:
            aux, _ = self.shelter_aux(batch)
            scores = (scores + aux) / 2
        return scores

    @torch.no_grad()
    def choose(self, observation, state, goal, tries=0):
        action = self._decide(observation, state, goal, tries)
        self.safety.last = action
        return action

    def _decide(self, observation, state, goal, tries):
        if goal not in GOALS:
            raise ValueError(goal)
        if state.get("ticks") == 0:
            self.reset_episode()
        if tries == 0:
            self.recovery = Recovery()
        emergency = self.safety.choose(state, observation.get("pov"), goal)
        self.override = self.safety.reason
        if emergency or goal!="wood" or state["air"]<270:
            self.focus = WoodFocus()
        elif self.tree is not None:
            frame = torch.from_numpy(pov_array(observation))[None].to(self.device)
            confidence, idx = self.tree(frame).softmax(1)[0].max(0)
            label = ACTIONS[int(idx)]
            prediction = label if confidence>=.8 and label!="defer" else None
            move = self.focus.choose(state,prediction)
            if move:
                self.override = self.focus.reason
                self.terrain.plan.clear()
                self.terrain.views.clear()
                self.terrain.scanning = False
                self.spatial.destination = None
                self.spatial.recent.clear()
                self.recovery = Recovery()
                return move
        route = self.terrain.choose(state, goal, tries, observation.get("pov"),
                                    self.shaft_progress.anchor is not None, emergency)
        if route:
            self.override = self.terrain.reason
            self.recovery = Recovery()
            self.spatial.recent.clear()
            self.spatial.destination = None
            return route
        escape = self.spatial.choose(state, goal, observation.get("pov"), bool(emergency))
        if escape:
            self.override = "escape"
            self.recovery = Recovery()
            return escape
        if emergency:
            self.recovery = Recovery()
            return emergency
        if goal in ("table", "pickaxe"):
            name = recipe_action(goal, state, tries)
            return name if action_mask(state)[MACRO_INDEX[name]] else None
        x = action_input(observation, state, goal)
        logits = self.logits(to_tensors({k: v[None] for k, v in x.items()}, self.device), goal)
        proposed = MACROS[int(logits.argmax(-1).item())]
        action = self.recovery.choose(state, goal, proposed, x["pov"])
        if goal == "shelter":
            adjusted = self.shaft_progress.choose(state, action, observation.get("pov"))
            if adjusted != action:
                self.override = self.shaft_progress.reason or "shaft"
                self.recovery = Recovery()
            return adjusted
        return action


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

