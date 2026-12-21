"""Bound movement failures using standard state and executed macro history."""
import math
import numpy as np
from collections import deque


def trunk_action(pov, pitch):
    """Suggest a small correction for a vertical bark-like region in standard RGB."""
    r, g, b = pov.astype(np.float32).transpose(2, 0, 1)
    bark = (r > 10) & (g > .46*r) & (g < .79*r) & (b < .46*r) & (b < .63*g)
    if bark[29:35, 29:35].mean() >= .53 and bark[31:33, 31:33].any():
        return "chop"
    # A felled middle block can leave another log above the crosshair.
    if pitch > -55 and bark[12:26, 29:35].mean() > .56:
        return "look_up"
    if pitch < 45 and bark[37:51, 29:35].mean() > .56:
        return "look_down"
    if abs(pitch) > 30:
        return "look_level"
    col = bark[14:44].sum(axis=0) >= 9
    edges = np.flatnonzero(np.diff(np.r_[False, col, False])).reshape(-1, 2)
    candidates = [(a, b) for a, b in edges if b-a >= 3]
    if not candidates:
        return None
    left, right = min(candidates, key=lambda ab: abs(sum(ab)/2-32) - .35*(ab[1]-ab[0]))
    if right < 30 or (left+right < 52 and right < 33):
        return "turn_left"
    if left > 34 or (left+right > 76 and left > 31):
        return "turn_right"
    return "forward"


class Recovery:
    def __init__(self):
        self.queue = deque()
        self.prev = None
        self.last = None
        self.turns = self.blocked = self.chops = self.jumps = 0
        self.escapes = 0
        self.age = 0
        self.corrections = 0

    def choose(self, s, goal, proposed, pov=None):
        self.age += 1
        if (goal == "wood" and pov is not None and s["air"] >= 270
                and (self.age >= 9 or s["log"] > 0) and not self.queue):
            # Give the network control again if a visual candidate is unproductive.
            if self.corrections >= 9:
                self.corrections = 0
                self.queue.extend(["back", "turn_right_big", "forward_jump"])
            else:
                hint = trunk_action(pov, s["pitch"])
                if hint is not None:
                    proposed = hint
                    self.corrections += 1
                else:
                    self.corrections = 0
        if self.prev is not None:
            moved = math.hypot(s["x"]-self.prev["x"], s["z"]-self.prev["z"])
            if moved >= .25 or s["log"] > self.prev["log"]:
                self.blocked = self.turns = self.chops = 0
            elif self.last in ("forward", "forward_jump"):
                self.blocked += 1
            if self.last == "chop" and s["log"] > self.prev["log"]:
                self.queue.clear()
        if s["air"] < 270:
            self.queue.clear()
            action = "forward_jump"
        elif self.queue:
            action = self.queue.popleft()
        elif goal == "shelter" and self.turns >= 4:
            action = "dig_down"
        elif self.blocked >= 3:
            self.blocked = 0
            self.escapes += 1
            if self.escapes % 2:
                action = "look_level"
                self.queue.extend(["chop", "chop", "forward"])
            else:
                action = "back"
                self.queue.extend(["turn_right_big", "turn_right_big", "forward_jump"])
        elif self.turns >= 4:
            self.turns = 0
            action = "forward_jump"
            self.queue.append("forward")
        elif goal == "wood" and self.chops >= 2 and proposed == "chop":
            self.chops = 0
            action = "forward"
        elif proposed == "forward_jump" and self.jumps >= 5:
            action = "forward"
        else:
            action = proposed
        self.turns = self.turns + 1 if action.startswith("turn_") else 0
        self.chops = self.chops + 1 if action == "chop" else 0
        self.jumps = self.jumps + 1 if action == "forward_jump" else 0
        self.prev = s.copy()
        self.last = action
        return action

class Safety:
    """Interrupt on fresh damage or a nearby saturated green hazard."""
    def __init__(self):
        self.life = None
        self.plan = deque()
        self.reason = None
        self.last = None

    @staticmethod
    def ahead(pov):
        if pov is None:
            return False
        r, g, b = pov[26:62, 15:49].astype(np.float32).transpose(2, 0, 1)
        green = (g > 45) & (g > 1.65*r) & (g > 1.7*b)
        return bool(green.sum() >= 75 and green.sum(axis=0).max() >= 7)

    def choose(self, s, pov, goal):
        hit = self.life is not None and s["life"] < self.life
        self.life = s["life"]
        self.reason = None
        if s["air"] < 270:
            self.plan.clear()
            return None
        if hit:
            # Never keep backing into damage from behind.
            if self.last == "back":
                self.plan = deque(["forward_jump", "turn_left_big", "forward_jump"])
            else:
                self.plan = deque(["back", "back", "turn_right_big", "turn_right_big", "forward_jump"])
            self.reason = "damage"
        elif not self.plan and goal == "wood" and self.ahead(pov):
            self.plan = deque(["back", "turn_left_big", "forward_jump"])
            self.reason = "visual"
        if self.plan:
            self.reason = self.reason or "retreat"
            self.last = self.plan.popleft()
            return self.last
        self.last = None
        return None
