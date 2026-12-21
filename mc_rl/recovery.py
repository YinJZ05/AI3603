"""Bound movement failures using standard state and executed macro history."""
import math
from collections import deque


class Recovery:
    def __init__(self):
        self.queue = deque()
        self.prev = None
        self.last = None
        self.turns = self.blocked = self.chops = self.jumps = 0
        self.escapes = 0

    def choose(self, s, goal, proposed):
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
