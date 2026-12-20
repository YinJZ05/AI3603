"""Second-generation training expert. Privileged grid stays inside the teacher."""
import math
import numpy as np

from mc_rl.expert import Expert, wrap
from mc_rl.privileged import GRID_SHAPE, GRID_CELLS
from mc_rl.tasks import sealed


class ExpertV2(Expert):
    def reset(self, task):
        super().reset(task)
        self.swimming = False
        self.dry_steps = self.swim_steps = self.reroute = 0
        self.shore_yaw = None
        self.ground_search = self.dig_tries = 0
        self.best_depth = 0
        self.blocked = False
        self.last_wood = None
        self.last_gain_tick = 0
        self.turn_out = 0
        self.reason_detail = None

    def act(self, state, priv, mem, tracker):
        grid = (priv or {}).get("grid")
        self.grid = (np.asarray(grid).reshape(GRID_SHAPE[1], GRID_SHAPE[2], GRID_SHAPE[0])
                     if grid is not None and len(grid) == GRID_CELLS else None)
        wet = state["air"] < 290 or (self.grid is not None and
                                     7 in self.grid[3:5, 10, 10])
        self.reason_detail = None
        if wet:
            self.swimming = True
            self.dry_steps = 0
        elif self.swimming:
            firm = self.grid is None or self.grid[2, 10, 10] not in (1, 7, 8)
            self.dry_steps = self.dry_steps + 1 if firm and state["air"] >= 299 else 0
            if self.dry_steps >= 2:
                self.swimming = False
                self.shore_yaw = None
                self.swim_steps = 0
        if self.swimming:
            self.mem, self.decision = mem, None
            if self.goal:
                self._finish_goal("interrupted")
            if self.override != "escape" and self.task.name in ("survive_day", "nightfall"):
                self.decision = dict(expert_goal=None, feasible=(False,) * 4, rule="escape",
                                     previous_goal=self.previous, previous_result=self.reason,
                                     resumed_from=self.override, use_for_planner=False)
            self.override = "escape"
            return self._swim(state)
        return super().act(state, priv, mem, tracker)

    def in_danger(self, state):
        # Dry land far below spawn is not itself an emergency.
        return self.swimming or state["air"] < 290

    def _swim(self, s):
        self.reason_detail = "swim"
        if self.dry_steps:
            return "sneak"
        self.swim_steps += 1
        if self.shore_yaw is None:
            self.shore_yaw = s["yaw"]
        if self.swim_steps % 12 == 1 and s["stuck"] >= 6:
            self.shore_yaw = wrap(s["yaw"] + 105)
            self.reroute = 6
        if self.grid is not None and not self.reroute and self.swim_steps % 4 == 1:
            # Search for a walkable shore with two free blocks above. Without
            # land in sight keep swimming in one direction, even after surfacing.
            options = []
            for level in (2, 3, 4, 5, 6):
                floor, feet, head = self.grid[level:level+3]
                valid = np.isin(floor, [2, 3, 4, 5, 9]) & (feet == 1) & (head == 1)
                zz, xx = np.nonzero(valid)
                if not len(xx):
                    continue
                dx = xx - 10 + .5 - s["x"] % 1
                dz = zz - 10 + .5 - s["z"] % 1
                yaw = np.degrees(np.arctan2(-dx, dz))
                cost = np.hypot(dx, dz) + abs((yaw - self.shore_yaw + 180) % 360 - 180) / 75
                cost += abs(level - 3) * .6
                i = cost.argmin()
                options.append((cost[i], yaw[i]))
            if options:
                self.shore_yaw = min(options)[1]
        self.reroute = max(0, self.reroute - 1)
        if self.swim_steps % 2 and s["air"] > 100 and abs(wrap(self.shore_yaw - s["yaw"])) > 18:
            return self._turn_towards(s, self.shore_yaw)
        if abs(s["pitch"]) > 35 and s["air"] > 100:
            return "look_level"
        return "forward_jump"

    def chop_toward(self, state, priv, kinds=("log",)):
        if kinds != ("log",):
            return super().chop_toward(state, priv, kinds)
        if self.last_wood != state["log"]:
            self.last_wood, self.last_gain_tick = state["log"], self.mem.ticks
            self.turn_out = 0
        ray = (priv or {}).get("ray") or {}
        if not self.turn_out and ray.get("type") != "log" and (
                state["stuck"] >= 12 or self.mem.ticks - self.last_gain_tick >= 480):
            if self.target is not None:
                self.blacklist.add(self.target)
            self.target = None
            self.turn_out = 6
            self.last_gain_tick = self.mem.ticks
        if self.turn_out:
            self.turn_out -= 1
            self.reason_detail = "wood_recovery"
            if self.turn_out >= 4 or self._hazard_ahead(state, priv):
                return "turn_right_big"
            return "forward_jump"
        return super().chop_toward(state, priv, kinds)

    def _site(self, s):
        if self.grid is None:
            return (0, 0)
        soil = (4, 5, 6) if s["wooden_pickaxe"] else (4,)
        g = self.grid
        candidates = []
        for y in (3, 4):
            clear = (g[y] == 1) & (g[y+1] == 1)
            diggable = np.isin(g[y-3:y], soil).all(axis=0)
            danger = np.isin(g[y-3:y+1], (7, 8)).any(axis=0)
            for axis in (0, 1):
                diggable &= ~np.roll(danger, 1, axis) & ~np.roll(danger, -1, axis)
            if y == 3 and clear[10, 10] and diggable[10, 10]:
                return (0, 0)
            z, x = np.nonzero(clear & diggable)
            if not len(x):
                continue
            dx = x - 10 + .5 - s["x"] % 1
            dz = z - 10 + .5 - s["z"] % 1
            yaw = np.degrees(np.arctan2(-dx, dz))
            cost = np.hypot(dx, dz) + (y - 3) + abs((yaw - s["yaw"] + 180) % 360 - 180)/140
            i = cost.argmin()
            candidates.append((cost[i], dx[i], dz[i]))
        return min(candidates)[1:] if candidates else None

    def shelter(self, state, tracker, priv=None):
        if sealed(tracker):
            self.reason_detail = "sealed_wait"
            return "sneak"
        if self.blocked:
            self.reason_detail = "failed_wait"
            return "sneak"
        if state["wooden_pickaxe"] and state["hand"] != "wooden_pickaxe":
            return "equip_pickaxe"
        if tracker.dig_anchor is None:
            site = self._site(state)
            if site != (0, 0):
                self.reason_detail = "site_search"
                self.ground_search += 1
                if site is None or state["stuck"] >= 8 or self.ground_search % 16 == 0:
                    return self.wander(state, priv)
                dx, dz = site
                turn = self._turn_towards(state, math.degrees(math.atan2(-dx, dz)))
                if turn:
                    return turn
                if self._hazard_ahead(state, priv):
                    return "turn_right_big"
                return "forward_jump" if state["stuck"] >= 3 else "forward"
            self.reason_detail = "start_shaft"
            return "dig_down"
        self.shaft_anchor = tracker.dig_anchor
        depth = self.shaft_depth(state)
        if depth is None:
            dx = tracker.dig_anchor[0] - state["x"]
            dz = tracker.dig_anchor[2] - state["z"]
            return self._turn_towards(state, math.degrees(math.atan2(-dx, dz))) or "forward"
        if depth > self.best_depth + .25:
            self.dig_tries = 0
            self.best_depth = depth
        if depth < 2.9 or state["dirt"] + state["cobblestone"] < 1:
            if self.dig_tries >= 5 or depth >= 6:
                self.blocked = True
                self.reason_detail = "dig_blocked"
                return "sneak"
            self.dig_tries += 1
            return "dig_down"
        self.committed = True
        if self.seal_tries >= 8:
            self.blocked = True
            self.reason_detail = "seal_blocked"
            return "sneak"
        self.seal_tries += 1
        if self.seal_tries == 5:
            self.reason_detail = "change_angle"
            return "turn_right"
        return "seal_above"
