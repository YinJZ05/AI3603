"""Bound movement failures using standard state and executed macro history."""
import math
import numpy as np
from collections import deque


def tree_target(pov):
    """Find a vertical strip of bark with foliage directly above it."""
    if pov is None:
        return None
    r,g,b = pov.astype(float).transpose(2,0,1)
    bark = (r>18) & (g>.47*r) & (g<.82*r) & (b<.68*g)
    leaves = (g>1.07*r) & (g>1.09*b) & (g>7)
    # Broad dirt banks and isolated grass edges often match individual bark pixels.
    if bark.mean()>.22 or leaves[:26].mean()<.10:
        return None
    columns = bark[18:49].sum(axis=0)>=11
    edges = np.flatnonzero(np.diff(np.r_[False,columns,False])).reshape(-1,2)
    choices = []
    for left,right in edges:
        width = right-left
        if not 3<=width<=23:
            continue
        canopy = leaves[:26,max(0,left-6):right+6].mean()
        if canopy>.18 and bark[18:49,left:right].mean()>.48:
            choices.append((width*canopy, (left+right)/2, width))
    return max(choices) if choices else None


def trunk_action(pov, pitch):
    """Suggest a small correction for a vertical bark-like region in standard RGB."""
    tree = tree_target(pov)
    if tree and abs(pitch)<=25:
        _,center,width = tree
        if abs(center-32)>max(5,width/2):
            return "turn_left" if center<32 else "turn_right"
        if width<8:
            return "forward"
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
        self.watch = ThreatWatch()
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
        turn = self.watch.choose(pov) if goal=="wood" and not self.plan else None
        if hit:
            # Never keep backing into damage from behind.
            if self.last == "back":
                self.plan = deque(["forward_jump", "turn_left_big", "forward_jump"])
            else:
                self.plan = deque(["back", "back", "turn_right_big", "turn_right_big", "forward_jump"])
            self.reason = "damage"
        elif turn:
            self.plan = deque(["back",turn,turn,"forward_jump"])
            self.reason = "threat"
        elif not self.plan and goal == "wood" and self.ahead(pov):
            self.plan = deque(["back", "turn_left_big", "forward_jump"])
            self.reason = "visual"
        if self.plan:
            self.reason = self.reason or "retreat"
            self.last = self.plan.popleft()
            return self.last
        self.last = None
        return None


class SpatialMemory:
    """Episode-local occupancy grid; forget stale micro-movements after a log gain."""
    def __init__(self):
        self.visits = {}
        self.recent = deque(maxlen=36)
        self.destination = None
        self.old = None
        self.last_move = None
        self.blocked = 0
        self.cooldown = 0
        self.remaining = 0
        self.last_logs = None
        self.jumps = 0

    @staticmethod
    def cell(x, z):
        return math.floor(x/4), math.floor(z/4)

    def heading(self, x, z, yaw):
        def cost(angle):
            r = math.radians(angle)
            return sum(self.visits.get(self.cell(x-d*math.sin(r), z+d*math.cos(r)), 0)
                       for d in (4, 8, 12, 16, 20))
        # 60 degree increments are exactly representable by the trained macro set.
        return min([yaw+delta for delta in (0,60,-60,120,-120,180)], key=cost)

    def choose(self, s, goal, pov, interrupted=False):
        if interrupted or goal != "wood" or s["air"] < 270:
            self.destination = self.old = None
            self.recent.clear()
            return None
        x, z = s["x"], s["z"]
        key = self.cell(x, z)
        self.visits[key] = self.visits.get(key, 0)+1
        if s["log"] != self.last_logs:
            self.last_logs = s["log"]
            self.destination = self.old = None
            self.recent.clear()
            self.cooldown = 0
        self.recent.append((x,z,s["ticks"]))
        self.cooldown = max(0,self.cooldown-1)
        hint = trunk_action(pov, s["pitch"]) if pov is not None else None
        if self.destination is None:
            if self.cooldown or len(self.recent)<24 or hint=="chop":
                return None
            # Require both local confinement and repeated visits; turns count as time.
            near = sum(math.hypot(x-a,z-b) < 7 for a,b,_ in self.recent)
            if near < 22 or s["ticks"]-self.recent[0][2]<200:
                return None
            yaw = self.heading(x,z,s["yaw"])
            self.destination = (x,z,yaw)
            self.remaining = 22
            self.blocked = self.jumps = 0
        a,b,yaw = self.destination
        if self.remaining<=0 or math.hypot(x-a,z-b)>=16 or hint=="chop":
            self.destination = self.old = None
            self.recent.clear()
            self.cooldown = 10
            return None
        self.remaining -= 1
        if self.old is not None and self.last_move in ("forward","forward_jump"):
            moved = math.hypot(x-self.old[0],z-self.old[1])
            self.blocked = self.blocked+1 if moved<.3 else 0
        self.old = (x,z)
        delta = (yaw-s["yaw"]+180)%360-180
        if abs(delta)>30:
            action = "turn_right_big" if delta>0 else "turn_left_big"
        elif abs(s["pitch"])>20:
            action = "look_level"
        elif self.blocked>=3:
            self.destination = (a,b,yaw+120)
            self.blocked = 0
            action = "back"
        elif self.blocked==2:
            self.blocked = 3
            action = "chop"
        elif self.jumps>=4:
            action = "forward"
        else:
            action = "forward_jump"
        self.jumps = self.jumps+1 if action=="forward_jump" else 0
        self.last_move = action
        return action

class ShaftProgress:
    """Bound site search and reposition after repeated digs at the same elevation."""
    def __init__(self):
        self.anchor = None
        self.search = self.attempts = 0
        self.low = None
        self.turns = 0

        self.probe = None
        self.move = deque()
        self.rejected = []
        self.shifts = 0
        self.reason = None

    @staticmethod
    def soft_ground(pov):
        # RGB is only evidence. Gray stone and granite are deliberately uncertain.
        if pov is None:
            return False
        r,g,b = pov[26:38,26:38].astype(float).transpose(2,0,1)
        soil = (r>1.23*g) & (g>1.22*b) & (r>40)
        turf = (g>1.08*r) & (g>1.35*b)
        snow = (r>165) & (b>165) & (g>165)
        return (soil | turf | snow).mean()>.65

    def relocate(self, x, z):
        self.rejected.append((x,z))
        self.rejected = self.rejected[-8:]
        self.search = 0
        self.reason = "relocate"
        self.move.extend(["turn_right_big"]*(1+len(self.rejected)%3)
                         +["forward_jump","forward","forward_jump"])
        return "look_level"

    def choose(self, s, action, pov=None):
        self.reason = None
        if s["air"] < 270:
            self.move.clear()
            self.probe = None
            return action
        x, y, z = s["x"], s["y"], s["z"]
        if self.anchor is None:
            if self.move:
                self.reason = "relocate"
                return self.move.popleft()
            self.search += 1
            if self.search<=2:
                return "sneak"
            if any(math.hypot(x-a,z-b)<1.5 for a,b in self.rejected):
                return self.relocate(x,z)
            if s["wooden_pickaxe"]:
                if s["hand"]!="wooden_pickaxe":
                    return "equip_pickaxe"
            elif self.probe is not None:
                a,h,b = self.probe
                self.probe = None
                if h-y<.6 or math.hypot(x-a,z-b)>.7:
                    return self.relocate(x,z)
            else:
                self.reason = "probe"
                if s["pitch"]<78:
                    return "look_down"
                if not self.soft_ground(pov):
                    self.probe = (x,y,z)
                    return "chop"
            self.anchor = (x,y,z)
            self.low = y
            self.attempts = 1
            return "dig_down"
        ax, ay, az = self.anchor
        dist = math.hypot(x-ax,z-az)
        if dist <= 1.5 and y <= self.low-.6:
            self.low = y
            self.shifts = self.attempts = 0
        if ay-self.low >= 2 and dist <= 1.5 and y <= ay-1 and (s["dirt"] or s["cobblestone"]):
            return "seal_above"
        if self.move:
            return self.move.popleft()
        if self.shifts >= 4 and self.attempts >= 3 and dist<=1.5:
            # No valid new anchor after the first dig. Stop futile digging.
            self.reason = "blocked_shaft"
            return "sneak"
        if self.attempts >= 3 or dist > 1.5:
            toward = math.degrees(math.atan2(x-ax,az-z))
            delta = (toward-s["yaw"]+180)%360-180
            if dist > .65 and abs(delta)>30 and self.turns<3:
                self.turns += 1
                return "turn_right_big" if delta>0 else "turn_left_big"
            if dist <= 1.5:
                self.shifts += 1
                if dist<=.65:
                    self.attempts = 0
                    self.move.append("forward")
                    return "turn_right_big"
            self.attempts = self.turns = 0
            return "forward_jump" if dist>.65 else "forward"
        self.attempts += 1
        if self.attempts == 2 and s["wooden_pickaxe"] and s["hand"] != "wooden_pickaxe":
            return "equip_pickaxe"
        return "dig_down"


class Terrain:
    """Remember high ground, break failed approaches and prospect before digging."""
    def __init__(self):
        self.path = deque(maxlen=32)
        self.plan = deque()
        self.until = 0
        self.logs = None
        self.reason = None
        self.search = 0
        self.views = []
        self.next_scan = 0
        self.scanning = False
        self.soil = None
        self.saw_sand = False
        self.probes = 0

    @staticmethod
    def grass(pov):
        if pov is None:
            return 0
        r,g,b = pov[34:60,18:46].astype(float).transpose(2,0,1)
        return ((g > r*1.02) & (g > b*1.35) & (g > 38)).mean()

    @staticmethod
    def surface(pov):
        if pov is None:
            return False,False
        r,g,b = pov[45:63,19:45].astype(float).transpose(2,0,1)
        sand = (r>=g) & (g>.85*r) & (b<.83*g) & (b>.47*g) & (r>100)
        snow = (b>165) & (g>165) & (r>155) & (abs(r-b)<36)
        return sand.mean()>.4, snow.mean()>.55

    @staticmethod
    def vegetation(pov):
        if pov is None:
            return 0,0
        # Suppress saturated green cactus pixels. Prefer foliage above the horizon.
        r,g,b = pov[:42].astype(float).transpose(2,0,1)
        green = (g>r*1.10) & (g>1.07*b) & (g>7) & (g<1.9*r)
        canopy = green[:32].sum(axis=0)
        weights = canopy*4 + green[32:].sum(axis=0)
        if weights.sum()<24:
            return 0,0
        center = np.average(np.arange(64),weights=weights)
        return weights.sum(), (center-31.5)*1.2

    def scan(self,s,pov):
        if abs(s["pitch"])>12:
            return "look_level"
        tree = tree_target(pov)
        if tree:
            self.views.clear()
            self.scanning = False
            self.plan.clear()
            return trunk_action(pov,s["pitch"]) or "forward"
        score,offset = self.vegetation(pov)
        self.views.append((score,s["yaw"]+offset))
        if len(self.views)<6 and not (len(self.views)>=2 and score>=900):
            return "turn_right_big"
        score,yaw = max(self.views,key=lambda item:item[0])
        self.views.clear()
        self.scanning = False
        if not score:
            yaw = s["yaw"]+120
        turns = round(((yaw-s["yaw"]+180)%360-180)/15)
        side = "right" if turns>=0 else "left"
        big,small = divmod(abs(turns),4)
        self.plan.extend(["turn_"+side+"_big"]*big+["turn_"+side]*small)
        self.plan.extend(["forward_jump","forward"]*(6 if score else 9))
        return self.plan.popleft()

    def choose(self,s,goal,tries,pov,anchored,emergency):
        if emergency or s["air"] < 270 or goal not in ("wood","shelter") or anchored:
            self.plan.clear()
            self.views.clear()
            self.scanning = False
            self.path.clear()
            return None
        x,y,z = s["x"],s["y"],s["z"]
        tick = s["ticks"]
        if goal=="wood" and s["log"] != self.logs:
            self.logs = s["log"]
            self.plan.clear()
            self.views.clear()
            self.scanning = False
            self.path.clear()
        if goal=="shelter" and (s["dirt"] or s["cobblestone"] or s["wooden_pickaxe"]):
            self.plan.clear()
            return None
        self.path.append((y,x,z))
        high,a,b = max(self.path)
        sand,snow = self.surface(pov)
        self.saw_sand |= bool(sand)
        if self.grass(pov)>.3 and abs(s["pitch"])<=15 and not sand:
            self.soil = (x,z)
        if high-y >= 5 and tick>=self.until:
            yaw = math.degrees(math.atan2(x-a,b-z))
            turns = round(((yaw-s["yaw"]+180)%360-180)/60)
            self.reason = "climb"
            self.scanning = False
            self.views.clear()
            self.plan = deque(["look_level"]+["turn_right_big" if turns>0 else "turn_left_big"]*abs(turns)
                              +["forward_jump"]*2+["chop","look_up","chop","look_level","forward_jump"]*2)
            self.until = tick+280
            self.path.clear()
        if goal=="wood":
            if tries==0 and tick>0 and len(self.path)>1 and not (self.plan and self.reason=="climb"):
                self.plan.clear()
                self.views.clear()
                self.scanning = True
                self.reason = "retarget"
            # Carry emergency material across the next stretch of desert.
            if (self.saw_sand and self.probes<2 and self.soil==(x,z)
                    and not s.get("dirt") and not s.get("cobblestone")
                    and not self.scanning and not self.plan and not self.logs
                    and trunk_action(pov,s["pitch"])!="chop"):
                self.reason = "prospect"
                self.probes += 1
                self.plan.extend(["look_down"]*4+["chop","forward","look_level"])
            if sand and tick>=self.next_scan and not self.plan and not self.scanning:
                self.scanning = True
                self.reason = "grassland"
            if self.scanning:
                self.next_scan = tick+360
                return self.scan(s,pov)
            if self.plan and self.reason in ("retarget","grassland") and tree_target(pov):
                self.plan.clear()
                return trunk_action(pov,s["pitch"]) or "forward"
            if self.plan and self.reason in ("retarget","grassland") and pov is not None and trunk_action(pov,s["pitch"])=="chop":
                self.plan.clear()
        elif self.reason!="climb" and not self.search:
            self.plan.clear()
            self.views.clear()
            self.scanning = False
        if self.plan:
            return self.plan.popleft()
        self.reason = None
        if goal=="shelter" and self.search<180:
            self.search += 1
            self.reason = "prospect"
            if abs(s["pitch"])>15:
                return "look_level"
            if self.grass(pov)>.16 or snow:
                self.plan.extend(["look_down"]*3+["chop","forward","look_level"])
                return "look_down"
            if self.soil and self.search<=120:
                ax,az = self.soil
                if math.hypot(ax-x,az-z)<2:
                    self.soil = None
                else:
                    delta = (math.degrees(math.atan2(x-ax,az-z))-s["yaw"]+180)%360-180
                    if abs(delta)>30:
                        return "turn_right_big" if delta>0 else "turn_left_big"
                    if self.search%9==0:
                        return "chop"
                    return "forward_jump"
            if self.scanning or self.search%18==1:
                self.scanning = True
                return self.scan(s,pov)
            return "forward_jump"
        return None


class ThreatWatch:
    """Track approximate zombie/creeper silhouettes in consecutive public RGB frames."""
    def __init__(self):
        self.previous = None
        self.cooldown = 0

    def choose(self, pov):
        if self.cooldown:
            self.cooldown -= 1
            self.previous = None
            return None
        if pov is None:
            self.previous = None
            return None
        r,g,b = pov.astype(float).transpose(2,0,1)
        green = (g>1.3*r)&(g>1.35*b)&(g>45)
        cyan = (g>1.55*r)&(b>1.55*r)&(abs(g-b)<45)&(g>55)
        blue = (b>1.35*g)&(b>1.35*r)&(b>40)
        black = (r+g+b)<95
        # A small creeper can appear for only one macro before detonation.
        # Require a dark face, narrow green torso and split feet against a clear flank.
        candidates = black & (r+g+b<30) & np.roll(green,1,axis=0)
        for y,x in zip(*np.where(candidates[9:49,7:57])):
            y,x = int(y)+9,int(x)+7
            if (black[y-1:y+2,x-1:x+2].sum()>=2
                    and green[y-1:y+3,x-1:x+3].sum()>=8
                    and green[y+3:y+7,x-1:x+3].sum()>=10
                    and green[y+7:y+10,x-2:x+4].sum()>=6
                    and green[y+2:y+8,x-5:x-1].sum()<3
                    and green[y+2:y+8,x+3:x+7].sum()<3):
                self.cooldown = 10
                return "turn_left_big" if x>=32 else "turn_right_big"
        old = self.previous
        self.previous = None
        for size in (12,8,5):
            for y in range(6,58-3*size,size//2):
                for x in range(6,58-size,size//2):
                    cx = x+size//2
                    if not green[y+size//2,cx] and not green[y,cx]:
                        continue
                    head = np.s_[y:y+size,x:x+size]
                    if green[head].mean()<.38:
                        continue
                    body = np.s_[y+size:y+2*size,x:x+size]
                    legs = np.s_[y+2*size:y+3*size,x:x+size]
                    zombie = cyan[body].mean()>.36 and blue[legs].mean()>.22
                    creeper = (green[body].mean()>.55 and green[legs].mean()>.25
                               and .10<black[head].mean()<.48
                               and green[y:y+2*size,x-3:x].mean()<.28
                               and green[y:y+2*size,x+size:x+size+3].mean()<.28)
                    if not zombie and not creeper:
                        continue
                    self.previous = (cx,size)
                    if size>=12 or (old and abs(cx-old[0])<12 and size>=old[1]):
                        self.cooldown = 10
                        return "turn_left_big" if cx>=32 else "turn_right_big"
                    return None
        return None


class WoodFocus:
    """Carry a bounded search for adjacent logs across one-log skill boundaries."""
    def __init__(self):
        self.logs = None
        self.scan = deque()
        self.remaining = 0
        self.streak = 0
        self.reason = None

    def choose(self, s, prediction):
        if self.logs is not None and s["log"]>self.logs:
            self.scan = deque(["look_level","look_up","look_up","look_up",
                               "look_level","look_down","look_down","look_level"])
            self.remaining = 12
            self.streak = 0
        self.logs = s["log"]
        if self.remaining and self.scan:
            self.remaining -= 1
            self.reason = "same_tree"
            if prediction=="chop" and self.streak<2:
                self.streak += 1
                return "chop"
            self.streak = 0
            return self.scan.popleft()
        self.reason = "tree_net"
        if not prediction or self.streak>=3:
            self.streak = 0
            return None
        self.streak += 1
        return prediction
