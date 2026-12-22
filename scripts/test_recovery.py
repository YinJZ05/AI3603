import unittest
from pathlib import Path
import numpy as np
from mc_rl.recovery import Recovery, Safety, SpatialMemory, ShaftProgress, Terrain, trunk_action, tree_target


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        self.r = Recovery()
        self.s = dict(x=0., z=0., log=0, air=300, pitch=0)

    def sequence(self, proposed, goal="wood", count=15):
        return [self.r.choose(self.s, goal, proposed) for _ in range(count)]

    def test_spin(self):
        actions = self.sequence("turn_right_big")
        self.assertEqual(actions[4:6], ["forward_jump", "forward"])
        self.assertIn("chop", actions)

    def test_jump(self):
        actions = self.sequence("forward_jump")
        self.assertIn("back", actions)
        self.assertEqual(actions[3], "look_level")

    def test_dig(self):
        self.assertEqual(self.sequence("dig_down", "shelter"), ["dig_down"] * 15)
        self.assertEqual(self.sequence("turn_left", "shelter")[4], "dig_down")

    def test_moving(self):
        for i in range(10):
            self.s["x"] = i
            self.assertEqual(self.r.choose(self.s, "wood", "forward"), "forward")

    def test_target(self):
        pov = np.zeros((64, 64, 3), dtype=np.uint8)
        self.assertIsNone(trunk_action(pov, 0))
        pov[12:44, 12:18] = (42, 27, 11)
        self.assertEqual(trunk_action(pov, 0), "turn_left")
        self.assertEqual(trunk_action(pov[:, ::-1], 0), "turn_right")
        pov[15:44, 28:37] = (42, 27, 11)
        self.assertEqual(trunk_action(pov, 0), "chop")

    def test_damage(self):
        guard = Safety()
        self.s["life"] = 20
        self.assertIsNone(guard.choose(self.s, None, "wood"))
        self.s["life"] = 17
        self.assertEqual(guard.choose(self.s, None, "wood"), "back")
        self.s["life"] = 15
        self.assertEqual(guard.choose(self.s, None, "wood"), "forward_jump")

    def test_visible_hazard(self):
        pov = np.zeros((64,64,3), np.uint8)
        pov[30:50,28:36] = (10,100,10)
        self.assertTrue(Safety.ahead(pov))

    def test_archived_cactus_approach(self):
        # Counterfactual check on the old trajectory only, not an online result.
        path = Path("results/stage_b/dev8/student_2009.npz")
        with np.load(path, allow_pickle=False) as z:
            frames = z["frames"]
        guard = Safety()
        self.s["life"] = 20
        self.assertIsNone(guard.choose(self.s, frames[66], "wood"))
        self.assertEqual(guard.choose(self.s, frames[67], "wood"), "back")
        self.assertEqual(guard.reason, "visual")

    def test_avoid_previous_path(self):
        m = SpatialMemory()
        for z in range(0, 25):
            m.visits[m.cell(0, z)] = 4
        self.assertNotEqual(m.heading(0,0,0),0)

    def test_local_loop(self):
        memory = SpatialMemory()
        for i in range(27):
            self.s.update(x=i%4, yaw=0, ticks=i*8)
            action = memory.choose(self.s, "wood", None)
        self.assertIsNotNone(action)
        self.s["log"] = 1
        self.assertIsNone(memory.choose(self.s, "wood", None))
        self.assertIsNone(memory.destination)

    def test_moving_exploration(self):
        memory = SpatialMemory()
        for i in range(90):
            self.s.update(x=i, yaw=0, ticks=i*8)
            self.assertIsNone(memory.choose(self.s, "wood", None))

    def test_anchor(self):
        shaft = ShaftProgress()
        self.s.update(y=70, pitch=85, yaw=0, wooden_pickaxe=0, dirt=2, cobblestone=0)
        for i in range(2):
            self.assertEqual(shaft.choose(self.s, "forward"), "sneak")
        action = shaft.choose(self.s, "forward", np.full((64,64,3),[120,80,50]))
        self.assertEqual(action, "dig_down")
        self.s.update(y=68)
        self.assertEqual(shaft.choose(self.s, "forward"), "seal_above")
        self.s.update(x=3)
        self.assertNotEqual(shaft.choose(self.s, "seal_above"), "seal_above")

    def test_climb_priority(self):
        terrain = Terrain()
        self.s.update(y=70, yaw=0, ticks=0)
        terrain.choose(self.s,"wood",0,None,False,None)
        self.s.update(y=65, z=4, ticks=16)
        self.assertEqual(terrain.choose(self.s,"wood",2,None,False,None),"look_level")
        self.assertEqual(terrain.reason,"climb")
        self.assertIsNone(terrain.choose(self.s,"wood",3,None,False,"back"))
        self.assertFalse(terrain.plan)

    def test_retarget_only_after_failure(self):
        for logs in (0,1):
            t = Terrain()
            self.s.update(y=70, yaw=0, ticks=0, log=0)
            t.choose(self.s,"wood",0,None,False,None)
            self.s.update(log=logs,ticks=1200)
            action = t.choose(self.s,"wood",0,None,False,None)
            self.assertEqual(action is None, bool(logs))

    def test_prospect_before_anchor(self):
        t = Terrain()
        self.s.update(y=70, yaw=0, ticks=9600, dirt=0,cobblestone=0,wooden_pickaxe=0)
        grass = np.full((64,64,3),[80,115,45],np.uint8)
        self.assertEqual(t.choose(self.s,"shelter",0,grass,False,None),"look_down")
        self.s["dirt"]=1
        self.assertIsNone(t.choose(self.s,"shelter",1,grass,False,None))
        self.s["dirt"]=0
        self.assertIsNone(t.choose(self.s,"shelter",2,grass,True,None))

    def test_surface_and_scan(self):
        sand = np.full((64,64,3),[218,206,147],np.uint8)
        snow = np.full((64,64,3),[225,228,240],np.uint8)
        self.assertEqual(Terrain.surface(sand),(True,False))
        self.assertEqual(Terrain.surface(snow),(False,True))
        t = Terrain()
        for i in range(5):
            self.s.update(yaw=i*60)
            a = sand.copy()
            if i==4:
                a[10:30,26:38]=[45,70,30]
            move = t.scan(self.s,a)
        self.assertEqual(move,"forward_jump")
        self.assertFalse(t.views)

    def test_stone_probe_and_relocate(self):
        with np.load("results/stage_b/terrain/round2/student_2009.npz") as z:
            rock = z["frames"][690]
        self.s.update(y=60,pitch=85,yaw=0,wooden_pickaxe=0,dirt=7,cobblestone=0)
        shaft = ShaftProgress()
        moves = [shaft.choose(self.s,"dig_down",rock) for _ in range(4)]
        self.assertEqual(moves,["sneak","sneak","chop","look_level"])
        self.assertIsNone(shaft.anchor)
        self.assertEqual(shaft.reason,"relocate")
        self.assertTrue(shaft.choose(self.s,"dig_down",rock).startswith("turn_"))

    def test_probe_drop_and_bounded_digs(self):
        self.s.update(y=70,pitch=85,yaw=0,wooden_pickaxe=0,dirt=1,cobblestone=0)
        shaft = ShaftProgress()
        for _ in range(3):
            move = shaft.choose(self.s,"dig_down")
        self.assertEqual(move,"chop")
        self.s["y"]=69
        moves = [shaft.choose(self.s,"dig_down") for _ in range(100)]
        self.assertEqual(shaft.anchor,(0,69,0))
        self.assertEqual(moves[0],"dig_down")
        self.assertLessEqual(moves.count("dig_down"),15)
        self.assertEqual(shaft.reason,"blocked_shaft")

    def test_early_scan_exit(self):
        with np.load("results/stage_b/terrain/round2/student_2006.npz") as z:
            tree = z["frames"][522]
        self.assertIsNotNone(tree_target(tree))
        t = Terrain()
        t.scanning = True
        self.s.update(yaw=0)
        self.assertNotEqual(t.scan(self.s,tree),"turn_right_big")
        self.assertFalse(t.scanning)
        self.assertIsNone(tree_target(np.full((64,64,3),[90,60,30])))

    def test_swim(self):
        self.s["air"] = 100
        self.assertEqual(self.sequence("turn_left"), ["forward_jump"] * 15)


if __name__ == "__main__":
    unittest.main()
