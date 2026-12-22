import tempfile
import unittest
from pathlib import Path
import torch
from mc_rl.skill_budget import Budget, LIMITS
from mc_rl.skill_policy import Shaft, SkillPolicy
from mc_rl.task_env import TaskEnv, make_base_factory
from scripts.collect_attempts import attempt, select, ShelterGuard
from mc_rl.recovery import WoodFocus, Safety
import numpy as np
import random


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.policy = SkillPolicy("runs/b/revised/skills.pt")

    def setUp(self):
        self.env = TaskEnv(make_base_factory("mock", privileged=False))
        self.obs = self.env.reset("survive_day", 1100)
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name)/"test.db"
        self.b = Budget(self.path, "attempts")

    def tearDown(self):
        self.env.close()
        self.b.db.close()
        self.tmp.cleanup()

    def test_allocations(self):
        self.assertEqual(tuple(map(sum,zip(*LIMITS.values()))), (100000,100))
        self.assertEqual(LIMITS["dev"], (30000,28))

    def test_limit(self):
        with self.b.db:
            steps, episodes = LIMITS["attempts"]
            self.b.db.execute("UPDATE usage SET steps=?, episodes=?", (steps-1,episodes-1))
        other = Budget(self.path, "attempts")
        self.assertTrue(self.b.reserve(True))
        self.assertFalse(other.reserve(True))
        self.assertTrue(other.reserve())
        self.assertFalse(self.b.reserve())
        other.db.close()

    def test_anchor(self):
        shaft = Shaft()
        s = dict(x=0, y=65, z=0, sky=0, sealed=1, ticks=12000)
        self.assertFalse(shaft.update(s, "noop", s))
        self.assertFalse(shaft.update(s, "dig_down", dict(s, y=64)))
        far = dict(s, x=5, y=63)
        self.assertFalse(shaft.update(far, "dig_down", far))
        self.assertTrue(shaft.update(s, "dig_down", dict(s, y=63, ticks=12601)))
        self.assertFalse(shaft.timely)

    def test_cut(self):
        row = dict(goal="wood", start_tick=0, H=1200)
        attempt(self.env, self.obs, self.policy, Shaft(), self.b, row, 1)
        self.assertEqual(row["end_reason"], "cut_short")
        self.assertIsNone(row["success"])
        self.assertIsNone(row["risk"])

    def test_danger(self):
        state = dict(self.env.state, life=6)
        goal, prob, _, _ = select(state, self.env.mem, None, "spawn", random.Random(1), .2)
        self.assertEqual((goal, prob), ("shelter", 1.))

    def test_same_tree(self):
        focus = WoodFocus()
        self.assertIsNone(focus.choose(dict(log=0),None))
        self.assertEqual(focus.choose(dict(log=1),None),"look_level")
        self.assertEqual(focus.choose(dict(log=1),None),"look_up")
        self.assertEqual(focus.choose(dict(log=1),"chop"),"chop")
        self.assertEqual(focus.choose(dict(log=2),None),"look_level")
        for _ in range(13):
            action = focus.choose(dict(log=2),None)
        self.assertIsNone(action)

    def test_archived_creeper(self):
        with np.load("results/stage_b/probe/latest/student_2009.npz") as z:
            frame = z["frames"][-2]
        guard = Safety()
        self.assertEqual(guard.choose(dict(life=20,air=300),frame,"wood"),"back")
        self.assertEqual(guard.reason,"threat")

    def test_mob_before_damage(self):
        pov = np.zeros((64,64,3),np.uint8)
        for y,color in zip((14,22,30),((55,95,45),(20,110,110),(30,35,90))):
            pov[y:y+8,38:46] = color
        guard = Safety()
        state = dict(life=20,air=300)
        self.assertIsNone(guard.choose(state,pov,"wood"))
        self.assertEqual(guard.choose(state,pov,"wood"),"back")
        self.assertEqual(guard.reason,"threat")
        self.assertEqual(guard.choose(state,pov,"wood"),"turn_left_big")

    def test_emergency(self):
        guard = ShelterGuard()
        guard.finish("wood","timeout")
        guard.finish("wood","success")
        for _ in range(2):
            guard.finish("wood","timeout")
        self.assertFalse(guard.forced)
        guard.finish("wood","timeout")
        goal,prob,_,mask = select(self.env.state,self.env.mem,"wood","timeout",
                                   random.Random(1),1.,guard.forced)
        self.assertEqual((goal,prob,sum(mask)),("shelter",1.,1))
        guard = ShelterGuard()
        guard.observe(dict(life=20),dict(ticks=100,life=18))
        guard.observe(dict(life=18),dict(ticks=500,life=16))
        self.assertFalse(guard.forced)
        guard.observe(dict(life=16),dict(ticks=512,life=14))
        self.assertTrue(guard.forced)

    def test_handoff(self):
        guard = ShelterGuard()
        guard.forced = True
        row = dict(goal="wood",start_tick=0,H=1200)
        _,stop = attempt(self.env,self.obs,self.policy,Shaft(),self.b,row,5,guard)
        self.assertFalse(stop)
        self.assertTrue(row["emergency_shelter"])
        self.assertEqual(row["decisions"],1)

    def test_tick_capture(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest.mock import Mock, patch
        from scripts.collect_attempts import TickRecorder
        from mc_rl.features import pov_array
        frame = np.zeros((256,256,3),dtype=np.uint8)
        raw = {"pov":frame}
        result = raw, 0., False, {}
        step = Mock(return_value=result)
        base = SimpleNamespace(env=SimpleNamespace(step=step))
        cv = Mock()
        cv.cvtColor.return_value = frame
        with patch.dict("sys.modules",{"cv2":cv}):
            tap = TickRecorder(base,"test.avi")
            for _ in range(8):
                self.assertIs(base.env.step({}),result)
            self.assertEqual(tap.count,8)
            self.assertEqual(tap.writer.write.call_count,8)
            self.assertEqual(pov_array(raw,64).shape,(64,64,3))
            tap.close()
            self.assertIs(base.env.step,step)
            tap.writer.release.assert_called_once()

    def test_recipes(self):
        env = self.env
        env.base.inv["log"] = 3
        obs, _, _, _ = env.step(0)
        for goal in ("table", "pickaxe"):
            row = dict(goal=goal, start_tick=env.mem.ticks, H=400)
            obs, _ = attempt(env, obs, self.policy, Shaft(), self.b, row, 50)
            self.assertTrue(row["success"], row)
        self.assertEqual(env.state["wooden_pickaxe"], 1)


if __name__ == "__main__":
    unittest.main()

