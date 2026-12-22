import tempfile
import unittest
from pathlib import Path
import torch
from mc_rl.skill_budget import Budget, LIMITS
from mc_rl.skill_policy import Shaft, SkillPolicy
from mc_rl.task_env import TaskEnv, make_base_factory
from scripts.collect_attempts import attempt, select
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
        self.assertEqual(LIMITS["dev"], (30000,26))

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

