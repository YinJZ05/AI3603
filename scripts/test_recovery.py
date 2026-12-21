import unittest
import numpy as np
from mc_rl.recovery import Recovery, trunk_action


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

    def test_swim(self):
        self.s["air"] = 100
        self.assertEqual(self.sequence("turn_left"), ["forward_jump"] * 15)


if __name__ == "__main__":
    unittest.main()
