import unittest
from mc_rl.recovery import Recovery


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

    def test_swim(self):
        self.s["air"] = 100
        self.assertEqual(self.sequence("turn_left"), ["forward_jump"] * 15)


if __name__ == "__main__":
    unittest.main()
