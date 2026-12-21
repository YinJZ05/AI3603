"""Reserve before reset/step. An interrupted reservation remains charged."""
import sqlite3
from pathlib import Path

LIMITS = {"dagger": (10000, 20), "attempts": (60000, 60), "dev": (30000, 20)}


class Budget:
    def __init__(self, path, stage):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=60)
        self.stage = stage
        with self.db:
            self.db.execute("""CREATE TABLE IF NOT EXISTS usage(
                stage TEXT PRIMARY KEY, steps INTEGER DEFAULT 0, episodes INTEGER DEFAULT 0,
                ticks INTEGER DEFAULT 0, choices INTEGER DEFAULT 0)""")
            self.db.execute("INSERT OR IGNORE INTO usage(stage) VALUES(?)", (stage,))

    def reserve(self, episode=False):
        steps, episodes = LIMITS[self.stage]
        with self.db:
            cur = self.db.execute("""UPDATE usage SET steps=steps+?, episodes=episodes+?
                WHERE stage=? AND steps<? AND episodes+?<=?
                AND (SELECT sum(steps) FROM usage)<100000
                AND (SELECT sum(episodes) FROM usage)+?<=100""",
                (int(not episode), int(episode), self.stage, steps, int(episode),
                 episodes, int(episode)))
            return cur.rowcount == 1

    def record(self, ticks, choices=0):
        with self.db:
            self.db.execute("UPDATE usage SET ticks=ticks+?, choices=choices+? WHERE stage=?",
                            (ticks, choices, self.stage))

    def totals(self):
        return self.db.execute("SELECT * FROM usage ORDER BY stage").fetchall()

