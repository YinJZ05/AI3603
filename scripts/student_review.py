"""Review actual closed-loop student runs. Input: directory containing attempts.jsonl and replays/."""
import argparse
import itertools
import json
from collections import Counter
from pathlib import Path

import numpy as np

from mc_rl.render import render_replay


def export(run, out):
    out.mkdir(parents=True, exist_ok=True)
    records = [json.loads(s) for s in (run / "attempts.jsonl").read_text().splitlines()]
    for path in (run / "replays").glob("student_*.npz"):
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            frames = data["frames"]
        seed = meta["seed"]
        trace = meta["trace"]
        rows = [r for r in records if r["seed"] == seed]
        if not rows or any(r["source"] != "student" for r in rows):
            raise ValueError("Need real student attempts for this seed")
        if len(trace) != len(frames) or len(trace) != 1 + sum(r["decisions"] for r in rows):
            raise ValueError("Missing samples or wrong recording frequency")
        if trace[-1]["ticks"] != rows[-1]["end_tick"]:
            raise ValueError("Trace and event clocks disagree")
        actions = [r["macro"] for r in trace[1:]]
        streaks = []
        i = 0
        for action, seq in itertools.groupby(actions):
            n = len(list(seq))
            streaks.append(dict(macro=action, count=n, start=trace[i]["ticks"],
                                end=trace[i+n]["ticks"], start_index=i))
            i += n
        longest = max(streaks, key=lambda r: r["count"])
        summary = dict(seed=seed, frames=len(trace), ticks=trace[-1]["ticks"],
                       max_logs=max(r["log"] for r in trace), life=trace[-1]["life"],
                       actions=dict(Counter(actions).most_common()), longest=longest,
                       results=[{k: r[k] for k in ("goal","start_tick","end_tick","end_reason",
                                                   "decisions","shaft_depth","sealed","min_air")}
                                for r in rows])
        print(json.dumps(summary, ensure_ascii=False))
        (out / (path.stem + ".json")).write_text(json.dumps(summary, indent=2))
        html = out / (path.stem + ".html")
        render_replay(str(path), str(html), max_frames=len(trace))
        goal = dict(wood="采木", shelter="庇护", table="工作台", pickaxe="木镐")
        reason = dict(timeout="超时", interrupted="安全中断", cut_short="采集截断",
                      success="成功", failed="失败", death="死亡", episode_end="环境结束")
        links = []
        for j, r in enumerate(rows):
            tick = int(r["start_tick"])
            links.append(f"""<button onclick="show(nearestIndex({tick}))">{j+1} · {goal[r['goal']]} / {reason[r['end_reason']]}</button>""")
        links.append(f"""<button onclick="show({longest['start_index']})">最长重复 · {longest['macro']} × {longest['count']}</button>""")
        header = f"""<h1>真实学生回放 · 地图 {seed}</h1>
        <p>新版 B 执行器 · 规则调度 · {len(actions)} 次宏动作 · {summary['ticks']} 游戏刻。每个宏动作结束后记录一帧，播放速度不等于游戏速度。</p>
        <div style="display:flex;gap:6px;flex-wrap:wrap">{''.join(links)}</div>"""
        page = html.read_text(encoding="utf8")
        page = page[:page.index("<h1>")] + header + page[page.index("</h1>")+5:]
        html.write_text(page, encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, default=Path("results/stage_b"))
    args = p.parse_args()
    export(args.run, args.out)
