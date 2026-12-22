"""Generate local event links for the full-length videos after export_ticks."""
import json
from pathlib import Path
import numpy as np
from mc_rl.macros import MACRO_TABLE

root = Path("results/stage_b/hd28")
metrics = json.loads((root/"metrics.json").read_text())
rows = list(map(json.loads,(root/"attempts_dev.jsonl").read_text().splitlines()))
data = {}
for seed, m in metrics.items():
    with np.load(root/f"student_{seed}.npz") as z:
        tr = json.loads(str(z["meta"]))["trace"]
    actions = dict(MACRO_TABLE)
    runs = [r for r in rows if r["seed"]==int(seed)]
    events = {"开始庇护":next((r["start_tick"] for r in runs if r["goal"]=="shelter"),None),
              "结束前":m["ticks"]-40}
    for i,r in enumerate(tr):
        t = int(r["ticks"])
        if i and r["life"]<tr[i-1]["life"]:
            events.setdefault("受伤",t)
        if i and r["log"]>tr[i-1]["log"]:
            events.setdefault("采到原木",t)
        for k,label in [("tree_net","模型接管"),("threat","危险预警"),("relocate","换址"),("probe","检查地面")]:
            if r.get("override")==k:
                events.setdefault(label,int(tr[i-1]["ticks"]))
        if r["macro"] in ("dig_down","seal_above"):
            events.setdefault("下挖" if r["macro"]=="dig_down" else "尝试封顶",int(tr[i-1]["ticks"]))
    trace = [[int(r["ticks"]),actions.get(r["macro"],r["macro"]),round(r["life"],1),
              round(r["y"],1),int(r["log"]),int(r["dirt"])] for r in tr]
    result = "按时封顶" if runs[-1]["timely"] else "未按时封顶"
    data[seed] = dict(ticks=m["ticks"],trace=trace,result=f"累计原木 {m['logs']} 根 · {result}",
                      events=sorted([(k,t) for k,t in events.items() if t],key=lambda x:x[1]))
    print(seed, data[seed]["events"])
page = Path("scripts/tick_player.html").read_text(encoding="utf8")
(root/"index.html").write_text(page.replace("/*DATA*/",json.dumps(data)),encoding="utf8")
