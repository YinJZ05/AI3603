"""Build a local, self-contained MineRL development review with exact RGB observations."""
import base64
import json
import numpy as np
from mc_rl.render import _png
from scripts.summarize_dev import ROOT, NEW, read_rows
from pathlib import Path


def pack(summary):
    for r in summary["runs"]:
        seed = r["seed"]
        folder = NEW if seed >= 2002 else ROOT/"recovery2"
        rows = [x for x in read_rows(folder/"attempts_dev.jsonl") if x["seed"]==seed]
        r["attempts"] = [[x["goal"], x["start_tick"], x["end_tick"], x["end_reason"],
                          x["min_air"], x["max_health_drop"]] for x in rows]
        with np.load(folder/f"student_{seed}.npz", allow_pickle=False) as z:
            tr=json.loads(str(z["meta"]))["trace"]
            r["frames"] = [[int(t["ticks"]), t["macro"], int(t["life"]), int(t["log"]),
                            int(t["wooden_pickaxe"]), round(t["x"],1), round(t["y"],1),
                            round(t["z"],1), base64.b64encode(_png(im)).decode()]
                           for im,t in zip(z["frames"], tr)]
    return summary


if __name__=="__main__":
    data=pack(json.loads((NEW/"summary.json").read_text()))
    page=Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    (NEW/"review.html").write_text(page.replace("/*RUNS*/",json.dumps(data)),encoding="utf8")
