"""Generate standalone, frame-aligned review of real Stage A expert observations."""
import base64
import json
from pathlib import Path
import numpy as np
import torch
from mc_rl.models import to_tensors
from mc_rl.stage_a import DATA
from mc_rl.macros import MACROS
from mc_rl.skill_policy import SkillPolicy
from mc_rl.render import _png


def review():
    with np.load(DATA / "actions_val.npz") as z:
        d = {k: z[k] for k in z.files}
    pred = {}
    for name in ("selected", "r1", "revised"):
        model = SkillPolicy("runs/b/" + name + "/skills.pt")
        ids = np.full(len(d["labels"]), -1)
        for g, goal in [(0, "wood"), (3, "shelter")]:
            ix = np.flatnonzero(d["goal"] == g)
            x = to_tensors({k: d[k][ix] for k in ("vec", "pov", "mask")}, "cpu")
            ids[ix] = model.logits(x, goal).argmax(-1).numpy()
        pred[name] = ids
    frames = []
    for i, im in enumerate(d["pov"]):
        frames.append(dict(img=base64.b64encode(_png(im)).decode(),
            scene=" · ".join([("采木" if d["goal"][i] == 0 else "庇护"),
                str(d["seed"][i]), "局 " + str(d["episode_id"][i]), str(d["run_id"][i])]),
            t=int(d["start_tick"][i]), end=int(d["end_tick"][i]),
            a=[MACROS[ids[i]] for ids in (d["labels"], *pred.values())]))
    page = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
    Path("runs/b/review.html").write_text(page.replace("/*DATA*/", json.dumps(frames)), encoding="utf8")


if __name__ == "__main__":
    torch.set_num_threads(2)
    review()
