"""Check held-out action agreement for all available stage B snapshots."""
from pathlib import Path
import json
import numpy as np
import torch
from mc_rl.stage_a import load_actions
from mc_rl.models import to_tensors
from mc_rl.macros import MACROS
from mc_rl.skill_policy import SkillPolicy


@torch.no_grad()
def compare():
    obs, labels, goals, groups = load_actions("val")
    assert np.all(groups % 20 == 1)
    batch = to_tensors(obs, "cpu")
    report = {}
    for name in ("bc", "v2", "v3", "selected", "r1", "r2", "revised", "dagger1", "dagger2"):
        path = Path("runs/b") / name / "skills.pt"
        if not path.exists():
            continue
        policy = SkillPolicy(path)
        pred = np.full_like(labels, -1)
        for goal, name_id in [("wood", 0), ("shelter", 3)]:
            idx = np.flatnonzero(goals == name_id)
            scores = policy.logits({k: v[idx] for k, v in batch.items()}, goal)
            pred[idx] = scores.argmax(1).numpy()
        assert (pred >= 0).all()
        assert obs["mask"][np.arange(len(labels)), pred].all()
        correct = pred == labels

        def metric(mask):
            return [int(correct[mask].sum()), int(mask.sum())]

        report[name] = dict(total=metric(goals >= 0), wood=metric(goals == 0),
                            shelter=metric(goals == 3),
                            by_seed={str(i): metric(groups == i) for i in np.unique(groups)},
                            by_macro={MACROS[i]: metric(labels == i) for i in np.unique(labels)})
        print(name, correct.mean(), report[name]["wood"], report[name]["shelter"])
    return report


if __name__ == "__main__":
    torch.set_num_threads(2)
    Path("runs/b/comparison.json").write_text(json.dumps(compare(), indent=2))
