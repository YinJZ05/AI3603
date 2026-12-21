"""Stage B offline training. Additional files must be cumulative DAgger inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from mc_rl.imitation import train_bc, evaluate_bc
from mc_rl.models import save_checkpoint, load_checkpoint
from mc_rl.stage_a import load_actions
from mc_rl.hierarchy import HORIZON, GOALS
from mc_rl.macros import MACROS


def train(out, epochs, device, extra=(), initial=None, mock=False, arch="cnn", balance=.5, lr=3e-4, seed=0, augment=False, ema=False, mirror=False):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    parts = []
    for split in ('train', 'val'):
        obs, labels, goals, groups = load_actions(split)
        if not np.all((groups % 20 == 1) == (split == 'val')):
            raise ValueError('Incorrect map split')
        parts.append(dict(obs, labels=labels, groups=groups, goal=goals))
    for file in extra:
        with np.load(file) as z:
            if not np.all((1000 <= z['groups']) & (z['groups'] < 2000)):
                raise ValueError('Invalid training maps')
            parts.append({k: z[k] for k in parts[0]})
    if mirror:
        # Mirror only training wood samples. Reflect heading, home angle and labels together.
        from mc_rl.features import core_vector_size, VECTOR_NAMES
        src = parts[0]
        mirrored = {k: v[src["goal"] == 0].copy() for k, v in src.items()}
        mirrored["pov"] = mirrored["pov"][:, :, ::-1].copy()
        mirrored["vec"][:, [len(VECTOR_NAMES), core_vector_size()]] *= -1
        swap = np.arange(len(MACROS))
        for suffix in ("", "_big"):
            a, b = [MACROS.index("turn_" + side + suffix) for side in ("left", "right")]
            swap[a], swap[b] = b, a
        mirrored["mask"] = mirrored["mask"][:, swap]
        mirrored["labels"] = swap[mirrored["labels"]]
        parts.append(mirrored)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    model = load_checkpoint(initial, device)[0] if initial else None
    model, history = train_bc(data, model=model, arch=arch, ema=ema, augment=augment, balance=balance, lr=lr, seed=seed, epochs=epochs, device=device, batch_size=128)
    metrics = {}
    for g in (0, 3):
        idx = np.flatnonzero(parts[1]['goal'] == g)
        metrics[GOALS[g]] = dict(n=len(idx), **evaluate_bc(model, parts[1], idx, device))
    config = dict(mirror=mirror, ema=ema, augment=augment, arch=model.arch, balance=balance, lr=lr, seed=seed, mock=mock, horizons=HORIZON, macros=list(MACROS), repeat=8, pov_size=64,
                  best_epoch=max(h['epoch'] for h in history if h.get('best')),
                  dagger_files=list(map(str, extra)))
    save_checkpoint(str(out/'skills.pt'), model, config)
    for key, value in [('history', history), ('validation', metrics), ('config', config)]:
        (out/(key+'.json')).write_text(json.dumps(value, indent=2), encoding='utf8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='runs/b/bc')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--device', default='cpu')
    parser.add_argument("--arch", choices=["cnn", "skill_v2"], default="cnn")
    parser.add_argument("--balance", type=float, default=.5)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--augment", action="store_true")
    parser.add_argument("--ema", action="store_true")
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    train(**vars(args))
