"""Train only on expert wood actions. Keep maps separate for validation."""
import json
from pathlib import Path
import torch
from mc_rl.tree_net import ACTIONS, TreeNet
from mc_rl.stage_a import load_actions
from mc_rl.macros import MACROS


def examples(split):
    obs, labels, goals, maps = load_actions(split)
    assert ((maps%20==1)==(split=="val")).all()
    use = goals==0
    y = torch.tensor([ACTIONS.index(MACROS[i]) if MACROS[i] in ACTIONS else 5 for i in labels[use]])
    return torch.from_numpy(obs["pov"][use]), y, set(maps[use])


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    x,y,train = examples("train")
    v,t,val = examples("val")
    assert not train & val
    model = TreeNet()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,18)
    best = -1
    out = Path("runs/b/tree")
    out.mkdir(exist_ok=True,parents=True)
    for epoch in range(18):
        model.train()
        for idx in torch.randperm(len(y)).split(96):
            a,b = x[idx],y[idx]
            if torch.rand(())<.5:
                a = a.flip(2)
                b = torch.tensor([0,1,2,4,3,5])[b]
            loss = torch.nn.functional.cross_entropy(model(a),b)
            opt.zero_grad()
            loss.backward()
            opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            conf,pred = model(v).softmax(1).max(1)
            matrix = torch.bincount(6*t+pred,minlength=36).reshape(6,6)
            score = (matrix.diag()/matrix.sum(1).clamp_min(1)).mean().item()
            print(epoch+1,score,flush=True)
            if score>best:
                best = score
                use = (conf>=.8)&(pred!=5)
                stats = dict(train=len(x),val=len(v),train_maps=len(train),val_maps=len(val),
                             actions=ACTIONS,epoch=epoch+1,balanced_accuracy=score,
                             matrix=matrix.tolist(),confident=int(use.sum()),
                             confident_correct=int((use & (pred==t)).sum()))
                torch.save(model.state_dict(),out/"tree.pt")
                (out/"metrics.json").write_text(json.dumps(stats,indent=2))


if __name__=="__main__":
    main()
