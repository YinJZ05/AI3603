"""RGB-only tree approach policy. Targets are expert intentions, not box annotations."""
import torch
from torch import nn

ACTIONS = ("chop", "forward", "forward_jump", "turn_left", "turn_right", "defer")


class TreeNet(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        for a, b in [(3,16),(16,32),(32,48),(48,64)]:
            layers.extend([nn.Conv2d(a,b,3,2,1), nn.BatchNorm2d(b), nn.ReLU()])
        self.net = nn.Sequential(*layers, nn.Flatten(), nn.Dropout(.2), nn.Linear(1024,len(ACTIONS)))

    def forward(self, x):
        return self.net(x.permute(0,3,1,2).float()/127.5-1)
