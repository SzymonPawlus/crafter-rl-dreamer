import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import OneHotCategorical

class Actor(nn.Module):
    def __init__(self, input_dim, action_dim, layers=4, units=400, act=nn.SiLU):
        super().__init__()
        self.net = nn.Sequential()
        for i in range(layers):
            self.net.add_module(f'linear{i}', nn.Linear(input_dim if i == 0 else units, units))
            self.net.add_module(f'act{i}', act())
            if i == 0:
                 self.net.add_module(f'norm{i}', nn.LayerNorm(units))

        self.out = nn.Linear(units, action_dim)

    def forward(self, features):
        # features: [B, T, D] or [B, D]
        x = self.net(features)
        logits = self.out(x)
        return OneHotCategorical(logits=logits)

class Critic(nn.Module):
    def __init__(self, input_dim, layers=4, units=400, act=nn.SiLU):
        super().__init__()
        self.net = nn.Sequential()
        for i in range(layers):
            self.net.add_module(f'linear{i}', nn.Linear(input_dim if i == 0 else units, units))
            self.net.add_module(f'act{i}', act())
            if i == 0:
                 self.net.add_module(f'norm{i}', nn.LayerNorm(units))

        self.out = nn.Linear(units, 1)

    def forward(self, features):
        x = self.net(features)
        return self.out(x).squeeze(-1) # [B, T] or [B]
