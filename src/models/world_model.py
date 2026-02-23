import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal, Independent

class Encoder(nn.Module):
    def __init__(self, depth=32, act=nn.SiLU):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, depth, 4, 2), act(),
            nn.Conv2d(depth, 2 * depth, 4, 2), act(),
            nn.Conv2d(2 * depth, 4 * depth, 4, 2), act(),
            nn.Conv2d(4 * depth, 8 * depth, 4, 2), act(),
            nn.Flatten()
        )

    def forward(self, obs):
        # obs: [B, T, 3, 64, 64]
        b, t, c, h, w = obs.shape
        x = obs.reshape(b * t, c, h, w)
        y = self.net(x)
        return y.reshape(b, t, -1)

class Decoder(nn.Module):
    def __init__(self, input_dim, depth=32, act=nn.SiLU):
        super().__init__()
        self.net_linear = nn.Linear(input_dim, 32 * depth)
        self.net_conv = nn.Sequential(
            nn.Unflatten(1, (32 * depth, 1, 1)), # 1x1
            nn.ConvTranspose2d(32 * depth, 4 * depth, 5, 2), act(), # 5x5
            nn.ConvTranspose2d(4 * depth, 2 * depth, 5, 2), act(), # 13x13
            nn.ConvTranspose2d(2 * depth, depth, 6, 2), act(), # 30x30
            nn.ConvTranspose2d(depth, 3, 6, 2) # 64x64
        )

    def forward(self, features):
        b, t, d = features.shape
        x = self.net_linear(features.reshape(b * t, d))
        x = self.net_conv(x)
        mean = x.reshape(b, t, 3, 64, 64)
        return Independent(Normal(mean, 1.0), 3)

class RewardDecoder(nn.Module):
    def __init__(self, input_dim, hidden_dim=400, act=nn.SiLU):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)

class RSSM(nn.Module):
    def __init__(self, embedding_dim, action_dim, deter_dim=1024, stoch_dim=32, hidden_dim=1024, min_std=0.1):
        super().__init__()
        self.deter_dim = deter_dim
        self.stoch_dim = stoch_dim
        self.min_std = min_std
        self.action_dim = action_dim
        self.embedding_dim = embedding_dim

        # Core RNN
        self.fc_state_action = nn.Linear(stoch_dim + action_dim, hidden_dim)
        self.gru = nn.GRUCell(hidden_dim, deter_dim)

        # Prior (Imagine)
        self.fc_prior = nn.Linear(deter_dim, hidden_dim)
        self.fc_prior_mean = nn.Linear(hidden_dim, stoch_dim)
        self.fc_prior_std = nn.Linear(hidden_dim, stoch_dim)

        # Posterior (Observe)
        self.fc_post = nn.Linear(deter_dim + embedding_dim, hidden_dim)
        self.fc_post_mean = nn.Linear(hidden_dim, stoch_dim)
        self.fc_post_std = nn.Linear(hidden_dim, stoch_dim)

    def initial(self, batch_size, device):
        return dict(
            mean=torch.zeros(batch_size, self.stoch_dim, device=device),
            std=torch.zeros(batch_size, self.stoch_dim, device=device),
            stoch=torch.zeros(batch_size, self.stoch_dim, device=device),
            deter=torch.zeros(batch_size, self.deter_dim, device=device),
        )

    def observe(self, embed, action, state=None):
        if state is None:
            state = self.initial(action.shape[0], action.device)

        # embed: [B, T, E]
        # action: [B, T, A]

        outputs = []
        for i in range(embed.shape[1]):
            # Step prior
            prior = self.img_step(state, action[:, i])
            # Step posterior
            post = self.obs_step(prior, embed[:, i])
            outputs.append(post)
            state = post

        stacked = {k: torch.stack([x[k] for x in outputs], dim=1) for k in outputs[0].keys()}
        return stacked

    def imagine(self, action, state=None):
        # action: [B, T, A]
        if state is None:
             state = self.initial(action.shape[0], action.device)

        outputs = []
        for i in range(action.shape[1]):
            prior = self.img_step(state, action[:, i])
            outputs.append(prior)
            state = prior

        stacked = {k: torch.stack([x[k] for x in outputs], dim=1) for k in outputs[0].keys()}
        return stacked

    def img_step(self, prev_state, prev_action):
        x = self.fc_state_action(torch.cat([prev_state['stoch'], prev_action], dim=-1))
        x = F.elu(x)
        deter = self.gru(x, prev_state['deter'])

        # Prior
        x = self.fc_prior(deter)
        x = F.elu(x)
        mean = self.fc_prior_mean(x)
        std = F.softplus(self.fc_prior_std(x)) + self.min_std
        stoch = self.reparameterize(mean, std)

        return {'mean': mean, 'std': std, 'stoch': stoch, 'deter': deter}

    def obs_step(self, prior_state, embed):
        # Posterior uses the deterministic state from the prior step (which already updated deter with action)
        # and mixes in the observation embedding.
        deter = prior_state['deter']
        x = self.fc_post(torch.cat([deter, embed], dim=-1))
        x = F.elu(x)
        mean = self.fc_post_mean(x)
        std = F.softplus(self.fc_post_std(x)) + self.min_std
        stoch = self.reparameterize(mean, std)

        return {'mean': mean, 'std': std, 'stoch': stoch, 'deter': deter}

    def reparameterize(self, mean, std):
        eps = torch.randn_like(std)
        return mean + std * eps
