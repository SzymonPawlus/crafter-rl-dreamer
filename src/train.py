import hydra
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from omegaconf import DictConfig
import numpy as np
import os
import time

from src.models.world_model import Encoder, Decoder, RSSM, RewardDecoder
from src.models.actor_critic import Actor, Critic
from src.utils.replay_buffer import ReplayBuffer
from src.utils.env_wrapper import make_env

def lambda_return(reward, value, p_cont, lambda_, bootstrap):
    # reward: [B, H]
    # value: [B, H]
    # p_cont: [B, H]
    # bootstrap: [B]

    next_values = torch.cat([value[:, 1:], bootstrap[:, None]], dim=1)
    inputs = reward + p_cont * next_values * (1 - lambda_)
    last = bootstrap
    returns = []
    for t in reversed(range(reward.shape[1])):
        inp = inputs[:, t]
        last = inp + p_cont[:, t] * lambda_ * last
        returns.append(last)

    returns = torch.stack(list(reversed(returns)), dim=1)
    return returns

class Workspace:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = torch.device(cfg.device) if torch.cuda.is_available() else torch.device("cpu")
        print(f"Using device: {self.device}")

        self.env = make_env(seed=cfg.seed, max_episode_steps=cfg.max_episode_steps)

        # Models
        self.encoder = Encoder(depth=cfg.cnn_depth).to(self.device)

        # Determine Embedding Dim
        with torch.no_grad():
             dummy = torch.zeros(1, 1, 3, 64, 64).to(self.device)
             embed_dim = self.encoder(dummy).shape[-1]

        self.rssm = RSSM(
            embedding_dim=embed_dim,
            action_dim=17,
            deter_dim=cfg.rssm_hidden,
            stoch_dim=cfg.rssm_dim,
            hidden_dim=cfg.rssm_hidden,
            min_std=cfg.rssm_min_std
        ).to(self.device)

        self.decoder = Decoder(input_dim=cfg.rssm_hidden + cfg.rssm_dim, depth=cfg.cnn_depth).to(self.device)
        self.reward = RewardDecoder(input_dim=cfg.rssm_hidden + cfg.rssm_dim, hidden_dim=cfg.mlp_units).to(self.device)

        self.actor = Actor(
            input_dim=cfg.rssm_hidden + cfg.rssm_dim,
            action_dim=17,
            units=cfg.mlp_units,
            layers=cfg.mlp_layers
        ).to(self.device)

        self.critic = Critic(
            input_dim=cfg.rssm_hidden + cfg.rssm_dim,
            units=cfg.mlp_units,
            layers=cfg.mlp_layers
        ).to(self.device)

        # Optimizers
        self.model_opt = optim.Adam(
            list(self.encoder.parameters()) +
            list(self.decoder.parameters()) +
            list(self.rssm.parameters()) +
            list(self.reward.parameters()),
            lr=cfg.model_lr
        )
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)

        self.replay = ReplayBuffer(cfg.replay_size, device=self.device)
        self.scaler = GradScaler(enabled=(cfg.precision == 16))

        self.step = 0

    def run(self):
        obs, _ = self.env.reset()
        state = self.rssm.initial(1, self.device)

        episode_obs = [obs]
        episode_action = []
        episode_reward = []
        episode_done = []

        print("Starting training loop...")

        while self.step < self.cfg.steps:
            # 1. Prepare Step
            obs_tensor = torch.tensor(obs, device=self.device).unsqueeze(0).unsqueeze(0).float() / 255.0
            embed = self.encoder(obs_tensor)

            if not episode_action:
                 prev_action = torch.zeros(1, 1, 17, device=self.device)
            else:
                 prev_action = torch.tensor(episode_action[-1], device=self.device).unsqueeze(0).unsqueeze(0)

            # 2. RSSM Update (Filter)
            with torch.no_grad():
                prior = self.rssm.img_step(state, prev_action[:, 0])
                post = self.rssm.obs_step(prior, embed[:, 0])
                state = post

            # 3. Action Selection
            if self.step < self.cfg.prefill:
                action_idx = self.env.action_space.sample()
            else:
                with torch.no_grad():
                    feat = torch.cat([state['stoch'], state['deter']], dim=-1)
                    action_dist = self.actor(feat)
                    action_idx = action_dist.sample().argmax().item()

            # 4. Environment Step
            next_obs, reward, done, truncated, info = self.env.step(action_idx)

            action_one_hot = np.zeros(17, dtype=np.float32)
            action_one_hot[action_idx] = 1.0

            episode_obs.append(next_obs)
            episode_action.append(action_one_hot)
            episode_reward.append(reward)
            episode_done.append(done)

            obs = next_obs
            self.step += 1

            # 5. Handle Episode End
            if done or truncated:
                self.replay.add({
                    'obs': np.array(episode_obs[:-1], dtype=np.uint8),
                    'action': np.array(episode_action, dtype=np.float32),
                    'reward': np.array(episode_reward, dtype=np.float32),
                    'done': np.array(episode_done, dtype=np.float32)
                })
                print(f"Episode done at step {self.step}, Reward: {sum(episode_reward)}")

                obs, _ = self.env.reset()
                state = self.rssm.initial(1, self.device)
                episode_obs = [obs]
                episode_action = []
                episode_reward = []
                episode_done = []

            # 6. Training
            if self.step % self.cfg.train_every == 0 and self.step > self.cfg.prefill:
                for _ in range(self.cfg.train_steps):
                    self.train_step()

            # 7. Checkpointing
            if self.step % self.cfg.save_every == 0:
                self.save_checkpoint()

    def train_step(self):
        batch = self.replay.sample(self.cfg.batch_size, self.cfg.batch_length)

        obs = batch['obs'].float() / 255.0
        actions = batch['action']
        rewards = batch['reward']

        # Shift actions for RSSM: 0, a0, a1 ...
        zeros = torch.zeros(self.cfg.batch_size, 1, 17, device=self.device)
        rssm_actions = torch.cat([zeros, actions[:, :-1]], dim=1)

        with autocast(enabled=(self.cfg.precision == 16)):
             embed = self.encoder(obs)
             post = self.rssm.observe(embed, rssm_actions)

             feat = torch.cat([post['stoch'], post['deter']], dim=-1)
             img_pred = self.decoder(feat)
             img_loss = -img_pred.log_prob(obs).mean()

             reward_pred = self.reward(feat)
             reward_loss = F.mse_loss(reward_pred, rewards)

             # Re-calculate prior for KL (Simple workaround)
             prior_means = []
             prior_stds = []
             state = self.rssm.initial(self.cfg.batch_size, self.device)
             for i in range(obs.shape[1]):
                 prior = self.rssm.img_step(state, rssm_actions[:, i])
                 prior_means.append(prior['mean'])
                 prior_stds.append(prior['std'])
                 # Use posterior for next step
                 state = {k: v[:, i] for k, v in post.items()}

             prior_mean = torch.stack(prior_means, dim=1)
             prior_std = torch.stack(prior_stds, dim=1)

             post_mean = post['mean']
             post_std = post['std']

             kl_loss = torch.log(prior_std / post_std) + (post_std**2 + (post_mean - prior_mean)**2) / (2 * prior_std**2) - 0.5
             kl_loss = kl_loss.sum(dim=-1).mean()

             model_loss = img_loss + reward_loss + kl_loss

        self.model_opt.zero_grad()
        self.scaler.scale(model_loss).backward()
        self.scaler.unscale_(self.model_opt)
        nn.utils.clip_grad_norm_(self.encoder.parameters(), self.cfg.grad_clip)
        nn.utils.clip_grad_norm_(self.decoder.parameters(), self.cfg.grad_clip)
        nn.utils.clip_grad_norm_(self.rssm.parameters(), self.cfg.grad_clip)
        self.scaler.step(self.model_opt)

        # Actor Critic
        with autocast(enabled=(self.cfg.precision == 16)):
            start_state = {k: v.detach() for k, v in post.items()}
            B, T, _ = start_state['stoch'].shape
            start_state = {k: v.reshape(B*T, -1) for k, v in start_state.items()}

            horizon = 15
            imagined = []
            state = start_state

            for i in range(horizon):
                feat = torch.cat([state['stoch'], state['deter']], dim=-1)
                logits = self.actor(feat).logits
                action = F.gumbel_softmax(logits, hard=True)

                prior = self.rssm.img_step(state, action)
                imagined.append({'state': prior})
                state = prior

            img_feats = torch.stack([torch.cat([x['state']['stoch'], x['state']['deter']], dim=-1) for x in imagined], dim=0)
            img_rewards = self.reward(img_feats)
            img_values = self.critic(img_feats)
            img_p_cont = torch.ones_like(img_rewards) * 0.99

            last_feat = torch.cat([state['stoch'], state['deter']], dim=-1)
            last_value = self.critic(last_feat)

            returns = lambda_return(img_rewards.transpose(0, 1), img_values.transpose(0, 1), img_p_cont.transpose(0, 1), 0.95, last_value)
            returns = returns.transpose(0, 1)

            actor_loss = -returns.mean()

            # Critic Loss on detached features
            critic_pred = self.critic(img_feats.detach())
            critic_loss = F.mse_loss(critic_pred, returns.detach())

        self.actor_opt.zero_grad()
        self.scaler.scale(actor_loss).backward()
        self.scaler.step(self.actor_opt)

        self.critic_opt.zero_grad()
        self.scaler.scale(critic_loss).backward()
        self.scaler.step(self.critic_opt)

        self.scaler.update()

    def save_checkpoint(self):
        path = os.path.join(os.getcwd(), 'checkpoint.pt')
        torch.save({
            'step': self.step,
            'encoder': self.encoder.state_dict(),
            'decoder': self.decoder.state_dict(),
            'rssm': self.rssm.state_dict(),
            'reward': self.reward.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
        }, path)
        print(f"Saved checkpoint to {path}")

@hydra.main(config_path="../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig):
    workspace = Workspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
