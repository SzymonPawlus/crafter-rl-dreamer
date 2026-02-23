import numpy as np
import torch
import random

class ReplayBuffer:
    def __init__(self, capacity, device='cpu'):
        self.capacity = capacity
        self.device = device
        self.episodes = []
        self.total_steps = 0

    def add(self, episode):
        # episode is a dict of numpy arrays
        self.episodes.append(episode)
        self.total_steps += len(episode['action'])
        while self.total_steps > self.capacity:
            discarded = self.episodes.pop(0)
            self.total_steps -= len(discarded['action'])

    def sample(self, batch_size, batch_length):
        # Sample random chunks
        batch = {}
        valid_episodes = [ep for ep in self.episodes if len(ep['action']) >= batch_length]
        if not valid_episodes:
             raise ValueError("No episodes long enough for batch_length")

        for _ in range(batch_size):
            episode = random.choice(valid_episodes)
            total_len = len(episode['action'])

            start = np.random.randint(0, total_len - batch_length + 1)
            chunk = {k: v[start:start+batch_length] for k, v in episode.items()}

            for k, v in chunk.items():
                if k not in batch:
                    batch[k] = []
                batch[k].append(v)

        # Stack
        stacked = {k: np.stack(v) for k, v in batch.items()}
        # Convert to torch
        tensored = {k: torch.tensor(v, device=self.device) for k, v in stacked.items()}
        return tensored

    def __len__(self):
        return self.total_steps
