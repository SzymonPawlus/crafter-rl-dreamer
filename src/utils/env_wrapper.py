import gymnasium as gym
import crafter
import numpy as np

class GymnasiumCrafterWrapper(gym.Env):
    def __init__(self, seed=None):
        self.env = crafter.Env(seed=seed)
        self.observation_space = gym.spaces.Box(0, 255, (3, 64, 64), dtype=np.uint8)
        self.action_space = gym.spaces.Discrete(17)

    def reset(self, seed=None, options=None):
        # Crafter Env.reset() doesn't take args in 1.8.3
        obs = self.env.reset()
        return obs.transpose(2, 0, 1), {}

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs.transpose(2, 0, 1), reward, done, False, info

def make_env(seed=None, max_episode_steps=None):
    env = GymnasiumCrafterWrapper(seed=seed)
    if max_episode_steps:
        env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    return env
