"""
discrete.py - adapting Walker2d-v5 to value-based methods (course lecture 04).

DiscreteTorques  Gymnasium action wrapper: each of the 6 joints takes one of 3 torques
                 (-1, 0, +1), giving 3^6 = 729 discrete actions. The environment's
                 physics, observations, reward and termination are unchanged.
DoubleDQN        Stable-Baselines3 DQN with one change in the target (see train()).

Stable-Baselines3's DQN already uses an experience replay buffer and a separate target
network. In its target the SAME target network both picks and scores the next action:
    y = r + gamma * max_a Q_target(s', a)
Double DQN separates the two to reduce over-estimation:
    a* = argmax_a Q_online(s', a);   y = r + gamma * Q_target(s', a*)
"""

import itertools

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3 import DQN
from torch.nn import functional as F

LEVELS = (-1.0, 0.0, 1.0)


def action_table(n_joints: int = 6, levels=LEVELS) -> np.ndarray:
    return np.array(list(itertools.product(levels, repeat=n_joints)), dtype=np.float32)


class DiscreteTorques(gym.ActionWrapper):
    def __init__(self, env, levels=LEVELS):
        super().__init__(env)
        self.table = action_table(env.action_space.shape[0], levels)
        self.action_space = gym.spaces.Discrete(len(self.table))

    def action(self, index):
        return self.table[int(index)]


class DoubleDQN(DQN):
    def compute_targets(self, replay_data) -> th.Tensor:
        discounts = replay_data.discounts if replay_data.discounts is not None else self.gamma
        with th.no_grad():
            best = self.q_net(replay_data.next_observations).argmax(dim=1, keepdim=True)
            next_q = self.q_net_target(replay_data.next_observations).gather(1, best)
            return replay_data.rewards + (1 - replay_data.dones) * discounts * next_q

    def train(self, gradient_steps: int, batch_size: int = 100) -> None:
        """DQN.train from Stable-Baselines3 2.9.2 with the Double DQN target."""
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        losses = []
        for _ in range(gradient_steps):
            replay_data = self.replay_buffer.sample(batch_size, env=self._vec_normalize_env)
            target = self.compute_targets(replay_data)
            current = th.gather(self.q_net(replay_data.observations), dim=1,
                                index=replay_data.actions.long())
            loss = F.smooth_l1_loss(current, target)
            losses.append(loss.item())
            self.policy.optimizer.zero_grad()
            loss.backward()
            th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.policy.optimizer.step()
        self._n_updates += gradient_steps
        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/loss", np.mean(losses))
