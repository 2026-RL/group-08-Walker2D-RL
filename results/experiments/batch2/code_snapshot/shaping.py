"""
shaping.py - training-only reward shaping for Walker2d-v5.

The wrapper changes ONLY the reward the learner sees. Physics, observations, termination
and every evaluation use the original environment and the original reward. It is placed
outside the SB3 Monitor, so training logs also record the original reward.

Walking here means: moving forward with (almost) no flight phase and with the two feet
taking turns. The terms below are our design choices, not part of Walker2d.

  effort          - w * sum(action^2)                       discourage large torques
  upright         - w * torso_angle^2                       discourage a deep forward lean
  flight          - w while neither foot touches the floor  discourage hopping and running
  speed_cap       forward reward uses min(velocity, cap)    remove the pay for sprinting
  single_support  + w while exactly one foot is down        discourage two-foot shuffling
  alternate       + w when a foot lands and it is not the foot that landed last
  healthy_bonus   + w every healthy step   (a PROBE: does the agent just stand still?)

contact and touchdown history are not in the observation, so the "alternate" term makes
the training problem slightly partially observable.
"""

import gymnasium as gym
import numpy as np

from telemetry import FOOT_GEOMS, floor_contacts

DEFAULTS = dict(effort=0.0, upright=0.0, flight=0.0, speed_cap=None, single_support=0.0,
                alternate=0.0, healthy_bonus=0.0, min_air_steps=5)


class WalkingReward(gym.Wrapper):
    def __init__(self, env, **terms):
        super().__init__(env)
        unknown = set(terms) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown shaping terms: {sorted(unknown)}")
        self.terms = {**DEFAULTS, **terms}
        self._reset_history()

    def _reset_history(self):
        self.air = {"contact_r": 0, "contact_l": 0}
        self.last_foot = None

    def reset(self, **kwargs):
        self._reset_history()
        return self.env.reset(**kwargs)

    def contacts(self) -> dict:
        touching = floor_contacts(self.env)
        return {key: geom in touching for key, geom in FOOT_GEOMS.items()}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        shaped = self.shaped_reward(float(reward), np.asarray(action), info,
                                    self.contacts(), float(self.env.unwrapped.data.qpos[2]),
                                    terminated)
        return obs, shaped, terminated, truncated, info

    def shaped_reward(self, reward, action, info, contacts, torso_angle, terminated):
        t = self.terms
        if t["speed_cap"] is not None:
            forward = float(info["reward_forward"])
            reward += min(forward, t["speed_cap"]) - forward
        reward -= t["effort"] * float(np.square(action).sum())
        reward -= t["upright"] * torso_angle ** 2
        down = sum(contacts.values())
        if down == 0:
            reward -= t["flight"]
        elif down == 1:
            reward += t["single_support"]
        for foot, touching in contacts.items():
            if touching:
                if self.air[foot] >= t["min_air_steps"]:
                    if self.last_foot is not None and foot != self.last_foot:
                        reward += t["alternate"]
                    self.last_foot = foot
                self.air[foot] = 0
            else:
                self.air[foot] += 1
        if not terminated:
            reward += t["healthy_bonus"]
        return reward
