"""
sb3_learner.py - Stable-Baselines3 algorithms behind the interface used by train.py.

model.learn() is called ONCE with the full budget (or the remaining budget on resume),
because SB3's schedules, including DQN exploration, depend on that total. Evaluation,
checkpoints and recovery happen in a callback at the start of a rollout.
"""

import os

import gymnasium as gym
import numpy as np
from stable_baselines3 import A2C, DQN, PPO, SAC, TD3
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from discrete import LEVELS, DiscreteTorques, DoubleDQN, action_table
from shaping import WalkingReward
from train_ppo import PPO_HPARAMS

CLASSES = {"ppo": PPO, "a2c": A2C, "sac": SAC, "td3": TD3, "dqn": DQN, "ddqn": DoubleDQN}
OFF_POLICY = ("sac", "td3", "dqn", "ddqn")
DISCRETE = ("dqn", "ddqn")

DQN_HPARAMS = dict(learning_rate=3e-4, buffer_size=100_000, learning_starts=10_000,
                   batch_size=128, train_freq=4, gradient_steps=1, gamma=0.99,
                   target_update_interval=1_000, exploration_fraction=0.2,
                   exploration_final_eps=0.05, policy_kwargs=dict(net_arch=[256, 256]))


def hyperparameters(algo: str, total_steps: int) -> dict:
    """Settings that differ from, or restate, SB3 defaults."""
    if algo == "ppo":
        return dict(PPO_HPARAMS)  # same settings as the original seed-42 run
    if algo == "a2c":
        return {}
    if algo == "sac":
        return dict(buffer_size=min(total_steps, 1_000_000), learning_starts=10_000)
    if algo == "td3":
        return dict(buffer_size=min(total_steps, 1_000_000), learning_starts=10_000)
    return dict(DQN_HPARAMS)


def make_env(algo: str, env_id: str, levels=LEVELS, shaping: dict = None):
    def init():
        env = gym.make(env_id)
        if shaping:
            # Monitor sits below the shaping wrapper, so logs keep the ORIGINAL reward
            env = WalkingReward(Monitor(env), **shaping)
            return DiscreteTorques(env, levels) if algo in DISCRETE else env
        if algo in DISCRETE:
            env = DiscreteTorques(env, levels)
        return Monitor(env)
    return init


def linear_schedule(start: float):
    """Value that falls linearly from `start` to 0 over training (SB3 convention)."""
    return lambda progress_remaining: start * progress_remaining


class _HookCallback(BaseCallback):
    def __init__(self, recorder):
        super().__init__()
        self.recorder = recorder

    def _on_rollout_start(self) -> None:
        # Safe point: all collected data is stored and no update is half done
        self.recorder.boundary(self.num_timesteps)

    def _on_step(self) -> bool:
        for info in self.locals["infos"]:
            if "episode" in info:
                self.recorder.episode_end(self.num_timesteps, float(info["episode"]["r"]),
                                          int(info["episode"]["l"]))
        self.recorder.heartbeat(self.num_timesteps)
        return True


class SB3Learner:
    extension = ".zip"

    def __init__(self, algo: str, env_id: str, seed: int, total_steps: int,
                 normalize: bool = False, device: str = "cpu", variant: dict = None):
        if algo not in CLASSES:
            raise ValueError(f"Unknown SB3 algorithm '{algo}'")
        variant = variant or {}
        if normalize and algo != "ppo" and not variant.get("normalize"):
            raise ValueError("--normalize is only supported for PPO (or via a variant)")
        self.algo, self.env_id, self.seed = algo, env_id, seed
        self.normalize, self.device = normalize, device
        self.variant = variant
        self.levels = tuple(variant.get("levels") or LEVELS)
        self.n_envs = int(variant.get("n_envs", 1))
        base, changes = hyperparameters(algo, total_steps), variant.get("hparams", {})
        self.h = {**base, **changes}
        if "policy_kwargs" in base and "policy_kwargs" in changes:
            self.h["policy_kwargs"] = {**base["policy_kwargs"], **changes["policy_kwargs"]}
        set_random_seed(seed)
        self.venv = DummyVecEnv([self._factory() for _ in range(self.n_envs)])
        if normalize:
            self.venv = VecNormalize(self.venv, norm_obs=True, norm_reward=True,
                                     clip_obs=10.0, gamma=self.h.get("gamma", 0.99))
        kwargs = dict(self.h)
        if variant.get("linear_lr"):
            default = {"a2c": 7e-4}.get(algo, 3e-4)
            kwargs["learning_rate"] = linear_schedule(self.h.get("learning_rate", default))
        if "policy_kwargs" in kwargs:
            kwargs["policy_kwargs"] = dict(kwargs["policy_kwargs"])
        if algo == "td3":
            n = self.venv.action_space.shape[0]
            kwargs["action_noise"] = NormalActionNoise(np.zeros(n), 0.1 * np.ones(n))
        self.model = CLASSES[algo]("MlpPolicy", self.venv, seed=seed, device=device,
                                   verbose=0, **kwargs)

    def _factory(self):
        return make_env(self.algo, self.env_id, self.levels, self.variant.get("shaping"))

    @property
    def step(self) -> int:
        return int(self.model.num_timesteps)

    def describe(self) -> dict:
        shown = dict(self.h)
        kwargs = shown.get("policy_kwargs")
        if kwargs and "activation_fn" in kwargs:
            shown["policy_kwargs"] = {**kwargs,
                                      "activation_fn": kwargs["activation_fn"].__name__}
        extra = {}
        if self.algo in DISCRETE:
            extra = {"action_levels": list(self.levels),
                     "discrete_actions": len(action_table(levels=self.levels))}
        if self.algo == "td3":
            extra = {"action_noise": "Normal(0, 0.1)"}
        if self.variant:
            extra.update(n_envs=self.n_envs, normalize=self.normalize,
                         linear_lr=bool(self.variant.get("linear_lr")),
                         shaping=self.variant.get("shaping"))
        return {"implementation": "Stable-Baselines3"
                + (" with custom Double DQN target" if self.algo == "ddqn" else ""),
                "settings_passed_to_sb3 (others are SB3 defaults)": shown, **extra}

    def train(self, total_steps: int, recorder) -> None:
        remaining = total_steps - self.step
        if remaining > 0:
            self.model.learn(total_timesteps=remaining, callback=_HookCallback(recorder),
                             reset_num_timesteps=False, log_interval=None)

    def policy(self, deterministic: bool = True):
        table = action_table(levels=self.levels) if self.algo in DISCRETE else None

        def act(obs):
            if self.normalize:
                obs = self.venv.normalize_obs(obs)  # uses statistics, does not update them
            action, _ = self.model.predict(obs, deterministic=deterministic)
            return action if table is None else table[int(action)]
        return act

    # -- files --------------------------------------------------------------
    def save_model(self, path: str) -> None:
        if os.path.exists(path):
            raise FileExistsError(path)
        self.model.save(path)
        if self.normalize:
            stats = os.path.splitext(path)[0] + ".vecnormalize.pkl"
            self.venv.save(stats)

    def save_state(self, folder: str) -> None:
        self.model.save(os.path.join(folder, "model.zip"))
        if self.normalize:
            self.venv.save(os.path.join(folder, "vecnormalize.pkl"))
        if self.algo in OFF_POLICY:
            self.model.save_replay_buffer(os.path.join(folder, "replay_buffer.pkl"))

    def load_state(self, folder: str, resume_index: int = 0) -> None:
        if self.normalize:
            base = DummyVecEnv([self._factory() for _ in range(self.n_envs)])
            self.venv = VecNormalize.load(os.path.join(folder, "vecnormalize.pkl"), base)
        self.model = CLASSES[self.algo].load(os.path.join(folder, "model.zip"),
                                             env=self.venv, device=self.device)
        if self.algo in OFF_POLICY:
            self.model.load_replay_buffer(os.path.join(folder, "replay_buffer.pkl"))
        # New random stream, so the resumed segment does not replay the first one
        new_seed = self.seed + 1000 * resume_index
        set_random_seed(new_seed)
        self.venv.seed(new_seed)
        self.model.action_space.seed(new_seed)
