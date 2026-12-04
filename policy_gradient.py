"""
policy_gradient.py - REINFORCE, REINFORCE with baseline and one-step actor-critic,
written from scratch in PyTorch following course lecture 05 (policy-based methods).

  reinforce           p27   theta <- theta + a * sum_t gamma^t * G_t * grad ln pi(a_t|s_t)
  reinforce_baseline  p28-29  G_t is replaced by (G_t - V_w(s_t));
                              w <- w + a_w * sum_t (G_t - V_w(s_t)) * grad V_w(s_t)
  actor_critic        p30-31  after every step:
                              delta = r + gamma * V_w(s') - V_w(s)
                              w     <- w + b * delta * grad V_w(s)
                              theta <- theta + a * d * delta * grad ln pi(a|s);  d <- gamma * d

Gaussian policy (p9): the mean is a neural network of the state. The standard deviation
is a learned parameter that does not depend on the state (constant features).

Practical choices that the lecture does not prescribe (identical for all three methods):
  * Adam is used instead of plain gradient steps.
  * log standard deviation is kept inside [-2.5, 0.5].
  * Output layers start with small weights.
  * By default observations and rewards are NOT normalized.
A terminated state has value 0. A time-limit truncation still bootstraps V(s').

Optional improvements (all OFF by default, so the defaults reproduce batch1; see
variants.py for the named configurations that switch them on):
  obs_norm         normalize observations with running mean and variance
  tanh_mean        keep the policy mean inside (-1, 1)
  reward_scale     multiply rewards used for learning (never for evaluation)
  discount_weight  False drops the gamma^t factor in the actor update
  batch_steps      REINFORCE: update once per batch of whole episodes of this many steps
  adv_norm         REINFORCE: divide by the batch standard deviation; with a baseline the
                   mean is also removed. Without a baseline the mean is NOT removed,
                   because that would act as a baseline.
  critic_epochs    REINFORCE with baseline: passes of minibatch critic updates per batch
"""

import gymnasium as gym
import numpy as np
import torch
from torch import nn

VARIANTS = ("reinforce", "reinforce_baseline", "actor_critic")

HPARAMS = dict(gamma=0.99, actor_lr=3e-4, critic_lr=1e-3, hidden=(64, 64),
               init_log_std=-0.5, log_std_bounds=(-2.5, 0.5), optimizer="Adam",
               obs_norm=False, tanh_mean=False, reward_scale=1.0, discount_weight=True,
               batch_steps=0, adv_norm=False, critic_epochs=0, critic_minibatch=64)


class RunningNorm:
    """Running mean and variance of observations (parallel-variance update)."""

    CLIP = 10.0

    def __init__(self, size: int):
        self.mean = np.zeros(size)
        self.var = np.ones(size)
        self.count = 0

    def update(self, batch) -> None:
        batch = np.atleast_2d(np.asarray(batch, dtype=np.float64))
        n = batch.shape[0]
        total = self.count + n
        delta = batch.mean(0) - self.mean
        m2 = (self.var * self.count if self.count else 0.0) + batch.var(0) * n
        self.var = (m2 + delta ** 2 * self.count * n / total) / total
        self.mean = self.mean + delta * n / total
        self.count = total

    def __call__(self, obs) -> np.ndarray:
        scaled = (np.asarray(obs, dtype=np.float64) - self.mean) / np.sqrt(self.var + 1e-8)
        return np.clip(scaled, -self.CLIP, self.CLIP).astype(np.float32)

    def state(self) -> dict:
        return {"mean": torch.tensor(self.mean), "var": torch.tensor(self.var),
                "count": int(self.count)}

    def load(self, state: dict) -> None:
        self.mean, self.var = state["mean"].numpy().copy(), state["var"].numpy().copy()
        self.count = int(state["count"])


def mlp(inputs: int, outputs: int, hidden, output_gain: float) -> nn.Sequential:
    layers, size = [], inputs
    for width in hidden:
        linear = nn.Linear(size, width)
        nn.init.orthogonal_(linear.weight, gain=np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        size = width
    last = nn.Linear(size, outputs)
    nn.init.orthogonal_(last.weight, gain=output_gain)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


class GaussianPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(64, 64), init_log_std=-0.5,
                 log_std_bounds=(-2.5, 0.5), tanh_mean=False):
        super().__init__()
        self.mean = mlp(obs_dim, act_dim, hidden, output_gain=0.01)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(init_log_std)))
        self.log_std_bounds = tuple(log_std_bounds)
        self.tanh_mean = bool(tanh_mean)

    def distribution(self, obs):
        std = self.log_std.clamp(*self.log_std_bounds).exp()
        mean = self.mean(obs)
        if self.tanh_mean:
            mean = torch.tanh(mean)
        return torch.distributions.Normal(mean, std, validate_args=False)

    def log_prob(self, obs, action):
        return self.distribution(obs).log_prob(action).sum(-1)


def returns_to_go(rewards, gamma: float) -> np.ndarray:
    """G_t = R_{t+1} + gamma * G_{t+1}  (lecture 05, p27)."""
    out, running = np.zeros(len(rewards)), 0.0
    for t in range(len(rewards) - 1, -1, -1):
        running = rewards[t] + gamma * running
        out[t] = running
    return out


def to_tensor(x) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32)


def act_with(policy: GaussianPolicy, low, high, deterministic: bool, normalizer=None):
    """Return policy(obs) -> action clipped to the environment's bounds."""
    def act(obs):
        if normalizer is not None:
            obs = normalizer(obs)
        with torch.no_grad():
            dist = policy.distribution(to_tensor(obs))
            action = dist.mean if deterministic else dist.sample()
        return np.clip(action.numpy(), low, high)
    return act


class PolicyGradientLearner:
    extension = ".pt"

    def __init__(self, variant: str, env_id: str, seed: int, hparams: dict = None):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'")
        self.variant, self.env_id, self.seed = variant, env_id, seed
        self.h = {**HPARAMS, **(hparams or {})}
        torch.manual_seed(seed)
        self.env = gym.make(env_id)
        self.obs_dim = self.env.observation_space.shape[0]
        self.act_dim = self.env.action_space.shape[0]
        self.low, self.high = self.env.action_space.low, self.env.action_space.high
        self.policy_net = GaussianPolicy(self.obs_dim, self.act_dim, self.h["hidden"],
                                         self.h["init_log_std"], self.h["log_std_bounds"],
                                         self.h["tanh_mean"])
        self.normalizer = RunningNorm(self.obs_dim) if self.h["obs_norm"] else None
        self.actor_opt = torch.optim.Adam(self.policy_net.parameters(), lr=self.h["actor_lr"])
        self.critic = self.critic_opt = None
        if variant != "reinforce":
            self.critic = mlp(self.obs_dim, 1, self.h["hidden"], output_gain=1.0)
            self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.h["critic_lr"])
        self.step, self.episode = 0, 0

    def describe(self) -> dict:
        return {"implementation": "from scratch (PyTorch)", "variant": self.variant, **self.h}

    # -- training ---------------------------------------------------------
    def _reset(self):
        # One seed per training episode makes resuming at an episode boundary exact
        obs, _ = self.env.reset(seed=self.seed * 1_000_000 + self.episode)
        return obs

    def _sample(self, obs):
        with torch.no_grad():
            return self.policy_net.distribution(to_tensor(obs)).sample()

    def _env_step(self, action):
        return self.env.step(np.clip(action.numpy(), self.low, self.high))

    def _reinforce_episode(self):
        gamma = self.h["gamma"]
        obs, done = self._reset(), False
        states, actions, rewards = [], [], []
        while not done:
            action = self._sample(obs)
            states.append(obs)
            actions.append(action)
            obs, reward, terminated, truncated, _ = self._env_step(action)
            rewards.append(float(reward))
            done = terminated or truncated
        self.update_from_episode(to_tensor(states), torch.stack(actions), rewards, gamma)
        return float(np.sum(rewards)), len(rewards)

    def _input(self, obs):
        """Observation as the networks see it."""
        return obs if self.normalizer is None else self.normalizer(obs)

    def _collect_batch(self, recorder) -> None:
        """Improved REINFORCE: whole episodes until batch_steps, then one update."""
        gamma, scale = self.h["gamma"], self.h["reward_scale"]
        raw, states, actions, returns, discounts, collected = [], [], [], [], [], 0
        while collected < self.h["batch_steps"]:
            obs, done = self._reset(), False
            rewards = []
            while not done:
                seen = self._input(obs)
                action = self._sample(seen)
                raw.append(obs)
                states.append(seen)
                actions.append(action)
                obs, reward, terminated, truncated, _ = self._env_step(action)
                rewards.append(float(reward))
                done = terminated or truncated
            returns.extend(returns_to_go([r * scale for r in rewards], gamma))
            discounts.extend(gamma ** t for t in range(len(rewards)))
            collected += len(rewards)
            self.step += len(rewards)
            self.episode += 1
            recorder.episode_end(self.step, float(np.sum(rewards)), len(rewards))
        self.update_from_batch(to_tensor(states), torch.stack(actions), to_tensor(returns),
                               to_tensor(discounts))
        if self.normalizer is not None:   # after the update, so log-probs stay consistent
            self.normalizer.update(raw)

    def update_from_batch(self, states, actions, returns, discounts) -> None:
        target = returns
        if self.critic is not None:
            with torch.no_grad():                        # baseline before its update
                target = returns - self.critic(states).squeeze(-1)
        if self.h["adv_norm"]:
            if self.critic is not None:
                target = target - target.mean()
            target = target / (target.std() + 1e-8)
        weight = discounts if self.h["discount_weight"] else torch.ones_like(discounts)
        actor_loss = -(weight * target * self.policy_net.log_prob(states, actions)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        if self.critic is not None:
            size = self.h["critic_minibatch"]
            for _ in range(max(1, self.h["critic_epochs"])):
                for index in torch.randperm(len(returns)).split(size):
                    error = self.critic(states[index]).squeeze(-1) - returns[index]
                    self.critic_opt.zero_grad()
                    (0.5 * error.pow(2).mean()).backward()
                    self.critic_opt.step()

    def update_from_episode(self, states, actions, rewards, gamma):
        """One REINFORCE update (with or without baseline) from a complete episode."""
        returns = to_tensor(returns_to_go(rewards, gamma))
        discount = gamma ** torch.arange(len(rewards), dtype=torch.float32)
        target = returns
        if self.critic is not None:
            values = self.critic(states).squeeze(-1)
            target = returns - values.detach()           # baseline before its update
            critic_loss = 0.5 * (returns - values).pow(2).sum()
            self.critic_opt.zero_grad()
            critic_loss.backward()
            self.critic_opt.step()
        actor_loss = -(discount * target * self.policy_net.log_prob(states, actions)).sum()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()

    def update_one_step(self, obs, action, reward, next_obs, terminated, discount):
        """One-step actor-critic update (lecture 05, p31). Returns the TD error delta."""
        gamma = self.h["gamma"]
        state = to_tensor(obs)
        with torch.no_grad():
            next_value = 0.0 if terminated else self.critic(to_tensor(next_obs)).item()
        value = self.critic(state).squeeze(-1)
        delta = reward + gamma * next_value - value
        self.critic_opt.zero_grad()
        (0.5 * delta.pow(2)).backward()
        self.critic_opt.step()
        actor_loss = -discount * delta.detach() * self.policy_net.log_prob(state, action)
        self.actor_opt.zero_grad()
        actor_loss.backward()
        self.actor_opt.step()
        return float(delta.detach())

    def _actor_critic_episode(self):
        obs, done, discount = self._reset(), False, 1.0
        total, length = 0.0, 0
        while not done:
            if self.normalizer is not None:
                self.normalizer.update(obs)
            seen = self._input(obs)
            action = self._sample(seen)
            next_obs, reward, terminated, truncated, _ = self._env_step(action)
            self.update_one_step(seen, action, float(reward) * self.h["reward_scale"],
                                 self._input(next_obs), terminated,
                                 discount if self.h["discount_weight"] else 1.0)
            discount *= self.h["gamma"]
            obs, done = next_obs, terminated or truncated
            total += float(reward)
            length += 1
        return total, length

    def train(self, total_steps: int, recorder) -> None:
        """Train until at least total_steps; hooks run only between episodes."""
        run_episode = (self._actor_critic_episode if self.variant == "actor_critic"
                       else self._reinforce_episode)
        batched = self.variant != "actor_critic" and self.h["batch_steps"] > 0
        while self.step < total_steps:
            recorder.boundary(self.step)
            if batched:
                self._collect_batch(recorder)
                continue
            reward, length = run_episode()
            self.step += length
            self.episode += 1
            recorder.episode_end(self.step, reward, length)

    # -- policies and files ------------------------------------------------
    def policy(self, deterministic: bool = True):
        return act_with(self.policy_net, self.low, self.high, deterministic,
                        self.normalizer)

    def _model_dict(self):
        return {"tanh_mean": self.h["tanh_mean"],
                "obs_norm": None if self.normalizer is None else self.normalizer.state(),
                "algo": self.variant, "env_id": self.env_id, "seed": self.seed,
                "timesteps": self.step, "obs_dim": self.obs_dim, "act_dim": self.act_dim,
                "hidden": list(self.h["hidden"]),
                "log_std_bounds": list(self.h["log_std_bounds"]),
                "policy": self.policy_net.state_dict(),
                "critic": None if self.critic is None else self.critic.state_dict()}

    def save_model(self, path: str) -> None:
        with open(path, "xb") as f:
            torch.save(self._model_dict(), f)

    def save_state(self, folder: str) -> None:
        state = {"model": self._model_dict(), "actor_opt": self.actor_opt.state_dict(),
                 "critic_opt": None if self.critic is None else self.critic_opt.state_dict(),
                 "torch_rng": torch.get_rng_state(), "step": self.step,
                 "episode": self.episode}
        torch.save(state, f"{folder}/state.pt")

    def load_state(self, folder: str, resume_index: int = 0) -> None:
        state = torch.load(f"{folder}/state.pt", map_location="cpu", weights_only=True)
        self.policy_net.load_state_dict(state["model"]["policy"])
        if self.normalizer is not None:
            self.normalizer.load(state["model"]["obs_norm"])
        self.actor_opt.load_state_dict(state["actor_opt"])
        if self.critic is not None:
            self.critic.load_state_dict(state["model"]["critic"])
            self.critic_opt.load_state_dict(state["critic_opt"])
        torch.set_rng_state(state["torch_rng"])
        self.step, self.episode = state["step"], state["episode"]


def load_policy(path: str, deterministic: bool = True):
    """Load a saved model for evaluation. Returns (policy, info)."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    net = GaussianPolicy(data["obs_dim"], data["act_dim"], data["hidden"],
                         log_std_bounds=data["log_std_bounds"],
                         tanh_mean=data.get("tanh_mean", False))
    net.load_state_dict(data["policy"])
    env = gym.make(data["env_id"])
    low, high = env.action_space.low, env.action_space.high
    env.close()
    normalizer = None
    if data.get("obs_norm"):
        normalizer = RunningNorm(data["obs_dim"])
        normalizer.load(data["obs_norm"])
    return (act_with(net, low, high, deterministic, normalizer),
            {"training_seed": data["seed"], "training_timesteps": data["timesteps"]})
