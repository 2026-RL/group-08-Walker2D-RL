"""
tabular.py - Q-learning and SARSA (course lecture 04, p19-31) on a heavily reduced
version of Walker2d-v5.

A table over the full 17 continuous observations and 6 continuous actions is impossible,
so this experiment keeps a few observations, bins them coarsely, and lets each leg take
one of 3 commands applied to all three of its joints:

  states   torso height (3) x torso angle (6) x torso angular velocity (4)
           x forward velocity (4) x thigh angle difference (3)
           x right knee (2) x left knee (2)                           = 3,456
  actions  right leg {-1, 0, +1} x left leg {-1, 0, +1}               = 9

This throws away information (joint velocities, ankles, and detail inside every bin), so
the discrete problem is no longer Markov. Weak results are an expected, useful finding.
The environment itself is unchanged and evaluation uses the original reward.

  Q-learning (off-policy): target = r + gamma * max_a' Q(s', a')
  SARSA      (on-policy):  target = r + gamma * Q(s', a')   with a' the action taken next
"""

import gymnasium as gym
import numpy as np

VARIANTS = ("q_learning", "sarsa")

HPARAMS = dict(alpha=0.1, gamma=0.99, epsilon_start=1.0, epsilon_end=0.05,
               epsilon_fraction=0.3,
               # 0 = constant alpha (batch1). Otherwise the step size of each state-action
               # pair is max(alpha_min, 1 / visits^alpha_power).
               alpha_power=0.0, alpha_min=0.02)

# (name, function of the 17-value observation, bin edges)
FEATURES = (
    ("torso_height", lambda o: o[0], (1.0, 1.15)),
    ("torso_angle", lambda o: o[1], (-0.2, 0.0, 0.2, 0.4, 0.6)),
    ("torso_angular_velocity", lambda o: o[10], (-1.0, 0.0, 1.0)),
    ("forward_velocity", lambda o: o[8], (0.0, 0.5, 1.5)),
    ("thigh_difference", lambda o: o[2] - o[5], (-0.2, 0.2)),
    ("right_knee", lambda o: o[3], (-0.3,)),
    ("left_knee", lambda o: o[6], (-0.3,)),
)
SHAPE = tuple(len(edges) + 1 for _, _, edges in FEATURES)
N_STATES = int(np.prod(SHAPE))

# Joint order: thigh, leg, foot (right), then thigh, leg, foot (left)
ACTIONS = np.array([[r] * 3 + [l] * 3 for r in (-1, 0, 1) for l in (-1, 0, 1)],
                   dtype=np.float32)


def discretize(obs) -> int:
    index = [int(np.searchsorted(edges, read(obs))) for _, read, edges in FEATURES]
    return int(np.ravel_multi_index(index, SHAPE))


def greedy(q_row, rng) -> int:
    best = np.flatnonzero(q_row == q_row.max())
    return int(rng.choice(best))


def td_update(q, variant, state, action, reward, next_state, next_action, terminated,
              alpha, gamma) -> None:
    if terminated:
        bootstrap = 0.0
    elif variant == "q_learning":
        bootstrap = q[next_state].max()
    else:
        bootstrap = q[next_state, next_action]
    q[state, action] += alpha * (reward + gamma * bootstrap - q[state, action])


class TabularLearner:
    extension = ".npz"

    def __init__(self, variant: str, env_id: str, seed: int, total_steps: int,
                 hparams: dict = None):
        if variant not in VARIANTS:
            raise ValueError(f"Unknown variant '{variant}'")
        self.variant, self.env_id, self.seed = variant, env_id, seed
        self.total_steps = total_steps
        self.h = {**HPARAMS, **(hparams or {})}
        self.env = gym.make(env_id)
        self.q = np.zeros((N_STATES, len(ACTIONS)))
        self.visits = np.zeros(N_STATES, dtype=np.int64)
        self.pair_visits = np.zeros((N_STATES, len(ACTIONS)), dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.step, self.episode = 0, 0

    def describe(self) -> dict:
        return {"implementation": "from scratch (NumPy)", "variant": self.variant,
                "states": N_STATES, "actions": len(ACTIONS),
                "features": [{"name": n, "bin_edges": list(e)} for n, _, e in FEATURES],
                **self.h}

    def epsilon(self) -> float:
        h = self.h
        fraction = min(1.0, self.step / max(1, h["epsilon_fraction"] * self.total_steps))
        return h["epsilon_start"] + fraction * (h["epsilon_end"] - h["epsilon_start"])

    def _alpha(self, state, action) -> float:
        if not self.h["alpha_power"]:
            return self.h["alpha"]
        return max(self.h["alpha_min"],
                   float(self.pair_visits[state, action]) ** -self.h["alpha_power"])

    def _choose(self, state) -> int:
        if self.rng.random() < self.epsilon():
            return int(self.rng.integers(len(ACTIONS)))
        return greedy(self.q[state], self.rng)

    def train(self, total_steps: int, recorder) -> None:
        while self.step < total_steps:
            recorder.boundary(self.step)
            obs, _ = self.env.reset(seed=self.seed * 1_000_000 + self.episode)
            state = discretize(obs)
            action = self._choose(state)
            done, total, length = False, 0.0, 0
            while not done:
                obs, reward, terminated, truncated, _ = self.env.step(ACTIONS[action])
                next_state = discretize(obs)
                self.visits[state] += 1
                self.pair_visits[state, action] += 1
                self.step += 1
                next_action = self._choose(next_state)
                td_update(self.q, self.variant, state, action, float(reward), next_state,
                          next_action, terminated, self._alpha(state, action),
                          self.h["gamma"])
                if self.variant == "q_learning":
                    # off-policy: pick the next action from the updated table
                    next_action = self._choose(next_state)
                state, action = next_state, next_action
                done = terminated or truncated
                total += float(reward)
                length += 1
            self.episode += 1
            recorder.episode_end(self.step, total, length)

    def extra_summary(self) -> dict:
        return {"states_visited": int((self.visits > 0).sum()), "states_total": N_STATES}

    def policy(self, deterministic: bool = True):
        rng = np.random.default_rng(0)  # only used to break ties
        return lambda obs: ACTIONS[greedy(self.q[discretize(obs)], rng)]

    def _arrays(self):
        return {"q": self.q, "visits": self.visits, "pair_visits": self.pair_visits,
                "seed": self.seed,
                "timesteps": self.step, "episode": self.episode}

    def save_model(self, path: str) -> None:
        with open(path, "xb") as f:
            np.savez_compressed(f, **self._arrays())

    def save_state(self, folder: str) -> None:
        import json
        np.savez_compressed(f"{folder}/state.npz", **self._arrays())
        with open(f"{folder}/rng.json", "w", encoding="utf-8") as f:
            json.dump(self.rng.bit_generator.state, f)

    def load_state(self, folder: str, resume_index: int = 0) -> None:
        import json
        with np.load(f"{folder}/state.npz") as data:
            self.q, self.visits = data["q"].copy(), data["visits"].copy()
            if "pair_visits" in data:
                self.pair_visits = data["pair_visits"].copy()
            self.step, self.episode = int(data["timesteps"]), int(data["episode"])
        with open(f"{folder}/rng.json", encoding="utf-8") as f:
            self.rng.bit_generator.state = json.load(f)


def load_policy(path: str, deterministic: bool = True):
    with np.load(path) as data:
        q, seed, steps = data["q"].copy(), int(data["seed"]), int(data["timesteps"])
    rng = np.random.default_rng(0)
    return (lambda obs: ACTIONS[greedy(q[discretize(obs)], rng)],
            {"training_seed": seed, "training_timesteps": steps})
