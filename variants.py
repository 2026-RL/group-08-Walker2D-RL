"""
variants.py - every named configuration beyond the batch1 defaults.

  python train.py --algo ddqn --variant ddqn_a64_norm --seed 42 --run-name my_run

Keys:
  algo       algorithm the variant belongs to
  hparams    overrides of the learner's default settings
  normalize  SB3 only: VecNormalize for observations and training rewards
  n_envs     SB3 only: number of environment copies in one process
  levels     DQN / Double DQN only: torque levels per joint
  linear_lr  SB3 only: learning rate falls linearly to zero over training
  shaping    SB3 only: training-only reward terms (see shaping.py)
"""

# ---- Policy gradient (our code) ---------------------------------------------------------
_RB = dict(obs_norm=True, batch_steps=4000, adv_norm=True, critic_epochs=10,
           actor_lr=3e-3, critic_lr=3e-3)
_R = dict(obs_norm=True, batch_steps=4000, adv_norm=True, actor_lr=3e-3)
_AC = dict(obs_norm=True, tanh_mean=True)

VARIANTS = {
    "rb_critic": dict(algo="reinforce_baseline",
                      hparams=dict(obs_norm=True, batch_steps=1, critic_epochs=10)),
    "rb_batch": dict(algo="reinforce_baseline", hparams=dict(_RB)),
    "rb_batch_nodisc": dict(algo="reinforce_baseline",
                            hparams=dict(_RB, discount_weight=False)),
    "rb_batch_small": dict(algo="reinforce_baseline",
                           hparams=dict(_RB, batch_steps=2000, actor_lr=1e-3,
                                        discount_weight=False)),
    "r_batch": dict(algo="reinforce", hparams=dict(_R)),
    "r_batch_nodisc": dict(algo="reinforce", hparams=dict(_R, discount_weight=False)),
    "ac_bounded": dict(algo="actor_critic", hparams=dict(_AC, actor_lr=1e-4)),
    "ac_bounded_slow": dict(algo="actor_critic", hparams=dict(_AC, actor_lr=3e-5)),
    "ac_scaled": dict(algo="actor_critic",
                      hparams=dict(_AC, actor_lr=3e-5, reward_scale=0.1,
                                   discount_weight=False)),
    # ---- A2C --------------------------------------------------------------------------
    "a2c_norm8": dict(algo="a2c", normalize=True, n_envs=8, hparams={}),
    "a2c_smallstd": dict(algo="a2c", normalize=True, n_envs=8, linear_lr=True,
                         hparams=dict(learning_rate=9.6e-4, n_steps=8, gae_lambda=0.9,
                                      vf_coef=0.4, policy_kwargs=dict(
                                          log_std_init=-2.0, ortho_init=False))),
    "a2c_long_rollout": dict(algo="a2c", normalize=True, n_envs=8,
                             hparams=dict(learning_rate=3e-4, n_steps=32, gae_lambda=0.95,
                                          normalize_advantage=True)),
    # ---- PPO --------------------------------------------------------------------------
    "ppo_decay": dict(algo="ppo", normalize=True, linear_lr=True, hparams={}),
    "ppo_8env": dict(algo="ppo", normalize=True, n_envs=8, linear_lr=True,
                     hparams=dict(n_steps=512, batch_size=256)),
    "ppo_smallstep": dict(algo="ppo", normalize=True,
                          hparams=dict(n_steps=512, batch_size=64, n_epochs=20,
                                       learning_rate=5e-5, clip_range=0.1,
                                       ent_coef=5e-4, max_grad_norm=1.0)),
    "ppo_gamma995": dict(algo="ppo", normalize=True, linear_lr=True,
                         hparams=dict(gamma=0.995)),
    "ppo_lowstd": dict(algo="ppo", normalize=True, linear_lr=True,
                       hparams=dict(policy_kwargs=dict(
                           net_arch=dict(pi=[64, 64], vf=[64, 64]),
                           log_std_init=-1.0))),
    # ---- tabular ----------------------------------------------------------------------
    "q_long": dict(algo="q_learning", hparams={}),
    "q_visit": dict(algo="q_learning", hparams=dict(alpha_power=0.6)),
    "sarsa_long": dict(algo="sarsa", hparams={}),
    "sarsa_visit": dict(algo="sarsa", hparams=dict(alpha_power=0.6)),
}

# ---- DQN and Double DQN: identical variants, so only the target differs -----------------
_STABLE = dict(learning_rate=1e-4)
for _name in ("dqn", "ddqn"):
    VARIANTS[f"{_name}_a64"] = dict(algo=_name, levels=(-0.5, 0.5), hparams=dict(_STABLE))
    VARIANTS[f"{_name}_a64_norm"] = dict(algo=_name, levels=(-0.5, 0.5), normalize=True,
                                         hparams=dict(_STABLE))
    VARIANTS[f"{_name}_a729_norm"] = dict(algo=_name, levels=(-1.0, 0.0, 1.0),
                                          normalize=True, hparams=dict(_STABLE))
    # second round, against the Q-value growth seen at 500k (see experiments/README.md)
    _soft = dict(_STABLE, tau=0.005, target_update_interval=1)
    for _suffix, _h in (("soft", _soft), ("nstep3", dict(_STABLE, n_steps=3)),
                        ("stable", dict(_soft, n_steps=3, gamma=0.98))):
        VARIANTS[f"{_name}_a64_norm_{_suffix}"] = dict(
            algo=_name, levels=(-0.5, 0.5), normalize=True, hparams=_h)


# ---- Reward shaping (training only), on the PPO setting chosen by screening ---------------
# Each condition ADDS to the previous one, so the ablation shows what each group of terms
# does. "healthy3" is a separate reward-hacking probe: it pays 3 instead of 1 per healthy
# step and nothing else, to see whether the agent learns to just stay up.
_PPO_BASE = dict(VARIANTS["ppo_decay"])
_EFFORT = dict(effort=0.05, upright=0.5)
_NOFLIGHT = dict(_EFFORT, flight=1.0, speed_cap=1.5)
_WALK = dict(_NOFLIGHT, single_support=0.25, alternate=5.0)
for _name, _terms in (("shape_effort", _EFFORT), ("shape_noflight", _NOFLIGHT),
                      ("shape_walk", _WALK), ("probe_healthy3", dict(healthy_bonus=2.0))):
    VARIANTS[_name] = dict(_PPO_BASE, shaping=_terms)


def get(name: str, algo: str) -> dict:
    if name not in VARIANTS:
        raise SystemExit(f"[error] Unknown variant '{name}'")
    spec = VARIANTS[name]
    if spec["algo"] != algo:
        raise SystemExit(f"[error] Variant '{name}' is for {spec['algo']}, not {algo}")
    return spec
