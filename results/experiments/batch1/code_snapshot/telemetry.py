"""
telemetry.py - step-by-step records of a Walker2d-v5 episode.

Episodes are set up exactly as in evaluate.run_episode, so a replay with the same policy
and reset seed reproduces the saved evaluation result.
"""

from evaluate import fall_cause

# qpos indices 3..8 and the six actuators share this order (from walker2d_v5.xml)
JOINTS = ("thigh_r", "leg_r", "foot_r", "thigh_l", "leg_l", "foot_l")
FOOT_GEOMS = {"contact_r": "foot_geom", "contact_l": "foot_left_geom"}


def floor_contacts(env) -> set:
    """Names of the robot geoms currently touching the floor."""
    model, data = env.unwrapped.model, env.unwrapped.data
    touching = set()
    for i in range(data.ncon):
        contact = data.contact[i]
        names = {model.geom(contact.geom1).name, model.geom(contact.geom2).name}
        if "floor" in names:
            touching |= names - {"floor"}
    return touching


def state_record(env) -> dict:
    """Robot state. qpos = [x, torso height, torso angle (+ leans forward), 6 joints]."""
    data = env.unwrapped.data
    touching = floor_contacts(env)
    record = {
        "x_m": float(data.qpos[0]),
        "height_m": float(data.qpos[1]),
        "torso_angle_rad": float(data.qpos[2]),
        "vertical_velocity_mps": float(data.qvel[1]),
        "torso_angular_velocity_radps": float(data.qvel[2]),
        **{f"q_{name}_rad": float(data.qpos[3 + i]) for i, name in enumerate(JOINTS)},
        **{key: int(geom in touching) for key, geom in FOOT_GEOMS.items()},
        "other_body_contact": int(bool(touching - set(FOOT_GEOMS.values()))),
    }
    return record


def rollout(env, policy, seed: int, on_step=None):
    """
    Run one episode and return (steps, outcome).

    steps[0] is the reset state; steps[t] is the state after the t-th action.
    on_step(record), if given, is called for every entry (used to capture video frames).
    """
    obs, _ = env.reset(seed=seed)
    env.action_space.seed(seed)
    dt = float(env.unwrapped.dt)

    first = {"step": 0, "time_s": 0.0, **state_record(env), "x_velocity_mps": 0.0,
             "reward": 0.0, "forward_reward": 0.0, "survive_reward": 0.0,
             "control_cost": 0.0, "return": 0.0, **{f"a_{n}": 0.0 for n in JOINTS},
             "terminated": 0, "truncated": 0}
    steps = [first]
    if on_step:
        on_step(first)

    total, terminated, truncated = 0.0, False, False
    while not (terminated or truncated):
        action = policy(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total += float(reward)
        record = {
            "step": len(steps), "time_s": len(steps) * dt, **state_record(env),
            "x_velocity_mps": float(info["x_velocity"]),
            "reward": float(reward),
            "forward_reward": float(info["reward_forward"]),
            "survive_reward": float(info["reward_survive"]),
            "control_cost": -float(info["reward_ctrl"]),
            "return": total,
            **{f"a_{n}": float(action[i]) for i, n in enumerate(JOINTS)},
            "terminated": int(terminated), "truncated": int(truncated),
        }
        steps.append(record)
        if on_step:
            on_step(record)

    last = steps[-1]
    outcome = {
        "reset_seed": seed,
        "reward": total,
        "length": len(steps) - 1,
        "distance_m": last["x_m"] - first["x_m"],
        "fell": int(terminated),
        "fall_cause": fall_cause(env, terminated, last["height_m"], last["torso_angle_rad"]),
    }
    return steps, outcome
