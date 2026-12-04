"""
gait.py - how a Walker2d policy moves, measured from step records (see telemetry.py).

Walking, as opposed to hopping or running, keeps a foot on the ground almost all the time
and has the two feet take turns. The thresholds below are OUR definition. They were fixed
on 1 Dec 2026, before any reward-shaping run had finished, and are applied to every policy.
"""

import numpy as np

import telemetry

MIN_AIR_STEPS = 5        # a touchdown counts only after this many steps off the floor
WALKING = dict(
    max_flight_fraction=0.10,        # almost no moment with both feet off the floor
    min_alternation_fraction=0.80,   # touchdowns switch between left and right
    min_touchdowns_per_foot=5,
    min_distance_m=3.0,              # over a full 8 s episode
    min_episode_steps=1000,          # the whole episode must be survived (time limit reached)
    max_thigh_correlation=0.0,       # thighs move against each other, not together
)


def touchdowns(contact, min_air=MIN_AIR_STEPS) -> list:
    """Step indices where a foot lands after at least min_air steps in the air."""
    found, air = [], 0
    for i, on in enumerate(contact):
        if on:
            if air >= min_air:
                found.append(i)
            air = 0
        else:
            air += 1
    return found


def touchdown_order(right_events, left_events):
    """Feet in order of landing, and how many landings were both feet in the same step.

    A two-footed landing has no order, so it is left out of the sequence instead of being
    sorted arbitrarily: sorting it would make every hop look like perfect alternation.
    """
    both = set(right_events) & set(left_events)
    events = sorted([(i, "r") for i in right_events if i not in both]
                    + [(i, "l") for i in left_events if i not in both])
    return [foot for _, foot in events], len(both)


def correlation(a, b) -> float:
    if len(a) < 3 or np.std(a) < 1e-8 or np.std(b) < 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def metrics(steps, outcome) -> dict:
    """steps and outcome as returned by telemetry.rollout."""
    body = steps[1:]
    right = np.array([s["contact_r"] for s in body])
    left = np.array([s["contact_l"] for s in body])
    order, simultaneous = touchdown_order(touchdowns(right), touchdowns(left))
    switches = sum(a != b for a, b in zip(order, order[1:]))
    actions = np.array([[s[f"a_{n}"] for n in telemetry.JOINTS] for s in body])
    duration = body[-1]["time_s"]
    result = {
        "flight_fraction": float(((right == 0) & (left == 0)).mean()),
        "single_support_fraction": float(((right + left) == 1).mean()),
        "double_support_fraction": float(((right == 1) & (left == 1)).mean()),
        "right_contact_fraction": float(right.mean()),
        "left_contact_fraction": float(left.mean()),
        "right_touchdowns": len(touchdowns(right)),
        "left_touchdowns": len(touchdowns(left)),
        "touchdowns_per_s": (len(order) + 2 * simultaneous) / duration,
        "alternation_fraction": (switches / (len(order) - 1) if len(order) > 1
                                 else float("nan")),
        "thigh_correlation": correlation([s["q_thigh_r_rad"] for s in body],
                                         [s["q_thigh_l_rad"] for s in body]),
        "mean_torso_angle_rad": float(np.mean([s["torso_angle_rad"] for s in body])),
        "mean_squared_action": float(np.square(actions).sum(1).mean()),
        "saturated_action_fraction": float((np.abs(actions) >= 0.99).mean()),
        "other_body_contact_fraction": float(np.mean([s["other_body_contact"]
                                                      for s in body])),
    }
    result["walking_like"] = int(is_walking(result, outcome))
    return result


def is_walking(m: dict, outcome: dict) -> bool:
    return bool(
        not outcome["fell"]
        and outcome["length"] >= WALKING["min_episode_steps"]
        and m["flight_fraction"] <= WALKING["max_flight_fraction"]
        and m["alternation_fraction"] >= WALKING["min_alternation_fraction"]
        and m["right_touchdowns"] >= WALKING["min_touchdowns_per_foot"]
        and m["left_touchdowns"] >= WALKING["min_touchdowns_per_foot"]
        and outcome["distance_m"] >= WALKING["min_distance_m"]
        and m["thigh_correlation"] <= WALKING["max_thigh_correlation"])
