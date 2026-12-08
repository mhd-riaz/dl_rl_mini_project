"""
RL Agents for Adaptive Learning Path Recommendation (Sessions 6-8).

Strictly uses Course Outline concepts:
- Session 6: Random Policy, Simple Heuristic Policy, Trajectory visualization & comparison.
- Session 7: MDPs, Value Functions V(s) & Q(s,a), Bellman Equations, Value Iteration (DP),
  Epsilon-Greedy Exploration, Fixed Epsilon vs Epsilon Decay.
- Session 8: Model-Free TD(0) Bootstrapping, Off-policy Tabular Q-Learning update rule,
  Convergence of Q-values, Learning curves & Episode rewards.
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.config import (
    MASTERY_THRESHOLD,
    MAX_EPISODE_STEPS,
    NUM_ACTIONS,
    NUM_MODES,
    NUM_TOPICS,
    PREREQ_READY_THRESHOLD,
    RANDOM_SEED,
    TOPICS,
)
from src.learning_env import (
    NUM_DISCRETE_STATES,
    AdaptiveLearningPathEnv,
    build_tabular_mdp_model,
)


@dataclass
class RLConfig:
    """Configurable RL hyperparameters grouped strictly by Course Outline Sessions 6-8."""

    # Group C: MDP & Exploration Strategy (Sessions 6-7)
    gamma: float = 0.95
    mastery_threshold: float = MASTERY_THRESHOLD
    max_steps: int = MAX_EPISODE_STEPS
    vi_theta: float = 1e-4
    vi_max_iters: int = 200
    epsilon_start: float = 1.0
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.996
    fixed_epsilon: float = 0.20

    # Group D: Tabular Q-Learning & TD(0) (Session 8)
    alpha: float = 0.15
    q_episodes: int = 1800


def select_random_action(rng: np.random.Generator) -> int:
    """Session 6: Uniform random baseline policy."""
    return int(rng.integers(0, NUM_ACTIONS))


def select_heuristic_action(mastery: np.ndarray, mastery_threshold: float = MASTERY_THRESHOLD) -> int:
    """
    Session 6: Simple prerequisite-aware heuristic policy.
    Selects the lowest-mastery unmastered topic whose prerequisites meet the readiness threshold.
    Recommends 'Study Concept' if mastery < 0.50, else 'Practice & Quiz'.
    """
    eligible: List[Tuple[float, int]] = []
    fallback: List[Tuple[float, int]] = []

    for t_id, topic in enumerate(TOPICS):
        m = float(mastery[t_id])
        if m >= mastery_threshold:
            continue
        prereqs = topic["prereqs"]
        min_p = 1.0 if not prereqs else float(np.min([mastery[p] for p in prereqs]))
        if min_p >= PREREQ_READY_THRESHOLD:
            eligible.append((m, t_id))
        else:
            fallback.append((m, t_id))

    if eligible:
        eligible.sort(key=lambda x: x[0])
        chosen_topic = eligible[0][1]
    elif fallback:
        fallback.sort(key=lambda x: x[0])
        chosen_topic = fallback[0][1]
    else:
        chosen_topic = int(np.argmin(mastery))

    mode = 0 if mastery[chosen_topic] < 0.50 else 1
    return chosen_topic * NUM_MODES + mode


def train_value_iteration(
    env: AdaptiveLearningPathEnv, cfg: RLConfig
) -> Dict[str, Any]:
    """
    Session 7: Value Iteration on the 729-state discretized MDP model.
    Uses Bellman Optimality Equation:
      V(s) <- max_a [ R(s,a) + gamma * (p_adv * V(s_adv) + (1 - p_adv) * V(s)) ]
    """
    next_s_adv, p_adv, exp_rew = build_tabular_mdp_model(
        env.ann_model, env.scaler, mastery_threshold=cfg.mastery_threshold
    )

    V = np.zeros(NUM_DISCRETE_STATES, dtype=np.float64)
    Q = np.zeros((NUM_DISCRETE_STATES, NUM_ACTIONS), dtype=np.float64)
    deltas: List[float] = []

    for _ in range(cfg.vi_max_iters):
        V_next_adv = V[next_s_adv]  # (729, 12)
        V_stay = V[:, None]         # (729, 1)
        Q = exp_rew + cfg.gamma * (p_adv * V_next_adv + (1.0 - p_adv) * V_stay)
        V_new = np.max(Q, axis=1)
        # Terminal goal state (728 = all topics at bin 2) has value 0
        V_new[-1] = 0.0
        delta = float(np.max(np.abs(V_new - V)))
        deltas.append(delta)
        V = V_new
        if delta < cfg.vi_theta:
            break

    policy = np.argmax(Q, axis=1).astype(np.int32)
    return {
        "V": V,
        "Q": Q,
        "policy": policy,
        "deltas": deltas,
        "iterations": len(deltas),
    }


def train_tabular_q_learning(
    env: AdaptiveLearningPathEnv,
    cfg: RLConfig,
    use_decay: bool = True,
    train_profile_indices: Optional[np.ndarray] = None,
    seed: int = RANDOM_SEED,
) -> Dict[str, Any]:
    """
    Session 8: Model-Free Off-Policy TD(0) Tabular Q-Learning.
    Update rule:
      Q(s, a) <- Q(s, a) + alpha * [ r + gamma * max_{a'} Q(s', a') - Q(s, a) ]
    Supports both decaying epsilon and fixed epsilon (Session 7 comparison).
    """
    rng = np.random.default_rng(seed)
    Q = np.zeros((NUM_DISCRETE_STATES, NUM_ACTIONS), dtype=np.float64)

    eps = cfg.epsilon_start if use_decay else cfg.fixed_epsilon
    episode_rewards: List[float] = []
    episode_steps: List[int] = []
    episode_success: List[int] = []
    mean_max_q_history: List[float] = []
    q_delta_history: List[float] = []
    eps_history: List[float] = []

    n_profiles = len(env.profiles_df)

    for ep in range(cfg.q_episodes):
        if train_profile_indices is not None:
            p_idx = int(train_profile_indices[rng.integers(0, len(train_profile_indices))])
        else:
            p_idx = int(rng.integers(0, n_profiles))

        _, info = env.reset(options={"profile_idx": p_idx})
        state = info["discrete_state"]

        ep_reward = 0.0
        max_td_delta = 0.0
        done = False

        while not done:
            if rng.random() < eps:
                action = int(rng.integers(0, NUM_ACTIONS))
            else:
                # Break ties randomly among max Q actions
                q_row = Q[state]
                best_actions = np.flatnonzero(q_row == np.max(q_row))
                action = int(rng.choice(best_actions))

            _, reward, terminated, truncated, step_info = env.step(action)
            next_state = step_info["discrete_state"]
            done = terminated or truncated

            td_target = reward if terminated else reward + cfg.gamma * float(np.max(Q[next_state]))
            td_error = td_target - Q[state, action]
            Q[state, action] += cfg.alpha * td_error

            max_td_delta = max(max_td_delta, abs(float(td_error)))
            ep_reward += reward
            state = next_state

        episode_rewards.append(float(ep_reward))
        episode_steps.append(int(env.steps))
        episode_success.append(1 if terminated else 0)
        mean_max_q_history.append(float(np.mean(np.max(Q, axis=1))))
        q_delta_history.append(float(max_td_delta))
        eps_history.append(float(eps))

        if use_decay:
            eps = max(cfg.epsilon_min, eps * cfg.epsilon_decay)

    return {
        "Q": Q,
        "policy": np.argmax(Q, axis=1).astype(np.int32),
        "episode_rewards": episode_rewards,
        "episode_steps": episode_steps,
        "episode_success": episode_success,
        "mean_max_q_history": mean_max_q_history,
        "q_delta_history": q_delta_history,
        "eps_history": eps_history,
    }


def evaluate_policy(
    env: AdaptiveLearningPathEnv,
    policy_name: str,
    policy_fn: Any,
    test_profile_indices: np.ndarray,
    seed: int = RANDOM_SEED + 100,
) -> Dict[str, Any]:
    """Evaluate any policy deterministically across held-out test learner profiles."""
    returns: List[float] = []
    steps_list: List[int] = []
    success_list: List[int] = []
    violation_rates: List[float] = []
    final_masteries: List[float] = []

    for i, p_idx in enumerate(test_profile_indices):
        _, info = env.reset(seed=seed + i, options={"profile_idx": int(p_idx)})
        ep_ret = 0.0
        violations = 0
        done = False

        while not done:
            action = policy_fn(env, info)
            _, reward, terminated, truncated, info = env.step(action)
            ep_ret += reward
            if info["prereq_violated"]:
                violations += 1
            done = terminated or truncated

        returns.append(float(ep_ret))
        steps_list.append(int(env.steps))
        success_list.append(1 if terminated else 0)
        violation_rates.append(violations / max(1, env.steps))
        final_masteries.append(float(np.mean(env.mastery)))

    return {
        "policy": policy_name,
        "mean_return": round(float(np.mean(returns)), 3),
        "std_return": round(float(np.std(returns)), 3),
        "completion_rate_pct": round(float(np.mean(success_list) * 100.0), 2),
        "mean_steps": round(float(np.mean(steps_list)), 2),
        "prereq_violation_rate_pct": round(float(np.mean(violation_rates) * 100.0), 2),
        "mean_final_mastery_pct": round(float(np.mean(final_masteries) * 100.0), 2),
    }


def rollout_single_learner(
    env: AdaptiveLearningPathEnv,
    policy_name: str,
    policy_fn: Any,
    profile: Optional[Dict[str, Any]] = None,
    profile_idx: Optional[int] = None,
    seed: int = RANDOM_SEED + 999,
) -> Dict[str, Any]:
    """Run one complete episode and record step-by-step adaptive trajectory."""
    options: Dict[str, Any] = {}
    if profile is not None:
        options["custom_profile"] = profile
    elif profile_idx is not None:
        options["profile_idx"] = profile_idx

    _, info = env.reset(seed=seed, options=options)
    init_mastery = info["mastery"].copy().tolist()
    init_readiness = info["ann_readiness"].copy().tolist()

    trajectory: List[Dict[str, Any]] = []
    cum_return = 0.0
    done = False

    while not done:
        action = policy_fn(env, info)
        _, reward, terminated, truncated, info = env.step(action)
        cum_return += reward
        done = terminated or truncated
        trajectory.append(
            {
                "step": int(env.steps),
                "action_id": int(action),
                "topic_id": int(info["topic_id"]),
                "topic_code": info["topic_code"],
                "topic_name": info["topic_name"],
                "mode": info["mode"],
                "old_mastery": info["old_mastery"],
                "new_mastery": info["new_mastery"],
                "gain": info["gain"],
                "ann_readiness": info["ann_readiness"],
                "prereq_violated": bool(info["prereq_violated"]),
                "reward": round(float(reward), 4),
                "cum_return": round(float(cum_return), 4),
                "mastery_snapshot": [round(float(x), 4) for x in info["mastery"]],
            }
        )

    return {
        "policy": policy_name,
        "learner_id": env.learner_profile.get("learner_id", "custom"),
        "archetype": env.learner_profile.get("archetype", "custom"),
        "init_mastery": [round(float(x), 4) for x in init_mastery],
        "init_ann_readiness": [round(float(x), 4) for x in init_readiness],
        "final_mastery": [round(float(x), 4) for x in env.mastery],
        "completed": bool(np.all(env.mastery >= env.mastery_threshold)),
        "total_steps": int(env.steps),
        "total_return": round(float(cum_return), 3),
        "prereq_violations": int(sum(1 for t in trajectory if t["prereq_violated"])),
        "trajectory": trajectory,
    }
