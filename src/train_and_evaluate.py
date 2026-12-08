"""
End-to-End Training & Evaluation Pipeline for Project #26:
Adaptive Learning Path Recommendation Using ANN and RL.

Executes:
1. ANN / DNN experiments (if not already saved)
2. Custom Gymnasium MDP Environment setup powered by the trained ANN
3. RL Policies (Sessions 6-8):
   - Random Policy (Session 6)
   - Heuristic Policy (Session 6)
   - Value Iteration (Session 7)
   - Tabular Q-Learning with Fixed Epsilon (Sessions 7-8)
   - Tabular Q-Learning with Decaying Epsilon (Sessions 7-8)
4. Evaluation across 200 held-out test learners + diagnostic visualizations.
"""

import json
import pickle
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

from src.ann_models import run_ann_experiments
from src.config import DATA_DIR, MODELS_DIR, OUTPUTS_DIR, RANDOM_SEED, TOPICS
from src.learning_env import AdaptiveLearningPathEnv
from src.rl_agents import (
    RLConfig,
    evaluate_policy,
    rollout_single_learner,
    select_heuristic_action,
    select_random_action,
    train_tabular_q_learning,
    train_value_iteration,
)


def moving_average(values: List[float], window: int = 50) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(arr, kernel, mode="valid")


def run_rl_experiments(
    rl_cfg: RLConfig = RLConfig(),
    ann_model: tf.keras.Model = None,
    scaler: Any = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Train Value Iteration & Tabular Q-Learning agents and evaluate all policies."""
    profiles_df = pd.read_csv(DATA_DIR / "learner_profiles.csv")

    # Stratified split of 1,000 learner profiles: 800 train / 200 held-out test
    rng = np.random.default_rng(RANDOM_SEED)
    all_idx = np.arange(len(profiles_df))
    rng.shuffle(all_idx)
    train_idx = all_idx[:800]
    test_idx = all_idx[800:]

    if ann_model is None or scaler is None:
        ann_model = tf.keras.models.load_model(MODELS_DIR / "tuned_ann_mastery_model.keras")
        with open(MODELS_DIR / "ann_scaler.pkl", "rb") as f:
            scaler = pickle.load(f)

    env = AdaptiveLearningPathEnv(
        ann_model=ann_model,
        scaler=scaler,
        profiles_df=profiles_df,
        mastery_threshold=rl_cfg.mastery_threshold,
        max_steps=rl_cfg.max_steps,
        seed=RANDOM_SEED,
    )

    print("[RL] Running Value Iteration (Session 7)...")
    vi_res = train_value_iteration(env, rl_cfg)
    print(f"     -> Converged in {vi_res['iterations']} iterations.")

    print("[RL] Training Tabular Q-Learning (Fixed Epsilon = {:.2f})...".format(rl_cfg.fixed_epsilon))
    q_fixed_res = train_tabular_q_learning(
        env, rl_cfg, use_decay=False, train_profile_indices=train_idx, seed=RANDOM_SEED
    )

    print("[RL] Training Tabular Q-Learning (Decaying Epsilon: {:.2f} -> {:.2f})...".format(
        rl_cfg.epsilon_start, rl_cfg.epsilon_min
    ))
    q_decay_res = train_tabular_q_learning(
        env, rl_cfg, use_decay=True, train_profile_indices=train_idx, seed=RANDOM_SEED + 1
    )

    # Policy callables
    eval_rng = np.random.default_rng(RANDOM_SEED + 50)
    vi_policy = vi_res["policy"]
    q_fixed_policy = q_fixed_res["policy"]
    q_decay_policy = q_decay_res["policy"]

    policy_map = {
        "Random Policy (Session 6)": lambda e, info: select_random_action(eval_rng),
        "Heuristic Policy (Session 6)": lambda e, info: select_heuristic_action(
            e.mastery, rl_cfg.mastery_threshold
        ),
        "Value Iteration (Session 7)": lambda e, info: int(vi_policy[info["discrete_state"]]),
        "Q-Learning Fixed ε (Session 7-8)": lambda e, info: int(q_fixed_policy[info["discrete_state"]]),
        "Q-Learning Decaying ε (Session 8)": lambda e, info: int(q_decay_policy[info["discrete_state"]]),
    }

    print("[RL] Evaluating all 5 policies on 200 held-out test learners...")
    eval_rows: List[Dict[str, Any]] = []
    for name, fn in policy_map.items():
        metrics = evaluate_policy(env, name, fn, test_idx)
        eval_rows.append(metrics)
        print(
            f"     -> {name:34s} | Return: {metrics['mean_return']:6.2f} | "
            f"Complete: {metrics['completion_rate_pct']:5.1f}% | Steps: {metrics['mean_steps']:4.1f} | "
            f"Prereq Viol: {metrics['prereq_violation_rate_pct']:4.1f}%"
        )

    # Generate sample demo trajectories for 2 representative test learners
    coder_idx = int(profiles_df[profiles_df["archetype"] == "coder_weak_math"].index[-1])
    beginner_idx = int(profiles_df[profiles_df["archetype"] == "beginner"].index[-1])

    sample_trajectories = {
        "coder_weak_math": {
            "q_learning_decay": rollout_single_learner(
                env, "Q-Learning Decaying ε", policy_map["Q-Learning Decaying ε (Session 8)"], profile_idx=coder_idx
            ),
            "heuristic": rollout_single_learner(
                env, "Heuristic Policy", policy_map["Heuristic Policy (Session 6)"], profile_idx=coder_idx
            ),
            "random": rollout_single_learner(
                env, "Random Policy", policy_map["Random Policy (Session 6)"], profile_idx=coder_idx
            ),
        },
        "beginner": {
            "q_learning_decay": rollout_single_learner(
                env, "Q-Learning Decaying ε", policy_map["Q-Learning Decaying ε (Session 8)"], profile_idx=beginner_idx
            ),
            "value_iteration": rollout_single_learner(
                env, "Value Iteration", policy_map["Value Iteration (Session 7)"], profile_idx=beginner_idx
            ),
        },
    }

    if save_artifacts:
        np.save(MODELS_DIR / "vi_policy.npy", vi_policy)
        np.save(MODELS_DIR / "vi_values.npy", vi_res["V"])
        np.save(MODELS_DIR / "q_table_fixed.npy", q_fixed_res["Q"])
        np.save(MODELS_DIR / "q_table_decay.npy", q_decay_res["Q"])

        rl_summary = {
            "evaluation": eval_rows,
            "vi_iterations": vi_res["iterations"],
            "vi_deltas": vi_res["deltas"],
            "q_fixed_rewards": q_fixed_res["episode_rewards"],
            "q_decay_rewards": q_decay_res["episode_rewards"],
            "q_fixed_mean_max_q": q_fixed_res["mean_max_q_history"],
            "q_decay_mean_max_q": q_decay_res["mean_max_q_history"],
            "q_decay_eps_history": q_decay_res["eps_history"],
            "sample_trajectories": sample_trajectories,
        }
        with open(OUTPUTS_DIR / "rl_results.json", "w", encoding="utf-8") as f:
            json.dump(rl_summary, f, indent=2)

        _generate_rl_plots(vi_res, q_fixed_res, q_decay_res, eval_rows, sample_trajectories)
        print(f"[RL] Saved Q-tables, Value Iteration policy, metrics, and plots to {OUTPUTS_DIR}")

    return {
        "vi_res": vi_res,
        "q_fixed_res": q_fixed_res,
        "q_decay_res": q_decay_res,
        "eval_rows": eval_rows,
        "sample_trajectories": sample_trajectories,
    }


def _generate_rl_plots(
    vi_res: Dict[str, Any],
    q_fixed_res: Dict[str, Any],
    q_decay_res: Dict[str, Any],
    eval_rows: List[Dict[str, Any]],
    sample_trajectories: Dict[str, Any],
) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Fixed vs Decaying Epsilon Learning Curve + Q-Value Convergence (Sessions 7-8)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ma_fixed = moving_average(q_fixed_res["episode_rewards"], window=60)
    ma_decay = moving_average(q_decay_res["episode_rewards"], window=60)
    axes[0].plot(ma_fixed, label="Fixed ε = 0.20", color="#f59e0b", lw=2.0)
    axes[0].plot(ma_decay, label="Decaying ε (1.0 → 0.05)", color="#10b981", lw=2.3)
    axes[0].set_title("Tabular Q-Learning: Fixed ε vs Decaying ε (Session 7-8)", fontweight="bold")
    axes[0].set_xlabel("Training Episode (60-ep Moving Avg)")
    axes[0].set_ylabel("Episode Return")
    axes[0].legend()

    axes[1].plot(q_fixed_res["mean_max_q_history"], label="Fixed ε Mean max Q(s,a)", color="#f59e0b", lw=2.0)
    axes[1].plot(q_decay_res["mean_max_q_history"], label="Decaying ε Mean max Q(s,a)", color="#2563eb", lw=2.3)
    axes[1].set_title("Q-Value Convergence Over Training Episodes (Session 8)", fontweight="bold")
    axes[1].set_xlabel("Training Episode")
    axes[1].set_ylabel("Mean max_a Q(s, a)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "rl_q_learning_convergence.png", dpi=180)
    plt.close(fig)

    # 2. Policy Evaluation Comparison Bar Charts (Session 6-8)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    short_names = ["Random", "Heuristic", "Value Iter.", "Q-Learn\n(Fixed ε)", "Q-Learn\n(Decay ε)"]
    colors = ["#94a3b8", "#64748b", "#3b82f6", "#f59e0b", "#10b981"]

    returns = [r["mean_return"] for r in eval_rows]
    comps = [r["completion_rate_pct"] for r in eval_rows]
    steps = [r["mean_steps"] for r in eval_rows]

    axes[0].bar(short_names, returns, color=colors)
    axes[0].set_title("Mean Episode Return", fontweight="bold")
    axes[0].set_ylabel("Return")
    axes[0].tick_params(axis="x", labelsize=8.5)

    axes[1].bar(short_names, comps, color=colors)
    axes[1].set_title("Mastery Completion Rate (%)", fontweight="bold")
    axes[1].set_ylabel("Completion (%)")
    axes[1].set_ylim(0, 108)
    axes[1].tick_params(axis="x", labelsize=8.5)

    axes[2].bar(short_names, steps, color=colors)
    axes[2].set_title("Average Steps to Complete (Lower=Faster)", fontweight="bold")
    axes[2].set_ylabel("Steps (Max 25)")
    axes[2].set_ylim(0, 28)
    axes[2].tick_params(axis="x", labelsize=8.5)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "rl_policy_comparison.png", dpi=180)
    plt.close(fig)

    # 3. Learner Trajectory Comparison (Coder Weak in Math)
    traj_q = sample_trajectories["coder_weak_math"]["q_learning_decay"]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    init_m = traj_q["init_mastery"]
    snapshots = np.array([init_m] + [step["mastery_snapshot"] for step in traj_q["trajectory"]])
    steps_axis = np.arange(len(snapshots))
    topic_colors = ["#1d4ed8", "#0891b2", "#059669", "#d97706", "#7c3aed", "#dc2626"]
    for t_id, topic in enumerate(TOPICS):
        ax.plot(
            steps_axis,
            snapshots[:, t_id],
            marker="o",
            markersize=4,
            lw=2.0,
            color=topic_colors[t_id],
            label=f"{topic['code']}: {topic['name']}",
        )
    ax.axhline(0.80, color="#111827", linestyle="--", lw=1.2, label="Mastery Goal (0.80)")
    ax.set_title(
        f"Adaptive Learning Trajectory — Q-Learning (Coder Weak in Math, Completed in {traj_q['total_steps']} steps)",
        fontweight="bold",
    )
    ax.set_xlabel("Recommendation Step")
    ax.set_ylabel("Topic Mastery Score")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right", fontsize=8.2)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "rl_sample_trajectory.png", dpi=180)
    plt.close(fig)


def main() -> None:
    if not (MODELS_DIR / "tuned_ann_mastery_model.keras").exists():
        run_ann_experiments(save_artifacts=True)
    run_rl_experiments(save_artifacts=True)


if __name__ == "__main__":
    main()
