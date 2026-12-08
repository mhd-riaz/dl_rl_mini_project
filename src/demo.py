"""
Command-Line Working Demonstration for Project #26:
Adaptive Learning Path Recommendation Using ANN and RL.

Demonstrates:
1. Loading the trained ANN/DNN mastery predictor and RL policies.
2. Evaluating a sample learner's initial ANN readiness profile.
3. Stepping through the adaptive learning path recommended by Tabular Q-Learning
   vs Heuristic and Random policies.
"""

import pickle
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import DATA_DIR, MODELS_DIR, RANDOM_SEED, TOPICS
from src.learning_env import AdaptiveLearningPathEnv
from src.rl_agents import (
    rollout_single_learner,
    select_heuristic_action,
    select_random_action,
)


def main() -> None:
    ann_model = tf.keras.models.load_model(MODELS_DIR / "tuned_ann_mastery_model.keras")
    with open(MODELS_DIR / "ann_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    q_table = np.load(MODELS_DIR / "q_table_decay.npy")
    q_policy = np.argmax(q_table, axis=1)
    vi_policy = np.load(MODELS_DIR / "vi_policy.npy")
    profiles_df = pd.read_csv(DATA_DIR / "learner_profiles.csv")

    env = AdaptiveLearningPathEnv(
        ann_model=ann_model,
        scaler=scaler,
        profiles_df=profiles_df,
        seed=RANDOM_SEED,
    )

    sample_idx = int(profiles_df[profiles_df["archetype"] == "coder_weak_math"].index[-1])
    rng = np.random.default_rng(RANDOM_SEED + 7)

    q_res = rollout_single_learner(
        env, "Tabular Q-Learning (Decaying ε)", lambda e, info: int(q_policy[info["discrete_state"]]), profile_idx=sample_idx
    )
    vi_res = rollout_single_learner(
        env, "Value Iteration (DP)", lambda e, info: int(vi_policy[info["discrete_state"]]), profile_idx=sample_idx
    )
    h_res = rollout_single_learner(
        env, "Heuristic Policy", lambda e, info: select_heuristic_action(e.mastery), profile_idx=sample_idx
    )
    r_res = rollout_single_learner(
        env, "Random Policy", lambda e, info: select_random_action(rng), profile_idx=sample_idx
    )

    print("=" * 78)
    print(f"DEMO: Adaptive Learning Path for Learner {q_res['learner_id']} ({q_res['archetype']})")
    print("=" * 78)
    print("Initial Topic Masteries & ANN Readiness:")
    for i, t in enumerate(TOPICS):
        print(f"  {t['code']} ({t['name']:30s}): Mastery={q_res['init_mastery'][i]:.2f} | ANN Readiness={q_res['init_ann_readiness'][i]:.2f}")

    print("\nStep-by-Step Path Recommended by Tabular Q-Learning:")
    for s in q_res["trajectory"]:
        flag = " [PREREQ VIOLATION]" if s["prereq_violated"] else ""
        print(
            f"  Step {s['step']:2d}: {s['topic_code']} ({s['mode']:15s}) | "
            f"{s['old_mastery']:.2f} -> {s['new_mastery']:.2f} (+{s['gain']:.2f}) | "
            f"ANN={s['ann_readiness']:.2f} | R={s['reward']:+.2f}{flag}"
        )

    print("\nPolicy Comparison on This Learner:")
    for res in (q_res, vi_res, h_res, r_res):
        print(
            f"  {res['policy']:32s} -> Completed: {str(res['completed']):5s} | "
            f"Steps: {res['total_steps']:2d} | Return: {res['total_return']:6.2f} | "
            f"Violations: {res['prereq_violations']}"
        )


if __name__ == "__main__":
    main()
