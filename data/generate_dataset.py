"""
Dataset Generator for Project #26: Adaptive Learning Path Recommendation Using ANN and RL.

Generates:
1. data/learner_interactions.csv (8,000 tabular learner-module interaction samples)
   used to train and evaluate the ANN / DNN learner performance & mastery predictor.
2. data/learner_profiles.csv (1,000 initial learner profiles) used to sample diverse
   students in the Gymnasium simulation environment and GUI demo.
3. data/curriculum_topics.json (6-topic prerequisite graph metadata).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, RANDOM_SEED, TOPICS


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def generate_interactions(n_samples: int = 8000, seed: int = RANDOM_SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    topic_ids = rng.integers(0, len(TOPICS), size=n_samples)
    difficulties = np.array([TOPICS[t]["difficulty"] for t in topic_ids], dtype=np.float32)

    prior_topic_mastery = rng.beta(2.0, 2.2, size=n_samples)
    avg_prereq_mastery = np.zeros(n_samples, dtype=np.float32)
    min_prereq_mastery = np.zeros(n_samples, dtype=np.float32)

    for i, t_id in enumerate(topic_ids):
        prereqs = TOPICS[t_id]["prereqs"]
        if not prereqs:
            avg_prereq_mastery[i] = 1.0
            min_prereq_mastery[i] = 1.0
        else:
            vals = rng.beta(2.3, 1.8, size=len(prereqs))
            avg_prereq_mastery[i] = float(np.mean(vals))
            min_prereq_mastery[i] = float(np.min(vals))

    study_hours_per_week = np.clip(rng.normal(7.5, 3.2, size=n_samples), 1.0, 20.0)
    quiz_attempts = rng.integers(1, 7, size=n_samples)
    prev_avg_score = np.clip(
        0.45 * avg_prereq_mastery + 0.35 * prior_topic_mastery + rng.normal(0.15, 0.10, size=n_samples),
        0.05,
        1.0,
    )
    engagement_rate = np.clip(rng.beta(3.0, 1.7, size=n_samples), 0.1, 1.0)
    learning_pace = np.clip(rng.normal(1.0, 0.25, size=n_samples), 0.4, 1.6)
    practice_completion_rate = np.clip(
        0.55 * engagement_rate + 0.25 * (study_hours_per_week / 20.0) + rng.normal(0.15, 0.12, size=n_samples),
        0.05,
        1.0,
    )
    mode_is_practice = rng.integers(0, 2, size=n_samples)

    prereq_gap = np.maximum(0.0, 0.60 - min_prereq_mastery)
    mode_effect = np.where(
        mode_is_practice == 1,
        0.35 * (avg_prereq_mastery - 0.50) + 0.25 * (prior_topic_mastery - 0.40),
        0.22 * (1.0 - prior_topic_mastery),
    )

    latent_score = (
        1.45 * prior_topic_mastery
        + 1.35 * avg_prereq_mastery
        + 0.90 * min_prereq_mastery
        - 1.95 * prereq_gap ** 1.2
        - 1.45 * difficulties
        + 0.045 * study_hours_per_week
        + 0.70 * engagement_rate
        + 0.65 * practice_completion_rate
        + 0.45 * prev_avg_score
        + 0.30 * (learning_pace - 1.0)
        - 0.06 * np.maximum(0, quiz_attempts - 3)
        + mode_effect
        - 2.10
        + rng.normal(0.0, 0.28, size=n_samples)
    )

    prob_success = sigmoid(latent_score)
    outcome_tier = np.where(prob_success < 0.35, 0, np.where(prob_success < 0.65, 1, 2))
    binary_pass = (prob_success >= 0.55).astype(int)

    df = pd.DataFrame(
        {
            "topic_id": topic_ids,
            "topic_code": [TOPICS[t]["code"] for t in topic_ids],
            "prior_topic_mastery": np.round(prior_topic_mastery, 4),
            "avg_prereq_mastery": np.round(avg_prereq_mastery, 4),
            "min_prereq_mastery": np.round(min_prereq_mastery, 4),
            "study_hours_per_week": np.round(study_hours_per_week, 2),
            "quiz_attempts": quiz_attempts,
            "prev_avg_score": np.round(prev_avg_score, 4),
            "engagement_rate": np.round(engagement_rate, 4),
            "topic_difficulty": np.round(difficulties, 2),
            "learning_pace": np.round(learning_pace, 3),
            "practice_completion_rate": np.round(practice_completion_rate, 4),
            "mode_is_practice": mode_is_practice,
            "success_probability": np.round(prob_success, 4),
            "outcome_tier": outcome_tier,
            "binary_pass": binary_pass,
        }
    )
    return df


def generate_learner_profiles(n_learners: int = 1000, seed: int = RANDOM_SEED + 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    archetypes = ["beginner", "coder_weak_math", "math_weak_code", "intermediate", "fast_learner"]
    rows = []

    for idx in range(n_learners):
        arch = archetypes[idx % len(archetypes)]
        if arch == "beginner":
            init_m = rng.uniform(0.05, 0.30, size=len(TOPICS))
            hours = rng.uniform(4.0, 9.0)
            eng = rng.uniform(0.55, 0.85)
            pace = rng.uniform(0.75, 1.05)
        elif arch == "coder_weak_math":
            init_m = np.array([
                rng.uniform(0.65, 0.90),
                rng.uniform(0.50, 0.78),
                rng.uniform(0.15, 0.40),
                rng.uniform(0.10, 0.30),
                rng.uniform(0.10, 0.30),
                rng.uniform(0.05, 0.20),
            ])
            hours = rng.uniform(6.0, 12.0)
            eng = rng.uniform(0.60, 0.90)
            pace = rng.uniform(0.85, 1.15)
        elif arch == "math_weak_code":
            init_m = np.array([
                rng.uniform(0.15, 0.40),
                rng.uniform(0.10, 0.30),
                rng.uniform(0.65, 0.90),
                rng.uniform(0.55, 0.82),
                rng.uniform(0.15, 0.35),
                rng.uniform(0.05, 0.25),
            ])
            hours = rng.uniform(6.0, 12.0)
            eng = rng.uniform(0.60, 0.90)
            pace = rng.uniform(0.85, 1.15)
        elif arch == "intermediate":
            init_m = np.array([
                rng.uniform(0.65, 0.88),
                rng.uniform(0.45, 0.70),
                rng.uniform(0.45, 0.70),
                rng.uniform(0.30, 0.55),
                rng.uniform(0.20, 0.45),
                rng.uniform(0.10, 0.30),
            ])
            hours = rng.uniform(7.0, 14.0)
            eng = rng.uniform(0.65, 0.92)
            pace = rng.uniform(0.95, 1.25)
        else:
            init_m = rng.uniform(0.35, 0.65, size=len(TOPICS))
            hours = rng.uniform(10.0, 18.0)
            eng = rng.uniform(0.80, 0.98)
            pace = rng.uniform(1.15, 1.45)

        rows.append(
            {
                "learner_id": f"L{idx:04d}",
                "archetype": arch,
                "init_T0": round(float(init_m[0]), 4),
                "init_T1": round(float(init_m[1]), 4),
                "init_T2": round(float(init_m[2]), 4),
                "init_T3": round(float(init_m[3]), 4),
                "init_T4": round(float(init_m[4]), 4),
                "init_T5": round(float(init_m[5]), 4),
                "study_hours_per_week": round(float(hours), 2),
                "engagement_rate": round(float(eng), 4),
                "learning_pace": round(float(pace), 3),
                "practice_completion_rate": round(float(np.clip(0.65 * eng + rng.normal(0.2, 0.08), 0.2, 1.0)), 4),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    df_inter = generate_interactions()
    df_inter.to_csv(DATA_DIR / "learner_interactions.csv", index=False)

    df_profiles = generate_learner_profiles()
    df_profiles.to_csv(DATA_DIR / "learner_profiles.csv", index=False)

    with open(DATA_DIR / "curriculum_topics.json", "w", encoding="utf-8") as f:
        json.dump(TOPICS, f, indent=2)

    print(f"Saved {len(df_inter)} interactions & {len(df_profiles)} learner profiles.")


if __name__ == "__main__":
    main()
