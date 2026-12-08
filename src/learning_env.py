"""
Custom Gymnasium MDP Environment for Adaptive Learning Path Recommendation (Sessions 6-7).

Strictly uses Course Outline concepts:
- Session 6: Agent-Environment Loop, Gymnasium API (observation_space, action_space,
  reset, step), State, Action, Reward, Episode, Return, Discount Factor.
- Session 7: Markov Decision Process (MDP) — States, Actions, Transition Dynamics,
  Reward Function, Markov Property, Discretized State Encoding for Value Iteration
  & Tabular Q-Learning.
"""

import pickle
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import pandas as pd
import tensorflow as tf
from gymnasium import spaces

from src.ann_models import predict_topic_readiness
from src.config import (
    DATA_DIR,
    MASTERY_THRESHOLD,
    MAX_EPISODE_STEPS,
    MODELS_DIR,
    MODES,
    NUM_ACTIONS,
    NUM_MODES,
    NUM_TOPICS,
    PREREQ_READY_THRESHOLD,
    RANDOM_SEED,
    TOPICS,
)

NUM_BINS = 3  # 0: <0.50 (Low), 1: 0.50-0.79 (Developing), 2: >=0.80 (Mastered)
NUM_DISCRETE_STATES = NUM_BINS ** NUM_TOPICS  # 729 states
POWERS_OF_3 = np.array([NUM_BINS ** i for i in range(NUM_TOPICS)], dtype=np.int32)


def mastery_to_bins(mastery: np.ndarray, mastery_threshold: float = MASTERY_THRESHOLD) -> np.ndarray:
    """Discretize continuous mastery vector into {0, 1, 2}^6."""
    bins = np.zeros(NUM_TOPICS, dtype=np.int32)
    bins[(mastery >= 0.50) & (mastery < mastery_threshold)] = 1
    bins[mastery >= mastery_threshold] = 2
    return bins


def encode_discrete_state(mastery: np.ndarray, mastery_threshold: float = MASTERY_THRESHOLD) -> int:
    """Convert 6D mastery vector into a unique integer state id in [0, 728]."""
    bins = mastery_to_bins(mastery, mastery_threshold)
    return int(np.dot(bins, POWERS_OF_3))


def decode_discrete_state(state_id: int) -> np.ndarray:
    """Decode integer state id in [0, 728] back to bin indices {0, 1, 2}^6."""
    bins = np.zeros(NUM_TOPICS, dtype=np.int32)
    rem = int(state_id)
    for i in range(NUM_TOPICS):
        bins[i] = rem % NUM_BINS
        rem //= NUM_BINS
    return bins


class AdaptiveLearningPathEnv(gym.Env):
    """
    OpenAI Gym / Gymnasium-compatible MDP environment simulating a learner
    progressing through a 6-topic prerequisite curriculum guided by the trained ANN.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        ann_model: Optional[tf.keras.Model] = None,
        scaler: Optional[Any] = None,
        profiles_df: Optional[pd.DataFrame] = None,
        mastery_threshold: float = MASTERY_THRESHOLD,
        max_steps: int = MAX_EPISODE_STEPS,
        seed: int = RANDOM_SEED,
    ) -> None:
        super().__init__()
        self.mastery_threshold = float(mastery_threshold)
        self.max_steps = int(max_steps)
        self.rng = np.random.default_rng(seed)

        if ann_model is not None and scaler is not None:
            self.ann_model = ann_model
            self.scaler = scaler
        else:
            self.ann_model = tf.keras.models.load_model(MODELS_DIR / "tuned_ann_mastery_model.keras")
            with open(MODELS_DIR / "ann_scaler.pkl", "rb") as f:
                self.scaler = pickle.load(f)

        self.profiles_df = (
            profiles_df
            if profiles_df is not None
            else pd.read_csv(DATA_DIR / "learner_profiles.csv")
        )

        # Observation: [6 topic masteries, 6 ANN readiness scores, normalized step progress]
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(NUM_TOPICS * 2 + 1,), dtype=np.float32
        )
        # Action: 6 topics x 2 modes (Study Concept, Practice & Quiz) = 12 discrete actions
        self.action_space = spaces.Discrete(NUM_ACTIONS)

        # Episode state variables
        self.mastery = np.zeros(NUM_TOPICS, dtype=np.float32)
        self.learner_profile: Dict[str, Any] = {}
        self.steps = 0
        self.quiz_attempts = np.ones(NUM_TOPICS, dtype=np.int32)
        self.ann_readiness = np.zeros(NUM_TOPICS, dtype=np.float32)

    def _build_ann_features_for_all_topics(self, mode_is_practice: int = 1) -> np.ndarray:
        """Build (6, 11) feature matrix matching ANN_FEATURE_COLS for the current learner."""
        rows = []
        avg_prev = float(np.mean(self.mastery))
        hours = float(self.learner_profile["study_hours_per_week"])
        eng = float(self.learner_profile["engagement_rate"])
        pace = float(self.learner_profile["learning_pace"])
        comp = float(self.learner_profile["practice_completion_rate"])

        for t_id, topic in enumerate(TOPICS):
            prereqs = topic["prereqs"]
            if not prereqs:
                avg_p, min_p = 1.0, 1.0
            else:
                p_vals = [float(self.mastery[p]) for p in prereqs]
                avg_p = float(np.mean(p_vals))
                min_p = float(np.min(p_vals))
            rows.append(
                [
                    float(self.mastery[t_id]),
                    avg_p,
                    min_p,
                    hours,
                    float(self.quiz_attempts[t_id]),
                    avg_prev,
                    eng,
                    float(topic["difficulty"]),
                    pace,
                    comp,
                    float(mode_is_practice),
                ]
            )
        return np.array(rows, dtype=np.float32)

    def get_ann_readiness(self, mode_is_practice: int = 1) -> np.ndarray:
        feats = self._build_ann_features_for_all_topics(mode_is_practice=mode_is_practice)
        return predict_topic_readiness(self.ann_model, self.scaler, feats)

    def _get_obs(self) -> np.ndarray:
        self.ann_readiness = self.get_ann_readiness(mode_is_practice=1)
        step_prog = np.array([self.steps / float(self.max_steps)], dtype=np.float32)
        return np.concatenate([self.mastery, self.ann_readiness, step_prog]).astype(np.float32)

    def get_discrete_state(self) -> int:
        return encode_discrete_state(self.mastery, self.mastery_threshold)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        if options and "custom_profile" in options:
            prof = options["custom_profile"]
        elif options and "profile_idx" in options:
            prof = self.profiles_df.iloc[int(options["profile_idx"])].to_dict()
        else:
            idx = int(self.rng.integers(0, len(self.profiles_df)))
            prof = self.profiles_df.iloc[idx].to_dict()

        self.learner_profile = prof
        self.mastery = np.array(
            [prof[f"init_T{i}"] for i in range(NUM_TOPICS)], dtype=np.float32
        )
        self.steps = 0
        self.quiz_attempts = np.ones(NUM_TOPICS, dtype=np.int32)

        obs = self._get_obs()
        info = {
            "discrete_state": self.get_discrete_state(),
            "learner_id": prof.get("learner_id", "custom"),
            "archetype": prof.get("archetype", "custom"),
            "mastery": self.mastery.copy(),
            "ann_readiness": self.ann_readiness.copy(),
        }
        return obs, info

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.action_space.contains(action), f"Invalid action {action}"
        self.steps += 1

        topic_id = int(action // NUM_MODES)
        mode_is_practice = int(action % NUM_MODES)
        topic = TOPICS[topic_id]
        prereqs = topic["prereqs"]

        old_mastery = float(self.mastery[topic_id])
        min_prereq = 1.0 if not prereqs else float(np.min([self.mastery[p] for p in prereqs]))
        prereq_violated = min_prereq < PREREQ_READY_THRESHOLD

        # Query ANN for learner's predicted success readiness on this (topic, mode)
        feats = self._build_ann_features_for_all_topics(mode_is_practice=mode_is_practice)
        topic_readiness = float(
            predict_topic_readiness(self.ann_model, self.scaler, feats[topic_id : topic_id + 1])[0]
        )

        # Stochastic learning outcome modulated by ANN readiness + prerequisite readiness
        pace = float(self.learner_profile["learning_pace"])
        noise = float(self.rng.normal(0.0, 0.025))

        if prereq_violated:
            # Struggles when attempting advanced topic before prerequisites
            base_gain = 0.06 if mode_is_practice == 0 else 0.03
            gain = max(0.0, base_gain * topic_readiness + noise * 0.5)
        elif mode_is_practice == 0:
            # Study Concept: reliable foundational progress, especially when mastery < 0.65
            ceiling_factor = max(0.25, 1.0 - old_mastery * 0.65)
            gain = max(0.03, (0.14 + 0.16 * topic_readiness) * pace * ceiling_factor + noise)
        else:
            # Practice & Quiz: strong mastery boost once prerequisites are met
            ceiling_factor = max(0.35, 1.05 - old_mastery * 0.55)
            gain = max(0.04, (0.18 + 0.24 * topic_readiness) * pace * ceiling_factor + noise)
            self.quiz_attempts[topic_id] = min(6, self.quiz_attempts[topic_id] + 1)

        new_mastery = float(np.clip(old_mastery + gain, 0.0, 1.0))
        actual_gain = new_mastery - old_mastery
        self.mastery[topic_id] = new_mastery

        # Reward shaping aligned with educational goal
        reward = 3.2 * actual_gain - 0.05  # step cost encourages shortest path
        if prereq_violated:
            reward -= 0.25
        if old_mastery >= self.mastery_threshold + 0.05:
            reward -= 0.18  # discourage repeating already-mastered topics

        all_mastered = bool(np.all(self.mastery >= self.mastery_threshold))
        terminated = all_mastered
        truncated = (not terminated) and (self.steps >= self.max_steps)

        if terminated:
            reward += 5.0

        obs = self._get_obs()
        info = {
            "discrete_state": self.get_discrete_state(),
            "topic_id": topic_id,
            "topic_code": topic["code"],
            "topic_name": topic["name"],
            "mode": MODES[mode_is_practice],
            "old_mastery": round(old_mastery, 4),
            "new_mastery": round(new_mastery, 4),
            "gain": round(actual_gain, 4),
            "ann_readiness": round(topic_readiness, 4),
            "prereq_violated": prereq_violated,
            "all_mastered": all_mastered,
            "mastery": self.mastery.copy(),
        }
        return obs, float(reward), terminated, truncated, info


def build_tabular_mdp_model(
    ann_model: tf.keras.Model,
    scaler: Any,
    mastery_threshold: float = MASTERY_THRESHOLD,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Construct an explicit (S, A) tabular MDP transition & reward approximation
    over the 729 discrete mastery states using the trained ANN's predicted readiness,
    enabling exact Value Iteration (Session 7).

    Returns:
        next_state_advance: (729, 12) next discrete state if topic advances 1 bin
        prob_advance:       (729, 12) probability of advancing 1 mastery bin
        expected_reward:    (729, 12) expected immediate reward R(s, a)
    """
    bin_midpoints = np.array([0.25, 0.65, 0.90], dtype=np.float32)

    # Precompute decoded bins for all 729 states -> (729, 6)
    all_bins = np.array([decode_discrete_state(s) for s in range(NUM_DISCRETE_STATES)], dtype=np.int32)
    all_mastery = bin_midpoints[all_bins]  # (729, 6)

    next_state_advance = np.zeros((NUM_DISCRETE_STATES, NUM_ACTIONS), dtype=np.int32)
    prob_advance = np.zeros((NUM_DISCRETE_STATES, NUM_ACTIONS), dtype=np.float32)
    expected_reward = np.zeros((NUM_DISCRETE_STATES, NUM_ACTIONS), dtype=np.float32)

    goal_state_mask = np.all(all_bins == 2, axis=1)

    for action in range(NUM_ACTIONS):
        t_id = action // NUM_MODES
        mode_is_practice = action % NUM_MODES
        topic = TOPICS[t_id]
        prereqs = topic["prereqs"]

        prior_m = all_mastery[:, t_id]
        if not prereqs:
            avg_p = np.ones(NUM_DISCRETE_STATES, dtype=np.float32)
            min_p = np.ones(NUM_DISCRETE_STATES, dtype=np.float32)
        else:
            p_mat = all_mastery[:, prereqs]
            avg_p = np.mean(p_mat, axis=1)
            min_p = np.min(p_mat, axis=1)

        feats = np.column_stack(
            [
                prior_m,
                avg_p,
                min_p,
                np.full(NUM_DISCRETE_STATES, 9.0, dtype=np.float32),
                np.full(NUM_DISCRETE_STATES, 2.0, dtype=np.float32),
                np.mean(all_mastery, axis=1),
                np.full(NUM_DISCRETE_STATES, 0.78, dtype=np.float32),
                np.full(NUM_DISCRETE_STATES, topic["difficulty"], dtype=np.float32),
                np.full(NUM_DISCRETE_STATES, 1.0, dtype=np.float32),
                np.full(NUM_DISCRETE_STATES, 0.75, dtype=np.float32),
                np.full(NUM_DISCRETE_STATES, float(mode_is_practice), dtype=np.float32),
            ]
        )
        readiness = predict_topic_readiness(ann_model, scaler, feats)

        prereq_violated = min_p < PREREQ_READY_THRESHOLD
        cur_bin = all_bins[:, t_id]
        can_advance = cur_bin < 2

        new_bins = all_bins.copy()
        new_bins[:, t_id] = np.minimum(2, cur_bin + 1)
        s_adv = (new_bins @ POWERS_OF_3).astype(np.int32)
        next_state_advance[:, action] = s_adv

        # Probability of transitioning to next mastery bin within a step
        base_p = np.where(mode_is_practice == 1, 0.45 + 0.45 * readiness, 0.38 + 0.35 * readiness)
        p_adv = np.where(prereq_violated, 0.12 * readiness, base_p)
        p_adv = np.where(can_advance, np.clip(p_adv, 0.05, 0.95), 0.0)
        prob_advance[:, action] = p_adv

        # Expected immediate reward
        exp_gain = np.where(can_advance, p_adv * 0.30, 0.02)
        rew = 3.2 * exp_gain - 0.05
        rew = np.where(prereq_violated, rew - 0.25, rew)
        rew = np.where(cur_bin == 2, rew - 0.18, rew)
        adv_is_goal = np.all(new_bins == 2, axis=1) & (~goal_state_mask)
        rew = np.where(adv_is_goal, rew + p_adv * 5.0, rew)
        rew = np.where(goal_state_mask, 0.0, rew)
        expected_reward[:, action] = rew

    return next_state_advance, prob_advance, expected_reward
