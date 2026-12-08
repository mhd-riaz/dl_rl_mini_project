"""
Project Configuration for Project #26:
Adaptive Learning Path Recommendation Using ANN and RL

All concepts strictly adhere to the DLRL Course Outline (UX25CS641B)
for covered modules (Sessions 1-3 & Sessions 6-8):
- ANN (Sessions 1-3): MLP, DNN, Activation Functions (ReLU, Tanh, Softmax),
  Cross-Entropy Loss, Weight Initialization (He Normal / Glorot),
  Batch Normalization, Dropout, SGD/Adam Optimization, Hyperparameter Tuning.
- RL (Sessions 6-8): Gymnasium Environment API, MDP Formulation, Discount Factor (gamma),
  Random & Heuristic Policies, Value Iteration (DP), Epsilon-Greedy (Fixed vs Decay),
  Tabular Q-Learning (Model-Free TD0).
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
REPORTS_DIR = BASE_DIR / "reports"
GUI_DIR = BASE_DIR / "gui"

for d in (DATA_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR, GUI_DIR):
    d.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = 42

# 6-Topic Curriculum with Prerequisite Graph (DAG)
TOPICS = [
    {
        "id": 0,
        "code": "T0",
        "name": "Programming Fundamentals",
        "difficulty": 0.25,
        "prereqs": [],
    },
    {
        "id": 1,
        "code": "T1",
        "name": "Data Structures & Algorithms",
        "difficulty": 0.45,
        "prereqs": [0],
    },
    {
        "id": 2,
        "code": "T2",
        "name": "Probability & Statistics",
        "difficulty": 0.50,
        "prereqs": [0],
    },
    {
        "id": 3,
        "code": "T3",
        "name": "Linear Algebra & Optimization",
        "difficulty": 0.65,
        "prereqs": [2],
    },
    {
        "id": 4,
        "code": "T4",
        "name": "Machine Learning Foundations",
        "difficulty": 0.78,
        "prereqs": [1, 2],
    },
    {
        "id": 5,
        "code": "T5",
        "name": "Neural Networks & RL",
        "difficulty": 0.90,
        "prereqs": [3, 4],
    },
]

NUM_TOPICS = len(TOPICS)
MODES = ["Study Concept", "Practice & Quiz"]
NUM_MODES = len(MODES)
NUM_ACTIONS = NUM_TOPICS * NUM_MODES  # 12 discrete actions

# ANN Feature columns (tabular learner-topic interaction features)
ANN_FEATURE_COLS = [
    "prior_topic_mastery",
    "avg_prereq_mastery",
    "min_prereq_mastery",
    "study_hours_per_week",
    "quiz_attempts",
    "prev_avg_score",
    "engagement_rate",
    "topic_difficulty",
    "learning_pace",
    "practice_completion_rate",
    "mode_is_practice",
]

MASTERY_TIER_NAMES = ["Low (Struggle)", "Medium (Developing)", "High (Mastered)"]
MASTERY_THRESHOLD = 0.80
PREREQ_READY_THRESHOLD = 0.60
MAX_EPISODE_STEPS = 25
