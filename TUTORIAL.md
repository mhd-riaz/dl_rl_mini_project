# Hands-On Tutorial: Adaptive Learning Path Recommendation Using ANN and RL

Welcome to the step-by-step walkthrough for **Adaptive Learning Path Recommendation Using ANN and RL** (`adaptive_learning_path_DlRl_Sem2_Project`).  
In ~15 minutes, you will understand how every piece of the codebase works, how **Sessions 1–3 (ANN/DNN)** and **Sessions 6–8 (MDPs, Value Iteration, Tabular Q-Learning)** connect, and how to run live experiments in the CLI and Interactive GUI.

---

## 1. The Big Picture (Why Hybrid ANN + RL?)

Suppose a software engineer (`coder_weak_math`) wants to learn Neural Networks & RL (`T5`). They already know Python (`T0`) and Data Structures (`T1`), but struggle with Probability (`T2`) and Linear Algebra (`T3`).

- A **static syllabus** forces them to sit through `T0` and `T1` again or jump blindly into `T4`/`T5` and get stuck.
- Our hybrid system solves this in two stages:
  1. **ANN / DNN Readiness Predictor ([src/ann_models.py](src/ann_models.py)):** Looks at the learner's tabular profile and prerequisite mastery scores to predict whether they will fall into `Low (Struggle)`, `Medium (Developing)`, or `High (Mastered)` for any topic & mode.
  2. **Tabular RL Path Recommender ([src/learning_env.py](src/learning_env.py), [src/rl_agents.py](src/rl_agents.py)):** Uses those readiness predictions inside a Gymnasium MDP to choose the shortest, prerequisite-safe sequence of `(Topic, Study Concept | Practice & Quiz)` steps until all 6 topics reach mastery $\ge 0.80$.

---

## 2. Environment Setup

Run all commands from the project root using the `dsai-env` Python environment (which includes TensorFlow 2.21, Keras, Gymnasium, NumPy, Pandas, scikit-learn, Matplotlib, Seaborn, `python-pptx`, and `reportlab`):

```bash
cd /Users/pradeepreddy/MTech_DSAI/Sem2/DLRL/MiniProject/adaptive_learning_path_DlRl_Sem2_Project
/opt/miniconda3/envs/dsai-env/bin/python --version
```

---

## 3. Step 1 — Explore the Curriculum DAG & Synthetic Dataset

Open [src/config.py](src/config.py) to see the 6-topic prerequisite Directed Acyclic Graph (`TOPICS`):

- `T0`: Programming Fundamentals *(prereqs: none, difficulty: 0.25)*
- `T1`: Data Structures & Algorithms *(prereqs: `T0`, difficulty: 0.45)*
- `T2`: Probability & Statistics *(prereqs: `T0`, difficulty: 0.50)*
- `T3`: Linear Algebra & Optimization *(prereqs: `T2`, difficulty: 0.65)*
- `T4`: Machine Learning Foundations *(prereqs: `T1`, `T2`, difficulty: 0.78)*
- `T5`: Neural Networks & RL *(prereqs: `T3`, `T4`, difficulty: 0.90)*

To regenerate the synthetic datasets from scratch:

```bash
/opt/miniconda3/envs/dsai-env/bin/python -m data.generate_dataset
```

This creates:
- `data/learner_interactions.csv` — `8,000` tabular learner-topic interaction rows with `11` features (`ANN_FEATURE_COLS`) and 3-class `outcome_tier` (`0 = Low`, `1 = Medium`, `2 = High`).
- `data/learner_profiles.csv` — `1,000` student profiles (`200` each across `beginner`, `coder_weak_math`, `math_weak_code`, `intermediate`, and `fast_learner`).
- `data/curriculum_topics.json` — serialized topic graph metadata.

---

## 4. Step 2 — Train & Tune the ANN / DNN Mastery Predictor

Run the Session 1–3 neural network experiments:

```bash
/opt/miniconda3/envs/dsai-env/bin/python -m src.ann_models
```

### What happens inside [src/ann_models.py](src/ann_models.py):
1. `load_and_preprocess_data()` performs a stratified `70% / 15% / 15%` train/validation/test split and fits a `StandardScaler`.
2. `build_ann_model()` builds and compares 4 TensorFlow/Keras architectures:
   - **Baseline MLP (SGD, lr=0.01):** 1 hidden layer (`32` ReLU units) → `86.17%` test accuracy.
   - **Baseline MLP (Adam, lr=0.001):** 1 hidden layer (`32` ReLU units) → `87.08%` test accuracy.
   - **Unregularized DNN (`[128, 64, 64, 32]`):** Overfits training data (`95.34%` train vs. `83.42%` val = `11.92%` gap; `82.75%` test accuracy).
   - **Tuned Regularized DNN (`[128, 64, 32]` with `He Normal`, `BatchNormalization`, `Dropout(0.20)`):** Cuts the overfitting gap down to **`0.40%`** and recovers `86.50%` test accuracy (`86.28%` Macro F1).
3. It also runs a 7-config Session 3 hyperparameter sweep and exports `models/tuned_ann_mastery_model.keras`, `models/ann_scaler.pkl`, `outputs/ann_results.json`, and 3 plots in `outputs/`.

### How the ANN Feeds the RL Environment
Inside `predict_topic_readiness()`, the trained Keras model outputs Softmax probabilities $[P(\text{Low}), P(\text{Med}), P(\text{High})]$ and converts them into a single expected readiness score in $[0.05, 0.98]$:

$$\text{Readiness} = 0.15 \cdot P(\text{Low}) + 0.55 \cdot P(\text{Med}) + 0.95 \cdot P(\text{High})$$

Because RL calls this thousands of times, `predict_topic_readiness()` caches a typed `@tf.function` (`_fast_infer_fn`) on the model for sub-millisecond inference.

---

## 5. Step 3 — Understand the Gymnasium MDP & Train RL Agents

Run the full RL training and evaluation pipeline:

```bash
/opt/miniconda3/envs/dsai-env/bin/python -m src.train_and_evaluate
```

### Inside [src/learning_env.py](src/learning_env.py):
- `AdaptiveLearningPathEnv` implements the standard `gymnasium.Env` API (`reset()`, `step(action)`, `observation_space`, `action_space`).
- **Actions (`Discrete(12)`):** `action // 2` selects topic `T0..T5`; `action % 2` selects mode (`0 = Study Concept`, `1 = Practice & Quiz`).
- **Discrete State (`0..728`):** `encode_discrete_state()` bins each of the 6 topic masteries into `{0: <0.50, 1: 0.50–0.79, 2: ≥0.80}`, giving $3^6 = 729$ states for tabular RL.
- **Rewards:** `+3.2 * delta_mastery` for progress, `-0.05` per step, `-0.25` for prerequisite violations (prerequisite `< 0.60`), `-0.18` for repeating already-mastered topics (`>= 0.85`), and `+5.0` bonus upon reaching `>= 0.80` on all 6 topics within `25` steps.

### Inside [src/rl_agents.py](src/rl_agents.py):
Five policies are trained (`800` learners) and benchmarked on `200` held-out test learners:
1. **Random Policy (Session 6):** `14.5%` completion, `24.34` avg steps, `33.57%` prereq violations.
2. **Heuristic Policy (Session 6):** Prerequisite-aware lowest-mastery rule → `99.5%` completion, `13.29` avg steps.
3. **Value Iteration (Session 7):** Exact Dynamic Programming over `build_tabular_mdp_model()` (converges in `23` iterations) → `100.0%` completion, `10.30` avg steps.
4. **Tabular Q-Learning Fixed $\varepsilon = 0.20$ (Sessions 7–8):** `100.0%` completion, `11.18` avg steps.
5. **Tabular Q-Learning Decaying $\varepsilon: 1.0 \to 0.05$ (Session 8):** Model-free TD(0) updates ($\alpha = 0.15, \gamma = 0.95$, `1,800` episodes) → `100.0%` completion, `11.27` avg steps, `92.26%` final avg mastery.

---

## 6. Step 4 — Run the CLI Demo & Interactive GUI

### A. Quick CLI Demo
Run a side-by-side trajectory comparison for sample learner `L0996` (`coder_weak_math`):

```bash
/opt/miniconda3/envs/dsai-env/bin/python -m src.demo
```

You will see the ANN's initial readiness diagnosis (flagging `T0/T1/T2` at `0.92–0.95` and `T3/T4/T5` at `0.15–0.19`), followed by Tabular Q-Learning guiding the student to full mastery in **10 steps** with **0 prerequisite violations** (vs. `13` steps for Heuristic and `25` steps / failed for Random).

### B. Interactive Concept-Grouped Demo GUI
Launch the local web dashboard at `http://localhost:8765`:

```bash
/opt/miniconda3/envs/dsai-env/bin/python -m gui.server
```

Try these 3 guided experiments in the browser:
1. **Tab 1 — Live Path Demo & DAG:** Switch the preset from `Coder Weak in Math` to `Math Strong / Weak Code` and watch how both the **ANN Readiness Diagnostic** and the **Q-Learning Recommended Path** immediately flip to prioritize coding prerequisites (`T0` → `T1`) before ML (`T4`).
2. **Tab 2 — Concept-Grouped Hyperparameter Studio (ANN):** Set Depth Preset to `Deep DNN [128, 64, 64, 32]`, uncheck `Enable Batch Normalization`, set `Dropout Rate` to `0.00`, and click **Train ANN / DNN with Above Config**. Watch the train/val curves diverge (overfitting). Re-enable BatchNorm + `Dropout = 0.20` and retrain to see the gap vanish!
3. **Tab 2 — Concept-Grouped Hyperparameter Studio (RL):** Adjust `Discount Factor (γ)` or `TD Learning Rate (α)` and click **Train RL Agents with Above Config** to observe live changes in Value Iteration convergence and Fixed vs. Decaying $\varepsilon$ Q-Learning curves.

---

## 7. Regenerating Reports & Presentations

If you modify code, data, or plots, regenerate all PDF and PPTX deliverables with:

```bash
/opt/miniconda3/envs/dsai-env/bin/python -m reports.generate_deliverables
/opt/miniconda3/envs/dsai-env/bin/python -m reports.generate_architecture_ppt
```

- [reports/Project_Report.pdf](reports/Project_Report.pdf) & [reports/Project_Report.md](reports/Project_Report.md)
- [reports/Project_Presentation.pptx](reports/Project_Presentation.pptx) (20 main slides + Backup divider + 4 SW Architecture backup slides)
- [reports/Software_Architecture_Presentation.pptx](reports/Software_Architecture_Presentation.pptx) (12 standalone SW Architecture slides)
