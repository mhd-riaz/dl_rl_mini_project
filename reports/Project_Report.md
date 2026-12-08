# Project Report: Adaptive Learning Path Recommendation Using ANN and RL

**Course:** Deep Learning and Reinforcement Learning (`UX25CS641B`)  
**Program:** Executive M.Tech in Data Science and Artificial Intelligence (PES University in Association with Great Learning)  
**Project Title #26:** Adaptive Learning Path Recommendation Using ANN and RL  
**Team Members:** Member 1 (`[SRN / Name Placeholder]`), Member 2 (`[SRN / Name Placeholder]`)

---

## 1. Abstract & Problem Statement
Traditional Learning Management Systems (LMS) deliver static, linear curricula that treat every learner identically, regardless of prior knowledge, pace, or prerequisite mastery. Learners with strong coding skills but weak mathematical foundations are often forced through redundant programming modules while struggling prematurely in advanced machine learning topics.

This project designs and implements a **Hybrid Artificial Neural Network (ANN) and Reinforcement Learning (RL)** system that dynamically predicts a learner's topic readiness and recommends the optimal next learning activity (`Topic + Study Concept / Practice & Quiz`) at every step. Strictly adhering to course concepts covered in **Sessions 1–3 (ANN/DNN)** and **Sessions 6–8 (MDPs, Value Iteration, and Tabular Q-Learning)**—without using uncovered Session 9 topics (DQN or Policy Gradients)—the system achieves **100% curriculum mastery completion** on held-out test learners in an average of **10.3–11.3 steps**, outperforming random (**14.5%**, 24.3 steps) and heuristic (**99.5%**, 13.3 steps) baselines.

---

## 2. Strict Course Outline Alignment
Every technical component maps directly to covered sessions in `Course Outline - Deep Learning and Reinforcement Learning(1).pdf`:

| Module / Sessions | Course Concepts Used | Application in Project #26 |
|---|---|---|
| **Module 1 (Sessions 1–2)** | Neurons, MLP, Fully Connected (`Dense`) layers, `ReLU` / `Tanh` / `Softmax`, Sparse Categorical Cross-Entropy, Backpropagation, Learning Rate, `SGD` vs `Adam` | Baseline Simple MLP classifier predicting 3-tier learner mastery outcome (`Low`, `Medium`, `High`) in TensorFlow/Keras |
| **Module 2 (Session 3)** | Deep Neural Networks (DNN), Weight Initialization (`He Normal` vs `Glorot Uniform`), Vanishing/Exploding Gradient mitigation, Batch Normalization, Dropout, Hyperparameter Tuning | Regularized DNN eliminating the **11.92%** overfitting gap of an unregularized DNN + systematic hyperparameter tuning grid |
| **Module 4 (Sessions 6–7)** | Agent–Environment Loop, Gymnasium API (`observation_space`, `action_space`, `reset`, `step`), MDP ($S, A, P, R, \gamma$), Bellman Equations, **Value Iteration (DP)**, Random & Heuristic policies, Fixed $\varepsilon$ vs Decaying $\varepsilon$ | Custom `AdaptiveLearningPathEnv` (`gymnasium.Env`), 729-state curriculum MDP, exact Value Iteration baseline, and $\varepsilon$-decay ablation |
| **Module 4 (Session 8)** | Model-Free TD(0) Bootstrapping, Off-Policy Tabular Q-Learning update rule, Q-value convergence & episode rewards | Tabular Q-Learning recommender agent trained across 1,800 episodes with Q-value convergence tracking |

*(Note: While CNNs and RNN/LSTM/GRU were covered for image and sequential time-series tasks, tabular learner-profile prediction and static-state MDP transitions directly call for Feedforward ANN/DNN architectures as specified in Project Title #26.)*

---

## 3. Dataset & Curriculum DAG Details
### 3.1 6-Topic Curriculum Prerequisite Graph
- **T0:** Programming Fundamentals *(Prereqs: None, Difficulty: 0.25)*
- **T1:** Data Structures & Algorithms *(Prereqs: T0, Difficulty: 0.45)*
- **T2:** Probability & Statistics *(Prereqs: T0, Difficulty: 0.50)*
- **T3:** Linear Algebra & Optimization *(Prereqs: T2, Difficulty: 0.65)*
- **T4:** Machine Learning Foundations *(Prereqs: T1, T2, Difficulty: 0.78)*
- **T5:** Neural Networks & RL *(Prereqs: T3, T4, Difficulty: 0.90)*

### 3.2 Synthetic Tabular Datasets
1. **`data/learner_interactions.csv` (8,000 records):**
   - **11 Features:** `prior_topic_mastery`, `avg_prereq_mastery`, `min_prereq_mastery`, `study_hours_per_week`, `quiz_attempts`, `prev_avg_score`, `engagement_rate`, `topic_difficulty`, `learning_pace`, `practice_completion_rate`, `mode_is_practice`.
   - **Target (`outcome_tier`):** `0 = Low/Struggle (1,603)`, `1 = Medium/Developing (2,959)`, `2 = High/Mastered (3,438)`.
   - Split via stratified **70% Train (5,600) / 15% Validation (1,200) / 15% Test (1,200)** with `StandardScaler`.
2. **`data/learner_profiles.csv` (1,000 learners):**
   - Balanced across 5 archetypes (`beginner`, `coder_weak_math`, `math_weak_code`, `intermediate`, `fast_learner`; 200 each). Split into **800 training learners** and **200 held-out test learners**.

---

## 4. Component 1: ANN / DNN Learner Performance Predictor
### 4.1 Model Comparison Results
| Model Architecture | Train Acc | Val Acc | Test Acc | Macro F1 | Overfit Gap |
|---|---:|---:|---:|---:|---:|
| **Baseline MLP (SGD, lr=0.01)** | 89.11% | 87.25% | 86.17% | 85.71% | 1.86% |
| **Baseline MLP (Adam, lr=0.001)** | 88.95% | 87.08% | **87.08%** | **86.65%** | 1.86% |
| **Unregularized DNN `[128,64,64,32]`** | 95.34% | 83.42% | 82.75% | 82.15% | **11.92%** |
| **Tuned Regularized DNN (`He` + BN + Dropout 0.20)** | 85.57% | 85.17% | **86.50%** | **86.28%** | **0.40%** |

**Key Observation:** Increasing depth without regularization caused severe overfitting (`95.34%` train vs. `83.42%` validation, `11.92%` gap). Adding `He Normal` initialization, `BatchNormalization`, and `Dropout(0.20)` reduced the overfitting gap to **`0.40%`** and boosted test accuracy back to **`86.50%`**. In the Session 3 hyperparameter tuning grid, `LR=0.001, Dropout=0.35, ReLU` achieved **`86.75%`** test accuracy (`86.53%` Macro F1).

### 4.2 Integration into RL
At each step, the trained ANN computes expected readiness per topic from its Softmax probabilities:
$$\text{Readiness}(s, t, m) = 0.15 \cdot P(\text{Low}) + 0.55 \cdot P(\text{Medium}) + 0.95 \cdot P(\text{High})$$

---

## 5. Component 2 & 3: Gymnasium MDP & Tabular RL Results
### 5.1 MDP Formulation (`AdaptiveLearningPathEnv`)
- **State Space ($S$):** Continuous mastery vector $m \in [0, 1]^6$ discretized into 3 bins per topic (`<0.50`, `0.50–0.79`, `≥0.80`) $\rightarrow 3^6 = 729$ discrete MDP states.
- **Action Space ($A$):** `Discrete(12)` = 6 topics $\times$ 2 modes (`Study Concept`, `Practice & Quiz`).
- **Reward ($R$):** $+3.2 \Delta m$ mastery gain, $-0.05$ step penalty, $-0.25$ prerequisite violation penalty, $-0.18$ redundant-topic penalty, and $+5.0$ completion bonus when all 6 topics reach $\ge 0.80$ within 25 steps ($\gamma = 0.95$).

### 5.2 Policy Evaluation on 200 Held-Out Test Learners
| Policy | Mean Return (± SD) | Completion Rate | Avg Steps | Prereq Violation Rate | Final Avg Mastery |
|---|---:|---:|---:|---:|---:|
| **Random Policy (Session 6)** | 3.76 ± 3.90 | 14.5% | 24.34 | 33.57% | 78.16% |
| **Heuristic Policy (Session 6)** | 14.85 ± 1.63 | 99.5% | 13.29 | 0.00% | 92.86% |
| **Value Iteration (Session 7, 23 iters)** | **14.97 ± 1.90** | **100.0%** | **10.30** | **0.00%** | 92.56% |
| **Tabular Q-Learning Fixed ε=0.20 (Session 7–8)** | 14.65 ± 2.12 | 100.0% | 11.18 | 2.79% | 91.64% |
| **Tabular Q-Learning Decaying ε (Session 8)** | **14.75 ± 2.15** | **100.0%** | **11.27** | 3.16% | **92.26%** |

**Key Observation:** Model-free Tabular Q-Learning (Decaying $\varepsilon$: $1.0 \rightarrow 0.05$, $\alpha = 0.15$, 1,800 episodes) learns from pure interaction experience without knowing the transition matrix, achieving **100% completion** in **11.27 steps** (2.02 fewer steps than the hand-crafted Heuristic, and nearly matching exact Dynamic Programming Value Iteration at 10.30 steps).

---

## 6. Interactive Concept-Grouped GUI Demo
Implemented in `gui/server.py` and `gui/static/`, the local web application provides:
1. **Live Path Demo & Curriculum DAG:** Interactive learner profile builder, initial ANN readiness bars, animated step-by-step mastery trajectory, and same-learner policy comparison table.
2. **Concept-Grouped Hyperparameter Studio:** Configurable controls organized strictly by syllabus module (**Sessions 1–2: ANN/MLP Fundamentals**, **Session 3: DNN Regularization & Tuning**, **Sessions 6–7: MDP & Exploration Strategy**, **Session 8: Tabular Q-Learning & TD(0)**) with live retraining buttons.
3. **Course Benchmarks & Concept Map:** Full model benchmarks and syllabus alignment table.

---

## 7. Individual Contributions (2-Member Team)
- **Member 1 (`[Name / SRN]`):** Synthetic dataset & curriculum DAG design, TensorFlow/Keras ANN/DNN models, regularization & hyperparameter tuning experiments, ANN evaluation plots, and Report/PPT authoring.
- **Member 2 (`[Name / SRN]`):** Custom Gymnasium MDP environment (`AdaptiveLearningPathEnv`), Value Iteration & Tabular Q-Learning implementation, $\varepsilon$-decay ablation, interactive concept-grouped Demo GUI, and live demonstration setup.

---

## 8. Limitations & Future Scope
1. **Tabular Discretization Constraint:** Binning mastery into $3^6 = 729$ states introduces coarse state boundaries; once **Session 9 (DQN & Policy Gradients)** is covered, replacing the Q-table with a **Deep Q-Network (DQN)** will handle continuous $[0,1]^6$ mastery states and larger 20+ topic curricula without the curse of dimensionality.
2. **Real-World LMS Data:** Validating the pipeline on public educational interaction logs (e.g., EdNet or ASSISTments) is a natural next step.
