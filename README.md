# Project #26: Adaptive Learning Path Recommendation Using ANN and RL

**Course:** Deep Learning and Reinforcement Learning (`UX25CS641B`)  
**Program:** Executive M.Tech in DS & AI (PES University & Great Learning)

## Strict Course Alignment
- **Included (Covered):** Sessions 1–3 (**ANN / MLP / Regularized DNN** in TensorFlow/Keras) and Sessions 6–8 (**Gymnasium MDP, Value Iteration, $\varepsilon$-Greedy Exploration, Tabular Q-Learning**).
- **Excluded (Uncovered):** Session 9 (DQN, Policy Gradients), CNNs, RNN/LSTM/GRU.

## Quick Start (using `dsai-env`)
```bash
cd /Users/pradeepreddy/MTech_DSAI/Sem2/DLRL/MiniProject/adaptive_learning_path_DlRl_Sem2_Project

# 1. Launch Interactive Concept-Grouped Demo GUI (http://localhost:8765)
/opt/miniconda3/envs/dsai-env/bin/python -m gui.server

# 2. Run CLI Demo
/opt/miniconda3/envs/dsai-env/bin/python -m src.demo

# 3. Re-run Full Training & Benchmarks (ANN + RL)
/opt/miniconda3/envs/dsai-env/bin/python -m data.generate_dataset
/opt/miniconda3/envs/dsai-env/bin/python -m src.ann_models
/opt/miniconda3/envs/dsai-env/bin/python -m src.train_and_evaluate
/opt/miniconda3/envs/dsai-env/bin/python -m reports.generate_deliverables
```

## Deliverables
- **Source Code:** `src/config.py`, `src/ann_models.py`, `src/learning_env.py`, `src/rl_agents.py`, `src/train_and_evaluate.py`, `src/demo.py`
- **Interactive GUI:** `gui/server.py`, `gui/static/index.html`, `gui/static/styles.css`, `gui/static/app.js`
- **Dataset:** `data/learner_interactions.csv` (8,000 rows), `data/learner_profiles.csv` (1,000 rows), `data/curriculum_topics.json`
- **Report & 20-Slide PPT:** `reports/Project_Report.pdf`, `reports/Project_Report.md`, `reports/Project_Presentation.pptx`
