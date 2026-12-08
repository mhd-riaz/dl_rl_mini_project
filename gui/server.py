"""
Interactive Web Demo Server for Project #26:
Adaptive Learning Path Recommendation Using ANN and RL.

Zero-dependency local web server (Python stdlib http.server) serving:
- Modern single-page GUI at http://localhost:8765
- JSON API endpoints for concept-grouped hyperparameter training (ANN & RL)
  and live learner adaptive path simulation.
"""

import json
import mimetypes
import pickle
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from src.ann_models import (
    ANNConfig,
    load_and_preprocess_data,
    predict_topic_readiness,
    train_and_evaluate_model,
)
from src.config import (
    DATA_DIR,
    GUI_DIR,
    MASTERY_THRESHOLD,
    MAX_EPISODE_STEPS,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
    TOPICS,
)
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

STATIC_DIR = GUI_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

DEPTH_PRESETS: Dict[str, Tuple[int, ...]] = {
    "mlp_32": (32,),
    "dnn_64_32": (64, 32),
    "dnn_128_64_32": (128, 64, 32),
    "dnn_128_64_64_32": (128, 64, 64, 32),
}


class AppState:
    """Thread-safe container holding active ANN model, RL policies, and results."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.profiles_df = pd.read_csv(DATA_DIR / "learner_profiles.csv")
        self.data_cache = None

        self.ann_config = ANNConfig()
        self.rl_config = RLConfig()

        # Load pre-trained artifacts if present
        self.ann_model = tf.keras.models.load_model(MODELS_DIR / "tuned_ann_mastery_model.keras")
        with open(MODELS_DIR / "ann_scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

        self.vi_policy = np.load(MODELS_DIR / "vi_policy.npy")
        self.q_fixed_policy = np.argmax(np.load(MODELS_DIR / "q_table_fixed.npy"), axis=1)
        self.q_decay_policy = np.argmax(np.load(MODELS_DIR / "q_table_decay.npy"), axis=1)

        with open(OUTPUTS_DIR / "ann_results.json", "r", encoding="utf-8") as f:
            self.ann_results = json.load(f)
        with open(OUTPUTS_DIR / "rl_results.json", "r", encoding="utf-8") as f:
            self.rl_results = json.load(f)

    def get_data(self) -> Dict[str, Any]:
        if self.data_cache is None:
            self.data_cache = load_and_preprocess_data()
        return self.data_cache

    def get_archetype_presets(self) -> Dict[str, Dict[str, Any]]:
        presets: Dict[str, Dict[str, Any]] = {}
        for arch in ["beginner", "coder_weak_math", "math_weak_code", "intermediate", "fast_learner"]:
            row = self.profiles_df[self.profiles_df["archetype"] == arch].iloc[0].to_dict()
            presets[arch] = row
        return presets


STATE = AppState()


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep console clean

    def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        if self.path == "/api/state":
            with STATE.lock:
                # Slim down large arrays for snappy initial load
                ann_core = [
                    {
                        "name": m["name"],
                        "metrics": m["metrics"],
                        "confusion_matrix": m["confusion_matrix"],
                        "history": m["history"],
                    }
                    for m in STATE.ann_results.get("core_models", [])
                ]
                payload = {
                    "topics": TOPICS,
                    "archetypes": STATE.get_archetype_presets(),
                    "ann_results": {
                        "core_models": ann_core,
                        "tuning_grid": STATE.ann_results.get("tuning_grid", []),
                        "best_model_name": STATE.ann_results.get("best_model_name", ""),
                    },
                    "rl_results": {
                        "evaluation": STATE.rl_results.get("evaluation", []),
                        "vi_iterations": STATE.rl_results.get("vi_iterations", 0),
                        "q_fixed_rewards": STATE.rl_results.get("q_fixed_rewards", []),
                        "q_decay_rewards": STATE.rl_results.get("q_decay_rewards", []),
                        "q_fixed_mean_max_q": STATE.rl_results.get("q_fixed_mean_max_q", []),
                        "q_decay_mean_max_q": STATE.rl_results.get("q_decay_mean_max_q", []),
                    },
                    "defaults": {
                        "ann": {
                            "activation": STATE.ann_config.activation,
                            "optimizer": STATE.ann_config.optimizer,
                            "learning_rate": STATE.ann_config.learning_rate,
                            "batch_size": STATE.ann_config.batch_size,
                            "epochs": STATE.ann_config.epochs,
                            "depth_preset": "dnn_128_64_32",
                            "initializer": STATE.ann_config.initializer,
                            "use_batch_norm": STATE.ann_config.use_batch_norm,
                            "dropout_rate": STATE.ann_config.dropout_rate,
                        },
                        "rl": {
                            "gamma": STATE.rl_config.gamma,
                            "mastery_threshold": STATE.rl_config.mastery_threshold,
                            "max_steps": STATE.rl_config.max_steps,
                            "vi_theta": STATE.rl_config.vi_theta,
                            "epsilon_start": STATE.rl_config.epsilon_start,
                            "epsilon_min": STATE.rl_config.epsilon_min,
                            "epsilon_decay": STATE.rl_config.epsilon_decay,
                            "fixed_epsilon": STATE.rl_config.fixed_epsilon,
                            "alpha": STATE.rl_config.alpha,
                            "q_episodes": STATE.rl_config.q_episodes,
                        },
                    },
                }
            self._send_json(payload)
            return

        # Serve static files
        rel_path = "index.html" if self.path in ("/", "") else self.path.lstrip("/")
        file_path = (STATIC_DIR / rel_path).resolve()
        if not str(file_path).startswith(str(STATIC_DIR.resolve())) or not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        mime_type, _ = mimetypes.guess_type(str(file_path))
        content = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", f"{mime_type or 'application/octet-stream'}; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        try:
            body = self._read_json()
        except json.JSONDecodeError:
            self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return

        if self.path == "/api/train-ann":
            with STATE.lock:
                depth_key = body.get("depth_preset", "dnn_128_64_32")
                cfg = ANNConfig(
                    activation=str(body.get("activation", "relu")),
                    optimizer=str(body.get("optimizer", "adam")),
                    learning_rate=float(body.get("learning_rate", 0.001)),
                    batch_size=int(body.get("batch_size", 32)),
                    epochs=int(np.clip(int(body.get("epochs", 25)), 5, 60)),
                    hidden_layers=DEPTH_PRESETS.get(depth_key, (128, 64, 32)),
                    initializer=str(body.get("initializer", "he_normal")),
                    use_batch_norm=bool(body.get("use_batch_norm", True)),
                    dropout_rate=float(np.clip(float(body.get("dropout_rate", 0.2)), 0.0, 0.5)),
                )
                data = STATE.get_data()
                res = train_and_evaluate_model(data, cfg, name="Custom GUI ANN/DNN")
                STATE.ann_model = res["model"]
                STATE.scaler = data["scaler"]
                STATE.ann_config = cfg
                self._send_json(
                    {
                        "name": res["name"],
                        "metrics": res["metrics"],
                        "history": res["history"],
                        "confusion_matrix": res["confusion_matrix"],
                        "config": res["config"],
                    }
                )
            return

        if self.path == "/api/train-rl":
            with STATE.lock:
                rl_cfg = RLConfig(
                    gamma=float(np.clip(float(body.get("gamma", 0.95)), 0.70, 0.99)),
                    mastery_threshold=float(np.clip(float(body.get("mastery_threshold", 0.80)), 0.65, 0.92)),
                    max_steps=int(np.clip(int(body.get("max_steps", 25)), 12, 40)),
                    vi_theta=float(body.get("vi_theta", 1e-4)),
                    epsilon_start=float(np.clip(float(body.get("epsilon_start", 1.0)), 0.1, 1.0)),
                    epsilon_min=float(np.clip(float(body.get("epsilon_min", 0.05)), 0.01, 0.3)),
                    epsilon_decay=float(np.clip(float(body.get("epsilon_decay", 0.995)), 0.95, 0.999)),
                    fixed_epsilon=float(np.clip(float(body.get("fixed_epsilon", 0.20)), 0.05, 0.60)),
                    alpha=float(np.clip(float(body.get("alpha", 0.15)), 0.02, 0.60)),
                    q_episodes=int(np.clip(int(body.get("q_episodes", 1000)), 200, 3000)),
                )
                env = AdaptiveLearningPathEnv(
                    ann_model=STATE.ann_model,
                    scaler=STATE.scaler,
                    profiles_df=STATE.profiles_df,
                    mastery_threshold=rl_cfg.mastery_threshold,
                    max_steps=rl_cfg.max_steps,
                    seed=RANDOM_SEED,
                )

                rng = np.random.default_rng(RANDOM_SEED)
                all_idx = np.arange(len(STATE.profiles_df))
                rng.shuffle(all_idx)
                train_idx, test_idx = all_idx[:800], all_idx[800:900]  # 100 fast eval learners

                vi_res = train_value_iteration(env, rl_cfg)
                q_fixed = train_tabular_q_learning(
                    env, rl_cfg, use_decay=False, train_profile_indices=train_idx, seed=RANDOM_SEED
                )
                q_decay = train_tabular_q_learning(
                    env, rl_cfg, use_decay=True, train_profile_indices=train_idx, seed=RANDOM_SEED + 1
                )

                STATE.vi_policy = vi_res["policy"]
                STATE.q_fixed_policy = q_fixed["policy"]
                STATE.q_decay_policy = q_decay["policy"]
                STATE.rl_config = rl_cfg

                eval_rng = np.random.default_rng(RANDOM_SEED + 50)
                policy_map = {
                    "Random Policy (Session 6)": lambda e, info: select_random_action(eval_rng),
                    "Heuristic Policy (Session 6)": lambda e, info: select_heuristic_action(
                        e.mastery, rl_cfg.mastery_threshold
                    ),
                    "Value Iteration (Session 7)": lambda e, info: int(STATE.vi_policy[info["discrete_state"]]),
                    "Q-Learning Fixed ε (Session 7-8)": lambda e, info: int(STATE.q_fixed_policy[info["discrete_state"]]),
                    "Q-Learning Decaying ε (Session 8)": lambda e, info: int(STATE.q_decay_policy[info["discrete_state"]]),
                }
                eval_rows = [evaluate_policy(env, name, fn, test_idx) for name, fn in policy_map.items()]
                self._send_json(
                    {
                        "evaluation": eval_rows,
                        "vi_iterations": vi_res["iterations"],
                        "q_fixed_rewards": q_fixed["episode_rewards"],
                        "q_decay_rewards": q_decay["episode_rewards"],
                        "q_fixed_mean_max_q": q_fixed["mean_max_q_history"],
                        "q_decay_mean_max_q": q_decay["mean_max_q_history"],
                    }
                )
            return

        if self.path == "/api/simulate-path":
            with STATE.lock:
                prof = {
                    "learner_id": "DEMO-LIVE",
                    "archetype": str(body.get("archetype", "custom")),
                    "init_T0": float(body.get("init_T0", 0.25)),
                    "init_T1": float(body.get("init_T1", 0.20)),
                    "init_T2": float(body.get("init_T2", 0.20)),
                    "init_T3": float(body.get("init_T3", 0.15)),
                    "init_T4": float(body.get("init_T4", 0.15)),
                    "init_T5": float(body.get("init_T5", 0.10)),
                    "study_hours_per_week": float(body.get("study_hours_per_week", 8.0)),
                    "engagement_rate": float(body.get("engagement_rate", 0.78)),
                    "learning_pace": float(body.get("learning_pace", 1.0)),
                    "practice_completion_rate": float(body.get("practice_completion_rate", 0.75)),
                }
                env = AdaptiveLearningPathEnv(
                    ann_model=STATE.ann_model,
                    scaler=STATE.scaler,
                    profiles_df=STATE.profiles_df,
                    mastery_threshold=STATE.rl_config.mastery_threshold,
                    max_steps=STATE.rl_config.max_steps,
                    seed=RANDOM_SEED,
                )
                rng = np.random.default_rng(RANDOM_SEED + 7)
                rollouts = {
                    "q_learning_decay": rollout_single_learner(
                        env,
                        "Tabular Q-Learning (Decaying ε)",
                        lambda e, info: int(STATE.q_decay_policy[info["discrete_state"]]),
                        profile=prof,
                    ),
                    "q_learning_fixed": rollout_single_learner(
                        env,
                        "Tabular Q-Learning (Fixed ε)",
                        lambda e, info: int(STATE.q_fixed_policy[info["discrete_state"]]),
                        profile=prof,
                    ),
                    "value_iteration": rollout_single_learner(
                        env,
                        "Value Iteration (DP)",
                        lambda e, info: int(STATE.vi_policy[info["discrete_state"]]),
                        profile=prof,
                    ),
                    "heuristic": rollout_single_learner(
                        env,
                        "Heuristic Policy",
                        lambda e, info: select_heuristic_action(e.mastery, STATE.rl_config.mastery_threshold),
                        profile=prof,
                    ),
                    "random": rollout_single_learner(
                        env,
                        "Random Policy",
                        lambda e, info: select_random_action(rng),
                        profile=prof,
                    ),
                }
                self._send_json({"rollouts": rollouts})
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")


def run_server(port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer(("127.0.0.1", port), DemoHandler)
    url = f"http://127.0.0.1:{port}"
    print(f"Project #26 Demo GUI running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down GUI server.")
        server.server_close()


if __name__ == "__main__":
    run_server()
