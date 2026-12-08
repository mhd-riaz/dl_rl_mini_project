"""
ANN / DNN Learner Performance & Mastery Predictor (Sessions 1-3).

Strictly uses Course Outline concepts:
- Sessions 1-2: Neurons, MLP, Dense layers, ReLU / Tanh / Softmax,
  Sparse Categorical Cross-Entropy loss, Backpropagation, Learning Rate,
  SGD vs Adam optimization.
- Session 3: Deep Neural Networks (DNN), Weight Initialization (He Normal vs Glorot Uniform),
  Vanishing/Exploding Gradient mitigation, Batch Normalization, Dropout,
  Architecture & Hyperparameter Optimization.
"""

import json
import pickle
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import (
    ANN_FEATURE_COLS,
    DATA_DIR,
    MASTERY_TIER_NAMES,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_SEED,
)


def set_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    tf.random.set_seed(seed)


@dataclass
class ANNConfig:
    """Configurable ANN/DNN hyperparameters grouped by Course Outline sessions."""

    # Group A: ANN / MLP Fundamentals (Sessions 1-2)
    activation: str = "relu"  # 'relu' or 'tanh'
    optimizer: str = "adam"  # 'adam' or 'sgd'
    learning_rate: float = 0.001
    batch_size: int = 32
    epochs: int = 30

    # Group B: DNN Regularization & Tuning (Session 3)
    hidden_layers: Tuple[int, ...] = (128, 64, 32)  # e.g. (32,) for MLP, (128,64,32) for DNN
    initializer: str = "he_normal"  # 'he_normal' or 'glorot_uniform'
    use_batch_norm: bool = True
    dropout_rate: float = 0.20


def load_and_preprocess_data(
    csv_path: Optional[str] = None, test_size: float = 0.15, val_size: float = 0.15
) -> Dict[str, Any]:
    """Load tabular learner interaction data and split into stratified train/val/test sets."""
    path = csv_path or (DATA_DIR / "learner_interactions.csv")
    df = pd.read_csv(path)

    X = df[ANN_FEATURE_COLS].values.astype(np.float32)
    y = df["outcome_tier"].values.astype(np.int32)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
    )
    val_ratio = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_ratio, random_state=RANDOM_SEED, stratify=y_temp
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train).astype(np.float32)
    X_val_s = scaler.transform(X_val).astype(np.float32)
    X_test_s = scaler.transform(X_test).astype(np.float32)

    return {
        "X_train": X_train_s,
        "y_train": y_train,
        "X_val": X_val_s,
        "y_val": y_val,
        "X_test": X_test_s,
        "y_test": y_test,
        "scaler": scaler,
        "df": df,
    }


def build_ann_model(input_dim: int, cfg: ANNConfig, num_classes: int = 3) -> tf.keras.Model:
    """Build a TensorFlow/Keras MLP or Regularized DNN using only Session 1-3 layers."""
    layers: List[tf.keras.layers.Layer] = [tf.keras.Input(shape=(input_dim,))]

    for units in cfg.hidden_layers:
        layers.append(
            tf.keras.layers.Dense(
                units,
                activation=None if cfg.use_batch_norm else cfg.activation,
                kernel_initializer=cfg.initializer,
            )
        )
        if cfg.use_batch_norm:
            layers.append(tf.keras.layers.BatchNormalization())
            layers.append(tf.keras.layers.Activation(cfg.activation))
        if cfg.dropout_rate > 0.0:
            layers.append(tf.keras.layers.Dropout(cfg.dropout_rate))

    layers.append(tf.keras.layers.Dense(num_classes, activation="softmax"))
    model = tf.keras.Sequential(layers)

    if cfg.optimizer.lower() == "sgd":
        opt = tf.keras.optimizers.SGD(learning_rate=cfg.learning_rate, momentum=0.9)
    else:
        opt = tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate)

    model.compile(
        optimizer=opt,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_evaluate_model(
    data: Dict[str, Any], cfg: ANNConfig, name: str = "model", verbose: int = 0
) -> Dict[str, Any]:
    """Train a configured ANN/DNN and compute validation & test classification metrics."""
    set_seeds(RANDOM_SEED)
    model = build_ann_model(data["X_train"].shape[1], cfg)
    history = model.fit(
        data["X_train"],
        data["y_train"],
        validation_data=(data["X_val"], data["y_val"]),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        verbose=verbose,
    )

    y_probs = model.predict(data["X_test"], verbose=0)
    y_pred = np.argmax(y_probs, axis=1)
    y_true = data["y_test"]

    acc = float(accuracy_score(y_true, y_pred))
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred)
    report = classification_report(
        y_true, y_pred, target_names=MASTERY_TIER_NAMES, output_dict=True, zero_division=0
    )

    val_acc = float(history.history["val_accuracy"][-1])
    train_acc = float(history.history["accuracy"][-1])
    best_val_acc = float(max(history.history["val_accuracy"]))

    return {
        "name": name,
        "config": asdict(cfg),
        "model": model,
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
        "metrics": {
            "train_accuracy": round(train_acc, 4),
            "val_accuracy": round(val_acc, 4),
            "best_val_accuracy": round(best_val_acc, 4),
            "test_accuracy": round(acc, 4),
            "macro_precision": round(float(prec), 4),
            "macro_recall": round(float(rec), 4),
            "macro_f1": round(float(f1), 4),
            "overfit_gap": round(train_acc - val_acc, 4),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


def predict_topic_readiness(
    model: tf.keras.Model,
    scaler: StandardScaler,
    feature_matrix: np.ndarray,
) -> np.ndarray:
    """
    Given raw feature vectors (N, 11), return expected readiness score in [0, 1]
    computed from the ANN's Softmax class probabilities:
    readiness = 0.15 * P(Low) + 0.55 * P(Medium) + 0.95 * P(High).
    """
    # Fast NumPy standardization (avoids sklearn DataFrame/validation overhead per RL step)
    scaled = ((feature_matrix - scaler.mean_) / scaler.scale_).astype(np.float32)

    if not hasattr(model, "_fast_infer_fn"):
        @tf.function(input_signature=[tf.TensorSpec(shape=[None, scaled.shape[1]], dtype=tf.float32)])
        def _infer(x):
            return model(x, training=False)

        model._fast_infer_fn = _infer

    probs = model._fast_infer_fn(scaled).numpy()
    tier_weights = np.array([0.15, 0.55, 0.95], dtype=np.float32)
    return np.clip(probs @ tier_weights, 0.05, 0.98)


def run_ann_experiments(save_artifacts: bool = True) -> Dict[str, Any]:
    """
    Run structured Session 1-3 experiments:
    1. Baseline Simple MLP (SGD vs Adam)
    2. Unregularized Deep Neural Network (demonstrates overfitting gap)
    3. Tuned Regularized DNN (He Normal + BatchNorm + Dropout + Hyperparameter Tuning)
    """
    data = load_and_preprocess_data()

    # Core architectural comparisons
    experiments_spec = [
        (
            "Baseline MLP (SGD)",
            ANNConfig(
                activation="relu",
                optimizer="sgd",
                learning_rate=0.01,
                batch_size=32,
                epochs=30,
                hidden_layers=(32,),
                initializer="glorot_uniform",
                use_batch_norm=False,
                dropout_rate=0.0,
            ),
        ),
        (
            "Baseline MLP (Adam)",
            ANNConfig(
                activation="relu",
                optimizer="adam",
                learning_rate=0.001,
                batch_size=32,
                epochs=30,
                hidden_layers=(32,),
                initializer="glorot_uniform",
                use_batch_norm=False,
                dropout_rate=0.0,
            ),
        ),
        (
            "Unregularized DNN",
            ANNConfig(
                activation="relu",
                optimizer="adam",
                learning_rate=0.001,
                batch_size=32,
                epochs=35,
                hidden_layers=(128, 64, 64, 32),
                initializer="glorot_uniform",
                use_batch_norm=False,
                dropout_rate=0.0,
            ),
        ),
        (
            "Tuned Regularized DNN",
            ANNConfig(
                activation="relu",
                optimizer="adam",
                learning_rate=0.001,
                batch_size=32,
                epochs=35,
                hidden_layers=(128, 64, 32),
                initializer="he_normal",
                use_batch_norm=True,
                dropout_rate=0.20,
            ),
        ),
    ]

    core_results: List[Dict[str, Any]] = []
    for label, cfg in experiments_spec:
        print(f"[ANN] Training {label}...")
        res = train_and_evaluate_model(data, cfg, name=label)
        print(f"      -> Test Acc: {res['metrics']['test_accuracy']:.4f}, Macro F1: {res['metrics']['macro_f1']:.4f}")
        core_results.append(res)

    # Session 3 Hyperparameter Tuning Grid on Regularized DNN
    tuning_configs = [
        ("LR=0.01, Drop=0.20, ReLU", ANNConfig(learning_rate=0.01, dropout_rate=0.20, activation="relu", epochs=30)),
        ("LR=0.003, Drop=0.20, ReLU", ANNConfig(learning_rate=0.003, dropout_rate=0.20, activation="relu", epochs=30)),
        ("LR=0.001, Drop=0.00, ReLU", ANNConfig(learning_rate=0.001, dropout_rate=0.00, activation="relu", epochs=30)),
        ("LR=0.001, Drop=0.20, ReLU", ANNConfig(learning_rate=0.001, dropout_rate=0.20, activation="relu", epochs=30)),
        ("LR=0.001, Drop=0.35, ReLU", ANNConfig(learning_rate=0.001, dropout_rate=0.35, activation="relu", epochs=30)),
        ("LR=0.001, Drop=0.20, Tanh", ANNConfig(learning_rate=0.001, dropout_rate=0.20, activation="tanh", initializer="glorot_uniform", epochs=30)),
        ("LR=0.0005, Drop=0.20, ReLU", ANNConfig(learning_rate=0.0005, dropout_rate=0.20, activation="relu", epochs=30)),
    ]

    tuning_results: List[Dict[str, Any]] = []
    for label, cfg in tuning_configs:
        res = train_and_evaluate_model(data, cfg, name=label)
        tuning_results.append({"label": label, **res["metrics"]})

    # Select best overall model (Tuned Regularized DNN or highest test F1)
    best_model_res = max(core_results, key=lambda r: r["metrics"]["macro_f1"])

    if save_artifacts:
        model_path = MODELS_DIR / "tuned_ann_mastery_model.keras"
        scaler_path = MODELS_DIR / "ann_scaler.pkl"
        best_model_res["model"].save(model_path)
        with open(scaler_path, "wb") as f:
            pickle.dump(data["scaler"], f)

        summary = {
            "core_models": [
                {
                    "name": r["name"],
                    "config": r["config"],
                    "metrics": r["metrics"],
                    "history": r["history"],
                    "confusion_matrix": r["confusion_matrix"],
                }
                for r in core_results
            ],
            "tuning_grid": tuning_results,
            "best_model_name": best_model_res["name"],
        }
        with open(OUTPUTS_DIR / "ann_results.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        _generate_ann_plots(core_results, tuning_results, best_model_res)
        print(f"[ANN] Saved best model ({best_model_res['name']}) to {model_path}")

    return {
        "core_results": core_results,
        "tuning_results": tuning_results,
        "best_result": best_model_res,
        "scaler": data["scaler"],
    }


def _generate_ann_plots(
    core_results: List[Dict[str, Any]],
    tuning_results: List[Dict[str, Any]],
    best_res: Dict[str, Any],
) -> None:
    sns.set_theme(style="whitegrid", font_scale=1.05)

    # 1. Training & Validation Accuracy / Loss Comparison
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    palette = ["#64748b", "#3b82f6", "#ef4444", "#10b981"]
    for idx, res in enumerate(core_results):
        c = palette[idx % len(palette)]
        epochs = range(1, len(res["history"]["accuracy"]) + 1)
        axes[0].plot(epochs, res["history"]["val_accuracy"], label=f"{res['name']} (Val)", color=c, lw=2.2)
        axes[0].plot(epochs, res["history"]["accuracy"], linestyle="--", alpha=0.55, color=c)
        axes[1].plot(epochs, res["history"]["val_loss"], label=f"{res['name']} (Val)", color=c, lw=2.2)
        axes[1].plot(epochs, res["history"]["loss"], linestyle="--", alpha=0.55, color=c)

    axes[0].set_title("ANN / DNN Accuracy Curves (Solid=Val, Dashed=Train)", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(fontsize=8.5)

    axes[1].set_title("Cross-Entropy Loss Curves (Solid=Val, Dashed=Train)", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Sparse Categorical Cross-Entropy")
    axes[1].legend(fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "ann_training_curves.png", dpi=180)
    plt.close(fig)

    # 2. Confusion Matrix of Best Tuned DNN
    fig, ax = plt.subplots(figsize=(6.5, 5.2))
    cm = np.array(best_res["confusion_matrix"])
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix — {best_res['name']}\n(Test Acc={best_res['metrics']['test_accuracy']:.3f}, F1={best_res['metrics']['macro_f1']:.3f})", fontweight="bold")
    ax.set_xlabel("Predicted Mastery Tier")
    ax.set_ylabel("True Mastery Tier")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "ann_confusion_matrix.png", dpi=180)
    plt.close(fig)

    # 3. Hyperparameter Tuning Comparison Bar Chart
    fig, ax = plt.subplots(figsize=(10, 4.8))
    labels = [r["label"] for r in tuning_results]
    test_accs = [r["test_accuracy"] * 100 for r in tuning_results]
    f1s = [r["macro_f1"] * 100 for r in tuning_results]
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, test_accs, width, label="Test Accuracy (%)", color="#2563eb")
    ax.bar(x + width / 2, f1s, width, label="Macro F1 (%)", color="#10b981")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(max(50, min(test_accs + f1s) - 5), 100)
    ax.set_ylabel("Score (%)")
    ax.set_title("Session 3 Hyperparameter Tuning — Regularized DNN", fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "ann_hyperparameter_tuning.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    run_ann_experiments(save_artifacts=True)
