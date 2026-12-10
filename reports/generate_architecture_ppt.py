"""
Generates the Software Architecture & Folder Setup presentation:
reports/Software_Architecture_Presentation.pptx (12 slides)

Includes generated high-resolution diagrams:
- outputs/arch_data_flow_diagram.png (Level-1 Data Flow Diagram)
- outputs/arch_execution_order_diagram.png (Offline Build + Online Runtime Execution Order)
"""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import OUTPUTS_DIR, REPORTS_DIR
from reports.generate_deliverables import add_card, add_styled_table

NAVY = RGBColor(15, 23, 42)
INDIGO = RGBColor(79, 70, 229)
BLUE = RGBColor(37, 99, 235)
EMERALD = RGBColor(5, 150, 105)
AMBER = RGBColor(217, 119, 6)
SLATE = RGBColor(71, 85, 105)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)

TOTAL_SLIDES = 12


def _draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF2FF", edgecolor="#4F46E5", title_color="#0F172A", sub_color="#334155", fontsize=9.5):
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.5, color=sub_color, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def _draw_arrow(ax, x1, y1, x2, y2, label="", color="#475569", rad=0.0, label_offset=(0, 0.025)):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=4",
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=1.7,
        zorder=2,
    )
    ax.add_patch(arr)
    if label:
        mx = (x1 + x2) / 2 + label_offset[0]
        my = (y1 + y2) / 2 + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=7.6,
            fontweight="bold",
            color="#1E293B",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
            zorder=5,
        )


def generate_execution_order_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Background bands
    offline_bg = FancyBboxPatch((0.2, 2.95), 12.6, 2.65, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#EFF6FF", edgecolor="#BFDBFE", linewidth=1.3, zorder=1)
    online_bg = FancyBboxPatch((0.2, 0.20), 12.6, 2.45, boxstyle="round,pad=0.02,rounding_size=0.08", facecolor="#ECFDF5", edgecolor="#A7F3D0", linewidth=1.3, zorder=1)
    ax.add_patch(offline_bg)
    ax.add_patch(online_bg)

    ax.text(0.45, 5.38, "PHASE A: OFFLINE BUILD, TRAINING & DELIVERABLE GENERATION (Sequential)", fontsize=10.5, fontweight="bold", color="#1E3A8A", zorder=4)
    ax.text(0.45, 2.43, "PHASE B: ONLINE RUNTIME & INTERACTIVE DEMO EXECUTION (On-Demand)", fontsize=10.5, fontweight="bold", color="#065F46", zorder=4)

    # Phase A stages (1 -> 2 -> 3 -> 4)
    _draw_box(ax, 0.45, 3.45, 2.55, 1.55, "1. Data Generation\npython -m data.generate_dataset",
              "Reads src/config.py\nWrites interactions.csv (8k)\nprofiles.csv (1k), topics.json",
              facecolor="#FFFFFF", edgecolor="#2563EB", fontsize=8.8)

    _draw_box(ax, 3.55, 3.45, 2.75, 1.55, "2. ANN / DNN Training\npython -m src.ann_models",
              "Trains MLP, Unreg DNN, Tuned DNN\nSaves .keras, ann_scaler.pkl\nann_results.json + 3 PNGs",
              facecolor="#FFFFFF", edgecolor="#4F46E5", fontsize=8.8)

    _draw_box(ax, 6.85, 3.45, 2.85, 1.55, "3. RL Training & Eval\npython -m src.train_and_evaluate",
              "Builds Gymnasium MDP + VI + Q-Learn\nEvaluates 200 test learners\nSaves .npy policies + 3 PNGs",
              facecolor="#FFFFFF", edgecolor="#059669", fontsize=8.8)

    _draw_box(ax, 10.25, 3.45, 2.35, 1.55, "4. Reports & PPTX\npython -m reports.generate_*",
              "Reads JSONs + 6 PNGs\nBuilds Project_Report.pdf\n20-slide & 10-slide PPTX",
              facecolor="#FFFFFF", edgecolor="#0F172A", fontsize=8.8)

    _draw_arrow(ax, 3.02, 4.22, 3.53, 4.22, "CSV", "#2563EB", label_offset=(0, 0.22))
    _draw_arrow(ax, 6.32, 4.22, 6.83, 4.22, ".keras + .pkl", "#4F46E5", label_offset=(0, 0.22))
    _draw_arrow(ax, 9.72, 4.22, 10.23, 4.22, "JSON + PNG", "#059669", label_offset=(0, 0.22))

    # Phase B runtime paths (5A & 5B)
    _draw_box(ax, 0.45, 0.50, 2.80, 1.60, "Saved Artifacts Loaded\nmodels/ + data/ + outputs/",
              "tuned_ann_mastery_model.keras\nann_scaler.pkl, q_table_*.npy\nvi_policy.npy, profiles.csv",
              facecolor="#FFFFFF", edgecolor="#64748B", fontsize=8.8)

    _draw_box(ax, 3.95, 1.35, 3.60, 0.85, "5A. Web GUI Server: python -m gui.server",
              "AppState + ThreadingHTTPServer (127.0.0.1:8765)",
              facecolor="#FFFFFF", edgecolor="#059669", fontsize=8.8)

    _draw_box(ax, 8.20, 1.35, 4.35, 0.85, "Browser SPA (index.html + app.js)",
              "Live Path Demo | Retrain ANN (2s) | Retrain RL (9s)",
              facecolor="#FFFFFF", edgecolor="#4F46E5", fontsize=8.8)

    _draw_box(ax, 3.95, 0.35, 3.60, 0.80, "5B. CLI Demo: python -m src.demo",
              "Rolls out Q-Learn vs VI vs Heuristic vs Random",
              facecolor="#FFFFFF", edgecolor="#D97706", fontsize=8.8)

    _draw_box(ax, 8.20, 0.35, 4.35, 0.80, "Terminal Trajectory Report",
              "Prints ANN Readiness & Step-by-Step Path Metrics",
              facecolor="#FFFFFF", edgecolor="#D97706", fontsize=8.8)

    _draw_arrow(ax, 1.85, 3.43, 1.85, 2.13, "Persisted Artifacts", "#64748B", rad=0.0, label_offset=(0.95, 0.16))
    _draw_arrow(ax, 3.27, 1.70, 3.93, 1.77, "Boot", "#059669", label_offset=(0, 0.16))
    _draw_arrow(ax, 7.57, 1.77, 8.18, 1.77, "JSON API", "#4F46E5", label_offset=(0, 0.18))
    _draw_arrow(ax, 3.27, 0.90, 3.93, 0.75, "Load", "#D97706", label_offset=(0, -0.16))
    _draw_arrow(ax, 7.57, 0.75, 8.18, 0.75, "Stdout", "#D97706", label_offset=(0, 0.16))

    out_path = OUTPUTS_DIR / "arch_execution_order_diagram.png"
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def generate_data_flow_diagram() -> Path:
    fig, ax = plt.subplots(figsize=(13.0, 5.8))
    ax.set_xlim(0, 13.0)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    fig.patch.set_facecolor("#F8FAFC")

    # Left: Config & Data Generation
    _draw_box(ax, 0.35, 4.35, 2.35, 1.15, "src/config.py",
              "TOPICS DAG (T0–T5)\n11 ANN_FEATURE_COLS\nConstants & Paths",
              facecolor="#EEF2FF", edgecolor="#4F46E5", fontsize=9)

    _draw_box(ax, 0.35, 2.45, 2.35, 1.25, "generate_dataset.py",
              "Simulates learner behavior\n& 5 student archetypes",
              facecolor="#EFF6FF", edgecolor="#2563EB", fontsize=9)

    _draw_box(ax, 0.35, 0.45, 2.35, 1.35, "D1 & D2 Data Stores",
              "interactions.csv (8000×16)\nprofiles.csv (1000×12)\ncurriculum_topics.json",
              facecolor="#F1F5F9", edgecolor="#475569", fontsize=8.8)

    # Center-Top: ANN Pipeline
    _draw_box(ax, 3.45, 4.15, 2.85, 1.35, "ANN Preprocessing\nload_and_preprocess_data()",
              "70/15/15 Stratified Split\nStandardScaler Fit/Transform\nX: (N,11)  y: {0,1,2}",
              facecolor="#EEF2FF", edgecolor="#4F46E5", fontsize=8.8)

    _draw_box(ax, 6.95, 4.15, 2.65, 1.35, "Keras ANN / DNN\ntrain_and_evaluate_model()",
              "Dense + BN + ReLU + Dropout\nSoftmax(3) + Cross-Entropy\nExports .keras & .pkl",
              facecolor="#EEF2FF", edgecolor="#4F46E5", fontsize=8.8)

    # Center-Bottom: Gymnasium MDP & RL
    _draw_box(ax, 3.45, 1.90, 3.05, 1.60, "AdaptiveLearningPathEnv\n(Gymnasium MDP)",
              "obs (13,): [6 masteries,\n6 ANN readiness, step_prog]\ndiscrete_state ∈ [0..728]\n12 Actions: Topic × Mode",
              facecolor="#FFFBEB", edgecolor="#D97706", fontsize=8.8)

    _draw_box(ax, 7.15, 1.90, 2.55, 1.60, "RL Solvers\nrl_agents.py",
              "Value Iteration (DP)\nTabular Q-Learning (TD0)\nFixed vs Decaying ε\nOutputs 729×12 Tables",
              facecolor="#ECFDF5", edgecolor="#059669", fontsize=8.8)

    # Bottom Center: Model Store
    _draw_box(ax, 4.95, 0.35, 4.65, 1.00, "M1 & M2 Model / Metric Stores (models/ & outputs/)",
              "tuned_ann_mastery_model.keras | ann_scaler.pkl | vi_policy.npy | q_table_*.npy | *.json",
              facecolor="#F1F5F9", edgecolor="#475569", fontsize=8.6)

    # Right: GUI Server & SPA
    _draw_box(ax, 10.25, 3.05, 2.40, 2.45, "gui/server.py\nAppState + DemoHandler",
              "Thread-safe Model Cache\n/api/state\n/api/train-ann\n/api/train-rl\n/api/simulate-path",
              facecolor="#EFF6FF", edgecolor="#2563EB", fontsize=8.8)

    _draw_box(ax, 10.25, 0.45, 2.40, 1.95, "Browser SPA\ngui/static/*",
              "Hyperparameter Studio\nANN Readiness Bars\nSVG Curriculum DAG\nTrajectory & Benchmarks",
              facecolor="#ECFDF5", edgecolor="#059669", fontsize=8.8)

    # Arrows
    _draw_arrow(ax, 1.52, 4.33, 1.52, 3.72, "DAG", "#4F46E5", label_offset=(0.35, 0))
    _draw_arrow(ax, 1.52, 2.43, 1.52, 1.82, "Write", "#2563EB", label_offset=(0.38, 0))
    _draw_arrow(ax, 2.72, 1.25, 3.43, 4.65, "D1 (8k)", "#4F46E5", rad=-0.12, label_offset=(-0.15, 0.15))
    _draw_arrow(ax, 2.72, 1.05, 3.43, 2.45, "D2 (1k)", "#D97706", rad=0.05, label_offset=(-0.05, 0.12))
    _draw_arrow(ax, 6.32, 4.82, 6.93, 4.82, "Scaled", "#4F46E5", label_offset=(0, 0.22))
    _draw_arrow(ax, 7.60, 4.13, 5.40, 3.52, "predict_topic_readiness()", "#4F46E5", label_offset=(-0.1, 0.20))
    _draw_arrow(ax, 6.52, 2.85, 7.13, 2.85, "(s, r, s')", "#059669", label_offset=(0, 0.22))
    _draw_arrow(ax, 7.13, 2.45, 6.52, 2.45, "action a", "#D97706", label_offset=(0, -0.22))
    _draw_arrow(ax, 8.40, 1.88, 7.80, 1.37, "Save .npy", "#059669", label_offset=(0.55, 0))
    _draw_arrow(ax, 9.62, 5.05, 10.23, 4.95, "M1 (Live)", "#4F46E5", label_offset=(0, 0.20))
    _draw_arrow(ax, 10.23, 4.45, 9.62, 4.45, "ANN Config", "#DC2626", label_offset=(0, -0.22))
    _draw_arrow(ax, 10.23, 3.65, 9.72, 2.95, "RL Config", "#DC2626", rad=0.10, label_offset=(0.05, 0.18))
    _draw_arrow(ax, 9.72, 2.35, 10.23, 3.20, "M2 (Live)", "#059669", rad=0.10, label_offset=(0.20, -0.18))
    _draw_arrow(ax, 9.62, 0.90, 10.23, 3.10, "Boot M1/M2", "#475569", rad=0.18, label_offset=(-0.38, -0.28))
    _draw_arrow(ax, 11.30, 3.03, 11.30, 2.42, "JSON Path", "#2563EB", label_offset=(-0.50, 0))
    _draw_arrow(ax, 11.75, 2.42, 11.75, 3.03, "Config/Profile", "#059669", label_offset=(0.68, 0))

    out_path = OUTPUTS_DIR / "arch_data_flow_diagram.png"
    plt.tight_layout(pad=0.3)
    plt.savefig(out_path, dpi=220)
    plt.close(fig)
    return out_path


def add_arch_header(slide, tag: str, title: str, slide_num: int, accent: RGBColor = INDIGO) -> None:
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = LIGHT_BG
    bg.line.fill.background()

    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.28), Inches(3.4), Inches(0.32))
    pill.fill.solid()
    pill.fill.fore_color.rgb = accent
    pill.line.fill.background()
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = tag.upper()
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER

    t_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.66), Inches(12.2), Inches(0.65))
    tf2 = t_box.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = title
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    f_box = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(10.5), Inches(0.30))
    fp = f_box.text_frame.paragraphs[0]
    fp.text = "Software Architecture & Folder Setup  |  adaptive_learning_path_DlRl_Sem2_Project  |  DLRL (UX25CS641B)"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED

    n_box = slide.shapes.add_textbox(Inches(11.8), Inches(7.08), Inches(1.0), Inches(0.30))
    np_p = n_box.text_frame.paragraphs[0]
    np_p.text = f"{slide_num} / {TOTAL_SLIDES}"
    np_p.font.size = Pt(10)
    np_p.font.bold = True
    np_p.font.color.rgb = SLATE
    np_p.alignment = PP_ALIGN.RIGHT


def add_layer_box(slide, top: float, title: str, detail: str, fill_rgb: RGBColor) -> None:
    box = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.65), Inches(top), Inches(12.0), Inches(1.05))
    box.fill.solid()
    box.fill.fore_color.rgb = fill_rgb
    box.line.fill.background()
    tf = box.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    p1.text = f"  {title}"
    p1.font.size = Pt(15)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p2 = tf.add_paragraph()
    p2.text = f"  {detail}"
    p2.font.size = Pt(12)
    p2.font.color.rgb = RGBColor(241, 245, 249)


def build_architecture_pptx() -> Path:
    exec_diag_path = generate_execution_order_diagram()
    dfd_diag_path = generate_data_flow_diagram()

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()

    bar1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(1.5), Inches(1.5), Inches(0.10))
    bar1.fill.solid()
    bar1.fill.fore_color.rgb = BLUE
    bar1.line.fill.background()

    tb1 = s1.shapes.add_textbox(Inches(0.85), Inches(1.8), Inches(11.5), Inches(2.5))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p0 = tf1.paragraphs[0]
    p0.text = "SOFTWARE ARCHITECTURE & ENGINEERING DESIGN"
    p0.font.size = Pt(13)
    p0.font.bold = True
    p0.font.color.rgb = RGBColor(147, 197, 253)
    p0.space_after = Pt(14)

    p1 = tf1.add_paragraph()
    p1.text = "Adaptive Learning Path Recommendation\nSystem Architecture & Folder Setup"
    p1.font.size = Pt(36)
    p1.font.bold = True
    p1.font.color.rgb = WHITE
    p1.space_after = Pt(16)

    p2 = tf1.add_paragraph()
    p2.text = "Repository: adaptive_learning_path_DlRl_Sem2_Project  •  Modular Python + TensorFlow/Keras + Gymnasium + Zero-Dependency Web GUI"
    p2.font.size = Pt(15)
    p2.font.color.rgb = RGBColor(203, 213, 225)

    footer_card = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.85), Inches(5.15), Inches(11.6), Inches(1.3))
    footer_card.fill.solid()
    footer_card.fill.fore_color.rgb = RGBColor(30, 41, 59)
    footer_card.line.color.rgb = RGBColor(71, 85, 105)
    ftf = footer_card.text_frame
    fp1 = ftf.paragraphs[0]
    fp1.text = "DLRL Mini-Project (UX25CS641B)  •  Abhilash, Riaz, and Pradeep"
    fp1.font.size = Pt(14)
    fp1.font.bold = True
    fp1.font.color.rgb = WHITE
    fp2 = ftf.add_paragraph()
    fp2.text = "Covers: Layered Architecture, Folder Setup, Data Flow Diagram (DFD), Execution Order Diagram, Module APIs & REST Contract"
    fp2.font.size = Pt(12.5)
    fp2.font.color.rgb = RGBColor(167, 243, 208)

    # SLIDE 2: 4-Layer Software Architecture
    s2 = prs.slides.add_slide(blank)
    add_arch_header(s2, "1. Layered Architecture", "4-Layer Modular Software Architecture", 2, INDIGO)
    add_layer_box(s2, 1.45, "Layer 1: Presentation & Interactive GUI  (gui/static/, src/demo.py)",
                  "Vanilla HTML5/CSS3/JS SPA (3 tabs, inline SVG DAG & charts, concept-grouped hyperparameters) + CLI demo runner", INDIGO)
    add_layer_box(s2, 2.75, "Layer 2: Application & Orchestration  (gui/server.py, src/train_and_evaluate.py, reports/generate_*)",
                  "ThreadingHTTPServer REST API (/api/*), thread-safe AppState, benchmark orchestration, ReportLab PDF & python-pptx generation", BLUE)
    add_layer_box(s2, 4.05, "Layer 3: Core ML & RL Domain Engines  (src/ann_models.py, src/learning_env.py, src/rl_agents.py, src/config.py)",
                  "TensorFlow/Keras MLP & DNN models, @tf.function inference bridge, Gymnasium MDP (729 states / 12 actions), Value Iteration & Q-Learning", EMERALD)
    add_layer_box(s2, 5.35, "Layer 4: Data, Model & Output Persistence  (data/, models/, outputs/, reports/)",
                  "CSV/JSON datasets, saved .keras / .pkl / .npy weights & policies, benchmark JSON metrics, PNG plots, PDF & PPTX deliverables", SLATE)

    # SLIDE 3: Repository & Folder Setup
    s3 = prs.slides.add_slide(blank)
    add_arch_header(s3, "2. Folder Setup", "Repository Directory Tree & Folder Responsibilities", 3, BLUE)
    tree_lines = [
        "adaptive_learning_path_DlRl_Sem2_Project/",
        "├── .gitignore, README.md         # Git exclusions & quickstart CLI",
        "├── data/                         # Dataset generator & tabular CSV/JSON",
        "│   ├── generate_dataset.py       # Generates 8k interactions + 1k profiles",
        "│   ├── learner_interactions.csv  # Supervised ANN training/test data",
        "│   ├── learner_profiles.csv      # 5 learner archetypes for RL episodes",
        "│   └── curriculum_topics.json    # 6-topic prerequisite DAG metadata",
        "├── src/                          # Core ML, MDP, RL & CLI modules",
        "│   ├── config.py, __init__.py    # Shared paths, DAG, feature constants",
        "│   ├── ann_models.py             # MLP/DNN builder, trainer & inference",
        "│   ├── learning_env.py           # Gymnasium MDP + 729-state builder",
        "│   ├── rl_agents.py              # Random, Heuristic, VI, Q-Learning",
        "│   ├── train_and_evaluate.py     # Benchmark runner & plot exporter",
        "│   └── demo.py                   # Terminal trajectory comparison demo",
        "├── gui/                          # Zero-dependency Web GUI server & SPA",
        "│   ├── server.py                 # ThreadingHTTPServer + JSON REST API",
        "│   └── static/ (index.html, styles.css, app.js)",
        "├── models/, outputs/, reports/   # Saved models, PNG/JSON, PDF & PPTX",
    ]
    add_card(s3, 0.55, 1.45, 7.15, 5.4, "Project Folder Tree", tree_lines, BLUE, title_size=14, body_size=10.2)
    add_styled_table(s3, 7.9, 1.45, 4.9, 5.4, [
        ["Directory", "Role in Architecture"],
        ["data/", "Synthetic data generation & persisted CSV/JSON inputs"],
        ["src/", "Pure ML/RL domain logic, configs, Gymnasium env & CLI"],
        ["gui/", "Local HTTP server & browser SPA (no Streamlit/Flask deps)"],
        ["models/", "Serialized Keras model (.keras), scaler (.pkl), policies (.npy)"],
        ["outputs/", "Experiment summaries (ann/rl_results.json) & PNG diagrams"],
        ["reports/", "Academic report (MD/PDF), 20-slide & 12-slide PPTX decks"],
    ], header_color=NAVY, font_size=10.5)

    # SLIDE 4: Data Flow Diagram (DFD)
    s4 = prs.slides.add_slide(blank)
    add_arch_header(s4, "3. Data Flow Diagram", "End-to-End Level-1 Data Flow Diagram (DFD)", 4, INDIGO)
    s4.shapes.add_picture(str(dfd_diag_path), Inches(0.45), Inches(1.42), width=Inches(12.4))

    # SLIDE 5: Configuration & Data Layer
    s5 = prs.slides.add_slide(blank)
    add_arch_header(s5, "4. Config & Data", "Configuration Management & Data Generation (src/config.py, data/)", 5, EMERALD)
    add_card(s5, 0.55, 1.5, 5.95, 5.25, "Single Source of Truth: src/config.py", [
        "Path resolution via pathlib.Path: BASE_DIR, DATA_DIR, MODELS_DIR, OUTPUTS_DIR, REPORTS_DIR, GUI_DIR (auto-created on import).",
        "Curriculum Graph (TOPICS): 6 ordered nodes T0–T5 with explicit difficulty weights (0.25 → 0.90) and prereqs index lists.",
        "Action & Feature Contracts: MODES = ['Study Concept', 'Practice & Quiz'] → NUM_ACTIONS = 12; ANN_FEATURE_COLS (11 exact columns).",
        "RL Constants: RANDOM_SEED = 42, MASTERY_THRESHOLD = 0.80, PREREQ_READY_THRESHOLD = 0.60, MAX_EPISODE_STEPS = 25.",
    ], EMERALD)
    add_card(s5, 6.85, 1.5, 5.95, 5.25, "Reproducible Data Generator: data/generate_dataset.py", [
        "generate_interactions(8000): Simulates nonlinear latent readiness with prerequisite gap penalties & mode interactions → outcome_tier ∈ {0,1,2}.",
        "generate_learner_profiles(1000): Balanced 200 profiles each across beginner, coder_weak_math, math_weak_code, intermediate, fast_learner.",
        "main(): Writes learner_interactions.csv (593 KB), learner_profiles.csv (84 KB), and curriculum_topics.json (824 B) deterministically.",
    ], BLUE)

    # SLIDE 6: ANN / DNN Subsystem
    s6 = prs.slides.add_slide(blank)
    add_arch_header(s6, "5. ANN Subsystem", "ANN / DNN Subsystem Design (src/ann_models.py)", 6, INDIGO)
    add_styled_table(s6, 0.55, 1.5, 12.2, 3.3, [
        ["Component / Symbol", "Signature / Structure", "Responsibility"],
        ["ANNConfig (dataclass)", "ANN/MLP params (activation, optimizer, lr, batch_size, epochs) + DNN params (hidden_layers, initializer, use_batch_norm, dropout_rate)", "Maps UI & script hyperparameters cleanly into Keras"],
        ["load_and_preprocess_data()", "Stratified 70/15/15 split + StandardScaler", "Prepares X_train/val/test without data leakage"],
        ["build_ann_model()", "Sequential: Input(11) → [Dense → BN → Act → Dropout]×k → Dense(3, Softmax)", "Constructs MLP or Regularized DNN in TensorFlow/Keras"],
        ["train_and_evaluate_model()", "Fits model, computes Accuracy, Macro F1, Confusion Matrix & overfit_gap", "Returns metrics + history + trained Keras model"],
        ["predict_topic_readiness()", "Fast NumPy scaling + cached @tf.function(_fast_infer_fn)", "Computes 0.15·P(Low)+0.55·P(Med)+0.95·P(High) in <0.1ms"],
    ], header_color=INDIGO, font_size=10.5)
    add_card(s6, 0.55, 5.05, 12.2, 1.7, "Performance Engineering: Bridging Keras to the RL Inner Loop", [
        "Calling standard Keras model(x) ~50,000 times inside RL episodes caused ~110s overhead. Caching a typed @tf.function(input_signature=[TensorSpec([None, 11])]) on the model plus vectorized NumPy scaling cut single-rollout time to 0.05s and full GUI RL retraining to ~9.35s.",
    ], EMERALD, title_size=13.5, body_size=12)

    # SLIDE 7: Gymnasium MDP Environment
    s7 = prs.slides.add_slide(blank)
    add_arch_header(s7, "6. MDP Environment", "Gymnasium Environment Architecture (src/learning_env.py)", 7, AMBER)
    add_card(s7, 0.55, 1.5, 5.95, 5.25, "Class: AdaptiveLearningPathEnv(gym.Env)", [
        "Standard OpenAI Gym / Gymnasium interface: observation_space = Box(0, 1, (13,)), action_space = Discrete(12).",
        "reset(seed, options): Loads a learner profile (by index or custom dict from GUI) and computes initial 6-topic ANN readiness.",
        "step(action): Decodes action → (topic_id, mode_is_practice), checks prereqs, queries predict_topic_readiness(), updates mastery, returns (obs, reward, terminated, truncated, info).",
        "Episode ends when all 6 topics ≥ mastery_threshold (terminated=True, +5.0 bonus) or steps == max_steps (truncated=True).",
    ], AMBER)
    add_card(s7, 6.85, 1.5, 5.95, 5.25, "State Discretization & MDP Model Builder", [
        "mastery_to_bins() & encode_discrete_state(): Maps continuous mastery ∈ [0,1]^6 to {0,1,2}^6 base-3 integer ∈ [0, 728] (NUM_DISCRETE_STATES = 729).",
        "decode_discrete_state(): Reconstructs bin tuple from state ID for model-based Dynamic Programming.",
        "build_tabular_mdp_model(ann_model, scaler): Vectorized construction of (729, 12) transition matrices (next_state_advance, prob_advance, expected_reward) powered by ANN readiness.",
    ], BLUE)

    # SLIDE 8: RL Agents & Evaluation Orchestrator
    s8 = prs.slides.add_slide(blank)
    add_arch_header(s8, "7. RL Engine", "RL Agents & Evaluation Pipeline (src/rl_agents.py, train_and_evaluate.py)", 8, EMERALD)
    add_styled_table(s8, 0.55, 1.5, 12.2, 3.3, [
        ["Module & Function", "RL Stage", "Architectural Responsibility"],
        ["RLConfig (dataclass)", "MDP & TD(0)", "Groups MDP/exploration params (gamma, threshold, eps_*) & TD params (alpha, q_episodes)"],
        ["select_random_action() / select_heuristic_action()", "Baselines", "Stateless baseline policies (uniform random vs. prerequisite-aware lowest-mastery rule)"],
        ["train_value_iteration(env, cfg)", "Model-Based DP", "Vectorized Bellman optimality updates over 729×12 MDP model until Δ < vi_theta"],
        ["train_tabular_q_learning(env, cfg, use_decay)", "Model-Free TD(0)", "Model-free off-policy TD(0) loop over 729×12 Q-table; logs rewards & mean max Q(s,a)"],
        ["evaluate_policy() & rollout_single_learner()", "Evaluation", "Evaluates policies on 200 test profiles or produces step-by-step JSON trajectories for GUI/CLI"],
    ], header_color=EMERALD, font_size=10.5)
    add_card(s8, 0.55, 5.05, 12.2, 1.7, "Orchestration & CLI Entrypoints", [
        "src/train_and_evaluate.py: Runs full 800-train / 200-test benchmark, persists models/vi_policy.npy, q_table_fixed.npy, q_table_decay.npy, outputs/rl_results.json, and 3 PNG charts.",
        "src/demo.py: Lightweight standalone CLI demo loading saved models for instant terminal inspection.",
    ], NAVY, title_size=13.5, body_size=12)

    # SLIDE 9: GUI Server & REST API Contract
    s9 = prs.slides.add_slide(blank)
    add_arch_header(s9, "8. GUI Backend", "Zero-Dependency Web Server & REST API (gui/server.py)", 9, BLUE)
    add_card(s9, 0.55, 1.5, 4.7, 5.25, "Server & Concurrency Design", [
        "Built purely on Python stdlib http.server.ThreadingHTTPServer — zero Flask/FastAPI/Streamlit dependencies.",
        "AppState singleton holds active Keras model, StandardScaler, RL policies, learner profiles, and cached dataset.",
        "threading.Lock() guards model updates & retraining calls to prevent race conditions during concurrent browser requests.",
        "Auto-opens http://127.0.0.1:8765 on startup.",
    ], BLUE)
    add_styled_table(s9, 5.5, 1.5, 7.3, 5.25, [
        ["HTTP Endpoint", "Input Payload", "Action & Response"],
        ["GET /\nGET /styles.css, /app.js", "Static asset path", "Path-traversal-safe static file serving from gui/static/"],
        ["GET /api/state", "None", "Returns curriculum DAG, archetypes, defaults, & pre-trained ANN/RL JSON results"],
        ["POST /api/train-ann", "Group A (ANN/MLP) & Group B (DNN Reg.) JSON params", "Rebuilds & trains Keras ANN (~2.0s), swaps STATE.ann_model, returns curves & CM"],
        ["POST /api/train-rl", "Group C (MDP/Explore) & Group D (TD Q-Learn) JSON params", "Runs VI + Fixed/Decay Q-Learning (~9.3s) with active ANN, updates STATE policies"],
        ["POST /api/simulate-path", "Custom learner profile (T0–T5, hours, eng, pace)", "Rolls out all 5 policies in ~0.05s; returns ANN readiness & trajectories"],
    ], header_color=INDIGO, font_size=10.5)

    # SLIDE 10: GUI Frontend Architecture
    s10 = prs.slides.add_slide(blank)
    add_arch_header(s10, "9. GUI Frontend", "Single-Page Frontend & Concept-Grouped Studio (gui/static/)", 10, INDIGO)
    add_card(s10, 0.55, 1.5, 5.95, 2.5, "index.html & styles.css (Modern Web Standards)", [
        "Accessible WAI-ARIA tablist (aria-selected, keyboard ArrowLeft/Right), semantic sticky tables, CSS Grid & Flexbox.",
        "Consistent accent-color controls, live <output> slider bindings, and print/viewport-safe responsive layout.",
    ], INDIGO)
    add_card(s10, 6.85, 1.5, 5.95, 2.5, "app.js (Client Controller & Native SVG Engine)", [
        "Zero charting libraries (no Chart.js/D3): lightweight renderLineChartSVG() and renderCurriculumDAG() generate crisp vector graphics.",
        "Asynchronously syncs state via fetch() to /api/* with live status indicator and button lock guards.",
    ], EMERALD)
    add_styled_table(s10, 0.55, 4.25, 12.2, 2.5, [
        ["GUI Tab / Hyperparameter Group", "DL / RL Concept", "Exposed Controls"],
        ["Group A: ANN / MLP Fundamentals", "Feedforward & Optimization", "Hidden Activation (ReLU/Tanh), Optimizer (Adam/SGD), LR, Batch Size, Epochs"],
        ["Group B: DNN Regularization & Tuning", "Depth & Regularization", "Depth Preset ([32] to [128,64,64,32]), Initializer (He/Glorot), BatchNorm, Dropout"],
        ["Group C: MDP & Exploration Strategy", "MDP & ε-Greedy", "Discount γ, Mastery Threshold, Max Steps, Fixed ε, Min ε, ε-Decay Factor"],
        ["Group D: Tabular Q-Learning & TD(0)", "Model-Free TD Control", "TD Learning Rate α, Training Episodes (400–2,400)"],
    ], header_color=NAVY, font_size=10.5)

    # SLIDE 11: Execution Order Diagram
    s11 = prs.slides.add_slide(blank)
    add_arch_header(s11, "10. Execution Order Diagram", "System Execution Order: Offline Build & Online Runtime", 11, BLUE)
    s11.shapes.add_picture(str(exec_diag_path), Inches(0.45), Inches(1.42), width=Inches(12.4))

    # SLIDE 12: Execution Lifecycle & Architectural Summary
    s12 = prs.slides.add_slide(blank)
    add_arch_header(s12, "11. Execution Lifecycle", "CLI Commands, Artifact Contract & Extensibility", 12, NAVY)
    add_styled_table(s12, 0.55, 1.5, 12.2, 3.3, [
        ["Stage", "Command", "Inputs → Artifacts Produced"],
        ["1. Data Generation", "python -m data.generate_dataset", "config.py → data/learner_interactions.csv, learner_profiles.csv, curriculum_topics.json"],
        ["2. ANN Training", "python -m src.ann_models", "learner_interactions.csv → models/tuned_ann_mastery_model.keras, ann_scaler.pkl, ann_results.json, 3 PNGs"],
        ["3. RL Training & Eval", "python -m src.train_and_evaluate", "Keras model + profiles → models/vi_policy.npy, q_table_*.npy, outputs/rl_results.json, 3 PNGs"],
        ["4. Docs & Decks", "python -m reports.generate_deliverables", "JSONs + PNGs → reports/Project_Report.pdf, Project_Presentation.pptx, Software_Architecture_Presentation.pptx"],
        ["5. Live Demo", "python -m gui.server  |  python -m src.demo", "Loads models/ & outputs/ → Serves http://127.0.0.1:8765 or prints terminal path"],
    ], header_color=BLUE, font_size=10.5)
    add_card(s12, 0.55, 5.05, 12.2, 1.7, "Architectural Takeaways", [
        "Clean separation between domain logic (src/), interactive presentation (gui/), and persisted artifacts (data/, models/, outputs/, reports/) enables independent testing, fast GUI retraining, and effortless future extension (e.g., swapping Tabular Q-Learning for DQN inside rl_agents.py without changing the environment or GUI API).",
    ], EMERALD, title_size=13.5, body_size=12)

    out_path = REPORTS_DIR / "Software_Architecture_Presentation.pptx"
    prs.save(str(out_path))
    return out_path


if __name__ == "__main__":
    p = build_architecture_pptx()
    print(f"Generated 12-slide architecture deck: {p}")
