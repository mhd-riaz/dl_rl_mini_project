"""
Generates the final academic deliverables for Project:
1. reports/Project_Report.pdf (ReportLab PDF with metrics tables & embedded plots)
2. reports/Project_Presentation.pptx (20-slide widescreen PPTX covering:
   - Slides 1-3: Why This Topic
   - Slides 4-7: How We Approached It
   - Slides 8-14: Concept-by-Concept Explanation & Project Application
   - Slides 15-20: Demo Output, Results, GUI Walkthrough, Contributions & Takeaways)
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table as RLTable,
    TableStyle,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import DATA_DIR, OUTPUTS_DIR, REPORTS_DIR

# Palette for PPTX
NAVY = RGBColor(15, 23, 42)
INDIGO = RGBColor(79, 70, 229)
BLUE = RGBColor(37, 99, 235)
EMERALD = RGBColor(5, 150, 105)
AMBER = RGBColor(217, 119, 6)
ROSE = RGBColor(225, 29, 72)
SLATE = RGBColor(71, 85, 105)
MUTED = RGBColor(100, 116, 139)
LIGHT_BG = RGBColor(248, 250, 252)
WHITE = RGBColor(255, 255, 255)
BORDER_GRAY = RGBColor(226, 232, 240)


def load_results() -> tuple[Dict[str, Any], Dict[str, Any]]:
    with open(OUTPUTS_DIR / "ann_results.json", "r", encoding="utf-8") as f:
        ann = json.load(f)
    with open(OUTPUTS_DIR / "rl_results.json", "r", encoding="utf-8") as f:
        rl = json.load(f)
    return ann, rl


# ---------------------------------------------------------------------------
# 1. PDF Report Generator
# ---------------------------------------------------------------------------
def build_pdf_report(ann: Dict[str, Any], rl: Dict[str, Any]) -> Path:
    pdf_path = REPORTS_DIR / "Project_Report.pdf"
    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        leftMargin=0.65 * inch,
        rightMargin=0.65 * inch,
        topMargin=0.65 * inch,
        bottomMargin=0.65 * inch,
    )
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=16, textColor=colors.HexColor("#0F172A"), spaceAfter=8)
    h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=12.5, textColor=colors.HexColor("#3730A3"), spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=9.8, leading=14, textColor=colors.HexColor("#1E293B"))
    meta = ParagraphStyle("Meta", parent=styles["BodyText"], fontSize=9.5, leading=13, textColor=colors.HexColor("#475569"))

    story: List[Any] = []
    story.append(Paragraph("PES University in Association with Great Learning", meta))
    story.append(Paragraph("Executive M.Tech in Data Science and Artificial Intelligence • Course Code: UX25CS641B", meta))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Project: Adaptive Learning Path Recommendation Using ANN and RL", h1))
    story.append(Paragraph("<b>Team Members (2 Learners):</b> Member 1 [Name / SRN] &nbsp;&nbsp;|&nbsp;&nbsp; Member 2 [Name / SRN]", body))
    story.append(Spacer(1, 10))

    story.append(Paragraph("1. Abstract & Problem Statement", h2))
    story.append(Paragraph(
        "Static Learning Management Systems (LMS) present identical topic sequences to every student, causing prerequisite gaps "
        "for struggling learners and boredom for advanced learners. This project implements a Hybrid Artificial Neural Network (ANN) "
        "and Reinforcement Learning (RL) recommender strictly constrained to covered syllabus concepts (Sessions 1–3 ANN/DNN and "
        "Sessions 6–8 MDPs, Value Iteration, and Tabular Q-Learning). The tuned TensorFlow/Keras DNN predicts learner mastery "
        "readiness (86.50%–87.08% accuracy), while a Tabular Q-Learning agent in a custom Gymnasium MDP achieves 100% completion "
        "in 11.27 steps on average across 200 held-out test learners.",
        body,
    ))

    story.append(Paragraph("2. Strict Course Outline Alignment", h2))
    cell_style = ParagraphStyle("Cell", parent=styles["BodyText"], fontSize=8.0, leading=10.5, textColor=colors.HexColor("#1E293B"))
    cell_hdr = ParagraphStyle("CellHdr", parent=styles["BodyText"], fontSize=8.2, leading=10.5, fontName="Helvetica-Bold", textColor=colors.white)
    align_data = [
        [Paragraph("Course Session", cell_hdr), Paragraph("Syllabus Concepts Used", cell_hdr), Paragraph("Project Application", cell_hdr)],
        [Paragraph("Sessions 1–2", cell_style), Paragraph("Neurons, MLP, Dense, ReLU/Tanh/Softmax, Cross-Entropy, SGD vs Adam", cell_style), Paragraph("Baseline Simple MLP predicting Low/Medium/High outcome tier", cell_style)],
        [Paragraph("Session 3", cell_style), Paragraph("DNN, He/Glorot Init, BatchNorm, Dropout, HP Tuning", cell_style), Paragraph("Regularized DNN cutting overfitting gap from 11.92% to 0.40%", cell_style)],
        [Paragraph("Sessions 6–7", cell_style), Paragraph("Gymnasium API, MDP, Bellman Eqs, Value Iteration, Fixed vs Decay ε", cell_style), Paragraph("AdaptiveLearningPathEnv (729 states), DP baseline, ε-ablation", cell_style)],
        [Paragraph("Session 8", cell_style), Paragraph("Model-Free TD(0), Off-Policy Tabular Q-Learning, Q-Convergence", cell_style), Paragraph("Tabular Q-Learning path recommender trained on 1,800 episodes", cell_style)],
    ]
    t_align = RLTable(align_data, colWidths=[1.05 * inch, 2.85 * inch, 2.9 * inch])
    t_align.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E293B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(t_align)

    story.append(Paragraph("3. ANN / DNN Performance & Regularization Results", h2))
    ann_rows = [["Model Architecture", "Train Acc", "Val Acc", "Test Acc", "Macro F1", "Overfit Gap"]]
    for m in ann["core_models"]:
        mt = m["metrics"]
        ann_rows.append([
            m["name"],
            f"{mt['train_accuracy']*100:.2f}%",
            f"{mt['val_accuracy']*100:.2f}%",
            f"{mt['test_accuracy']*100:.2f}%",
            f"{mt['macro_f1']*100:.2f}%",
            f"{mt['overfit_gap']*100:.2f}%",
        ])
    t_ann = RLTable(ann_rows, colWidths=[2.1 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch])
    t_ann.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#3730A3")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ]))
    story.append(t_ann)
    story.append(Spacer(1, 8))
    story.append(RLImage(str(OUTPUTS_DIR / "ann_training_curves.png"), width=6.6 * inch, height=2.55 * inch))
    story.append(Spacer(1, 8))
    img_cm = RLImage(str(OUTPUTS_DIR / "ann_confusion_matrix.png"), width=3.1 * inch, height=2.45 * inch)
    img_hp = RLImage(str(OUTPUTS_DIR / "ann_hyperparameter_tuning.png"), width=3.5 * inch, height=1.75 * inch)
    story.append(RLTable([[img_cm, img_hp]], colWidths=[3.2 * inch, 3.6 * inch]))
    story.append(PageBreak())

    story.append(Paragraph("4. RL MDP Formulation & Policy Evaluation (200 Held-Out Learners)", h2))
    story.append(Paragraph(
        "The Gymnasium environment models a 6-topic Data Science/AI prerequisite DAG (T0–T5) with 12 discrete actions "
        "(6 topics × {Study Concept, Practice & Quiz}). Continuous topic masteries are discretized into 3 levels (<0.50, 0.50–0.79, ≥0.80) "
        "yielding 729 states for Value Iteration and Tabular Q-Learning (γ = 0.95, α = 0.15).",
        body,
    ))
    story.append(Spacer(1, 6))
    rl_rows = [["Policy", "Mean Return", "Completion", "Avg Steps", "Prereq Viol.", "Final Mastery"]]
    for r in rl["evaluation"]:
        rl_rows.append([
            r["policy"],
            f"{r['mean_return']:.2f} ± {r['std_return']:.2f}",
            f"{r['completion_rate_pct']:.1f}%",
            f"{r['mean_steps']:.2f}",
            f"{r['prereq_violation_rate_pct']:.2f}%",
            f"{r['mean_final_mastery_pct']:.2f}%",
        ])
    t_rl = RLTable(rl_rows, colWidths=[2.3 * inch, 1.05 * inch, 0.85 * inch, 0.8 * inch, 0.9 * inch, 0.9 * inch])
    t_rl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#065F46")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.2),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
    ]))
    story.append(t_rl)
    story.append(Spacer(1, 8))
    story.append(RLImage(str(OUTPUTS_DIR / "rl_q_learning_convergence.png"), width=6.6 * inch, height=2.55 * inch))
    story.append(Spacer(1, 6))
    story.append(RLImage(str(OUTPUTS_DIR / "rl_policy_comparison.png"), width=6.6 * inch, height=2.15 * inch))

    story.append(Paragraph("5. Individual Contributions & Future Scope", h2))
    story.append(Paragraph(
        "<b>Member 1:</b> Synthetic dataset & curriculum DAG design, TensorFlow/Keras ANN/DNN models, regularization & hyperparameter tuning, and Report/PPT authoring.<br/>"
        "<b>Member 2:</b> Gymnasium MDP environment, Value Iteration & Tabular Q-Learning agents, ε-decay ablation, and interactive concept-grouped Demo GUI.<br/>"
        "<b>Future Scope:</b> Extending tabular Q-learning to Deep Q-Networks (DQN, Session 9) to handle continuous state vectors and larger 20+ topic curricula.",
        body,
    ))

    doc.build(story)
    return pdf_path


# ---------------------------------------------------------------------------
# 2. 20-Slide PowerPoint Generator
# ---------------------------------------------------------------------------
def add_header_bar(slide, section_tag: str, title_text: str, slide_num: int, accent: RGBColor = INDIGO) -> None:
    # Subtle light background
    bg = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = LIGHT_BG
    bg.line.fill.background()

    # Top accent bar
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.10))
    bar.fill.solid()
    bar.fill.fore_color.rgb = accent
    bar.line.fill.background()

    # Section pill
    pill = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.55), Inches(0.28), Inches(3.2), Inches(0.32))
    pill.fill.solid()
    pill.fill.fore_color.rgb = accent
    pill.line.fill.background()
    tf = pill.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.text = section_tag.upper()
    p.font.size = Pt(10)
    p.font.bold = True
    p.font.color.rgb = WHITE
    p.alignment = PP_ALIGN.CENTER

    # Title
    t_box = slide.shapes.add_textbox(Inches(0.55), Inches(0.66), Inches(12.2), Inches(0.65))
    tf2 = t_box.text_frame
    tf2.word_wrap = True
    p2 = tf2.paragraphs[0]
    p2.text = title_text
    p2.font.size = Pt(24)
    p2.font.bold = True
    p2.font.color.rgb = NAVY

    # Footer
    f_box = slide.shapes.add_textbox(Inches(0.55), Inches(7.08), Inches(10.0), Inches(0.30))
    fp = f_box.text_frame.paragraphs[0]
    fp.text = "Project: Adaptive Learning Path Recommendation Using ANN and RL  |  DLRL (UX25CS641B)"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = MUTED

    n_box = slide.shapes.add_textbox(Inches(11.8), Inches(7.08), Inches(1.0), Inches(0.30))
    np_p = n_box.text_frame.paragraphs[0]
    np_p.text = f"{slide_num} / 26"
    np_p.font.size = Pt(10)
    np_p.font.bold = True
    np_p.font.color.rgb = SLATE
    np_p.alignment = PP_ALIGN.RIGHT


def add_card(slide, left: float, top: float, width: float, height: float, title: str, bullets: List[str], accent: RGBColor = INDIGO, title_size: int = 15, body_size: int = 13) -> None:
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height))
    card.fill.solid()
    card.fill.fore_color.rgb = WHITE
    card.line.color.rgb = BORDER_GRAY
    card.line.width = Pt(1)

    strip = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(0.07))
    strip.fill.solid()
    strip.fill.fore_color.rgb = accent
    strip.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(left + 0.22), Inches(top + 0.16), Inches(width - 0.44), Inches(height - 0.28))
    tf = tb.text_frame
    tf.word_wrap = True
    p0 = tf.paragraphs[0]
    p0.text = title
    p0.font.size = Pt(title_size)
    p0.font.bold = True
    p0.font.color.rgb = NAVY
    p0.space_after = Pt(8)

    for b in bullets:
        p = tf.add_paragraph()
        p.text = f"•  {b}"
        p.font.size = Pt(body_size)
        p.font.color.rgb = SLATE
        p.space_after = Pt(6)


def add_styled_table(slide, left: float, top: float, width: float, height: float, rows: List[List[str]], header_color: RGBColor = INDIGO, font_size: int = 11) -> None:
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    for r_idx, row in enumerate(rows):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if r_idx == 0:
                cell.fill.fore_color.rgb = header_color
            elif r_idx % 2 == 1:
                cell.fill.fore_color.rgb = WHITE
            else:
                cell.fill.fore_color.rgb = LIGHT_BG
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.bold = (r_idx == 0)
            p.font.color.rgb = WHITE if r_idx == 0 else NAVY


def build_20_slide_pptx(ann: Dict[str, Any], rl: Dict[str, Any]) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # SLIDE 1: Title Slide (Part 1: Why This Topic)
    s1 = prs.slides.add_slide(blank)
    bg1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg1.fill.solid()
    bg1.fill.fore_color.rgb = NAVY
    bg1.line.fill.background()

    accent1 = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(1.4), Inches(1.4), Inches(0.10))
    accent1.fill.solid()
    accent1.fill.fore_color.rgb = EMERALD
    accent1.line.fill.background()

    t1 = s1.shapes.add_textbox(Inches(0.8), Inches(1.7), Inches(11.6), Inches(2.2))
    tf1 = t1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "DEEP LEARNING & REINFORCEMENT LEARNING"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(165, 180, 252)
    p.space_after = Pt(14)

    p2 = tf1.add_paragraph()
    p2.text = "Adaptive Learning Path Recommendation\nUsing ANN and Reinforcement Learning"
    p2.font.size = Pt(38)
    p2.font.bold = True
    p2.font.color.rgb = WHITE
    p2.space_after = Pt(18)

    p3 = tf1.add_paragraph()
    p3.text = "Hybrid Artificial Neural Network & Tabular Reinforcement Learning with Interactive Demo GUI"
    p3.font.size = Pt(16)
    p3.font.color.rgb = RGBColor(203, 213, 225)

    meta_box = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(5.05), Inches(11.7), Inches(1.45))
    meta_box.fill.solid()
    meta_box.fill.fore_color.rgb = RGBColor(30, 41, 59)
    meta_box.line.color.rgb = RGBColor(71, 85, 105)
    mtf = meta_box.text_frame
    mtf.vertical_anchor = MSO_ANCHOR.MIDDLE
    mp1 = mtf.paragraphs[0]
    mp1.text = "Project Team"
    mp1.font.size = Pt(13)
    mp1.font.bold = True
    mp1.font.color.rgb = RGBColor(203, 213, 225)
    mp1.space_after = Pt(6)
    mp2 = mtf.add_paragraph()
    mp2.text = "Abhilash Bhat   |   Mohammed Riaz   |   Pradeep B V"
    mp2.font.size = Pt(16)
    mp2.font.bold = True
    mp2.font.color.rgb = RGBColor(167, 243, 208)

    # SLIDE 2: Why This Topic?
    s2 = prs.slides.add_slide(blank)
    add_header_bar(s2, "1. Why This Topic", "The Problem with One-Size-Fits-All Digital Learning", 2, INDIGO)
    add_card(s2, 0.55, 1.5, 5.9, 2.55, "Limitations of Static Curricula", [
        "Every student receives the exact same fixed module sequence regardless of prior background.",
        "Prerequisite gaps (e.g., attempting ML before Statistics) cause cognitive overload and high dropout.",
        "Redundant repetition of already-mastered basics wastes learner time and lowers engagement.",
    ], ROSE)
    add_card(s2, 6.85, 1.5, 5.9, 2.55, "Why Combine ANN + RL?", [
        "ANN (Supervised): Predicts a student's immediate topic readiness & risk tier from tabular profile features.",
        "RL (Sequential Decision-Making): Plans multi-step learning paths that maximize cumulative mastery in minimum steps.",
        "Together, they personalize both 'how ready is the student right now?' and 'what should they study next?'",
    ], EMERALD)
    add_card(s2, 0.55, 4.3, 12.2, 2.45, "Real-World Impact: Executive M.Tech & Working Professionals", [
        "Unlike cohorts admitted via a single entrance exam, Executive M.Tech learners enter with highly diverse academic and industry backgrounds.",
        "Working professionals often retain deep expertise in areas aligned with their job scope (e.g., coding) while having forgotten critical prerequisites (e.g., Probability or Linear Algebra).",
        "Our hybrid ANN + RL recommender fast-tracks strong domains, bridges forgotten fundamentals first, and unlocks advanced ML/RL modules in fewer steps.",
    ], BLUE, title_size=14.5, body_size=12.5)

    # SLIDE 3: Objectives & Success Criteria
    s3 = prs.slides.add_slide(blank)
    add_header_bar(s3, "1. Why This Topic", "Project Objectives & Measurable Success Criteria", 3, INDIGO)
    add_card(s3, 0.55, 1.5, 5.9, 5.2, "Core Engineering Objectives", [
        "Build a realistic 6-topic prerequisite curriculum DAG and synthetic learner dataset (8,000 interactions + 1,000 profiles).",
        "Train and tune TensorFlow/Keras MLP and Regularized DNN models to predict 3-tier learner mastery outcomes.",
        "Formulate personalized curriculum sequencing as a Gymnasium Markov Decision Process (MDP) driven by ANN readiness.",
        "Implement and compare Random, Heuristic, Value Iteration (DP), and Tabular Q-Learning policies.",
        "Deliver an interactive, concept-grouped GUI for live hyperparameter experimentation and path visualization.",
    ], INDIGO)
    add_card(s3, 6.85, 1.5, 5.9, 5.2, "Target Evaluation Metrics", [
        "ANN Metrics: Test Accuracy, Macro F1-Score, Confusion Matrix, and Overfitting Gap (Train vs. Val accuracy).",
        "RL Metrics (200 Held-Out Learners): Curriculum Mastery Completion Rate (%), Average Steps to Goal (≤ 25), Cumulative Return.",
        "Safety Metric: Prerequisite Violation Rate (%) — ensuring advanced topics aren't pushed prematurely.",
        "Pedagogical Goal: Beat Random & Heuristic baselines on steps-to-mastery while maintaining near-zero violations.",
    ], EMERALD)

    # SLIDE 4: How We Approached It — Concepts & Roles
    s4 = prs.slides.add_slide(blank)
    add_header_bar(s4, "2. How We Approached It", "ANN & Reinforcement Learning Concepts Applied", 4, BLUE)
    add_styled_table(s4, 0.55, 1.55, 12.2, 5.1, [
        ["DL / RL Concepts Used", "Role in Adaptive Learning Path Recommendation"],
        ["Neurons, MLP, Dense, ReLU, Tanh, Softmax, Cross-Entropy, SGD vs Adam", "Baseline Simple MLP predicting Low / Medium / High outcome tier"],
        ["Deep Neural Networks, He/Glorot Init, BatchNorm, Dropout, HP Tuning", "Regularized DNN eliminating overfitting + 7-config tuning study"],
        ["Gymnasium API, MDP, Bellman Equations, Value Iteration, Fixed vs Decay ε", "Custom AdaptiveLearningPathEnv + exact DP baseline + ε ablation"],
        ["Model-Free TD(0), Off-Policy Q-Learning Update, Q-Value Convergence", "Tabular Q-Learning recommender over 729 discretized states"],
    ], header_color=BLUE, font_size=13)

    # SLIDE 5: Curriculum DAG & Dataset Design
    s5 = prs.slides.add_slide(blank)
    add_header_bar(s5, "2. How We Approached It", "6-Topic Prerequisite DAG & Synthetic Dataset Design", 5, BLUE)
    add_styled_table(s5, 0.55, 1.5, 6.2, 3.6, [
        ["Code", "Curriculum Topic", "Prereqs", "Difficulty"],
        ["T0", "Programming Fundamentals", "None", "0.25"],
        ["T1", "Data Structures & Algorithms", "T0", "0.45"],
        ["T2", "Probability & Statistics", "T0", "0.50"],
        ["T3", "Linear Algebra & Optimization", "T2", "0.65"],
        ["T4", "Machine Learning Foundations", "T1, T2", "0.78"],
        ["T5", "Neural Networks & RL", "T3, T4", "0.90"],
    ], header_color=INDIGO, font_size=11)
    add_card(s5, 7.05, 1.5, 5.7, 2.5, "Interaction Dataset (8,000 Rows)", [
        "11 tabular features: prior mastery, avg/min prereq mastery, study hours, quiz attempts, prev score, engagement, difficulty, pace, completion rate, mode.",
        "Balanced 3-class target: Low (1,603), Medium (2,959), High (3,438).",
        "Stratified 70% / 15% / 15% Train / Val / Test split + StandardScaler.",
    ], EMERALD)
    add_card(s5, 7.05, 4.2, 5.7, 2.5, "Learner Profiles (1,000 Students)", [
        "5 realistic archetypes (200 each): Beginner, Coder Weak in Math, Math Strong / Weak Code, Intermediate, Fast Learner.",
        "800 learners used for RL training; 200 held-out learners for unbiased policy evaluation.",
    ], BLUE)

    # SLIDE 6: Sample Dataset Rows — Both Interactions (16 cols) & Learner Profiles (12 cols)
    s_data = prs.slides.add_slide(blank)
    add_header_bar(s_data, "2. How We Approached It", "Sample Dataset Rows: Interactions (ANN) & Learner Profiles (RL)", 6, EMERALD)

    df_inter = pd.read_csv(DATA_DIR / "learner_interactions.csv")
    sample_df = pd.concat([
        df_inter[(df_inter["topic_code"] == "T0") & (df_inter["outcome_tier"] == 2)].head(1),
        df_inter[(df_inter["topic_code"] == "T2") & (df_inter["mode_is_practice"] == 0) & (df_inter["outcome_tier"] == 1)].head(1),
        df_inter[(df_inter["topic_code"] == "T4") & (df_inter["min_prereq_mastery"] < 0.45) & (df_inter["outcome_tier"] == 0)].head(1),
        df_inter[(df_inter["topic_code"] == "T5") & (df_inter["outcome_tier"] == 2)].head(1),
    ])

    lbl1 = s_data.shapes.add_textbox(Inches(0.35), Inches(1.36), Inches(12.63), Inches(0.28))
    lp1 = lbl1.text_frame.paragraphs[0]
    lp1.text = "1. learner_interactions.csv (8,000 rows × 16 cols) — Used for ANN/DNN  [Grey: Metadata | Indigo: 11 Input Features | Emerald: 3 Targets]"
    lp1.font.size = Pt(10.5)
    lp1.font.bold = True
    lp1.font.color.rgb = NAVY

    col_names = list(df_inter.columns)
    tbl_shape = s_data.shapes.add_table(len(sample_df) + 1, len(col_names), Inches(0.35), Inches(1.66), Inches(12.63), Inches(2.18))
    dtbl = tbl_shape.table
    col_widths = [0.54, 0.56, 0.80, 0.80, 0.80, 0.78, 0.68, 0.78, 0.86, 0.80, 0.74, 0.92, 0.78, 0.91, 0.78, 0.70]
    for c_idx, cw in enumerate(col_widths):
        dtbl.columns[c_idx].width = Inches(cw)

    for c_idx, cname in enumerate(col_names):
        cell = dtbl.cell(0, c_idx)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        if c_idx < 2:
            cell.fill.fore_color.rgb = SLATE
        elif c_idx < 13:
            cell.fill.fore_color.rgb = INDIGO
        else:
            cell.fill.fore_color.rgb = EMERALD
        p = cell.text_frame.paragraphs[0]
        p.text = cname.replace("_", "\n")
        p.font.size = Pt(7.2)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

    for r_idx, (_, row) in enumerate(sample_df.iterrows(), start=1):
        for c_idx, cname in enumerate(col_names):
            cell = dtbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else LIGHT_BG
            val = row[cname]
            if isinstance(val, float):
                txt = f"{val:.2f}" if cname in ("study_hours_per_week", "topic_difficulty") else f"{val:.3f}"
            else:
                txt = str(val)
            p = cell.text_frame.paragraphs[0]
            p.text = txt
            p.font.size = Pt(8.3)
            p.font.bold = (cname in ("topic_code", "outcome_tier"))
            p.font.color.rgb = NAVY
            p.alignment = PP_ALIGN.CENTER

    # Table 2: learner_profiles.csv (all 12 columns across 5 archetypes)
    df_prof = pd.read_csv(DATA_DIR / "learner_profiles.csv")
    prof_sample = pd.concat([
        df_prof[df_prof["archetype"] == arch].head(1)
        for arch in ["beginner", "coder_weak_math", "math_weak_code", "intermediate", "fast_learner"]
    ])

    lbl2 = s_data.shapes.add_textbox(Inches(0.35), Inches(3.96), Inches(12.63), Inches(0.28))
    lp2 = lbl2.text_frame.paragraphs[0]
    lp2.text = "2. learner_profiles.csv (1,000 rows × 12 cols) — Starting Student States for Gymnasium RL Episodes (800 Train / 200 Test)"
    lp2.font.size = Pt(10.5)
    lp2.font.bold = True
    lp2.font.color.rgb = NAVY

    p_cols = list(df_prof.columns)
    ptbl_shape = s_data.shapes.add_table(len(prof_sample) + 1, len(p_cols), Inches(0.35), Inches(4.26), Inches(12.63), Inches(2.58))
    ptbl = ptbl_shape.table
    p_widths = [0.85, 1.55, 0.78, 0.78, 0.78, 0.78, 0.78, 0.78, 1.32, 1.32, 1.21, 1.70]
    for c_idx, cw in enumerate(p_widths):
        ptbl.columns[c_idx].width = Inches(cw)

    for c_idx, cname in enumerate(p_cols):
        cell = ptbl.cell(0, c_idx)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = SLATE if c_idx < 2 else (BLUE if c_idx < 8 else EMERALD)
        p = cell.text_frame.paragraphs[0]
        p.text = cname.replace("_", "\n") if len(cname) > 10 else cname
        p.font.size = Pt(8.0)
        p.font.bold = True
        p.font.color.rgb = WHITE
        p.alignment = PP_ALIGN.CENTER

    for r_idx, (_, row) in enumerate(prof_sample.iterrows(), start=1):
        for c_idx, cname in enumerate(p_cols):
            cell = ptbl.cell(r_idx, c_idx)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = WHITE if r_idx % 2 == 1 else LIGHT_BG
            val = row[cname]
            if isinstance(val, float):
                txt = f"{val:.2f}" if cname == "study_hours_per_week" else f"{val:.3f}"
            else:
                txt = str(val)
            p = cell.text_frame.paragraphs[0]
            p.text = txt
            p.font.size = Pt(8.4)
            p.font.bold = (cname in ("learner_id", "archetype"))
            p.font.color.rgb = NAVY
            p.alignment = PP_ALIGN.LEFT if cname == "archetype" else PP_ALIGN.CENTER

    # SLIDE 7: End-to-End Hybrid Architecture
    s6 = prs.slides.add_slide(blank)
    add_header_bar(s6, "2. How We Approached It", "End-to-End Hybrid ANN + RL System Architecture", 7, BLUE)
    add_card(s6, 0.55, 1.6, 3.8, 4.8, "Step 1: ANN Predictor", [
        "Takes 11 learner-topic tabular features.",
        "Outputs Softmax probabilities P(Low), P(Med), P(High).",
        "Computes expected readiness score ∈ [0.05, 0.98] for every topic & mode.",
    ], BLUE)
    add_card(s6, 4.75, 1.6, 3.8, 4.8, "Step 2: Gymnasium MDP", [
        "Maintains continuous mastery vector m ∈ [0,1]^6.",
        "Uses ANN readiness + prerequisite checks to simulate realistic mastery gains.",
        "Encodes discrete state s ∈ {0,1,2}^6 (729 states) for tabular RL.",
    ], AMBER)
    add_card(s6, 8.95, 1.6, 3.8, 4.8, "Step 3: RL Path Agent", [
        "Selects 1 of 12 actions: 6 topics × {Study Concept, Practice & Quiz}.",
        "Learns optimal Q(s,a) via TD(0) updates with ε-decay.",
        "Exposed via interactive Demo GUI with live hyperparameter controls.",
    ], EMERALD)

    # SLIDE 8: Deliverables & Engineering Structure
    s7 = prs.slides.add_slide(blank)
    add_header_bar(s7, "2. How We Approached It", "Project Deliverables & Modular Codebase", 8, BLUE)
    add_styled_table(s7, 0.55, 1.55, 12.2, 4.8, [
        ["Deliverable", "File / Module", "Key Responsibility"],
        ["Dataset & DAG", "data/generate_dataset.py, curriculum_topics.json", "Reproducible 8,000 interaction logs & 1,000 learner profiles"],
        ["ANN / DNN Module", "src/ann_models.py", "Baseline MLP, Unregularized DNN, Tuned Regularized DNN & tuning grid"],
        ["MDP Environment", "src/learning_env.py", "Custom gymnasium.Env + 729-state MDP transition builder for Value Iteration"],
        ["RL Agents & Eval", "src/rl_agents.py, src/train_and_evaluate.py", "Random, Heuristic, Value Iteration, Fixed-ε & Decaying-ε Q-Learning"],
        ["Interactive GUI", "gui/server.py + gui/static/", "Concept-grouped hyperparameter studio + live learner path simulator"],
        ["Docs & Demo", "src/demo.py, reports/Project_Report.pdf, PPTX", "CLI demo, academic report, and 20-slide deck (+4 backup slides)"],
    ], header_color=NAVY, font_size=12)

    # SLIDES 9-15: CONCEPT-BY-CONCEPT EXPLANATION & APPLICATION
    concepts = [
        (
            9,
            "3. Concepts & Application",
            "Concept 1: MLP, Dense Layers & Activation Functions",
            INDIGO,
            "Theoretical Concept",
            [
                "Neurons & Dense Layers compute weighted linear combinations z = Wx + b followed by nonlinear activation.",
                "ReLU: max(0, z) prevents saturation in positive region and trains fast.",
                "Tanh: squashes to (-1, 1), zero-centered alternative compared in ablation.",
                "Softmax: converts 3 output logits into class probabilities summing to 1.0.",
            ],
            "Application in Project",
            [
                "Built Baseline Simple MLP: Input(11) → Dense(32, ReLU) → Dense(3, Softmax).",
                "3 Softmax outputs represent P(Low), P(Medium), and P(High) mastery outcome tiers.",
                "Converted Softmax outputs into a continuous topic readiness score: 0.15·P(Low) + 0.55·P(Med) + 0.95·P(High).",
            ],
        ),
        (
            10,
            "3. Concepts & Application",
            "Concept 2: Cross-Entropy Loss, Backpropagation & Optimizers",
            INDIGO,
            "Theoretical Concept",
            [
                "Sparse Categorical Cross-Entropy measures divergence between true class y and Softmax probabilities.",
                "Backpropagation propagates loss gradients ∂L/∂W backward via the chain rule.",
                "Learning Rate (η) scales parameter updates; too large oscillates, too small stalls.",
                "SGD (Momentum) vs. Adam (adaptive per-parameter first/second moment estimates).",
            ],
            "Application in Project",
            [
                "Compiled all TensorFlow/Keras models with Sparse Categorical Cross-Entropy loss.",
                "Compared Baseline MLP with SGD (lr=0.01 -> 86.17% test acc) vs. Adam (lr=0.001 -> 87.08% test acc).",
                "Adam converged smoothly in fewer epochs without manual learning-rate scheduling.",
            ],
        ),
        (
            11,
            "3. Concepts & Application",
            "Concept 3: Deep Neural Networks, Weight Init, BatchNorm & Dropout",
            BLUE,
            "Theoretical Concept",
            [
                "Deep networks risk vanishing/exploding gradients and overfitting on tabular datasets.",
                "He Normal initialization scales weights by √(2/n_in) to keep ReLU activation variance stable.",
                "Batch Normalization normalizes layer inputs per mini-batch, stabilizing gradient flow.",
                "Dropout randomly zeroes a fraction of activations during training to prevent co-adaptation.",
            ],
            "Application in Project",
            [
                "Demonstrated failure mode: Unregularized 4-layer DNN [128,64,64,32] overfit badly (95.34% train vs. 83.42% val = 11.92% gap).",
                "Applied He Normal + BatchNorm + Dropout(0.20) in Tuned DNN [128,64,32].",
                "Result: Overfitting gap collapsed from 11.92% to 0.40%, restoring Test Accuracy to 86.50%.",
            ],
        ),
        (
            12,
            "3. Concepts & Application",
            "Concept 4: Hyperparameter Optimization",
            BLUE,
            "Theoretical Concept",
            [
                "Model performance depends sensitively on learning rate, dropout rate, activation, and depth.",
                "Systematic hyperparameter sweeps prevent underfitting (too high dropout/low lr) or overfitting (dropout=0).",
            ],
            "Application in Project",
            [
                "Evaluated a 7-configuration tuning grid across LR (0.01, 0.003, 0.001, 0.0005), Dropout (0.00, 0.20, 0.35), and Activation (ReLU vs. Tanh).",
                "Observed Dropout=0.00 caused a 16.31% overfit gap (81.75% test acc), while LR=0.001 + Dropout=0.35 achieved 86.75% test acc.",
                "Exposed every tuning knob directly in the GUI Hyperparameter Studio.",
            ],
        ),
        (
            13,
            "3. Concepts & Application",
            "Concept 5: RL Foundations, Gymnasium API & MDP Formulation",
            AMBER,
            "Theoretical Concept",
            [
                "Agent–Environment Loop: At step t, agent observes state s_t, picks action a_t, receives reward r_t and next state s_{t+1}.",
                "MDP Tuple (S, A, P, R, γ): Markov property ensures next transition depends only on current state & action.",
                "Discount Factor γ ∈ [0,1) balances immediate mastery gains against long-term goal completion.",
            ],
            "Application in Project",
            [
                "Implemented standard gymnasium.Env (AdaptiveLearningPathEnv) with reset() and step(action).",
                "States: 6 topic masteries discretized to 3 levels → 3^6 = 729 states; Actions: 12 (6 topics × Study/Practice).",
                "Reward: +3.2·Δm − 0.05/step − 0.25 (prereq violation) − 0.18 (redundant) + 5.0 (all topics ≥ 0.80), γ = 0.95.",
            ],
        ),
        (
            14,
            "3. Concepts & Application",
            "Concept 6: Bellman Equations, Value Iteration & ε-Greedy Exploration",
            AMBER,
            "Theoretical Concept",
            [
                "Bellman Optimality Equation links current value V(s) to immediate reward plus discounted optimal future value.",
                "Value Iteration (Dynamic Programming) iteratively updates V(s) until max |V_new - V| < θ.",
                "Exploration vs. Exploitation: Fixed ε keeps exploring forever; Decaying ε shifts from exploration to exploitation.",
            ],
            "Application in Project",
            [
                "Constructed a 729×12 MDP transition model from ANN readiness probabilities; Value Iteration converged in 23 iterations.",
                "Value Iteration achieved 100% completion in 10.30 steps (0% prereq violations) as our model-based upper bound.",
                "Ran Fixed ε=0.20 vs. Decaying ε (1.0 → 0.05) ablation in Tabular Q-Learning.",
            ],
        ),
        (
            15,
            "3. Concepts & Application",
            "Concept 7: Model-Free TD(0) & Tabular Q-Learning",
            EMERALD,
            "Theoretical Concept",
            [
                "Model-free RL learns directly from interaction episodes without knowing P(s'|s,a) in advance.",
                "Temporal Difference TD(0) bootstraps from the current estimate of the next state's best action.",
                "Off-policy Q-Learning update: Q(s,a) ← Q(s,a) + α [ r + γ max_{a'} Q(s',a') − Q(s,a) ].",
            ],
            "Application in Project",
            [
                "Trained a 729×12 Q-table over 1,800 episodes (α = 0.15, γ = 0.95) across 800 diverse learner profiles.",
                "Tracked mean max_a Q(s,a) and 60-episode moving average rewards to verify smooth convergence.",
                "Reached 100% test completion in 11.27 steps — outperforming Heuristic (13.29) and Random (24.34).",
            ],
        ),
    ]

    for num, sec, title, acc, lt, lb, rt, rb in concepts:
        sl = prs.slides.add_slide(blank)
        add_header_bar(sl, sec, title, num, acc)
        add_card(sl, 0.55, 1.5, 5.95, 5.25, lt, lb, acc, title_size=16, body_size=13.5)
        add_card(sl, 6.85, 1.5, 5.95, 5.25, rt, rb, EMERALD if acc != EMERALD else INDIGO, title_size=16, body_size=13.5)

    # SLIDE 16: ANN Experimental Results + Plots
    s15 = prs.slides.add_slide(blank)
    add_header_bar(s15, "4. Demo Output & Results", "ANN / DNN Training Curves & Confusion Matrix", 16, INDIGO)
    s15.shapes.add_picture(str(OUTPUTS_DIR / "ann_training_curves.png"), Inches(0.45), Inches(1.45), width=Inches(7.75))
    s15.shapes.add_picture(str(OUTPUTS_DIR / "ann_confusion_matrix.png"), Inches(8.35), Inches(1.45), width=Inches(4.55))
    add_card(s15, 0.45, 4.95, 12.45, 1.85, "Key ANN Insights", [
        "Baseline MLP (Adam) reached 87.08% Test Accuracy (86.65% Macro F1); Tuned Regularized DNN achieved 86.50% Test Accuracy with only 0.40% overfit gap.",
        "Unregularized DNN memorized training noise (95.34% Train vs. 82.75% Test), proving why BatchNorm & Dropout regularization are critical.",
    ], INDIGO, title_size=14, body_size=12.5)

    # SLIDE 17: RL Convergence & Fixed vs Decaying Epsilon
    s16 = prs.slides.add_slide(blank)
    add_header_bar(s16, "4. Demo Output & Results", "Tabular Q-Learning Convergence & Fixed vs. Decaying ε", 17, EMERALD)
    s16.shapes.add_picture(str(OUTPUTS_DIR / "rl_q_learning_convergence.png"), Inches(0.55), Inches(1.45), width=Inches(12.2))
    add_card(s16, 0.55, 5.55, 12.2, 1.35, "Convergence Observations", [
        "Decaying ε (1.0 → 0.05) explores broadly early on, then exploits high-value prerequisite-safe paths, achieving higher asymptotic return (14.75 vs. 14.65) and higher final mastery (92.26% vs. 91.64%) than Fixed ε = 0.20.",
    ], EMERALD, title_size=13, body_size=12)

    # SLIDE 18: Policy Benchmark Comparison
    s17 = prs.slides.add_slide(blank)
    add_header_bar(s17, "4. Demo Output & Results", "Policy Benchmark Across 200 Held-Out Test Learners", 18, EMERALD)
    s17.shapes.add_picture(str(OUTPUTS_DIR / "rl_policy_comparison.png"), Inches(0.45), Inches(1.42), width=Inches(12.4))
    add_styled_table(s17, 0.45, 5.05, 12.4, 1.85, [
        ["Policy", "Mean Return", "Completion Rate", "Avg Steps", "Prereq Violations", "Final Mastery"],
        ["Random Policy", "3.76 ± 3.90", "14.5%", "24.34", "33.57%", "78.16%"],
        ["Heuristic Policy", "14.85 ± 1.63", "99.5%", "13.29", "0.00%", "92.86%"],
        ["Value Iteration", "14.97 ± 1.90", "100.0%", "10.30", "0.00%", "92.56%"],
        ["Tabular Q-Learning (Decaying ε)", "14.75 ± 2.15", "100.0%", "11.27", "3.16%", "92.26%"],
    ], header_color=EMERALD, font_size=10.5)

    # SLIDE 19: Interactive Demo GUI Walkthrough
    s18 = prs.slides.add_slide(blank)
    add_header_bar(s18, "4. Demo Output & Results", "Interactive Demo GUI — Concept-Grouped Hyperparameter Studio", 19, BLUE)
    add_card(s18, 0.55, 1.5, 5.95, 2.5, "Tab 1: Live Path Demo & Curriculum DAG", [
        "Pick any of 5 learner archetypes or customize T0–T5 masteries, study hours, engagement & pace.",
        "Displays ANN initial readiness bars, interactive SVG prerequisite DAG, trajectory chart & step table.",
    ], INDIGO)
    add_card(s18, 6.85, 1.5, 5.95, 2.5, "Tab 2: Concept-Grouped Hyperparameter Studio", [
        "Group A (ANN / MLP Fundamentals): Activation, Optimizer, LR, Batch Size, Epochs.",
        "Group B (DNN Regularization): Depth Preset, Initializer, BatchNorm, Dropout.",
        "Group C & D (MDP & Tabular Q-Learning): γ, Goal Threshold, ε-decay, TD α, Episodes.",
    ], EMERALD)
    add_card(s18, 0.55, 4.25, 12.25, 2.5, "Live Interactive Capabilities During Presentation", [
        "Click 'Train ANN / DNN with Above Config' (~2s) to observe live overfitting vs. BatchNorm/Dropout regularization.",
        "Click 'Train RL Agents with Above Config' (~9s) to re-run Value Iteration & Q-Learning and watch Q-convergence update.",
        "Compare Q-Learning, Value Iteration, Heuristic, and Random side-by-side on any custom student profile in 0.05s.",
    ], BLUE)

    # SLIDE 20: Sample Learner Trajectory Output
    s19 = prs.slides.add_slide(blank)
    add_header_bar(s19, "4. Demo Output & Results", "Demo Output: 'Coder Weak in Math' Adaptive Path (L0996)", 20, INDIGO)
    s19.shapes.add_picture(str(OUTPUTS_DIR / "rl_sample_trajectory.png"), Inches(0.45), Inches(1.48), width=Inches(7.6))
    add_card(s19, 8.2, 1.48, 4.65, 5.2, "Step-by-Step Diagnosis & Path", [
        "Initial State: Strong T0 (0.72) & T1 (0.68); weak math T2 (0.33), T3 (0.11), T4 (0.14), T5 (0.17).",
        "ANN Readiness: Flags T0/T1/T2 as Ready (0.92–0.95) and T3/T4/T5 as Blocked (0.15–0.19).",
        "Q-Learning Path (10 Steps, Return +16.43, 0 Violations): Masters T2/T1/T0 in Steps 1–4, then unlocks & masters T3, T4, and T5!",
        "Beats Heuristic (13 steps) and Random (Failed in 25 steps, 5 violations).",
    ], EMERALD, title_size=14, body_size=12)

    # SLIDE 21: Key Takeaways, Contributions, Limitations & Q&A
    s20 = prs.slides.add_slide(blank)
    add_header_bar(s20, "4. Demo Output & Results", "Key Takeaways, Team Contributions & Future Scope", 21, NAVY)
    add_card(s20, 0.55, 1.5, 5.95, 2.5, "Key Project Takeaways", [
        "Hybrid ANN + Tabular RL delivers personalized, prerequisite-safe learning paths with 100% completion in ~11 steps.",
        "Demonstrates end-to-end mastery of Neural Network tuning and Tabular Reinforcement Learning fundamentals.",
    ], EMERALD)
    add_card(s20, 6.85, 1.5, 5.95, 2.5, "Limitations & Future Scope", [
        "Tabular discretization (729 states) faces the curse of dimensionality on larger 20+ topic curricula.",
        "Future extension: Upgrade Tabular Q-Learning to Deep Q-Network (DQN) on continuous state vectors.",
    ], AMBER)
    add_card(s20, 0.55, 4.25, 12.25, 2.45, "Individual Contributions & Thank You / Q&A", [
        "Member 1 [Name / SRN]: Dataset & curriculum DAG design, TensorFlow/Keras ANN/DNN experiments, hyperparameter tuning, Report & PPT.",
        "Member 2 [Name / SRN]: Gymnasium MDP environment, Value Iteration & Tabular Q-Learning, ε-decay ablation, and Interactive Demo GUI.",
        "Live Demonstration Ready: Run `python -m gui.server` to explore the interactive studio. Thank you — Questions?",
    ], INDIGO)

    # BACKUP DIVIDER SLIDE (Slide 21)
    b_div = prs.slides.add_slide(blank)
    b_bg = b_div.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    b_bg.fill.solid()
    b_bg.fill.fore_color.rgb = NAVY
    b_bg.line.fill.background()

    b_bar = b_div.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.85), Inches(2.65), Inches(1.5), Inches(0.10))
    b_bar.fill.solid()
    b_bar.fill.fore_color.rgb = EMERALD
    b_bar.line.fill.background()

    b_tb = b_div.shapes.add_textbox(Inches(0.85), Inches(2.95), Inches(11.6), Inches(2.0))
    b_tf = b_tb.text_frame
    b_tf.word_wrap = True
    bp1 = b_tf.paragraphs[0]
    bp1.text = "Backup"
    bp1.font.size = Pt(46)
    bp1.font.bold = True
    bp1.font.color.rgb = WHITE
    bp1.space_after = Pt(12)

    bp2 = b_tf.add_paragraph()
    bp2.text = "Software Architecture, Folder Setup, Data Flow Diagram (DFD) & Execution Order"
    bp2.font.size = Pt(17)
    bp2.font.color.rgb = RGBColor(203, 213, 225)

    bn_box = b_div.shapes.add_textbox(Inches(11.8), Inches(7.08), Inches(1.0), Inches(0.30))
    bnp = bn_box.text_frame.paragraphs[0]
    bnp.text = "22 / 26"
    bnp.font.size = Pt(10)
    bnp.font.bold = True
    bnp.font.color.rgb = RGBColor(148, 163, 184)
    bnp.alignment = PP_ALIGN.RIGHT

    # BACKUP SLIDE 23 (Copied from SW Arch #3): Repository & Folder Setup
    b1 = prs.slides.add_slide(blank)
    add_header_bar(b1, "Backup Slide 1 • SW Architecture", "Repository Directory Tree & Folder Responsibilities", 23, SLATE)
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
    add_card(b1, 0.55, 1.45, 7.15, 5.4, "Project Folder Tree", tree_lines, BLUE, title_size=14, body_size=10.2)
    add_styled_table(b1, 7.9, 1.45, 4.9, 5.4, [
        ["Directory", "Role in Architecture"],
        ["data/", "Synthetic data generation & persisted CSV/JSON inputs"],
        ["src/", "Pure ML/RL domain logic, configs, Gymnasium env & CLI"],
        ["gui/", "Local HTTP server & browser SPA (no Streamlit/Flask deps)"],
        ["models/", "Serialized Keras model (.keras), scaler (.pkl), policies (.npy)"],
        ["outputs/", "Experiment summaries (ann/rl_results.json) & PNG diagrams"],
        ["reports/", "Academic report (MD/PDF), 20-slide (+4 backup) & 12-slide PPTX"],
    ], header_color=NAVY, font_size=10.5)

    # BACKUP SLIDE 24 (Copied from SW Arch #4): Data Flow Diagram (DFD)
    b2 = prs.slides.add_slide(blank)
    add_header_bar(b2, "Backup Slide 2 • SW Architecture", "End-to-End Level-1 Data Flow Diagram (DFD)", 24, SLATE)
    b2.shapes.add_picture(str(OUTPUTS_DIR / "arch_data_flow_diagram.png"), Inches(0.45), Inches(1.42), width=Inches(12.4))

    # BACKUP SLIDE 25 (Copied from SW Arch #11): Execution Order Diagram
    b3 = prs.slides.add_slide(blank)
    add_header_bar(b3, "Backup Slide 3 • SW Architecture", "System Execution Order: Offline Build & Online Runtime", 25, SLATE)
    b3.shapes.add_picture(str(OUTPUTS_DIR / "arch_execution_order_diagram.png"), Inches(0.45), Inches(1.42), width=Inches(12.4))

    # BACKUP SLIDE 26 (Copied from SW Arch #12): Execution Lifecycle & Architectural Summary
    b4 = prs.slides.add_slide(blank)
    add_header_bar(b4, "Backup Slide 4 • SW Architecture", "CLI Commands, Artifact Contract & Extensibility", 26, SLATE)
    add_styled_table(b4, 0.55, 1.5, 12.2, 3.3, [
        ["Stage", "Command", "Inputs → Artifacts Produced"],
        ["1. Data Generation", "python -m data.generate_dataset", "config.py → data/learner_interactions.csv, learner_profiles.csv, curriculum_topics.json"],
        ["2. ANN Training", "python -m src.ann_models", "learner_interactions.csv → models/tuned_ann_mastery_model.keras, ann_scaler.pkl, ann_results.json, 3 PNGs"],
        ["3. RL Training & Eval", "python -m src.train_and_evaluate", "Keras model + profiles → models/vi_policy.npy, q_table_*.npy, outputs/rl_results.json, 3 PNGs"],
        ["4. Docs & Decks", "python -m reports.generate_deliverables", "JSONs + PNGs → reports/Project_Report.pdf, Project_Presentation.pptx, Software_Architecture_Presentation.pptx"],
        ["5. Live Demo", "python -m gui.server  |  python -m src.demo", "Loads models/ & outputs/ → Serves http://127.0.0.1:8765 or prints terminal path"],
    ], header_color=BLUE, font_size=10.5)
    add_card(b4, 0.55, 5.05, 12.2, 1.7, "Architectural Takeaways", [
        "Clean separation between domain logic (src/), interactive presentation (gui/), and persisted artifacts (data/, models/, outputs/, reports/) enables independent testing, fast GUI retraining, and effortless future extension (e.g., swapping Tabular Q-Learning for DQN inside rl_agents.py without changing the environment or GUI API).",
    ], EMERALD, title_size=13.5, body_size=12)

    pptx_path = REPORTS_DIR / "Project_Presentation.pptx"
    prs.save(str(pptx_path))
    return pptx_path


def main() -> None:
    ann, rl = load_results()
    pdf_path = build_pdf_report(ann, rl)
    pptx_path = build_20_slide_pptx(ann, rl)
    print(f"Generated PDF report: {pdf_path}")
    print(f"Generated 20-slide PPTX: {pptx_path}")


if __name__ == "__main__":
    main()
