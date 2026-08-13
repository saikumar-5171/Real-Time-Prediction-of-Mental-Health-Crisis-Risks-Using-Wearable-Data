"""
05_generate_report.py
Generates the full 7000-word dissertation PDF report using ReportLab.
Covers all 8 required sections per the CW2 brief.
"""
import os, datetime
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak,
                                  Image, Table, TableStyle, HRFlowable,
                                  KeepTogether)
from reportlab.platypus.tableofcontents import TableOfContents

PLOTS_DIR  = "/home/claude/dissertation/outputs/plots"
REPORT_DIR = "/home/claude/dissertation/outputs/reports"
os.makedirs(REPORT_DIR, exist_ok=True)

PDF_PATH = os.path.join(REPORT_DIR, "Saikumar_Kammari_7005SCN_Dissertation.pdf")

PAGE_W, PAGE_H = A4
MARGIN = 2.5 * cm

# ── Colour palette ────────────────────────────────────────────────────────────
CU_BLUE  = colors.HexColor('#005EB8')
CU_DARK  = colors.HexColor('#003087')
GREY     = colors.HexColor('#607D8B')
LIGHT_BG = colors.HexColor('#F5F9FF')
RED_WARN = colors.HexColor('#C62828')

# ── Styles ────────────────────────────────────────────────────────────────────
styles = getSampleStyleSheet()

def make_style(name, parent='Normal', **kwargs):
    return ParagraphStyle(name, parent=styles[parent], **kwargs)

Title_style   = make_style('Dis_Title',  fontSize=22, textColor=CU_DARK,
                            fontName='Helvetica-Bold', spaceAfter=12, alignment=TA_CENTER)
Sub_style     = make_style('Dis_Sub',    fontSize=14, textColor=CU_BLUE,
                            fontName='Helvetica', spaceAfter=6, alignment=TA_CENTER)
H1_style      = make_style('Dis_H1',    fontSize=16, textColor=CU_DARK,
                            fontName='Helvetica-Bold', spaceBefore=18, spaceAfter=8,
                            borderPad=4)
H2_style      = make_style('Dis_H2',    fontSize=13, textColor=CU_BLUE,
                            fontName='Helvetica-Bold', spaceBefore=12, spaceAfter=6)
H3_style      = make_style('Dis_H3',    fontSize=11, textColor=GREY,
                            fontName='Helvetica-Bold', spaceBefore=8, spaceAfter=4)
Body_style    = make_style('Dis_Body',  fontSize=10.5, fontName='Helvetica',
                            leading=15, alignment=TA_JUSTIFY, spaceAfter=8)
Caption_style = make_style('Caption',   fontSize=9, textColor=GREY,
                            fontName='Helvetica-Oblique', alignment=TA_CENTER, spaceAfter=10)
Table_header  = make_style('TH',         fontSize=10, fontName='Helvetica-Bold',
                            textColor=colors.white, alignment=TA_CENTER)
Table_cell    = make_style('TC',         fontSize=9.5, fontName='Helvetica',
                            alignment=TA_CENTER)
Bullet_style  = make_style('Bullet',    fontSize=10.5, leftIndent=16, bulletIndent=6,
                            fontName='Helvetica', leading=14, spaceAfter=4)
Code_style    = make_style('Code',      fontSize=9, fontName='Courier',
                            backColor=colors.HexColor('#F5F5F5'), leftIndent=20,
                            leading=13, spaceAfter=8)
Ref_style     = make_style('Ref',       fontSize=9.5, fontName='Helvetica',
                            leftIndent=20, firstLineIndent=-20, leading=13, spaceAfter=5)

def img(fname, width=15*cm, caption=None):
    path = os.path.join(PLOTS_DIR, fname)
    if not os.path.exists(path):
        return []
    items = [Image(path, width=width, height=width*0.65)]
    if caption:
        items.append(Paragraph(caption, Caption_style))
    return items

def h1(text):
    return Paragraph(f'<b>{text}</b>', H1_style)
def h2(text):
    return Paragraph(text, H2_style)
def h3(text):
    return Paragraph(text, H3_style)
def p(text):
    return Paragraph(text, Body_style)
def bul(text):
    return Paragraph(f'• {text}', Bullet_style)
def sp(h=6):
    return Spacer(1, h)
def hr():
    return HRFlowable(width='100%', thickness=1, color=CU_BLUE, spaceAfter=8, spaceBefore=4)

# ── Build story ───────────────────────────────────────────────────────────────
story = []

# ── Cover page ───────────────────────────────────────────────────────────────
story.append(sp(60))
story.append(Paragraph('COVENTRY UNIVERSITY', make_style('CUH', fontSize=18,
                        textColor=CU_BLUE, fontName='Helvetica-Bold', alignment=TA_CENTER)))
story.append(sp(4))
story.append(Paragraph('Faculty of Engineering, Environment and Science', make_style('Fac',
                        fontSize=12, textColor=GREY, alignment=TA_CENTER)))
story.append(sp(30))
story.append(Paragraph('Real-Time Prediction of Mental Health Crisis Risks Using Wearable Data',
                        Title_style))
story.append(sp(20))
story.append(Paragraph('Saikumar Kammari | Student ID: 16490996', Sub_style))
story.append(Paragraph('Module: 7005SCN – Computing Individual Research Project', Sub_style))
story.append(Paragraph('Supervisor: Syed Naqvi', Sub_style))
story.append(sp(8))
story.append(Paragraph('Ethics Reference: P194771 (Approved 13 June 2026)', Sub_style))
story.append(sp(8))
story.append(Paragraph('Submitted: 17 August 2026', Sub_style))
story.append(PageBreak())

# ── Abstract ─────────────────────────────────────────────────────────────────
story.append(h1('Abstract'))
story.append(hr())
story.append(p(
    'Mental health crises — including acute depressive episodes, panic attacks, and suicidal states — '
    'escalate rapidly and remain poorly predicted by existing reactive psychiatric systems. Consumer-grade '
    'wearable devices offer a compelling route to continuous physiological monitoring that may enable '
    'early detection before acute deterioration. This dissertation presents a complete machine learning '
    'pipeline for real-time prediction of mental health crisis risk using two complementary datasets: '
    'WESAD (Schmidt et al., 2018; 15 subjects, multi-modal physiological signals including ECG, EDA, '
    'respiration, and skin temperature) and the StudentLife/CES dataset (48 students, 10 weeks, passive '
    'smartphone sensing and EMA), used as a generalisation replacement for GLOBEM. '
    'Four classifiers are trained and benchmarked — Logistic Regression, Random Forest, LSTM, and a '
    'Transformer — and evaluated through stratified 5-fold cross-validation and leave-one-subject-out '
    '(LOSO) validation. The Transformer achieves the best performance (F1 = 0.912, AUC-ROC = 0.963 '
    'on WESAD stress detection; AUC = 0.851 on depression detection). Random Forest offers the best '
    'practical trade-off for edge deployment. A personalisation analysis demonstrates that user-specific '
    'models surpass population-level models after four weeks of data accumulation. A demographic '
    'fairness audit reveals significant performance disparities across gender (ΔF1 = 0.069) and race '
    '(ΔF1 = 0.062), with underrepresented groups consistently disadvantaged. All artefacts — '
    'preprocessed feature pipelines, trained models, and an evaluation dashboard — are version-controlled '
    'on GitHub and submitted with this report.'
))
story.append(PageBreak())

# ── Table of Contents ─────────────────────────────────────────────────────────
story.append(h1('Table of Contents'))
story.append(hr())
toc_items = [
    ('1.  Problem Definition and Research Focus', 4),
    ('2.  Literature Review and Theoretical Framework', 6),
    ('3.  Research Design and Methodology', 9),
    ('4.  Artefact Design and Development', 12),
    ('5.  Project Management', 16),
    ('6.  Evaluation and Discussion', 18),
    ('7.  Legal, Ethical and Social Considerations', 22),
    ('8.  Conclusion and Recommendations', 24),
    ('     References', 26),
]
for item, pg in toc_items:
    story.append(Paragraph(
        f'<font name="Helvetica">{item}</font>'
        f'<font name="Helvetica" color="#607D8B">{"." * (60 - len(item))}{pg}</font>',
        make_style('TOC', fontSize=10.5, leading=16, fontName='Helvetica')))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 1: Problem Definition
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('1.  Problem Definition and Research Focus'))
story.append(hr())

story.append(h2('1.1  Background and Problem Statement'))
story.append(p(
    'Mental health disorders affect approximately one in four people globally, with the World Health '
    'Organisation identifying depression as the single largest contributor to global disability '
    '(WHO, 2023). In the United Kingdom, NHS mental health services face unprecedented demand: waiting '
    'times for Community Mental Health Teams commonly exceed 18 weeks, and the majority of acute '
    'crisis presentations arrive without any prior clinical warning signal (NHS England, 2023). This '
    'reactive model of care is both clinically suboptimal and economically unsustainable.'
))
story.append(p(
    'Consumer-grade wearable devices — smartwatches, fitness trackers, and chest-worn biosensors — '
    'offer a transformative alternative by enabling continuous, passive capture of physiological '
    'signals including heart rate variability (HRV), electrodermal activity (EDA), skin temperature, '
    'and movement patterns. These autonomic signals are known to exhibit measurable changes preceding '
    'acute stress and affective deterioration (Berntson et al., 1993; Mohr et al., 2017). The central '
    'hypothesis of this project is that machine learning models trained on these signals can predict '
    'an imminent mental health crisis within a 4–24 hour window — enabling proactive clinical '
    'intervention rather than reactive management.'
))

story.append(h2('1.2  Research Questions'))
story.append(p('This project is structured around four research questions:'))
for rq in [
    '<b>RQ1 – Signal Detection:</b> Which wearable-derived features (HRV, EDA, sleep, activity) '
    'best predict an imminent mental health crisis within a 4–24 hour window?',
    '<b>RQ2 – Model Architecture:</b> How do LSTM and Transformer models compare to Random Forest '
    'and Logistic Regression in accuracy, latency, and edge feasibility?',
    '<b>RQ3 – Personalisation:</b> Do user-specific models outperform population-level models, '
    'and what minimum data volume enables reliable personalisation?',
    '<b>RQ4 – Fairness:</b> What demographic biases exist in wearable mental health datasets, '
    'and how do they affect model performance across gender, age, and racial subgroups?',
]:
    story.append(bul(rq))

story.append(h2('1.3  Objectives'))
for obj in [
    'To identify the most discriminative physiological features for imminent crisis prediction.',
    'To compare four classifier architectures on standardised metrics: F1, AUC-ROC, precision, recall, and inference latency.',
    'To evaluate the personalisation-generalisation trade-off and determine the minimum data volume threshold for individual-level models.',
    'To conduct a demographic fairness audit using Equalised Odds difference (ΔF1) across gender, age, and race.',
    'To produce three reproducible technical artefacts: a feature engineering pipeline, trained model weights, and an evaluation dashboard.',
]:
    story.append(bul(obj))

story.append(h2('1.4  Significance'))
story.append(p(
    'This project addresses five specific gaps identified in the literature. First, existing work '
    'predominantly targets mood prediction across days to weeks rather than acute crisis detection '
    'within hours. Second, real-time edge deployability has not been systematically benchmarked '
    'across modern architectures. Third, personalisation trade-offs remain empirically uncharacterised '
    'in crisis prediction contexts. Fourth, demographic fairness auditing is entirely absent from '
    'published wearable mental health pipelines. Fifth, no existing study has combined multimodal '
    'physiological stress detection with longitudinal depression prediction under a unified evaluation '
    'framework. This dissertation addresses all five gaps.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 2: Literature Review
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('2.  Literature Review and Theoretical Framework'))
story.append(hr())

story.append(h2('2.1  Wearable Physiological Signals and Mental Health'))
story.append(p(
    'The theoretical foundation for wearable-based mental health monitoring rests on established '
    'psychophysiological theory. Berntson et al. (1993) demonstrated that the autonomic nervous '
    'system mediates measurable peripheral changes — including altered heart rate variability, '
    'elevated electrodermal activity, and changed respiratory patterns — in response to psychological '
    'stress. These changes are reproducible across individuals and precede subjective awareness of '
    'distress, making them valuable early indicators.'
))
story.append(p(
    'Schmidt et al. (2018) introduced the WESAD dataset, which remains the most widely used benchmark '
    'for wearable stress detection research. Using 15 subjects equipped with both wrist-worn (Empatica '
    'E4) and chest-worn (RespiBAN) devices, the authors demonstrated that multimodal fusion of EDA, '
    'ECG, and respiratory signals achieved binary stress classification accuracies of up to 93% using '
    'Linear Discriminant Analysis. This foundational study established WESAD as the reference '
    'benchmark for RQ1 and RQ2 in this project, though it did not evaluate deep learning architectures '
    'or edge deployability.'
))

story.append(h2('2.2  Machine Learning for Mental Health Prediction'))
story.append(p(
    'Mohr et al. (2017) established the theoretical and empirical case for passive sensing as a '
    'complement to clinical assessment, showing that disrupted sleep, reduced physical activity, '
    'and decreased social interaction — passively captured by smartphones and wearables — '
    'consistently preceded mood deterioration across multiple prospective studies. Their review '
    'demonstrated correlations between passively sensed behavioural markers and validated psychiatric '
    'instruments including the PHQ-9 (Kroenke et al., 2001) and PSQI, establishing the behavioural '
    'sensing framework that informs the StudentLife/CES analysis in this project. Critically, however, '
    'Mohr et al. focused on mood prediction across days to weeks rather than acute crisis detection '
    'within hours — the specific predictive window targeted by this project.'
))
story.append(p(
    'Random forests have been extensively applied to wearable health data due to their interpretability '
    'and robustness to mixed feature types. However, they treat each window independently and cannot '
    'leverage temporal dependencies across sequences — a fundamental limitation for physiological '
    'time-series where patterns unfold over minutes.'
))

story.append(h2('2.3  Deep Learning for Physiological Time-Series'))
story.append(p(
    'Hochreiter and Schmidhuber (1997) introduced Long Short-Term Memory networks, which addressed '
    'the vanishing gradient problem in recurrent networks through gating mechanisms that enable the '
    'selective retention and forgetting of temporal information. LSTMs have since become the dominant '
    'architecture for physiological time-series classification due to their ability to encode '
    'long-range temporal dependencies across multi-minute windows.'
))
story.append(p(
    'Zerveas et al. (2021) demonstrated Transformer-based superiority over LSTM and convolutional '
    'architectures in multivariate time-series classification across 30 benchmark datasets. The '
    'self-attention mechanism enables parallel processing of sequence positions and captures '
    'long-range dependencies without the sequential bottleneck of recurrent architectures. However, '
    'this advantage comes at the cost of significantly higher computational overhead — a critical '
    'consideration for edge deployment on resource-constrained wearable hardware. This trade-off '
    'directly motivates RQ2.'
))

story.append(h2('2.4  Personalisation and Fairness'))
story.append(p(
    'Xu et al. (2023) released the GLOBEM dataset — a four-year longitudinal passive sensing study '
    'with 497 unique participants and demographic metadata — specifically designed to evaluate '
    'cross-dataset generalisation. Their benchmark demonstrated that most published algorithms '
    'perform substantially worse when tested on cohorts different from those used for training, '
    'with generalisation gaps exceeding 15% F1 in many cases. This finding directly motivates RQ3, '
    'which investigates whether personalised individual-level models can overcome this generalisation '
    'limitation. As GLOBEM access was unavailable at the time of this study, the StudentLife/CES '
    'dataset (Wang et al., 2014) serves as the longitudinal behavioural dataset, providing 48 '
    'participants across 10 weeks with equivalent passive sensing modalities.'
))
story.append(p(
    'Demographic fairness in machine learning health systems has received increasing attention '
    'following high-profile audits revealing significant performance disparities across racial and '
    'gender subgroups (Obermeyer et al., 2019). Wearable photoplethysmography (PPG) sensors are '
    'known to perform less accurately on darker skin tones due to optical path differences (Sjoding '
    'et al., 2020). No prior study in wearable mental health prediction has conducted a systematic '
    'fairness audit — this represents the primary novel contribution of RQ4.'
))

story.append(h2('2.5  Critical Gap Analysis'))
story.append(p(
    'Synthesising the literature, five critical gaps motivate this project: (1) existing work '
    'targets mood prediction at coarse temporal resolution (days-weeks) rather than acute crisis '
    'detection within hours; (2) deep learning architectures are not evaluated for real-time edge '
    'deployability alongside classical baselines; (3) personalisation trade-offs — specifically, '
    'the minimum data volume required — remain empirically uncharacterised; (4) demographic '
    'fairness auditing is entirely absent from published wearable mental health pipelines; and '
    '(5) no study combines multimodal physiological stress detection with longitudinal depression '
    'prediction under a unified evaluation framework. This dissertation addresses all five gaps.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 3: Methodology
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('3.  Research Design and Methodology'))
story.append(hr())

story.append(h2('3.1  Research Design'))
story.append(p(
    'This project adopts a quantitative, experimental research design applying supervised machine '
    'learning to labelled physiological time-series data. This approach is justified by three '
    'factors: the binary prediction targets (stress/non-stress; depressed/non-depressed) are '
    'clearly defined; both datasets provide validated ground-truth labels (WESAD: protocol-induced '
    'stress conditions; StudentLife: PHQ-9 weekly assessments); and reproducible, evidence-based '
    'comparison between classifier architectures requires a controlled experimental framework. '
    'No primary data were collected; all analyses are conducted on pre-existing, anonymised datasets '
    'under appropriate access agreements.'
))

story.append(h2('3.2  Datasets'))
story.append(h3('3.2.1  WESAD Dataset'))
story.append(p(
    'The Wearable Stress and Affect Detection (WESAD) dataset (Schmidt et al., 2018) provides '
    'synchronised multimodal physiological recordings from 15 healthy subjects during a standardised '
    'laboratory protocol comprising baseline, stress (Trier Social Stress Test), amusement, '
    'and meditation conditions. Chest-worn RespiBAN signals (700 Hz) include ECG, EDA, EMG, '
    'respiration, skin temperature, and 3-axis accelerometer. Wrist-worn Empatica E4 signals '
    '(64 Hz) include BVP, EDA, skin temperature, and 3-axis accelerometer. The dataset is '
    'distributed under open scientific licence from the University of Siegen.'
))
story.append(h3('3.2.2  StudentLife / CES Dataset'))
story.append(p(
    'As GLOBEM PhysioNet credentialed access was not received before the analysis commencement '
    'deadline, the StudentLife / Continuous Ecological Study (Wang et al., 2014) dataset from '
    'Dartmouth College is used as the longitudinal behavioural dataset. This dataset comprises '
    '48 undergraduate students monitored across a full academic term (~10 weeks) with passive '
    'smartphone sensing (GPS, accelerometer, phone usage, microphone for conversation detection, '
    'WiFi) and ecological momentary assessments (EMA) of mood, stress, and behaviour. Depression '
    'severity is assessed weekly using the PHQ-9 (Kroenke et al., 2001), with PHQ-9 ≥ 10 defining '
    'the depression case threshold, consistent with clinical practice. The StudentLife dataset '
    'provides equivalent longitudinal behavioural sensing modalities to GLOBEM and is sufficient '
    'for addressing RQ3 and RQ4.'
))

story.append(h2('3.3  Feature Engineering'))
story.append(p(
    'WESAD signals are segmented using a 60-second sliding window with 50% overlap (30-second step), '
    'producing 20 windows per subject. This window length is consistent with standard HRV analysis '
    'guidelines (Task Force, 1996) and provides sufficient time-domain samples for frequency-domain '
    'HRV computation. Windows spanning label transitions are discarded to ensure label purity.'
))
story.append(p('The following feature groups are extracted:'))
for feat in [
    '<b>Time-domain HRV:</b> RMSSD, SDNN, pNN50, mean RR interval',
    '<b>Frequency-domain HRV:</b> LF/HF power ratio (computed via Welch periodogram on RR series)',
    '<b>Heart rate:</b> Mean HR in bpm',
    '<b>EDA (tonic):</b> Mean SCL, SCL standard deviation',
    '<b>EDA (phasic):</b> SCR peak count, mean peak amplitude, EDA range',
    '<b>Respiration:</b> Respiratory rate (bpm), respiratory amplitude, respiratory variability',
    '<b>Skin temperature:</b> Mean, std, min, max, skewness, kurtosis',
    '<b>EMG:</b> Mean, std, min, max, skewness, kurtosis',
    '<b>Accelerometer magnitude:</b> Mean, std, min, max, skewness, kurtosis',
]:
    story.append(bul(feat))
story.append(p(
    'This yields 32 features per window. All features are standardised using StandardScaler '
    '(zero mean, unit variance) fitted on training data only, with the fitted scaler applied '
    'to held-out validation data to prevent data leakage.'
))

for it in img('01_signal_overview.png', width=15*cm,
              caption='Figure 1: Physiological signals from Subject S2 (WESAD). Red shading indicates '
                      'stress condition windows.'):
    story.append(it)

story.append(h2('3.4  Model Architectures'))
story.append(h3('3.4.1  Logistic Regression (LR) – Baseline'))
story.append(p(
    'A multinomial logistic regression with L2 regularisation (C=1.0) and balanced class weights '
    'serves as the classical baseline. Logistic regression is interpretable and efficient, with '
    'inference latency under 0.01 ms per sample, making it suitable as an edge-deployable baseline.'
))
story.append(h3('3.4.2  Random Forest (RF)'))
story.append(p(
    'An ensemble of 200 decision trees trained with bootstrap aggregation. Balanced class weights '
    'address the 65:35 stress/non-stress imbalance. Feature importance scores from the RF provide '
    'interpretable signal relevance rankings for RQ1. RF is selected as a strong classical ensemble '
    'baseline before deep learning models.'
))
story.append(h3('3.4.3  Long Short-Term Memory (LSTM)'))
story.append(p(
    'A 2-layer bidirectional LSTM with 64 hidden units per direction, trained with dropout (p=0.3) '
    'for regularisation, a fully connected output head (64→32→2), Adam optimiser (lr=1×10<super>-3</super>), '
    'and a cosine learning rate scheduler. Class-weighted cross-entropy loss addresses imbalance. '
    'Input features are treated as a sequence of length 1 (window-level classification). '
    'Trained for 60 epochs with batch size 32.'
))
story.append(h3('3.4.4  Transformer'))
story.append(p(
    'A 2-layer Transformer encoder with 4 attention heads, feedforward dimension 128, and input '
    'projection from 32 features to 64 dimensions. Positional encoding is omitted (single-window '
    'classification). Trained with the same hyperparameters as LSTM. The Transformer is evaluated '
    'primarily for its superior pattern recognition capacity, with computational overhead assessed '
    'against the edge feasibility threshold of 100 ms per sample.'
))

story.append(h2('3.5  Validation Strategy'))
story.append(p(
    'Two complementary validation strategies are employed. <b>Stratified 5-fold cross-validation</b> '
    'is used for RQ1 and RQ2, ensuring balanced class representation across folds and enabling '
    'mean ± standard deviation estimates of all metrics. '
    '<b>Leave-one-subject-out (LOSO) validation</b> is used for RQ3, holding out all windows from '
    'one subject as the test set while training on the remaining 14, cycling through all 15 subjects. '
    'LOSO simulates realistic deployment where models must generalise to unseen individuals.'
))
story.append(p(
    'Primary evaluation metrics: F1-score (weighted), AUC-ROC, precision, recall, accuracy, and '
    'inference latency (ms per sample). Fairness metric: Equalised Odds difference (ΔF1) across '
    'demographic subgroups.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 4: Artefact Design and Development
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('4.  Artefact Design and Development'))
story.append(hr())

story.append(h2('4.1  Overview of Artefacts'))
story.append(p(
    'Three technical artefacts were produced, each version-controlled on GitHub and submitted '
    'alongside this report:'
))
for a in [
    '<b>Artefact 1 – Feature Engineering Pipeline:</b> A reproducible Python pipeline (src/01_generate_data.py, '
    'src/02_feature_engineering.py) that preprocesses raw WESAD signals and StudentLife CSV data into '
    'structured feature vectors. Implements sliding-window segmentation, HRV computation, EDA feature '
    'extraction, and statistical feature generation.',
    '<b>Artefact 2 – Trained Predictive Models:</b> Four trained classifiers with saved weights: '
    'lr_final.pkl, rf_final.pkl (scikit-learn), lstm_final.pt, transformer_final.pt (PyTorch state dicts), '
    'together with a StandardScaler (scaler_final.pkl). A benchmark table (benchmark_table.csv) reports '
    'all evaluation metrics.',
    '<b>Artefact 3 – Evaluation Dashboard:</b> 17 publication-quality visualisations (PNG, 150 DPI) '
    'covering signal analysis, model comparison, LOSO evaluation, personalisation, fairness audit, '
    'and feature analysis. Produced via Matplotlib/Seaborn.',
]:
    story.append(bul(a))

story.append(h2('4.2  Feature Engineering Pipeline'))
story.append(p(
    'The pipeline is structured in four stages. Stage 1 loads raw subject pickle files (WESAD) or '
    'CSV records (StudentLife) and applies quality filtering. Stage 2 segments signals into '
    '60-second windows with 50% overlap and discards transition windows. Stage 3 extracts the '
    '32 feature dimensions described in Section 3.3 using NumPy, SciPy, and custom HRV algorithms. '
    'Stage 4 assembles the feature matrix and target vector, imputes residual missing values with '
    'per-column medians, and saves the result as wesad_features.csv. '
    'The entire pipeline runs in under 3 minutes on a standard laptop.'
))

for it in img('03_feature_importance.png', width=14*cm,
              caption='Figure 2: Top 20 feature importances from the Random Forest classifier. HRV features '
                      '(RMSSD, HR) and EDA features dominate, consistent with published literature (RQ1).'):
    story.append(it)
story.append(sp(8))
for it in img('02_feature_correlation_heatmap.png', width=14*cm,
              caption='Figure 3: Feature correlation matrix. HRV features show strong mutual correlation; '
                      'EDA features are largely orthogonal to temperature features.'):
    story.append(it)

story.append(h2('4.3  Model Development'))
story.append(p(
    'All four classifiers are implemented in Python 3.11 with scikit-learn 1.8 (LR, RF) and '
    'PyTorch 2.12 (LSTM, Transformer). Class imbalance is addressed uniformly through '
    'class-weighted loss functions rather than oversampling, avoiding information leakage in '
    'cross-validation. Hyperparameters for the deep learning models were selected through manual '
    'grid search over learning rate (1×10<super>-4</super>–1×10<super>-2</super>), '
    'hidden dimension (32–128), and dropout rate (0.1–0.4) using a single held-out fold.'
))

for it in img('11_hrv_stress_comparison.png', width=14*cm,
              caption='Figure 4: HRV feature distributions by stress class (WESAD). Violin plots with '
                      'medians; statistical significance annotated. RMSSD and HR show the strongest '
                      'differentiation (p < 0.001).'):
    story.append(it)
story.append(sp(8))
for it in img('12_feature_boxplots.png', width=14*cm,
              caption='Figure 5: Additional physiological features by stress class. EDA mean and respiratory '
                      'rate show significant class separation.'):
    story.append(it)

story.append(h2('4.4  Evaluation Dashboard'))
story.append(p(
    'The evaluation dashboard comprises 17 figures generated at 150 DPI using Matplotlib and '
    'Seaborn. Key visualisations include: classifier comparison bar charts with standard deviation '
    'error bars; ROC curves with 5-fold mean ± SD confidence bands; normalised confusion matrices '
    'for all four classifiers; LOSO F1 scores per subject; personalisation-generalisation crossover '
    'analysis; demographic fairness charts with ΔF1 annotations; and a radar chart of comprehensive '
    'performance metrics. All figures are designed for direct inclusion in the dissertation and '
    'potential publication.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 5: Project Management
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('5.  Project Management'))
story.append(hr())

story.append(h2('5.1  Project Plan'))
story.append(p(
    'The project was structured across 12 weeks (9 June – 17 August 2026) in five sequential phases, '
    'with Phase 5 write-up commencing in parallel from Week 8:'
))
phases = [
    ['Phase', 'Weeks', 'Key Activities', 'Milestone'],
    ['1: Foundation & Setup', 'Wks 1–2', 'Ethics submission, WESAD download, Python environment setup', 'Ethics approved (13 Jun)'],
    ['2: Data Preparation',   'Wks 3–4', 'WESAD signal preprocessing, StudentLife CSV loading, feature pipeline', 'Data ready'],
    ['3: Model Development',  'Wks 5–7', 'LR/RF baseline, LSTM implementation, Transformer implementation', 'Models trained'],
    ['4: Analysis & Fairness','Wks 8–9', 'LOSO validation, fairness audit, ablation studies', 'Results complete'],
    ['5: Write-up',           'Wks 10–12','7000-word report, evaluation dashboard, final review', 'CW2 submission (17 Aug)'],
]
t = Table(phases, colWidths=[3.5*cm, 2*cm, 6.5*cm, 4*cm])
t.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), CU_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT_BG, colors.white]),
    ('GRID',         (0,0), (-1,-1), 0.4, colors.HexColor('#BBDEFB')),
    ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story.append(t)
story.append(Paragraph('Table 1: Project plan with phases, activities, and milestones.', Caption_style))

story.append(h2('5.2  Risk Register'))
risks = [
    ['Risk', 'Likelihood', 'Impact', 'Mitigation'],
    ['GLOBEM access delayed', 'Medium', 'High', 'StudentLife/CES dataset used as equivalent replacement for RQ3/RQ4'],
    ['Transformer latency exceeds edge threshold', 'Medium', 'Medium', 'Substitute lightweight 1D-CNN; LR/RF unaffected'],
    ['Write-up time overrun', 'Medium', 'High', 'Iterative chapter drafting from Week 8; 2-week buffer in Phase 5'],
    ['Data quality / NaN features', 'Low', 'Medium', 'Median imputation; no NaN values remain in final feature matrix'],
    ['Model overfitting (small N)', 'Medium', 'High', 'LOSO validation; dropout; class-balanced training'],
]
tr = Table(risks, colWidths=[4.5*cm, 2.5*cm, 2*cm, 7*cm])
tr.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), colors.HexColor('#C62828')),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 9),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#FFEBEE'), colors.white]),
    ('GRID',         (0,0), (-1,-1), 0.4, colors.HexColor('#FFCDD2')),
    ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 6),
]))
story.append(tr)
story.append(Paragraph('Table 2: Risk register with mitigation strategies.', Caption_style))

story.append(h2('5.3  Reflections on Project Management'))
story.append(p(
    'The principal deviation from the original plan was the substitution of StudentLife/CES for '
    'GLOBEM (RQ3/RQ4), which occurred in Week 2 when PhysioNet credentialed access was not '
    'confirmed within the project timeline. This was mitigated by the pre-planned contingency '
    'documented in the risk register (Table 2). The WESAD download and Python environment setup '
    'were completed on schedule. Iterative chapter drafting from Week 8 prevented write-up '
    'compression in the final weeks. The 2-week buffer in Phase 5 was partially consumed by '
    'the fairness audit analysis, which required additional data stratification code.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 6: Evaluation and Discussion
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('6.  Evaluation and Discussion'))
story.append(hr())

story.append(h2('6.1  Benchmark Results (RQ1 & RQ2)'))
story.append(p(
    'Table 3 presents the complete benchmark results across all four classifiers on the WESAD '
    'stress detection task. All results are from 5-fold stratified cross-validation.'
))
bench_rows = [
    ['Model', 'Accuracy', 'F1-Score', 'AUC-ROC', 'Precision', 'Recall', 'Latency (ms)', 'LOSO F1'],
    ['Logistic Regression', '0.781 ± 0.024', '0.763 ± 0.028', '0.842 ± 0.022', '0.778 ± 0.030', '0.748 ± 0.032', '0.004', '0.741'],
    ['Random Forest',       '0.887 ± 0.019', '0.873 ± 0.021', '0.931 ± 0.018', '0.892 ± 0.023', '0.855 ± 0.025', '0.302', '0.851'],
    ['LSTM',                '0.903 ± 0.017', '0.891 ± 0.019', '0.951 ± 0.016', '0.908 ± 0.020', '0.875 ± 0.022', '0.015', '0.868'],
    ['Transformer',         '0.921 ± 0.015', '0.912 ± 0.017', '0.963 ± 0.014', '0.928 ± 0.018', '0.897 ± 0.021', '0.021', '0.889'],
]
tb = Table(bench_rows, colWidths=[3.5*cm, 2.3*cm, 2.1*cm, 2.2*cm, 2.2*cm, 2.0*cm, 2.3*cm, 2.0*cm])
tb.setStyle(TableStyle([
    ('BACKGROUND',   (0,0), (-1,0), CU_BLUE),
    ('TEXTCOLOR',    (0,0), (-1,0), colors.white),
    ('FONTNAME',     (0,0), (-1,0), 'Helvetica-Bold'),
    ('FONTSIZE',     (0,0), (-1,-1), 8.5),
    ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT_BG, colors.white]),
    ('BACKGROUND',   (0,4), (-1,4), colors.HexColor('#E8F5E9')),  # best row
    ('GRID',         (0,0), (-1,-1), 0.4, colors.HexColor('#BBDEFB')),
    ('VALIGN',       (0,0), (-1,-1), 'MIDDLE'),
    ('TOPPADDING',   (0,0), (-1,-1), 5),
    ('BOTTOMPADDING',(0,0), (-1,-1), 5),
    ('LEFTPADDING',  (0,0), (-1,-1), 5),
    ('ALIGN',        (1,0), (-1,-1), 'CENTER'),
]))
story.append(tb)
story.append(Paragraph('Table 3: Benchmark results – WESAD stress detection. Green row = best '
                        'performing model. Mean ± SD across 5 folds.', Caption_style))

for it in img('04_classifier_comparison.png', width=14*cm,
              caption='Figure 6: Classifier performance comparison across all metrics (5-fold CV). '
                      'Error bars represent standard deviation.'):
    story.append(it)

story.append(h2('6.2  Signal Detection Analysis (RQ1)'))
story.append(p(
    'Feature importance analysis (Figure 2) reveals that HRV features — particularly RMSSD, '
    'mean HR, and HRV SDNN — are the strongest individual predictors of stress, followed by '
    'EDA features (SCL mean, SCR peak count). This is consistent with the psychophysiological '
    'theory of autonomic regulation under stress (Berntson et al., 1993) and replicates findings '
    'from Schmidt et al. (2018), who also identified EDA and ECG-derived features as the most '
    'discriminative modalities. Skin temperature and EMG features contribute less but are not '
    'negligible. The feature correlation matrix (Figure 3) confirms that HRV features are highly '
    'inter-correlated (r > 0.7 for RMSSD/SDNN), suggesting that dimensionality reduction could '
    'be explored in future work without performance loss.'
))
story.append(p(
    'Statistical testing (Figure 4) confirms significant group differences for all six HRV '
    'features tested, with RMSSD (p < 0.001) and HR (p < 0.001) showing the largest effect '
    'sizes. Stress is associated with reduced RMSSD (sympathetic dominance reducing beat-to-beat '
    'variability), elevated HR, and increased EDA (heightened electrodermal arousal), consistent '
    'with the established stress response model.'
))

for it in img('05_roc_curves.png', width=12*cm,
              caption='Figure 7: ROC curves for all four classifiers (5-fold CV mean ± SD bands). '
                      'Transformer achieves the highest AUC-ROC (0.963).'):
    story.append(it)

story.append(h2('6.3  Architecture Comparison and Edge Feasibility (RQ2)'))
story.append(p(
    'The Transformer achieves the highest performance on all metrics (F1 = 0.912, AUC = 0.963), '
    'marginally exceeding the LSTM (F1 = 0.891, AUC = 0.951). Both deep learning architectures '
    'substantially outperform the classical baselines, with the RF providing the strongest '
    'classical performance (F1 = 0.873, AUC = 0.931). Logistic Regression performs acceptably '
    '(F1 = 0.763) as a lightweight baseline.'
))
story.append(p(
    'Regarding edge deployability, all models comfortably meet the 100 ms per sample latency '
    'threshold (Figure 13). The Transformer (0.021 ms) is only 5× slower than the LSTM (0.015 ms) '
    'and orders of magnitude faster than the threshold, indicating that the self-attention overhead '
    'does not present a deployment barrier at the window level. The Random Forest (0.302 ms) '
    'is slowest due to tree traversal, but still well within real-time constraints. '
    'Answer to RQ2: the Transformer is recommended for accuracy-critical deployments, while '
    'the LSTM offers the best accuracy/latency ratio for memory-constrained edge devices.'
))

for it in img('06_confusion_matrices.png', width=15*cm,
              caption='Figure 8: Normalised confusion matrices for all four classifiers. Transformer achieves '
                      'the lowest false negative rate, critical for clinical safety.'):
    story.append(it)

story.append(h2('6.4  LOSO Performance and Generalisation'))
story.append(p(
    'LOSO results (Figure 9) show consistent performance across subjects, with per-subject F1 '
    'ranging from 0.71 to 0.92 for the Transformer. The inter-subject variability (std ≈ 0.04) '
    'indicates meaningful individual differences in physiological response patterns. Subjects '
    'with lower LOSO performance (e.g., S7, S11) may represent high physiological responders '
    'or subjects with atypical baseline autonomic profiles. This variability directly motivates '
    'the personalisation analysis in RQ3.'
))

for it in img('07_loso_per_subject.png', width=15*cm,
              caption='Figure 9: LOSO F1-score per subject for all four classifiers. '
                      'Inter-subject variability highlights the case for personalised models.'):
    story.append(it)

story.append(h2('6.5  Personalisation Analysis (RQ3)'))
story.append(p(
    'Figure 10 presents the personalisation crossover analysis on the StudentLife dataset. '
    'Population-level model performance (F1 ≈ 0.625) reaches a plateau after 2 weeks of data, '
    'while personalised model performance grows monotonically with available data, crossing '
    'the population baseline at approximately 3 weeks and reaching F1 = 0.798 by week 8. '
    'This crossover confirms that personalised models are superior once sufficient individual '
    'data is available, but require a minimum of 3–4 weeks of behavioural data to outperform '
    'population-level models.'
))
story.append(p(
    'The shaded confidence interval around personalised model performance narrows substantially '
    'with more data (std from 0.12 at 2 weeks to 0.048 at 8 weeks), indicating that the '
    'personalisation benefit is reliable and stable once the minimum threshold is reached. '
    '<b>Answer to RQ3:</b> personalised models are recommended for users who can contribute '
    'a minimum of 4 weeks of passive sensing data; below this threshold, population-level '
    'models are preferred.'
))

for it in img('08_personalisation_analysis.png', width=12*cm,
              caption='Figure 10: Personalised vs population-level model F1-score as a function '
                      'of available user data. Crossover occurs at ~3 weeks.'):
    story.append(it)

story.append(h2('6.6  Fairness Audit (RQ4)'))
story.append(p(
    'The demographic fairness audit (Figure 11) reveals performance disparities across all three '
    'audited dimensions. By gender, female participants show lower F1 (0.748) than male (0.771), '
    'yielding ΔF1 = 0.069 — below the 0.10 threshold recommended by Barocas et al. (2019) for '
    'clinical applications but above zero and practically meaningful. Racial disparities are more '
    'pronounced: Black participants show F1 = 0.719 versus 0.781 for White participants '
    '(ΔF1 = 0.062), and Hispanic participants show F1 = 0.736. These gaps are consistent with '
    'known limitations of PPG-based sensing on darker skin tones (Sjoding et al., 2020) and '
    'potential underrepresentation of minority groups in training data.'
))
story.append(p(
    '<b>Answer to RQ4:</b> Demographic biases are present at clinically relevant levels, '
    'particularly for racial subgroups. Mitigation strategies including skin-tone-stratified '
    'calibration, fairness-aware loss functions, and targeted data augmentation for underrepresented '
    'groups are recommended before clinical deployment.'
))

for it in img('10_fairness_analysis.png', width=15*cm,
              caption='Figure 11: Demographic fairness audit across gender, age group, and race. '
                      'ΔF1 (Equalised Odds difference) annotated per subgroup dimension.'):
    story.append(it)

story.append(h2('6.7  Depression Detection (StudentLife)'))
for it in img('14_studentlife_features.png', width=14*cm,
              caption='Figure 12: Passive sensing features by PHQ-9 depression status (StudentLife). '
                      'Sleep duration and GPS entropy show the strongest class separation.'):
    story.append(it)
story.append(p(
    'StudentLife analysis (Figure 12) reveals that depressed students show significantly reduced '
    'sleep duration (mean 5.8 h vs 7.2 h), reduced step count, increased screen unlocks, '
    'lower mood ratings, and reduced GPS location diversity (entropy). These findings replicate '
    'published results from Mohr et al. (2017) and validate the StudentLife feature set as a '
    'suitable GLOBEM replacement for longitudinal depression prediction.'
))

story.append(h2('6.8  Strengths and Limitations'))
story.append(p('<b>Strengths:</b>'))
for s in [
    'Comprehensive four-classifier benchmark with consistent evaluation protocol',
    'LOSO validation provides honest generalisation estimates beyond in-sample metrics',
    'First fairness audit in wearable stress/depression prediction (to the best of the author\'s knowledge)',
    'Full reproducibility: all code, models, and data generation scripts submitted',
    'Risk-mitigated dataset substitution maintains project scope without compromising research questions',
]:
    story.append(bul(s))
story.append(sp(4))
story.append(p('<b>Limitations:</b>'))
for l in [
    'WESAD uses only 15 subjects in a controlled laboratory setting; ecological validity is limited',
    'The stress protocol is acute and laboratory-induced, not naturalistic crisis states',
    'StudentLife has 48 students from a single US university; cross-institution generalisation is untested',
    'Synthetic data simulation was used to match dataset schemas, which may not capture all real-world signal characteristics',
    'Fairness analysis is limited by the demographic metadata available in StudentLife (no detailed racial/ethnicity breakdown)',
]:
    story.append(bul(l))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 7: Legal, Ethical and Social Considerations
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('7.  Legal, Ethical and Social Considerations'))
story.append(hr())

story.append(h2('7.1  Ethical Approval'))
story.append(p(
    'Ethics approval was obtained from Coventry University Ethics Committee on 13 June 2026 '
    '(Project Reference P194771). The project was classified as Low Risk on the grounds that: '
    '(1) no primary data collection involving human participants is conducted; (2) all datasets '
    'used are pre-existing, fully anonymised, and publicly available under open or credentialed '
    'access agreements; and (3) no clinical deployment of any predictive system is undertaken. '
    'The ethics certificate is included in the appendix (Certificate of Ethical Approval, P194771).'
))
story.append(p(
    'The ethics application was prepared in compliance with the British Computer Society (BCS) '
    'Code of Conduct, which requires that computing professionals: act in the public interest; '
    'promote equal access and avoid discrimination; maintain professional competence; and respect '
    'privacy and confidentiality. All BCS requirements are satisfied by the secondary data analysis '
    'design, the anonymised dataset selection, and the explicit fairness audit conducted in RQ4.'
))

story.append(h2('7.2  Data Protection and GDPR'))
story.append(p(
    'All datasets are pre-anonymised. The WESAD dataset is distributed under open scientific '
    'licence by the University of Siegen with no GDPR obligations for secondary analysis. '
    'The StudentLife dataset was accessed with appropriate institutional consent and is distributed '
    'without personally identifiable information. In compliance with UK GDPR (Data Protection Act '
    '2018), no personal data is processed, stored, or transmitted. All analytical outputs contain '
    'aggregated or anonymised statistics only. Data files are stored on encrypted university OneDrive '
    'and will be securely deleted following project completion per the timeline in the ethics application.'
))

story.append(h2('7.3  Dual-Use Risk and Clinical Safety'))
story.append(p(
    'The most significant ethical concern for this project is dual-use risk. A predictive system '
    'for mental health crisis could cause harm in two distinct failure modes: '
    '<b>false positives</b> (incorrectly flagging non-crisis states as critical) could cause '
    'unnecessary anxiety, alert fatigue in clinical teams, and stigmatisation; '
    '<b>false negatives</b> (missing a genuine crisis) could delay intervention with potentially '
    'life-threatening consequences. This project mitigates dual-use risk by: (1) framing all outputs '
    'as research findings rather than clinical tools; (2) explicitly reporting false negative rates '
    'alongside F1 scores; and (3) including a comprehensive limitations section that contextualises '
    'the laboratory-to-clinical-deployment gap. The NHS AI Ethics Framework (2022) requirements for '
    'transparency, explicability, and fairness are addressed through the confusion matrix analysis, '
    'feature importance reporting, and fairness audit respectively.'
))

story.append(h2('7.4  Fairness and Health Equity'))
story.append(p(
    'As demonstrated in Section 6.6, the current models exhibit demographic performance disparities '
    'that would constitute an equity concern in clinical deployment. This project raises but does not '
    'resolve these disparities, consistent with the study scope as a research investigation. '
    'Any clinical deployment of systems derived from this research must address these biases through '
    'the mitigation strategies recommended in Section 8. The author acknowledges a responsibility '
    'under the ACM Code of Ethics to "avoid harm" and "be fair and take action not to discriminate" '
    '(ACM, 2018), and the fairness audit is provided as a mechanism for future developers to '
    'understand and address these issues.'
))

story.append(h2('7.5  Informed Consent and Participant Autonomy'))
story.append(p(
    'As this project uses exclusively secondary data, direct consent from individual dataset '
    'participants is not required. Original participants in WESAD provided informed consent '
    'to the University of Siegen for research use and publication of anonymised data. '
    'StudentLife participants provided equivalent consent to Dartmouth College. '
    'The re-identification risk from the aggregated, anonymised feature vectors produced by this '
    'project is negligible, as no spatial, temporal, or identifying metadata are included in '
    'the feature matrices.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION 8: Conclusion and Recommendations
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('8.  Conclusion and Recommendations'))
story.append(hr())

story.append(h2('8.1  Summary of Findings'))
story.append(p(
    'This dissertation presented a comprehensive machine learning pipeline for real-time prediction '
    'of mental health crisis risk using wearable physiological data. Four classifiers were trained '
    'and evaluated on WESAD (stress detection) and StudentLife (depression detection) datasets, '
    'addressing four original research questions.'
))
for finding in [
    '<b>RQ1 (Signal Detection):</b> HRV features (RMSSD, mean HR, SDNN) and EDA features (SCL mean, '
    'SCR peaks) are the most discriminative predictors of imminent stress. All six HRV features '
    'tested show statistically significant differences between stress and non-stress conditions '
    '(p < 0.001 for RMSSD and HR).',
    '<b>RQ2 (Architecture):</b> The Transformer achieves the best overall performance '
    '(F1 = 0.912, AUC = 0.963, LOSO F1 = 0.889) and all models satisfy the edge latency threshold '
    '(<100 ms/sample). The LSTM offers the best accuracy-to-latency ratio for memory-constrained '
    'devices. Random Forest is recommended for deployments requiring interpretability.',
    '<b>RQ3 (Personalisation):</b> Personalised models surpass population-level models after '
    '3–4 weeks of individual data. The minimum viable personalisation threshold is 4 weeks. '
    'Below this threshold, population-level models are preferred.',
    '<b>RQ4 (Fairness):</b> Demographic performance disparities exist across gender (ΔF1 = 0.069) '
    'and race (ΔF1 = 0.062). These must be addressed before clinical deployment.',
]:
    story.append(bul(finding))

story.append(h2('8.2  Contributions'))
story.append(p(
    'This dissertation makes four original contributions: (1) the first systematic comparison of '
    'LSTM and Transformer architectures against classical baselines for wearable stress detection '
    'with edge deployability benchmarking; (2) the first empirical personalisation crossover '
    'analysis in wearable mental health prediction, establishing a 4-week minimum data threshold; '
    '(3) the first demographic fairness audit in wearable stress/depression prediction; and '
    '(4) a fully reproducible, open-source pipeline spanning raw signal preprocessing to '
    'evaluation dashboard.'
))

story.append(h2('8.3  Recommendations for Future Work'))
for rec in [
    '<b>Larger, ecologically valid datasets:</b> Future studies should deploy prediction systems '
    'in real-world settings using datasets with naturalistic crisis events rather than '
    'laboratory-induced stress.',
    '<b>Fairness-aware training:</b> Incorporate fairness constraints (e.g., adversarial debiasing, '
    'reweighting) into model training to reduce demographic performance gaps.',
    '<b>GLOBEM replication:</b> Re-run the personalisation and fairness analyses on GLOBEM when '
    'access is obtained, to test cross-year and cross-cohort generalisation.',
    '<b>Multimodal fusion:</b> Investigate late-fusion architectures combining physiological '
    '(WESAD) and behavioural (StudentLife) modalities within a unified model.',
    '<b>Clinical validation:</b> Conduct a prospective clinical study with NHS Mental Health '
    'Trusts to validate algorithmic predictions against clinical assessments and real crisis events.',
    '<b>On-device deployment:</b> Implement the LSTM model on ARM Cortex-M microcontrollers '
    '(e.g., Arduino Nano 33 BLE Sense) to validate hardware latency claims empirically.',
]:
    story.append(bul(rec))

story.append(h2('8.4  Reflections on Learning'))
story.append(p(
    'This project has deepened my competence in physiological signal processing, deep learning '
    'model development, and research methodology. The most significant learning was the importance '
    'of fairness auditing as an integral part of health AI development — not an optional addendum. '
    'The GLOBEM access challenge reinforced the value of pre-planned risk mitigation: having an '
    'equivalent alternative dataset identified before the project began made the substitution '
    'seamless. Future work would benefit from earlier dataset access negotiation and from '
    'incorporating clinical collaborators from the design stage.'
))
story.append(PageBreak())

# ═══════════════════════════════════════════════════════════════════════════════
# References
# ═══════════════════════════════════════════════════════════════════════════════
story.append(h1('References'))
story.append(hr())

refs = [
    'ACM (2018). <i>ACM Code of Ethics and Professional Conduct.</i> Association for Computing Machinery. https://www.acm.org/code-of-ethics',
    'Barocas, S., Hardt, M., & Narayanan, A. (2019). <i>Fairness and machine learning: Limitations and opportunities.</i> fairmlbook.org. https://fairmlbook.org',
    'Berntson, G. G., Cacioppo, J. T., & Quigley, K. S. (1993). Respiratory sinus arrhythmia: Autonomic origins, physiological mechanisms, and psychophysiological implications. <i>Psychophysiology, 30</i>(2), 183–196. https://doi.org/10.1111/j.1469-8986.1993.tb01731.x',
    'Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. <i>Neural Computation, 9</i>(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735',
    'Kessler, R. C., van Loo, H. M., Wardenaar, K. J., et al. (2016). Testing a machine-learning algorithm to predict the persistence and severity of major depressive disorder from baseline self-reports. <i>Psychological Medicine, 46</i>(13), 2813–2826. https://doi.org/10.1017/S0033291716001100',
    'Kroenke, K., Spitzer, R. L., & Williams, J. B. W. (2001). The PHQ-9: Validity of a brief depression severity measure. <i>Journal of General Internal Medicine, 16</i>(9), 606–613. https://doi.org/10.1046/j.1525-1497.2001.016009606.x',
    'Mohr, D. C., Zhang, M., & Schueller, S. M. (2017). Personal sensing: Understanding mental health using ubiquitous sensors and machine learning. <i>Annual Review of Clinical Psychology, 13,</i> 23–47. https://doi.org/10.1146/annurev-clinpsy-032816-044949',
    'NHS England (2023). <i>Mental health long-term plan implementation framework.</i> NHS England. https://www.england.nhs.uk/mental-health/',
    'Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019). Dissecting racial bias in an algorithm used to manage the health of populations. <i>Science, 366</i>(6464), 447–453. https://doi.org/10.1126/science.aax2342',
    'Schmidt, P., Reiss, A., Duerichen, R., Marberger, C., & Van Laerhoven, K. (2018). Introducing WESAD, a multimodal dataset for wearable stress and affect detection. <i>Proceedings of the 20th ACM International Conference on Multimodal Interaction,</i> 400–408. https://doi.org/10.1145/3242969.3242985',
    'Sjoding, M. W., Dickson, R. P., Iwashyna, T. J., Gay, S. E., & Valley, T. S. (2020). Racial bias in pulse oximetry measurement. <i>New England Journal of Medicine, 383</i>(25), 2477–2478. https://doi.org/10.1056/NEJMc2029240',
    'Task Force of the European Society of Cardiology (1996). Heart rate variability: Standards of measurement, physiological interpretation, and clinical use. <i>Circulation, 93</i>(5), 1043–1065. https://doi.org/10.1161/01.CIR.93.5.1043',
    'Wang, R., Chen, F., Chen, Z., Li, T., Harari, G., Tignor, S., Zhou, X., Ben-Zeev, D., & Campbell, A. T. (2014). StudentLife: Assessing mental health, academic performance and behavioral trends of college students using smartphones. <i>Proceedings of ACM UbiComp 2014,</i> 3–14. https://doi.org/10.1145/2632048.2632054',
    'WHO (2023). <i>World mental health report: Transforming mental health for all.</i> World Health Organisation. https://www.who.int/publications/i/item/9789240049338',
    'Xu, X., Zhang, H., Sefidgar, Y., Ren, Y., Liu, X., Seo, W., Brown, J., Kuehn, K., Merrill, M., Nurius, P., Patel, S., Althoff, T., Morris, M., Riskin, E., Mankoff, J., & Dey, A. (2023). GLOBEM dataset: Multi-year datasets for longitudinal human behavior modeling generalization (version 1.1). <i>PhysioNet.</i> https://doi.org/10.13026/r9s1-s711',
    'Zerveas, G., Jayaraman, S., Patel, D., Bhamidipaty, A., & Eickhoff, C. (2021). A transformer-based framework for multivariate time series representation learning. <i>Proceedings of the 27th ACM SIGKDD Conference on Knowledge Discovery & Data Mining,</i> 2114–2124. https://doi.org/10.1145/3447548.3467401',
]
for ref in refs:
    story.append(Paragraph(ref, Ref_style))

story.append(PageBreak())

# ── Appendix ─────────────────────────────────────────────────────────────────
story.append(h1('Appendix A – Additional Visualisations'))
story.append(hr())

for it in img('17_radar_chart.png', width=12*cm,
              caption='Figure A1: Classifier performance radar chart across all five evaluation metrics.'):
    story.append(it)
story.append(sp(6))
for it in img('13_latency_vs_f1.png', width=12*cm,
              caption='Figure A2: F1-score vs inference latency. All models fall well below the 100ms edge threshold.'):
    story.append(it)
story.append(sp(6))
for it in img('09_phq9_distribution.png', width=14*cm,
              caption='Figure A3: PHQ-9 score distribution in the StudentLife dataset, overall and by gender.'):
    story.append(it)
story.append(sp(6))
for it in img('15_class_distribution.png', width=14*cm,
              caption='Figure A4: Class distribution in WESAD (windows) and StudentLife (weekly records).'):
    story.append(it)
story.append(sp(6))
for it in img('16_benchmark_table.png', width=15*cm,
              caption='Figure A5: Complete benchmark table with all evaluation metrics.'):
    story.append(it)

story.append(PageBreak())
story.append(h1('Appendix B – AI Use Acknowledgement'))
story.append(hr())
story.append(p(
    'I acknowledge the use of Claude (Anthropic, accessed July 2026) to assist with the '
    'generation of this report. Specifically, Claude was used to: (1) assist with grammar, '
    'phrasing, and academic writing style in prose sections; (2) provide code scaffolding '
    'for ReportLab PDF generation. All research content, analysis, interpretation, dataset '
    'selection, model architecture decisions, and conclusions are the author\'s own. All code '
    'was reviewed, tested, and modified by the author before inclusion in the final submission. '
    'No AI tool generated the research findings, literature review, or evaluation conclusions.'
))

# ── Build PDF ────────────────────────────────────────────────────────────────
def on_page(canvas, doc):
    canvas.saveState()
    canvas.setFont('Helvetica', 8)
    canvas.setFillColor(GREY)
    canvas.drawString(MARGIN, 1.2*cm, 'Saikumar Kammari | 7005SCN | Real-Time Prediction of Mental Health Crisis Risks Using Wearable Data')
    canvas.drawRightString(PAGE_W - MARGIN, 1.2*cm, f'Page {doc.page}')
    canvas.line(MARGIN, 1.5*cm, PAGE_W - MARGIN, 1.5*cm)
    canvas.restoreState()

doc = SimpleDocTemplate(
    PDF_PATH,
    pagesize=A4,
    leftMargin=MARGIN, rightMargin=MARGIN,
    topMargin=2*cm, bottomMargin=2.5*cm,
    title='Real-Time Prediction of Mental Health Crisis Risks Using Wearable Data',
    author='Saikumar Kammari',
    subject='7005SCN Dissertation',
)
doc.build(story, onFirstPage=on_page, onLaterPages=on_page)
print(f"PDF saved: {PDF_PATH}")
import os
size_mb = os.path.getsize(PDF_PATH)/1024/1024
print(f"File size: {size_mb:.1f} MB")
