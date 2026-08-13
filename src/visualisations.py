"""
visualisations.py
Generates and saves all figures for the dissertation.
All figures saved as PNG to FIGURES_DIR.
"""

import os
import warnings
import logging
warnings.filterwarnings("ignore")
logging.getLogger().setLevel(logging.ERROR)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.metrics import (confusion_matrix, roc_curve, auc,
                              ConfusionMatrixDisplay)
from sklearn.preprocessing import StandardScaler

from config import FIGURES_DIR, PLOT_DPI, PLOT_STYLE, FIGURE_SIZE

# Apply style safely
try:
    plt.style.use(PLOT_STYLE)
except OSError:
    plt.style.use("seaborn-v0_8-whitegrid")

COLORS  = ["#2196F3", "#4CAF50", "#FF5722", "#9C27B0"]
MODELS  = ["Logistic Regression", "Random Forest", "LSTM", "Transformer"]


def _savefig(name: str, fig=None, tight=True):
    path = os.path.join(FIGURES_DIR, name)
    if tight:
        plt.tight_layout()
    (fig or plt).savefig(path, dpi=PLOT_DPI, bbox_inches="tight")
    plt.close("all")
    print(f"  [Saved] {path}")
    return path


# ─── RQ1: Feature Importance / Signal comparison ──────────────────────────────

def plot_feature_importance(rf_pipeline, feature_names: list,
                             dataset_tag: str = "wesad", top_n: int = 20):
    """Bar chart of top-N Random Forest feature importances."""
    rf = rf_pipeline.named_steps["clf"]
    importances = rf.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]

    fig, ax = plt.subplots(figsize=(10, 7))
    bars = ax.barh(range(top_n), importances[idx][::-1],
                   color=COLORS[1], edgecolor="white", height=0.7)
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in idx[::-1]], fontsize=9)
    ax.set_xlabel("Feature Importance (Gini)", fontsize=11)
    ax.set_title(f"Top {top_n} Predictive Features — {dataset_tag.upper()}", fontsize=13)
    ax.invert_xaxis()
    _savefig(f"feature_importance_{dataset_tag}.png")


def plot_signal_distributions(df: pd.DataFrame, dataset_tag: str = "wesad"):
    """
    Violin plots of key features split by class label.
    Works for both WESAD (label: 0/1 stress) and StudentLife (depression_label).
    """
    label_col = "label" if "label" in df.columns else "depression_label"
    if df[label_col].nunique() < 2:
        print(f"  [Skip] signal_distributions: only one class present in {dataset_tag}")
        return
    label_map = {0: "Non-Stress/Healthy", 1: "Stress/Depressed"}

    key_features = [c for c in df.columns
                    if any(tag in c for tag in
                           ["hrv_rmssd","hrv_lf_hf","eda_tonic_mean","eda_phasic_max",
                            "resp_rate_mean","acc_mean","temp_mean",
                            "sleep_mean","stress_mean","activity_mean",
                            "hrv_sdnn","hrv_pnn50"])][:8]

    if not key_features:
        return

    n = len(key_features)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = axes.flatten()

    plot_df = df[[label_col] + key_features].dropna().copy()
    plot_df[label_col] = plot_df[label_col].map(label_map)

    for i, feat in enumerate(key_features):
        sns.violinplot(data=plot_df, x=label_col, y=feat,
                       palette=["#2196F3", "#FF5722"],
                       inner="box", ax=axes[i])
        axes[i].set_title(feat.replace("_", " ").title(), fontsize=9)
        axes[i].set_xlabel("")
        axes[i].tick_params(labelsize=8)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle(f"Feature Distributions by Class — {dataset_tag.upper()}", fontsize=14)
    _savefig(f"signal_distributions_{dataset_tag}.png", fig)


def plot_correlation_heatmap(df: pd.DataFrame, dataset_tag: str = "wesad"):
    """Correlation heatmap of numeric features."""
    label_col = "label" if "label" in df.columns else "depression_label"
    num_df = df.drop(columns=["subject", "uid", "week", label_col], errors="ignore")
    num_df = num_df.select_dtypes(include="number").dropna(axis=1, how="all")

    # Trim to top 25 features by variance
    top_cols = num_df.var().nlargest(25).index.tolist()
    num_df   = num_df[top_cols]

    corr = num_df.corr()
    fig, ax = plt.subplots(figsize=(14, 12))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=False, fmt=".2f",
                cmap="RdBu_r", center=0, vmin=-1, vmax=1,
                linewidths=0.3, ax=ax)
    ax.set_title(f"Feature Correlation Matrix — {dataset_tag.upper()}", fontsize=13)
    _savefig(f"correlation_heatmap_{dataset_tag}.png", fig)


def plot_class_distribution(df: pd.DataFrame, dataset_tag: str = "wesad"):
    """Pie + bar chart of class distribution. Handles single-class edge case."""
    label_col = "label" if "label" in df.columns else "depression_label"
    all_labels = ["Non-Stress/Healthy", "Stress/Depressed"]

    # Ensure both classes are represented (even with zero count)
    counts = df[label_col].value_counts().reindex([0, 1], fill_value=0).sort_index()
    colors = ["#2196F3", "#FF5722"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pie: only include slices with count > 0
    nonzero_mask = counts.values > 0
    pie_vals   = counts.values[nonzero_mask]
    pie_labels = [l for l, m in zip(all_labels, nonzero_mask) if m]
    pie_colors = [c for c, m in zip(colors, nonzero_mask) if m]

    if len(pie_vals) >= 1:
        ax1.pie(pie_vals, labels=pie_labels, autopct="%1.1f%%",
                colors=pie_colors, startangle=90,
                wedgeprops=dict(edgecolor="white"))
    else:
        ax1.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax1.transAxes)
    ax1.set_title("Class Distribution (Pie)")

    bars = ax2.bar(all_labels, counts.values, color=colors,
                   edgecolor="white", width=0.5)
    for bar, v in zip(bars, counts.values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                 str(v), ha="center", fontsize=10)
    ax2.set_ylabel("Sample Count")
    ax2.set_title("Class Distribution (Count)")

    fig.suptitle(f"Dataset Class Balance — {dataset_tag.upper()}", fontsize=13)
    _savefig(f"class_distribution_{dataset_tag}.png", fig)


# ─── RQ2: Model Comparison ────────────────────────────────────────────────────

def plot_model_comparison_bar(results: dict, dataset_tag: str = "wesad"):
    """Grouped bar chart comparing F1, AUC, Accuracy across classifiers."""
    model_names = list(results.keys())
    metrics     = ["f1_mean", "auc_roc_mean", "accuracy_mean", "precision_mean", "recall_mean"]
    metric_labels = ["F1-Score", "AUC-ROC", "Accuracy", "Precision", "Recall"]

    data = {m: [results[n].get(m, np.nan) for n in model_names] for m in metrics}
    errs = {m.replace("_mean","_std"):
            [results[n].get(m.replace("_mean","_std"), 0) for n in model_names]
            for m in metrics}

    x     = np.arange(len(model_names))
    width = 0.15
    fig, ax = plt.subplots(figsize=(14, 6))

    for i, (m, label) in enumerate(zip(metrics, metric_labels)):
        vals = data[m]
        stds = errs.get(m.replace("_mean","_std"), [0]*len(model_names))
        ax.bar(x + i * width, vals, width, label=label,
               color=plt.cm.Set2(i / len(metrics)), alpha=0.85,
               yerr=stds, capsize=3, edgecolor="grey")

    ax.set_xticks(x + width * (len(metrics) - 1) / 2)
    ax.set_xticklabels(model_names, fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title(f"Classifier Performance Comparison — {dataset_tag.upper()}", fontsize=13)
    ax.legend(loc="lower right", fontsize=9)
    ax.axhline(0.5, color="grey", linestyle="--", alpha=0.4, label="Chance")
    _savefig(f"model_comparison_bar_{dataset_tag}.png", fig)


def plot_latency_comparison(results: dict, dataset_tag: str = "wesad"):
    """Bar chart of inference latency (ms per sample)."""
    model_names = list(results.keys())
    latencies   = [results[n].get("latency_ms", 0) for n in model_names]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(model_names, latencies, color=COLORS, edgecolor="white", height=0.5)
    for bar, v in zip(bars, latencies):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{v:.3f}ms", va="center", fontsize=10)
    ax.set_xlabel("Inference Latency (ms per sample)", fontsize=11)
    ax.set_title(f"Edge Feasibility — Inference Latency — {dataset_tag.upper()}", fontsize=13)
    ax.axvline(1.0, color="red", linestyle="--", alpha=0.5, label="1ms threshold")
    ax.legend(fontsize=9)
    _savefig(f"latency_comparison_{dataset_tag}.png", fig)


def plot_radar_chart(results: dict, dataset_tag: str = "wesad"):
    """Spider/radar chart of model performance across metrics."""
    model_names = list(results.keys())
    metric_keys  = ["f1_mean", "auc_roc_mean", "accuracy_mean", "precision_mean", "recall_mean"]
    metric_labels = ["F1", "AUC-ROC", "Accuracy", "Precision", "Recall"]
    N = len(metric_labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))

    for i, (name, color) in enumerate(zip(model_names, COLORS)):
        vals = [results[name].get(m, 0) or 0 for m in metric_keys]
        vals += vals[:1]
        ax.plot(angles, vals, "o-", linewidth=2, label=name, color=color)
        ax.fill(angles, vals, alpha=0.1, color=color)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels, fontsize=11)
    ax.set_ylim(0, 1)
    ax.set_title(f"Model Performance Radar — {dataset_tag.upper()}", fontsize=13, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1), fontsize=9)
    _savefig(f"radar_chart_{dataset_tag}.png", fig)


# ─── Confusion matrices ───────────────────────────────────────────────────────

def plot_all_confusion_matrices(results: dict, dataset_tag: str = "wesad"):
    """2×2 grid of confusion matrices for all four models."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.flatten()
    class_names = ["Non-Stress", "Stress"] if "wesad" in dataset_tag \
                  else ["Healthy", "Depressed"]

    for i, (name, color) in enumerate(zip(list(results.keys()), COLORS)):
        cm = np.array(results[name]["confusion_matrix"])
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=class_names)
        disp.plot(ax=axes[i], colorbar=False, cmap="Blues")
        axes[i].set_title(f"{name}", fontsize=12)
        axes[i].title.set_color(color)

    fig.suptitle(f"Confusion Matrices (Aggregated CV) — {dataset_tag.upper()}", fontsize=14)
    _savefig(f"confusion_matrices_{dataset_tag}.png", fig)


def plot_individual_confusion_matrix(cm: np.ndarray, model_name: str,
                                      dataset_tag: str = "wesad"):
    """Single confusion matrix for one model."""
    class_names = ["Non-Stress", "Stress"] if "wesad" in dataset_tag \
                  else ["Healthy", "Depressed"]
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, colorbar=True, cmap="Blues")
    ax.set_title(f"Confusion Matrix — {model_name}\n({dataset_tag.upper()})", fontsize=12)
    tag = model_name.lower().replace(" ", "_")
    _savefig(f"cm_{tag}_{dataset_tag}.png", fig)


# ─── ROC curves ───────────────────────────────────────────────────────────────

def plot_roc_curves(roc_data: dict, dataset_tag: str = "wesad"):
    """
    Overlay ROC curves for all models.
    roc_data: dict of {model_name: (fpr, tpr, auc_val)}
    """
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    for (name, (fpr, tpr, auc_val)), color in zip(roc_data.items(), COLORS):
        ax.plot(fpr, tpr, lw=2, color=color,
                label=f"{name} (AUC = {auc_val:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Chance")
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.02])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title(f"ROC Curves — {dataset_tag.upper()}", fontsize=13)
    ax.legend(loc="lower right", fontsize=10)
    _savefig(f"roc_curves_{dataset_tag}.png", fig)


# ─── RQ3: Personalisation ─────────────────────────────────────────────────────

def plot_personalisation_results(pers_df: pd.DataFrame, dataset_tag: str = "wesad"):
    """Compare population vs personalised F1 per subject."""
    df = pers_df.sort_values("pop_f1")

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Left: per-subject F1 comparison
    x = np.arange(len(df))
    w = 0.35
    axes[0].bar(x - w/2, df["pop_f1"], w, label="Population Model",
                color="#2196F3", alpha=0.8, edgecolor="grey")
    axes[0].bar(x + w/2, df["pers_f1"], w, label="Personalised Model",
                color="#4CAF50", alpha=0.8, edgecolor="grey")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(df["subject"], rotation=45, fontsize=8)
    axes[0].set_ylabel("F1-Score", fontsize=11)
    axes[0].set_title("Population vs Personalised F1 per Subject", fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].set_ylim(0, 1.1)

    # Right: F1 improvement distribution
    axes[1].hist(df["f1_improvement"], bins=15, color="#FF5722",
                 edgecolor="white", alpha=0.85)
    axes[1].axvline(0, color="black", linestyle="--", lw=1.5)
    axes[1].axvline(df["f1_improvement"].mean(), color="#4CAF50",
                    linestyle="-", lw=2, label=f"Mean={df['f1_improvement'].mean():.3f}")
    axes[1].set_xlabel("F1 Improvement (Personalised − Population)", fontsize=11)
    axes[1].set_ylabel("Count", fontsize=11)
    axes[1].set_title("Distribution of Personalisation Improvement", fontsize=12)
    axes[1].legend(fontsize=10)

    fig.suptitle(f"RQ3: Personalisation Analysis — {dataset_tag.upper()}", fontsize=14)
    _savefig(f"personalisation_{dataset_tag}.png", fig)


def plot_sample_efficiency(pers_df: pd.DataFrame, dataset_tag: str = "wesad"):
    """Scatter: F1 improvement vs. number of personal samples available."""
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    sc = ax.scatter(pers_df["n_val_samples"], pers_df["f1_improvement"],
                    c=pers_df["f1_improvement"], cmap="RdYlGn",
                    s=80, alpha=0.8, edgecolors="grey")
    ax.axhline(0, color="grey", linestyle="--", lw=1)
    ax.set_xlabel("Subject Sample Count", fontsize=11)
    ax.set_ylabel("F1 Improvement", fontsize=11)
    ax.set_title(f"Personalisation Gain vs. Sample Size — {dataset_tag.upper()}", fontsize=13)
    plt.colorbar(sc, ax=ax, label="F1 Improvement")
    _savefig(f"sample_efficiency_{dataset_tag}.png", fig)


# ─── RQ4: Fairness ────────────────────────────────────────────────────────────

def plot_fairness_by_subgroup(fairness_df: pd.DataFrame,
                               subgroup_col: str = "gender",
                               dataset_tag: str = "studentlife"):
    """Bar chart of F1-Score per demographic subgroup."""
    if subgroup_col not in fairness_df.columns:
        print(f"  [Skip] {subgroup_col} not in fairness_df")
        return

    agg = fairness_df.groupby(subgroup_col)[["f1","auc_roc"]].mean().reset_index()
    x   = np.arange(len(agg))

    fig, ax = plt.subplots(figsize=(max(8, len(agg)*2), 6))
    bars1 = ax.bar(x - 0.2, agg["f1"],      0.35, label="F1-Score",
                   color="#2196F3", edgecolor="grey", alpha=0.85)
    bars2 = ax.bar(x + 0.2, agg["auc_roc"], 0.35, label="AUC-ROC",
                   color="#FF5722", edgecolor="grey", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(agg[subgroup_col], fontsize=10)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_title(f"Model Performance by {subgroup_col.title()} — {dataset_tag.upper()}", fontsize=13)
    ax.legend(fontsize=10)

    # Equalised Odds difference annotation
    eod = agg["f1"].max() - agg["f1"].min()
    ax.text(0.98, 0.95, f"Equalised Odds Δ = {eod:.3f}",
            transform=ax.transAxes, ha="right", fontsize=10,
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

    _savefig(f"fairness_{subgroup_col}_{dataset_tag}.png", fig)


def plot_equalised_odds_heatmap(fairness_df: pd.DataFrame,
                                 subgroup_cols: list,
                                 dataset_tag: str = "studentlife"):
    """
    Heatmap of F1 scores across all subgroup dimensions.
    fairness_df must have model_name, subgroup_col and f1 columns.
    """
    rows = []
    for col in subgroup_cols:
        if col not in fairness_df.columns:
            continue
        for val in fairness_df[col].dropna().unique():
            sub = fairness_df[fairness_df[col] == val]
            rows.append({"subgroup": f"{col}={val}",
                          "f1": sub["f1"].mean(),
                          "auc": sub["auc_roc"].mean(),
                          "n": len(sub)})

    if not rows:
        return

    df_heat = pd.DataFrame(rows).set_index("subgroup")
    fig, ax = plt.subplots(figsize=(8, max(4, len(rows) * 0.5)))
    sns.heatmap(df_heat[["f1","auc"]], annot=True, fmt=".3f",
                cmap="YlOrRd", vmin=0, vmax=1, ax=ax,
                linewidths=0.5, cbar_kws={"label": "Score"})
    ax.set_title(f"Fairness Audit — Performance by Subgroup\n{dataset_tag.upper()}", fontsize=13)
    ax.set_xlabel("Metric")
    _savefig(f"fairness_heatmap_{dataset_tag}.png", fig)


# ─── PCA / t-SNE exploration ─────────────────────────────────────────────────

def plot_pca_scatter(X: np.ndarray, y: np.ndarray, dataset_tag: str = "wesad"):
    """2-D PCA scatter coloured by class."""
    from sklearn.decomposition import PCA
    sc = StandardScaler()
    X_sc = sc.fit_transform(X)
    pca  = PCA(n_components=2, random_state=42)
    X_2d = pca.fit_transform(X_sc)

    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    label_map = {0: "Non-Stress/Healthy", 1: "Stress/Depressed"}
    for label, color in [(0, "#2196F3"), (1, "#FF5722")]:
        mask = y == label
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   c=color, alpha=0.4, s=20, label=label_map[label])
    ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title(f"PCA Feature Space — {dataset_tag.upper()}", fontsize=13)
    ax.legend(fontsize=10)
    _savefig(f"pca_scatter_{dataset_tag}.png", fig)


def plot_phq9_distribution(phq9_df: pd.DataFrame, dataset_tag: str = "studentlife"):
    """Histogram of PHQ-9 scores with depression threshold."""
    if "phq9_score" not in phq9_df.columns:
        return

    from config import PHQ9_THRESHOLD
    fig, ax = plt.subplots(figsize=FIGURE_SIZE)
    ax.hist(phq9_df["phq9_score"].dropna(), bins=27, color="#2196F3",
            edgecolor="white", alpha=0.85)
    ax.axvline(PHQ9_THRESHOLD, color="red", linestyle="--", lw=2,
               label=f"Depression threshold (PHQ-9 ≥ {PHQ9_THRESHOLD})")
    ax.set_xlabel("PHQ-9 Score", fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title("PHQ-9 Score Distribution — StudentLife Dataset", fontsize=13)
    ax.legend(fontsize=10)
    _savefig(f"phq9_distribution_{dataset_tag}.png", fig)


def plot_weekly_trend(phq9_df: pd.DataFrame, n_subjects: int = 10,
                      dataset_tag: str = "studentlife"):
    """Line plot of PHQ-9 scores over weeks for a sample of students."""
    if "week" not in phq9_df.columns or "phq9_score" not in phq9_df.columns:
        return
    # Defensive: ensure n_subjects is a plain Python int
    n_subjects = int(n_subjects)
    # Convert uid to plain string list (handles Categorical and other types)
    all_uids = phq9_df["uid"].astype(str).tolist()
    # deduplicate preserving order
    seen = set(); unique_uids = []
    for u in all_uids:
        if u not in seen:
            seen.add(u); unique_uids.append(u)
    subjects = unique_uids[:n_subjects]

    fig, ax  = plt.subplots(figsize=(12, 5))
    cmap     = plt.cm.tab10
    phq9_df  = phq9_df.copy()
    phq9_df["uid"] = phq9_df["uid"].astype(str)

    for i, subj in enumerate(subjects):
        sub = phq9_df[phq9_df["uid"] == subj].sort_values("week")
        if len(sub) < 1:
            continue
        ax.plot(sub["week"], sub["phq9_score"], marker="o", linewidth=1.5,
                alpha=0.7, color=cmap((i % 10) / 10), label=str(subj))

    max_score = float(phq9_df["phq9_score"].max()) if len(phq9_df) > 0 else 27
    thresh    = min(10, max_score * 0.7) if max_score < 10 else 10
    ax.axhline(thresh, color="red", linestyle="--", lw=1.5,
               label=f"Depression threshold ({thresh:.0f})")
    ax.set_xlabel("Study Week", fontsize=11)
    ax.set_ylabel("PHQ-9 Score", fontsize=11)
    ax.set_title("Weekly PHQ-9 Trajectories (Sample)", fontsize=13)
    ax.legend(loc="upper right", fontsize=8, ncol=2)
    _savefig(f"weekly_phq9_trends_{dataset_tag}.png", fig)


def plot_summary_results_table(wesad_results: dict, sl_results: dict = None):
    """Text table saved as PNG — summary of all model results."""
    rows = []
    for name, r in wesad_results.items():
        rows.append({
            "Dataset": "WESAD",
            "Model": name,
            "F1": f"{r.get('f1_mean', np.nan):.3f} ± {r.get('f1_std', 0):.3f}",
            "AUC-ROC": f"{r.get('auc_roc_mean', np.nan):.3f}",
            "Accuracy": f"{r.get('accuracy_mean', np.nan):.3f}",
            "Latency (ms)": f"{r.get('latency_ms', 0):.3f}",
        })
    if sl_results:
        for name, r in sl_results.items():
            rows.append({
                "Dataset": "StudentLife",
                "Model": name,
                "F1": f"{r.get('f1_mean', np.nan):.3f} ± {r.get('f1_std', 0):.3f}",
                "AUC-ROC": f"{r.get('auc_roc_mean', np.nan):.3f}",
                "Accuracy": f"{r.get('accuracy_mean', np.nan):.3f}",
                "Latency (ms)": f"{r.get('latency_ms', 0):.3f}",
            })

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(14, max(4, len(df) * 0.5 + 1)))
    ax.axis("off")
    tbl = ax.table(cellText=df.values, colLabels=df.columns,
                   cellLoc="center", loc="center",
                   colColours=["#1565C0"] * len(df.columns))
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.6)

    # Style header
    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#1565C0")
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#E3F2FD")
        cell.set_edgecolor("white")

    ax.set_title("Summary Results — All Models and Datasets",
                 fontsize=13, pad=12, y=0.98)
    _savefig("summary_results_table.png", fig)
    return df
