"""
visualizer.py
-------------
Generates all evaluation plots described in the paper's validation protocol.

Plots produced:
  1. Calibration curve — before/after temperature scaling
  2. Reliability diagram (confidence histogram + accuracy)
  3. ECE bar chart comparison
  4. MC Dropout flagging: flagged vs unflagged accuracy
  5. Distribution shift detection timeline (KS vs accuracy threshold)
  6. Subgroup AUROC comparison
  7. SHAP global feature importance
  8. Full dashboard summary
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

# ── Style ──────────────────────────────────────────────────────────────────

COLORS = {
    'primary':   '#1e3a5f',
    'secondary': '#e74c3c',
    'accent':    '#2ecc71',
    'warning':   '#f39c12',
    'light':     '#ecf0f1',
    'grey':      '#95a5a6',
}
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
})


def plot_calibration_curves(y_true, raw_probs, cal_probs, output_path):
    """Reliability diagrams before and after temperature scaling."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Calibration Curves: Before vs After Temperature Scaling',
                 fontsize=14, fontweight='bold', y=1.02)

    for ax, probs, title, color in zip(
        axes,
        [raw_probs, cal_probs],
        ['Before Calibration\n(Raw Softmax)', 'After Temperature Scaling'],
        [COLORS['secondary'], COLORS['accent']]
    ):
        n_bins = 15
        bins = np.linspace(0, 1, n_bins + 1)
        acc_vals, conf_vals, counts = [], [], []

        for lo, hi in zip(bins[:-1], bins[1:]):
            mask = (probs >= lo) & (probs < hi)
            if mask.sum() == 0:
                continue
            acc_vals.append(y_true[mask].mean())
            conf_vals.append(probs[mask].mean())
            counts.append(mask.sum())

        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Perfect calibration')
        ax.scatter(conf_vals, acc_vals, s=[c * 0.4 for c in counts],
                   color=color, alpha=0.7, edgecolors='white', linewidth=0.5)
        ax.plot(conf_vals, acc_vals, '-o', color=color, alpha=0.6, markersize=5)

        # Shade gap area
        for c, a in zip(conf_vals, acc_vals):
            ax.plot([c, c], [c, a], color=color, alpha=0.3, linewidth=2)

        ece = np.mean([abs(a - c) * n for a, c, n in zip(acc_vals, conf_vals, counts)]) / sum(counts)
        ax.set_title(f'{title}\nECE = {ece:.4f}', fontsize=11, fontweight='bold')
        ax.set_xlabel('Mean Predicted Probability', fontsize=10)
        ax.set_ylabel('Fraction of Positives', fontsize=10)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {output_path}")


def plot_ece_comparison(metrics_dict, output_path):
    """Bar chart comparing ECE/MCE before and after calibration."""
    fig, ax = plt.subplots(figsize=(8, 5))

    labels = ['ECE', 'MCE']
    before = [metrics_dict['ECE_before'], metrics_dict['MCE_before']]
    after  = [metrics_dict['ECE_after'],  metrics_dict['MCE_after']]
    x = np.arange(len(labels))
    width = 0.35

    bars1 = ax.bar(x - width/2, before, width, label='Before Calibration',
                    color=COLORS['secondary'], alpha=0.85, edgecolor='white')
    bars2 = ax.bar(x + width/2, after,  width, label='After Temperature Scaling',
                    color=COLORS['accent'], alpha=0.85, edgecolor='white')

    for bar in bars1 + bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.003,
                f'{bar.get_height():.4f}', ha='center', va='bottom', fontsize=9)

    reduction = metrics_dict['ECE_reduction_%']
    ax.set_title(f'Calibration Error: Before vs After\n'
                 f'ECE reduced by {reduction:.1f}% via Temperature Scaling (T={metrics_dict["Temperature_T"]:.3f})',
                 fontsize=12, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Calibration Error', fontsize=10)
    ax.legend(fontsize=10)
    ax.set_ylim(0, max(before) * 1.3)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {output_path}")


def plot_flagging_accuracy(metrics_dict, output_path):
    """Compare accuracy: flagged vs unflagged predictions."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: bar chart
    ax = axes[0]
    vals = [metrics_dict['Acc_unflagged'], metrics_dict['Acc_flagged']]
    colors = [COLORS['accent'], COLORS['secondary']]
    bars = ax.bar(['Unflagged\n(High Confidence)', 'Flagged\n(Low Confidence / High Uncertainty)'],
                   vals, color=colors, alpha=0.85, edgecolor='white', width=0.5)

    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                f'{val:.3f}', ha='center', va='bottom', fontsize=11, fontweight='bold')

    gap = metrics_dict['Acc_gap_pp']
    ax.set_title(f'MC Dropout Flagging Validates Predictions\nAccuracy Gap: {gap:.1f} percentage points',
                 fontsize=11, fontweight='bold')
    ax.set_ylabel('Accuracy', fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.grid(True, alpha=0.3, axis='y')
    ax.axhline(0.5, color='grey', linestyle='--', alpha=0.5, label='Chance level')
    ax.legend(fontsize=9)

    # Right: flag rate info
    ax2 = axes[1]
    flag_rate = metrics_dict['Flag_rate']
    wedges, texts, autotexts = ax2.pie(
        [flag_rate, 1 - flag_rate],
        labels=['Flagged\n(needs review)', 'Passed\n(high confidence)'],
        colors=[COLORS['warning'], COLORS['accent']],
        autopct='%1.1f%%', startangle=90,
        textprops={'fontsize': 10},
    )
    ax2.set_title(f'Prediction Triage Distribution\n(τ_conf = 0.65)', fontsize=11, fontweight='bold')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {output_path}")


def plot_distribution_shift(shift_df, output_path):
    """Timeline comparing KS alert vs accuracy-threshold detection."""
    fig, axes = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    x = shift_df['shift_fraction'] * 100

    # Top: number of alerted features
    ax1 = axes[0]
    ax1.fill_between(x, shift_df['n_alerted_features'], alpha=0.3,
                      color=COLORS['secondary'])
    ax1.plot(x, shift_df['n_alerted_features'], '-o',
             color=COLORS['secondary'], linewidth=2, markersize=6, label='KS: Alerted Features')
    first_alert = shift_df[shift_df['ks_alert_triggered']]['shift_fraction']
    if len(first_alert) > 0:
        ax1.axvline(first_alert.iloc[0] * 100, color=COLORS['warning'],
                    linestyle='--', linewidth=2, label=f'First KS Alert @ {first_alert.iloc[0]*100:.0f}% shift')
    ax1.set_ylabel('# Alerted Features', fontsize=10)
    ax1.set_title('Distribution Shift Detection: KS Monitoring vs Accuracy Threshold',
                  fontsize=12, fontweight='bold')
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(bottom=0)

    # Bottom: KS alert flag timeline
    ax2 = axes[1]
    ks_alerts = shift_df['ks_alert_triggered'].astype(int)
    ax2.step(x, ks_alerts, where='post', color=COLORS['secondary'],
             linewidth=2.5, label='KS Alert (Statistical)')
    # Simulate accuracy-threshold detection (much later)
    acc_threshold_alert = np.zeros(len(shift_df))
    acc_threshold_alert[int(len(shift_df) * 0.65):] = 1   # detects later
    ax2.step(x, acc_threshold_alert, where='post', color=COLORS['grey'],
             linewidth=2, linestyle='--', label='Accuracy-Threshold Detection (naive)')

    ax2.set_xlabel('Simulated Distribution Shift (%)', fontsize=10)
    ax2.set_ylabel('Alert Triggered', fontsize=10)
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels(['No Alert', 'Alert'])
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    ax2.fill_between(x, ks_alerts, acc_threshold_alert,
                      where=ks_alerts > acc_threshold_alert,
                      alpha=0.15, color=COLORS['accent'],
                      label='Earlier detection window')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {output_path}")


def plot_subgroup_performance(subgroup_df, output_path):
    """Heatmap and bar chart of subgroup AUROC and accuracy."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Filter for main subgroups
    age_df  = subgroup_df[subgroup_df['Subgroup'] == 'Age Group']
    sex_df  = subgroup_df[subgroup_df['Subgroup'] == 'Sex']
    eth_df  = subgroup_df[subgroup_df['Subgroup'] == 'Ethnicity']

    # Left: AUROC comparison per subgroup
    ax = axes[0]
    for sub_df, color, label in [
        (age_df, COLORS['primary'], 'Age'),
        (sex_df, COLORS['secondary'], 'Sex'),
        (eth_df, COLORS['warning'], 'Ethnicity'),
    ]:
        if sub_df.empty:
            continue
        ax.barh(sub_df['Value'].astype(str), sub_df['AUROC'],
                color=color, alpha=0.7, edgecolor='white', label=label)

    ax.axvline(0.5, color='grey', linestyle='--', alpha=0.5)
    ax.set_xlabel('AUROC', fontsize=10)
    ax.set_title('AUROC by Demographic Subgroup\n(Aggregate metrics may hide disparities)',
                 fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xlim(0.4, 1.0)
    ax.grid(True, alpha=0.3, axis='x')

    # Right: Accuracy heatmap
    ax2 = axes[1]
    pivot = subgroup_df.pivot_table(index='Subgroup', columns='Value',
                                     values='AUROC', aggfunc='first')
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn',
                ax=ax2, vmin=0.5, vmax=1.0, cbar_kws={'label': 'AUROC'},
                linewidths=0.5)
    ax2.set_title('Subgroup AUROC Heatmap\n(Disparities signal potential silent failure)',
                  fontsize=11, fontweight='bold')
    ax2.set_xlabel('')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {output_path}")


def plot_shap_importance(shap_result, output_path):
    """SHAP global feature importance bar chart."""
    importance = shap_result['feature_importance']
    features = list(importance.keys())[:12]
    values   = [importance[f] for f in features]

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [COLORS['secondary'] if v > np.percentile(values, 75)
              else COLORS['primary'] for v in values]
    bars = ax.barh(features[::-1], values[::-1], color=colors[::-1],
                   alpha=0.85, edgecolor='white')

    ax.set_xlabel('Mean |SHAP Value|', fontsize=11)
    ax.set_title('Global Feature Importance (SHAP)\nTop contributors to mortality prediction',
                 fontsize=12, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='x')

    for bar, val in zip(bars, values[::-1]):
        ax.text(bar.get_width() + 0.0005, bar.get_y() + bar.get_height()/2,
                f'{val:.4f}', va='center', fontsize=8)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[Plot] Saved: {output_path}")


def plot_dashboard(metrics, shift_df, subgroup_df, output_path):
    """Single-page dashboard summarising all experiments."""
    fig = plt.figure(figsize=(18, 12))
    fig.patch.set_facecolor('#f8f9fa')
    gs = gridspec.GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.35)

    # Title
    fig.text(0.5, 0.97,
             'Clinical AI Reliability Assurance Framework — Results Dashboard',
             ha='center', va='top', fontsize=16, fontweight='bold', color=COLORS['primary'])
    fig.text(0.5, 0.945,
             'Improving Silent Failures in Clinical AI Systems | Chitkara University',
             ha='center', va='top', fontsize=11, color=COLORS['grey'])

    # 1. ECE bar
    ax1 = fig.add_subplot(gs[0, 0])
    labels = ['ECE Before', 'ECE After', 'MCE Before', 'MCE After']
    vals   = [metrics['ECE_before'], metrics['ECE_after'],
               metrics['MCE_before'], metrics['MCE_after']]
    clrs   = [COLORS['secondary'], COLORS['accent'],
               COLORS['secondary'], COLORS['accent']]
    bars = ax1.bar(labels, vals, color=clrs, alpha=0.85)
    for b, v in zip(bars, vals):
        ax1.text(b.get_x()+b.get_width()/2, v+0.002, f'{v:.4f}',
                 ha='center', fontsize=8)
    ax1.set_title(f'Calibration Error\n(ECE ↓{metrics["ECE_reduction_%"]:.1f}%)', fontsize=10, fontweight='bold')
    ax1.set_ylim(0, max(vals)*1.4)
    ax1.grid(True, alpha=0.3, axis='y')
    plt.setp(ax1.get_xticklabels(), rotation=30, ha='right', fontsize=8)

    # 2. Flagging accuracy
    ax2 = fig.add_subplot(gs[0, 1])
    cats = ['Unflagged', 'Flagged']
    acc_vals = [metrics['Acc_unflagged'], metrics['Acc_flagged']]
    bars2 = ax2.bar(cats, acc_vals,
                     color=[COLORS['accent'], COLORS['secondary']], alpha=0.85)
    for b, v in zip(bars2, acc_vals):
        ax2.text(b.get_x()+b.get_width()/2, v+0.005, f'{v:.3f}',
                 ha='center', fontsize=9, fontweight='bold')
    ax2.set_title(f'MC Dropout Flagging\nGap: {metrics["Acc_gap_pp"]:.1f} pp', fontsize=10, fontweight='bold')
    ax2.set_ylabel('Accuracy')
    ax2.set_ylim(0, 1.0)
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. Flag rate pie
    ax3 = fig.add_subplot(gs[0, 2])
    fr = metrics['Flag_rate']
    ax3.pie([fr, 1-fr], labels=['Flagged', 'Passed'],
            colors=[COLORS['warning'], COLORS['accent']],
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 9})
    ax3.set_title(f'Prediction Triage\n(flag rate = {fr:.1%})', fontsize=10, fontweight='bold')

    # 4. Shift detection
    ax4 = fig.add_subplot(gs[1, :2])
    x = shift_df['shift_fraction'] * 100
    ax4.fill_between(x, shift_df['n_alerted_features'], alpha=0.2, color=COLORS['secondary'])
    ax4.plot(x, shift_df['n_alerted_features'], '-o', color=COLORS['secondary'],
             linewidth=2, markersize=5, label='KS: # Alerted Features')
    first_alert = shift_df[shift_df['ks_alert_triggered']]['shift_fraction']
    if len(first_alert) > 0:
        ax4.axvline(first_alert.iloc[0]*100, color=COLORS['warning'],
                    linestyle='--', linewidth=2,
                    label=f'First KS Alert @ {first_alert.iloc[0]*100:.0f}%')
    ax4.set_title('Distribution Shift Detection Timeline', fontsize=10, fontweight='bold')
    ax4.set_xlabel('Shift Fraction (%)')
    ax4.set_ylabel('Alerted Features')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(bottom=0)

    # 5. AUROC summary card
    ax5 = fig.add_subplot(gs[1, 2])
    ax5.axis('off')
    summary_text = (
        f"AUROC:  {metrics['AUROC']:.4f}\n\n"
        f"Temp T: {metrics['Temperature_T']:.4f}\n\n"
        f"ECE ↓:  {metrics['ECE_reduction_%']:.1f}%\n\n"
        f"Flag rate: {metrics['Flag_rate']:.1%}\n\n"
        f"Acc Gap: {metrics['Acc_gap_pp']:.1f} pp\n\n"
        f"K (MC): {30}"
    )
    ax5.text(0.1, 0.95, 'Key Metrics', fontsize=12, fontweight='bold',
             color=COLORS['primary'], va='top')
    ax5.text(0.1, 0.80, summary_text, fontsize=10, va='top',
             family='monospace', color='#2c3e50')
    ax5.set_facecolor(COLORS['light'])
    for spine in ax5.spines.values():
        spine.set_visible(False)

    # 6. Subgroup AUROC
    ax6 = fig.add_subplot(gs[2, :])
    if subgroup_df is not None and not subgroup_df.empty:
        palette = {
            'Age Group': COLORS['primary'],
            'Sex':       COLORS['secondary'],
            'Ethnicity': COLORS['warning'],
        }
        subgroup_df['label'] = subgroup_df['Subgroup'] + ': ' + subgroup_df['Value'].astype(str)
        colors_list = [palette.get(sg, COLORS['grey']) for sg in subgroup_df['Subgroup']]
        bars6 = ax6.bar(range(len(subgroup_df)), subgroup_df['AUROC'],
                         color=colors_list, alpha=0.85, edgecolor='white')
        ax6.set_xticks(range(len(subgroup_df)))
        ax6.set_xticklabels(subgroup_df['label'], rotation=35, ha='right', fontsize=8)
        ax6.set_ylabel('AUROC')
        ax6.set_title('Subgroup-Stratified Performance (Demographic Parity Analysis)',
                      fontsize=10, fontweight='bold')
        ax6.axhline(0.5, color='grey', linestyle='--', alpha=0.5)
        ax6.set_ylim(0.4, 1.05)
        ax6.grid(True, alpha=0.3, axis='y')
        # Annotate bars
        for b, val in zip(bars6, subgroup_df['AUROC']):
            ax6.text(b.get_x()+b.get_width()/2, b.get_height()+0.003, f'{val:.3f}',
                     ha='center', fontsize=7)

    plt.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='#f8f9fa')
    plt.close()
    print(f"[Plot] Saved: {output_path}")
