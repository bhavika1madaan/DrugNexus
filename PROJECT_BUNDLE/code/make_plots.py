#!/usr/bin/env python3
"""Generate paper-ready figures from Phase 1 outputs."""
import pandas as pd, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

IN = 'phase1_out'; OUT = 'figs'
import os; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'figure.dpi': 150,
                     'axes.grid': True, 'grid.alpha': 0.3})
C = {'xgb': '#2c6fbb', 'logreg': '#c0504d', 'freq': '#888888'}

def save(fig, name):
    """Export each figure as high-res PNG (300 dpi), PDF (vector), and SVG (vector)."""
    fig.savefig(f'{OUT}/{name}.png', bbox_inches='tight', dpi=300)
    fig.savefig(f'{OUT}/{name}.pdf', bbox_inches='tight')
    fig.savefig(f'{OUT}/{name}.svg', bbox_inches='tight')
    plt.close(fig)

rm = pd.read_csv(f'{IN}/results_main.csv')
ms = pd.read_csv(f'{IN}/multiseed_results.csv')
imp = pd.read_csv(f'{IN}/feature_importance_label_objective_response.csv')
cal = pd.read_csv(f'{IN}/calibration_label_objective_response__xgb.csv')

# ---------- Fig 1: model ladder, objective-response AUROC ----------
fig, ax = plt.subplots(figsize=(7.2, 4.4))
sub = rm[rm.target == 'label_objective_response']
rungs = [1, 2, 3, 4, 5]
labels = ['M1\nmajority', 'M2\n+stage/hist', 'M3\n+markers', 'M4\n+regimen', 'M5\n+history']
for fam in ['logreg', 'xgb']:
    s = sub[sub.model == fam].set_index('rung').reindex(rungs)
    ax.errorbar(rungs, s.AUROC_mean, yerr=s.AUROC_sd, marker='o', capsize=3,
                color=C[fam], label=fam.upper(), lw=2)
# frequency baselines as horizontal lines
fb = sub[sub.model == 'freq_baseline'].AUROC_mean.iloc[0]
fbr = sub[sub.model == 'freq_baseline_regimen'].AUROC_mean.iloc[0]
ax.axhline(fb, ls='--', color=C['freq'], alpha=0.8, label=f'freq baseline ({fb:.3f})')
ax.axhline(fbr, ls=':', color=C['freq'], alpha=0.8, label=f'freq+regimen ({fbr:.3f})')
ax.set_xticks(rungs); ax.set_xticklabels(labels)
ax.set_ylabel('AUROC (mean ± SD over 5 folds)')
ax.set_title('Objective-response prediction: feature ladder\n(NSCLC, patient-grouped 5-fold CV)')
ax.legend(fontsize=8, loc='lower right'); ax.set_ylim(0.45, 0.75)
ax.annotate('history adds\n+0.028 AUROC', xy=(5, sub[(sub.model=="xgb")&(sub.rung==5)].AUROC_mean.iloc[0]),
            xytext=(4.0, 0.71), fontsize=8, color=C['xgb'],
            arrowprops=dict(arrowstyle='->', color=C['xgb']))
fig.tight_layout(); save(fig, 'fig1_ladder_objective_auroc')

# ---------- Fig 2: robustness dAUROC (M5-M4) across settings ----------
key = ms[(ms.target == 'label_objective_response') & (ms.model == 'xgb')]
dc = ms[(ms.target == 'label_disease_control') & (ms.model == 'xgb')]
no_dxy = pd.read_csv(f'{IN}/sensitivity_no_diagnosis_year.csv')
nd = no_dxy[(no_dxy.target == 'label_objective_response') & (no_dxy.model == 'xgb')]
temporal = pd.read_csv(f'{IN}/temporal_validation.csv')
t_or = temporal[temporal.target == 'label_objective_response']
t_d = t_or[t_or.rung == 5].AUROC.iloc[0] - t_or[t_or.rung == 4].AUROC.iloc[0]
lines = pd.read_csv(f'{IN}/line_specific_results.csv')
l_or = lines[lines.target == 'label_objective_response']
l2 = l_or[l_or.group == 'line2'].dAUROC.iloc[0]
l3 = l_or[l_or.group == 'line3plus'].dAUROC.iloc[0]
ms_all = pd.read_csv(f'{IN}/multiseed_results_all_lung.csv')
al = ms_all[(ms_all.target == 'label_objective_response') & (ms_all.model == 'xgb')]

fig, ax = plt.subplots(figsize=(9.0, 4.8))
# each entry gets its own integer slot: (label, values-or-single, color, marker, is_distribution)
entries = [
    ('Multi-seed CV\n(obj. resp)',      key.dAUROC.values,            C['xgb'], 'o', True),
    ('Disease control\n(reference)',     dc.dAUROC.values,             C['logreg'], 'o', True),
    ('No diagnosis_year\n(obj. resp)',   nd.dAUROC_no_dxyear.values,   '#3a9d6e', 'o', True),
    ('All-lung cohort\n(obj. resp)',     al.dAUROC.values,             '#999999', 'o', True),
    ('Temporal split\n(test \u22652016)',     np.array([t_d]),         '#b5651d', 'D', False),
    ('Line 2 only',                      np.array([l2]),               '#9b59b6', 's', False),
    ('Line 3+ only',                     np.array([l3]),               '#5b2c8a', '^', False),
]
xticks, xlabels = [], []
for i, (lab, vals, col, mk, is_dist) in enumerate(entries):
    if is_dist:
        jitter = np.random.uniform(-0.10, 0.10, len(vals))
        ax.scatter(np.full(len(vals), i) + jitter, vals, color=col, s=34, alpha=0.85, zorder=3)
        ax.hlines(np.mean(vals), i - 0.24, i + 0.24, color=col, lw=2.6, zorder=4)
    else:
        ax.scatter([i], vals, color=col, s=95, marker=mk, zorder=4,
                   edgecolor='white', linewidth=0.6)
    xticks.append(i); xlabels.append(lab)
ax.axhline(0, color='k', lw=0.9)
ax.set_xticks(xticks); ax.set_xticklabels(xlabels, fontsize=8.5)
ax.set_xlim(-0.6, len(entries) - 0.4)
ax.set_ylabel('Model 5 \u2212 Model 4   \u0394AUROC')
ax.set_title('Robustness of the treatment-history effect  (positive = history helps)')
# value annotations above the single-point markers, placed to avoid overlap
for i, (lab, vals, col, mk, is_dist) in enumerate(entries):
    if not is_dist:
        v = vals[0]
        ax.annotate(f'{v:+.3f}', xy=(i, v), xytext=(0, 9), textcoords='offset points',
                    ha='center', fontsize=8, color=col, fontweight='bold')
ax.margins(y=0.15)
fig.tight_layout(); save(fig, 'fig2_robustness_dauroc')

# ---------- Fig 3: calibration, objective-response XGBoost (full model) ----------
fig, ax = plt.subplots(figsize=(5.2, 5.0))
ax.plot([0, 1], [0, 1], 'k--', alpha=0.6, label='perfect calibration')
ax.plot(cal.mean_predicted, cal.fraction_positive, marker='o', color=C['xgb'],
        lw=2, label='Model 5 (XGBoost)')
ax.set_xlabel('Mean predicted probability'); ax.set_ylabel('Observed fraction positive')
ax.set_title('Calibration: objective-response\nModel 5 (XGBoost), pooled CV folds')
ax.legend(fontsize=9); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect('equal')
fig.tight_layout(); save(fig, 'fig3_calibration_objective_xgb')

# ---------- Fig 4: feature importance, objective response ----------
fig, ax = plt.subplots(figsize=(6.8, 5.2))
top = imp.head(12).iloc[::-1]
colors = ['#2c6fbb' if any(k in f for k in ['prior_', 'progression_before', 'cand_reuses',
          'cand_class_seen', 'n_prior']) else '#bbb' for f in top.feature]
ax.barh(range(len(top)), top.importance_mean, xerr=top.importance_sd,
        color=colors, capsize=2)
ax.set_yticks(range(len(top))); ax.set_yticklabels(top.feature, fontsize=8)
ax.set_xlabel('Permutation importance (ΔAUROC, fold-averaged)')
ax.set_title('Top features — objective response, Model 5 (XGBoost)\nblue = treatment-history features')
fig.tight_layout(); save(fig, 'fig4_feature_importance_objective')

print('Figures written (PNG 300dpi + PDF + SVG):')
for f in sorted(os.listdir(OUT)): print(' ', f)
