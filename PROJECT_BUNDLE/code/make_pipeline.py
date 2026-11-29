#!/usr/bin/env python3
"""Generate the Phase 0->4 pipeline diagram (fig5)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import os
os.makedirs('figs', exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 5.2))
ax.set_xlim(0, 100); ax.set_ylim(0, 52); ax.axis('off')

NAVY = '#1F4E79'; BLUE = '#2c6fbb'; GREEN = '#3a9d6e'; AMBER = '#b5651d'; PURPLE = '#5b2c8a'; GREY = '#666'

def box(x, y, w, h, title, lines, color):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6,rounding_size=2",
                       linewidth=1.6, edgecolor=color, facecolor=color+'14')
    ax.add_patch(p)
    ax.text(x + w/2, y + h - 3.0, title, ha='center', va='top', fontsize=10.5,
            fontweight='bold', color=color)
    ax.text(x + w/2, y + h - 7.2, '\n'.join(lines), ha='center', va='top', fontsize=7.6, color='#222')

def arrow(x1, y1, x2, y2, color=GREY, text=None):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=16,
                        lw=1.7, color=color, shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    if text:
        ax.text((x1+x2)/2, (y1+y2)/2 + 1.4, text, ha='center', fontsize=7, color=color, style='italic')

# Row 1: core pipeline
box(1, 30, 21, 18, 'Phase 0\nDecision-point dataset', [
    '637 NSCLC next-line points', 'leakage-controlled,', 'time-indexed (t<=decision)',
    'dual labels + 53-drug vocab'], NAVY)
box(27, 30, 21, 18, 'Phase 1\nModel 5 prediction', [
    'history-aware XGBoost', 'patient-grouped CV', 'objective response',
    'AUROC 0.68, reasonably calibrated'], BLUE)
box(53, 30, 21, 18, 'Phase 3\nRegimen ranking', [
    'score supported', 'candidate regimens', 'indirect validation',
    'top-3 recall 0.69'], GREEN)

arrow(22, 39, 27, 39, NAVY)
arrow(48, 39, 53, 39, BLUE)

# Row 2: the two annotation channels feeding off the ranking
box(53, 4, 21, 18, 'Phase 4 - Channel 1\nMolecular eligibility', [
    'EGFR/ALK compatible /', 'discordant / confirm /', 'prior-progression tags',
    '(annotation only)'], PURPLE)
box(78, 17, 21, 18, 'Phase 4 - Channel 2\nDrugBank DDI / safety', [
    '493 typed interactions', 'metabolism / serum-conc /', 'excretion + monitoring',
    '(annotation only)'], AMBER)

arrow(63.5, 30, 63.5, 22, GREEN)                 # ranking -> channel 1
arrow(74, 39, 88, 35, GREEN)                     # ranking -> channel 2

# annotation note
ax.text(86, 8, 'Tags ANNOTATE the ranked output.\nThey never modify the calibrated\nprobability or the ranking order.',
        ha='center', va='center', fontsize=7.8, color='#444',
        bbox=dict(boxstyle='round,pad=0.5', fc='#f3f3f3', ec='#bbb'))

ax.text(50, 50.5, 'Leakage-controlled sequential decision-point pipeline for next-line NSCLC response prediction',
        ha='center', fontsize=11.5, fontweight='bold', color='#222')

fig.tight_layout()
for ext in ['png', 'pdf', 'svg']:
    fig.savefig(f'figs/fig5_pipeline.{ext}', bbox_inches='tight', dpi=300)
plt.close()
print('fig5_pipeline written (png/pdf/svg)')
