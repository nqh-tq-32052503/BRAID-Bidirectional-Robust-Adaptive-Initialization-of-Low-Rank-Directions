import os
import matplotlib.pyplot as plt
import numpy as np

# Set publication-quality style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 10,
    'figure.titlesize': 14,
    'axes.linewidth': 1.2,
    'grid.linewidth': 0.6,
    'grid.alpha': 0.5,
})

scales = [0.5, 0.75, 1.0, 1.25, 1.5]

# Data (Mean across seeds)
faa_5t  = [82.55, 82.62, 83.19, 82.66, 82.62]
faa_10t = [81.77, 81.81, 82.25, 81.74, 81.97]
faa_20t = [79.36, 79.21, 79.73, 79.25, 79.12]

caa_5t  = [86.99, 86.97, 87.68, 86.95, 87.00]
caa_10t = [86.79, 86.91, 87.46, 86.91, 87.04]
caa_20t = [84.94, 84.88, 85.91, 84.97, 84.81]

# High-contrast color palette suitable for both color & grayscale printing
colors = {
    '5-task': '#1f77b4',   # Cobalt Blue
    '10-task': '#ff7f0e',  # Warm Amber
    '20-task': '#2ca02c',  # Forest Green
}

out_dir = 'results/figures'
os.makedirs(out_dir, exist_ok=True)

# ==============================================================================
# Figure 1: 1 Row x 2 Columns (FAA & CAA across tasks) - RECOMMENDED FOR PAPER
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True)

# --- Subplot 1: FAA ---
ax1.plot(scales, faa_5t, marker='o', linewidth=2.4, markersize=7, color=colors['5-task'], label='5-task (40 cls/task)')
ax1.plot(scales, faa_10t, marker='s', linewidth=2.4, markersize=7, color=colors['10-task'], label='10-task (20 cls/task)')
ax1.plot(scales, faa_20t, marker='^', linewidth=2.4, markersize=7, color=colors['20-task'], label='20-task (10 cls/task)')

# Highlight optimal point (c = 1.0)
ax1.axvline(x=1.0, color='#d62728', linestyle='--', linewidth=1.5, alpha=0.85, label='Theoretical Optimum ($c=1.0$)')
ax1.plot(1.0, 83.19, marker='*', markersize=15, color='#d62728', markeredgecolor='black', markeredgewidth=1.0, zorder=6)
ax1.plot(1.0, 82.25, marker='*', markersize=15, color='#d62728', markeredgecolor='black', markeredgewidth=1.0, zorder=6)
ax1.plot(1.0, 79.73, marker='*', markersize=15, color='#d62728', markeredgecolor='black', markeredgewidth=1.0, zorder=6)

ax1.set_title('(a) Final Average Accuracy (FAA)', fontweight='bold', pad=10)
ax1.set_xlabel('Hedge Learning Rate Scaling Factor ($c$)', fontweight='bold')
ax1.set_ylabel('FAA (%)', fontweight='bold')
ax1.set_xticks(scales)
ax1.set_xticklabels(['0.5', '0.75', '1.0\n(Theory)', '1.25', '1.5'])
ax1.set_ylim(78.5, 83.8)
ax1.legend(loc='lower left', frameon=True, framealpha=0.92)

# --- Subplot 2: CAA ---
ax2.plot(scales, caa_5t, marker='o', linewidth=2.4, markersize=7, color=colors['5-task'], label='5-task (40 cls/task)')
ax2.plot(scales, caa_10t, marker='s', linewidth=2.4, markersize=7, color=colors['10-task'], label='10-task (20 cls/task)')
ax2.plot(scales, caa_20t, marker='^', linewidth=2.4, markersize=7, color=colors['20-task'], label='20-task (10 cls/task)')

# Highlight optimal point (c = 1.0)
ax2.axvline(x=1.0, color='#d62728', linestyle='--', linewidth=1.5, alpha=0.85, label='Theoretical Optimum ($c=1.0$)')
ax2.plot(1.0, 87.68, marker='*', markersize=15, color='#d62728', markeredgecolor='black', markeredgewidth=1.0, zorder=6)
ax2.plot(1.0, 87.46, marker='*', markersize=15, color='#d62728', markeredgecolor='black', markeredgewidth=1.0, zorder=6)
ax2.plot(1.0, 85.91, marker='*', markersize=15, color='#d62728', markeredgecolor='black', markeredgewidth=1.0, zorder=6)

ax2.set_title('(b) Cumulative Average Accuracy (CAA)', fontweight='bold', pad=10)
ax2.set_xlabel('Hedge Learning Rate Scaling Factor ($c$)', fontweight='bold')
ax2.set_ylabel('CAA (%)', fontweight='bold')
ax2.set_xticks(scales)
ax2.set_xticklabels(['0.5', '0.75', '1.0\n(Theory)', '1.25', '1.5'])
ax2.set_ylim(84.2, 88.3)
ax2.legend(loc='lower left', frameon=True, framealpha=0.92)

plt.tight_layout()
png_2col = os.path.join(out_dir, 'hedge_scale_ablation_2col.png')
pdf_2col = os.path.join(out_dir, 'hedge_scale_ablation_2col.pdf')
plt.savefig(png_2col, dpi=300, bbox_inches='tight')
plt.savefig(pdf_2col, bbox_inches='tight')
plt.close()
print(f'Successfully generated Figure 1: {png_2col} & {pdf_2col}')

# ==============================================================================
# Figure 2: 1 Row x 3 Columns (5-task, 10-task, 20-task side-by-side)
# ==============================================================================
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), sharey=False)
tasks = [
    ('5-task (40 cls/task)', faa_5t, caa_5t),
    ('10-task (20 cls/task)', faa_10t, caa_10t),
    ('20-task (10 cls/task)', faa_20t, caa_20t)
]

for idx, (t_name, faa, caa) in enumerate(tasks):
    ax = axes[idx]
    ax.plot(scales, caa, marker='s', linewidth=2.3, markersize=7, color='#1f77b4', label='CAA (%)')
    ax.plot(scales, faa, marker='o', linewidth=2.3, markersize=7, color='#e05d44', label='FAA (%)')
    
    # Optimum marker
    ax.axvline(x=1.0, color='#d62728', linestyle='--', linewidth=1.3, alpha=0.85)
    ax.plot(1.0, caa[2], marker='*', markersize=14, color='#d62728', markeredgecolor='black', zorder=5)
    ax.plot(1.0, faa[2], marker='*', markersize=14, color='#d62728', markeredgecolor='black', zorder=5)
    
    # Peak text annotation
    ax.annotate(f'Peak: {faa[2]:.2f}%', xy=(1.0, faa[2]), xytext=(1.0, faa[2] - 0.25),
                ha='center', fontsize=9.5, fontweight='bold', color='#a81c1c')
    ax.annotate(f'Peak: {caa[2]:.2f}%', xy=(1.0, caa[2]), xytext=(1.0, caa[2] + 0.15),
                ha='center', fontsize=9.5, fontweight='bold', color='#104e8b')
    
    ax.set_title(f'({chr(97+idx)}) {t_name}', fontweight='bold', pad=10)
    ax.set_xlabel('Hedge Scaling Factor ($c$)', fontweight='bold')
    if idx == 0:
        ax.set_ylabel('Accuracy (%)', fontweight='bold')
    ax.set_xticks(scales)
    ax.set_xticklabels(['0.5', '0.75', '1.0\n(Theory)', '1.25', '1.5'])
    ax.legend(loc='lower right', frameon=True)

plt.tight_layout()
png_3col = os.path.join(out_dir, 'hedge_scale_ablation_3col.png')
pdf_3col = os.path.join(out_dir, 'hedge_scale_ablation_3col.pdf')
plt.savefig(png_3col, dpi=300, bbox_inches='tight')
plt.savefig(pdf_3col, bbox_inches='tight')
plt.close()
print(f'Successfully generated Figure 2: {png_3col} & {pdf_3col}')
