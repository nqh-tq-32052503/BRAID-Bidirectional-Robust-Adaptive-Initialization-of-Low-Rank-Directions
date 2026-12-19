import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import RectBivariateSpline

plt.style.use('seaborn-v0_8-white' if 'seaborn-v0_8-white' in plt.style.available else 'default')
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
})

out_dir = 'results/figures'
os.makedirs(out_dir, exist_ok=True)

# Experimental grid
# X: Hedge Scaling Factor c (0.5, 0.75, 1.0, 1.25, 1.5)
scales = np.array([0.5, 0.75, 1.0, 1.25, 1.5])
# Y: Number of Tasks T (5, 10, 20)
tasks = np.array([5, 10, 20])

# Z: FAA (%) Mean
faa_grid = np.array([
    [82.55, 82.62, 83.19, 82.66, 82.62],  # 5-task
    [81.77, 81.81, 82.25, 81.74, 81.97],  # 10-task
    [79.36, 79.21, 79.73, 79.25, 79.12],  # 20-task
])

# Z: CAA (%) Mean
caa_grid = np.array([
    [86.99, 86.97, 87.68, 86.95, 87.00],  # 5-task
    [86.79, 86.91, 87.46, 86.91, 87.04],  # 10-task
    [84.94, 84.88, 85.91, 84.97, 84.81],  # 20-task
])

# Dense 2D grid for smooth topographic isolines
dense_scales = np.linspace(0.5, 1.5, 200)
dense_tasks = np.linspace(5, 20, 200)

spline_faa = RectBivariateSpline(tasks, scales, faa_grid, kx=2, ky=2)
dense_faa = spline_faa(dense_tasks, dense_scales)

spline_caa = RectBivariateSpline(tasks, scales, caa_grid, kx=2, ky=2)
dense_caa = spline_caa(dense_tasks, dense_scales)

Scale_mesh, Task_mesh = np.meshgrid(dense_scales, dense_tasks)
Orig_Scale, Orig_Task = np.meshgrid(scales, tasks)


def generate_contour_figure(cmap_name='terrain', filename_prefix='hedge_scale_contour_map', is_dark_contour=True):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.5))
    line_color = '#222222' if is_dark_contour else 'white'
    label_color = '#111111' if is_dark_contour else 'white'

    # --- Panel 1: FAA ---
    levels_faa = np.linspace(79.0, 83.3, 18)
    cf1 = ax1.contourf(Scale_mesh, Task_mesh, dense_faa, levels=levels_faa, cmap=cmap_name, alpha=0.90)
    cs1 = ax1.contour(Scale_mesh, Task_mesh, dense_faa, levels=levels_faa, colors=line_color, linewidths=0.7, alpha=0.65)
    ax1.clabel(cs1, inline=True, fontsize=8.5, fmt='%.1f%%', colors=label_color)

    ax1.axvline(x=1.0, color='#d62728', linestyle='--', linewidth=2.0, alpha=0.9, label='Optimal Ridge ($c=1.0$)')
    ax1.scatter(Orig_Scale, Orig_Task, color='white' if is_dark_contour else 'yellow', edgecolor='black', s=45, zorder=5, label='Tested configs')
    ax1.plot(1.0, 5, marker='^', markersize=14, color='#d62728', markeredgecolor='black', markeredgewidth=1.3, zorder=6)
    ax1.annotate('Global Summit: 83.19%\n(c=1.0, T=5)', xy=(1.0, 5), xytext=(1.0, 8.5),
                 ha='center', fontsize=9.5, fontweight='bold', color='#8b0000',
                 bbox=dict(boxstyle='round,pad=0.28', facecolor='#ffffff', edgecolor='#d62728', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.3))

    ax1.set_title('(a) FAA Topographic Contour Map (%)', fontweight='bold', pad=12)
    ax1.set_xlabel('Hedge Scaling Factor ($c$)', fontweight='bold')
    ax1.set_ylabel('Number of Tasks ($T$)', fontweight='bold')
    ax1.set_xticks(scales)
    ax1.set_xticklabels(['0.5', '0.75', '1.0\n(Theory)', '1.25', '1.5'])
    ax1.set_yticks([5, 10, 15, 20])
    ax1.legend(loc='lower left', frameon=True, framealpha=0.88)
    cbar1 = fig.colorbar(cf1, ax=ax1, fraction=0.046, pad=0.04)
    cbar1.set_label('FAA Elevation (%)', fontweight='bold')

    # --- Panel 2: CAA ---
    levels_caa = np.linspace(84.6, 87.8, 17)
    cf2 = ax2.contourf(Scale_mesh, Task_mesh, dense_caa, levels=levels_caa, cmap=cmap_name, alpha=0.90)
    cs2 = ax2.contour(Scale_mesh, Task_mesh, dense_caa, levels=levels_caa, colors=line_color, linewidths=0.7, alpha=0.65)
    ax2.clabel(cs2, inline=True, fontsize=8.5, fmt='%.1f%%', colors=label_color)

    ax2.axvline(x=1.0, color='#d62728', linestyle='--', linewidth=2.0, alpha=0.9, label='Optimal Ridge ($c=1.0$)')
    ax2.scatter(Orig_Scale, Orig_Task, color='white' if is_dark_contour else 'yellow', edgecolor='black', s=45, zorder=5, label='Tested configs')
    ax2.plot(1.0, 5, marker='^', markersize=14, color='#d62728', markeredgecolor='black', markeredgewidth=1.3, zorder=6)
    ax2.annotate('Global Summit: 87.68%\n(c=1.0, T=5)', xy=(1.0, 5), xytext=(1.0, 8.5),
                 ha='center', fontsize=9.5, fontweight='bold', color='#8b0000',
                 bbox=dict(boxstyle='round,pad=0.28', facecolor='#ffffff', edgecolor='#d62728', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color='#d62728', lw=1.3))

    ax2.set_title('(b) CAA Topographic Contour Map (%)', fontweight='bold', pad=12)
    ax2.set_xlabel('Hedge Scaling Factor ($c$)', fontweight='bold')
    ax2.set_ylabel('Number of Tasks ($T$)', fontweight='bold')
    ax2.set_xticks(scales)
    ax2.set_xticklabels(['0.5', '0.75', '1.0\n(Theory)', '1.25', '1.5'])
    ax2.set_yticks([5, 10, 15, 20])
    ax2.legend(loc='lower left', frameon=True, framealpha=0.88)
    cbar2 = fig.colorbar(cf2, ax=ax2, fraction=0.046, pad=0.04)
    cbar2.set_label('CAA Elevation (%)', fontweight='bold')

    plt.tight_layout()
    png_f = os.path.join(out_dir, f'{filename_prefix}.png')
    pdf_f = os.path.join(out_dir, f'{filename_prefix}.pdf')
    plt.savefig(png_f, dpi=300, bbox_inches='tight')
    plt.savefig(pdf_f, bbox_inches='tight')
    plt.close()
    print(f'Saved {png_f} & {pdf_f}')


# 1. Geographic Topographic Style (terrain colormap)
generate_contour_figure(cmap_name='terrain', filename_prefix='hedge_scale_contour_map', is_dark_contour=True)

# 2. Modern Scientific Publication Style (viridis colormap)
generate_contour_figure(cmap_name='viridis', filename_prefix='hedge_scale_contour_viridis', is_dark_contour=False)

# 3. 3D Topographic Surface with Contour Base Projection
fig = plt.figure(figsize=(14, 6))
for p_idx, (title, z_data, z_lim, peak_val, metric_name) in enumerate([
    ('FAA Landscape (%)', dense_faa, (78.5, 83.5), 83.19, 'FAA'),
    ('CAA Landscape (%)', dense_caa, (84.0, 88.0), 87.68, 'CAA'),
], 1):
    ax = fig.add_subplot(1, 2, p_idx, projection='3d')
    surf = ax.plot_surface(Scale_mesh, Task_mesh, z_data, cmap='terrain',
                           linewidth=0.2, antialiased=True, alpha=0.88, rstride=4, cstride=4)
    ax.contour(Scale_mesh, Task_mesh, z_data, zdir='z', offset=z_lim[0],
               levels=14, cmap='terrain', linewidths=1.2)
    ax.scatter([1.0], [5], [peak_val], color='#d62728', s=80, marker='^', edgecolor='black', zorder=10)
    ax.text(1.0, 5, peak_val + 0.35, f' Summit: {peak_val:.2f}%', color='#8b0000', fontweight='bold', fontsize=9.5)

    ax.set_title(f'({chr(96+p_idx)}) 3D Topographic {title}', fontweight='bold', pad=15)
    ax.set_xlabel('Scale ($c$)', fontweight='bold')
    ax.set_ylabel('Tasks ($T$)', fontweight='bold')
    ax.set_zlabel(f'{metric_name} (%)', fontweight='bold')
    ax.set_zlim(z_lim)
    ax.view_init(elev=28, azim=-55)

plt.tight_layout()
p3_png = os.path.join(out_dir, 'hedge_scale_3d_topographic.png')
p3_pdf = os.path.join(out_dir, 'hedge_scale_3d_topographic.pdf')
plt.savefig(p3_png, dpi=300, bbox_inches='tight')
plt.savefig(p3_pdf, bbox_inches='tight')
plt.close()
print(f'Saved {p3_png} & {p3_pdf}')
