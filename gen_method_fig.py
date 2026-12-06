import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

# ---- style ----
plt.rcParams['font.family'] = 'DejaVu Sans'
INK = '#1a1a1a'

fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=380)
ax.set_xlim(0, 7.2)
ax.set_ylim(0, 3.4)
ax.axis('off')

def box(x, y, w, h, text, fc, fs=10.5, bold=False, ec='#2c3e50', lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                 fc=fc, ec=ec, lw=lw, mutation_scale=1.0, zorder=2))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center',
            fontsize=fs, color=INK, zorder=3, fontweight='bold' if bold else 'normal')

def arrow(x1, y1, x2, y2, color=INK, ls='-', lw=1.4, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                 color=color, linestyle=ls, lw=lw, mutation_scale=13,
                 connectionstyle=f"arc3,rad={rad}", zorder=4))

def group(x, y, w, h, label, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04",
                 fc=fc, ec='none', lw=0, mutation_scale=1.0, zorder=0))
    ax.text(x + 0.12, y + h - 0.14, label, ha='left', va='top',
            fontsize=9.5, color='#4a4a4a', zorder=1, fontstyle='italic')

# ---- group backgrounds ----
group(0.08, 0.22, 4.95, 3.10, 'Enhancer  (trainable)', '#eef5fb')
group(5.16, 0.22, 1.96, 3.10, 'Frozen', '#f6f0f8')

# ---- pipeline (top row) ----
TY = 2.30; TH = 0.82
box(0.20, TY, 0.86, TH, 'Nighttime\ninput $I_n$', '#fbe4e4')
box(1.18, TY, 1.28, TH, 'IllumNet\n(U-Net)', '#d6eaf8')
box(2.58, TY, 0.66, TH, '$L$\nillum.', '#e8f6f3')
box(3.40, TY, 1.28, TH, 'learnable $\\gamma$\n$\\hat I=I_n/(L{+}\\epsilon)^\\gamma$', '#fef9e7')
box(4.66, TY, 0.58, TH, '$\\hat I$', '#fbe4e4')
box(5.36, TY, 1.60, TH, 'frozen $D$\n(FC-EF / YOLOv8)', '#ebdef0', bold=True)

# forward arrows
arrow(1.06, TY+TH/2, 1.18, TY+TH/2)
arrow(2.46, TY+TH/2, 2.58, TY+TH/2)
arrow(3.24, TY+TH/2, 3.40, TY+TH/2)
arrow(4.68, TY+TH/2, 4.66, TY+TH/2)  # gamma -> Ihat (rightward)
arrow(5.24, TY+TH/2, 5.36, TY+TH/2)

# ---- task loss (bottom right) ----
box(5.56, 0.40, 1.42, 0.72, 'task loss\n$\\mathcal{L}_{\\mathrm{task}}$', '#fdebd0', fs=10)
arrow(6.16, TY, 6.16, 1.12, color='#c0392b', ls='--', lw=1.4)

# backprop (dashed red) from task loss back to gamma and IllumNet
arrow(5.52, 0.40, 4.05, TY, color='#c0392b', ls='--', lw=1.4, rad=0.18)
arrow(5.66, 0.40, 1.82, TY, color='#c0392b', ls='--', lw=1.4, rad=0.26)

# ---- auxiliary priors (bottom left) ----
box(3.00, 0.40, 1.68, 0.72, 'auxiliary priors\n$\\mathcal{L}_{\\mathrm{reflect}}$, $\\mathcal{L}_{\\mathrm{TV}}$', '#f2f3f4', fs=9.5)
arrow(3.84, TY, 3.84, 1.12, color='#7f8c8d', ls='--', lw=1.2)

# ---- legend ----
ax.text(0.20, 0.06, 'solid: forward      dashed red: task gradient (back-prop)      dashed gray: auxiliary loss',
        fontsize=8.8, color='#555555')

plt.savefig('/workspace/nighttime-rs-enhancement/tex_en/figures/fig_method.png',
            bbox_inches='tight', facecolor='white')
plt.savefig('/workspace/nighttime-rs-enhancement/results/figures/fig_method.png',
            bbox_inches='tight', facecolor='white')
print('saved fig_method.png')
