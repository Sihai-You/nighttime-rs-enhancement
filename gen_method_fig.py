import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(13.5, 5.6), dpi=200)
ax.set_xlim(0, 13.5)
ax.set_ylim(0, 5.6)
ax.axis('off')

def box(x, y, w, h, text, fc, fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06",
                 fc=fc, ec='#222222', lw=1.3, mutation_scale=1.0))
    ax.text(x + w/2, y + h/2, text, ha='center', va='center', fontsize=fs)

def arrow(x1, y1, x2, y2, color='#222222', ls='-', lw=1.6, rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>',
                 color=color, linestyle=ls, lw=lw, mutation_scale=16,
                 connectionstyle=f"arc3,rad={rad}"))

# ---- main pipeline (top row) ----
box(0.3, 3.3, 1.35, 1.15, '$I_n$\n(nighttime input)', '#fbe4e4')
box(2.05, 3.3, 1.95, 1.15, 'IllumNet\n(U-Net base32)', '#d6e9ff')
box(4.4, 3.3, 1.35, 1.15, '$L$\n(illumination)', '#e6f4e6')
box(6.15, 3.3, 2.35, 1.15, 'learnable $\\gamma$ remap\n$\\hat{I}=I_n/(L{+}\\epsilon)^\\gamma$', '#fff2cc')
box(8.9, 3.3, 1.15, 1.15, '$\\hat{I}$', '#fbe4e4')
box(10.45, 3.3, 2.5, 1.15, 'frozen $D$\n(FC-EF / YOLOv8)', '#d6e9ff')

arrow(1.65, 3.875, 2.05, 3.875)
arrow(4.0, 3.875, 4.4, 3.875)
arrow(5.75, 3.875, 6.15, 3.875)
arrow(8.5, 3.875, 8.9, 3.875)
arrow(10.05, 3.875, 10.45, 3.875)

# ---- task loss (bottom) ----
box(10.75, 0.55, 1.95, 1.05, 'task loss\n$\\mathcal{L}_{\\mathrm{task}}$', '#efe3f5')
arrow(11.7, 3.3, 11.7, 1.6, color='#c0392b', ls='--')

# backprop (dashed red) from task loss back to gamma and IllumNet
arrow(11.0, 0.55, 7.2, 3.3, color='#c0392b', ls='--', rad=0.22)
arrow(10.75, 0.55, 3.0, 3.3, color='#c0392b', ls='--', rad=0.28)

# ---- auxiliary priors (bottom) ----
box(5.9, 0.55, 2.6, 1.05, 'auxiliary priors\n$\\mathcal{L}_{\\mathrm{reflect}}$, $\\mathcal{L}_{\\mathrm{TV}}$', '#f0f0f0')
arrow(7.1, 3.3, 7.1, 1.6, color='#777777', ls='--')

# legend
ax.text(0.3, 0.1, 'solid: forward   |   dashed red: task gradient (back-prop)   |   dashed gray: auxiliary loss',
        fontsize=8, color='#444444')

plt.savefig('/workspace/nighttime-rs-enhancement/results/figures/fig_method.png',
            bbox_inches='tight', facecolor='white')
print('saved fig_method.png')
