"""seam_figure.py: zoom on the worst seam found by seam_check.py (worst_seam_<year>.npz).
Panels: flooded days from tile A, from tile B, A minus B, and the two tiles' class on the shared date.
Legend only, no titles. usage: seam_figure.py <npz> <out_png>"""
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

z = np.load(sys.argv[1])
a, b = int(z['a']), int(z['b'])
da, db, inside = z['dur_a'], z['dur_b'], z['inside']
both = ~np.isnan(da) & ~np.isnan(db)
ramp = ListedColormap(['#f3f3f3', '#dbe9f6', '#9ecae1', '#4292c6', '#08519c', '#08306b'])
norm = BoundaryNorm([0, 1, 7, 14, 30, 60, 120], ramp.N)
fig, ax = plt.subplots(1, 4, figsize=(20, 5.8), constrained_layout=True)
im = ax[0].imshow(np.ma.masked_invalid(da), cmap=ramp, norm=norm, interpolation='nearest')
ax[1].imshow(np.ma.masked_invalid(db), cmap=ramp, norm=norm, interpolation='nearest')
imd = ax[2].imshow(np.ma.masked_invalid(np.where(both, da - db, np.nan)), cmap='RdBu_r', vmin=-15, vmax=15, interpolation='nearest')
ca, cb = z['cls_a'], z['cls_b']
agree = np.where(~np.isnan(ca) & ~np.isnan(cb), np.where((ca == 1) & (cb == 1), 3, np.where((ca == 1), 1, np.where(cb == 1, 2, 0))), np.nan)
cmc = ListedColormap(['#f3f3f3', '#d7301f', '#2171b5', '#08306b'])
imc = ax[3].imshow(np.ma.masked_invalid(agree), cmap=cmc, vmin=-0.5, vmax=3.5, interpolation='nearest')
for k, lab in enumerate([f'tile {a}', f'tile {b}', f'tile {a} minus tile {b}', 'shared date, both tiles']):
    ax[k].text(0.01, 0.99, lab, transform=ax[k].transAxes, va='top', fontsize=11); ax[k].set_axis_off()
for k in range(3):
    ax[k].contour(both.astype(float), levels=[0.5], colors='k', linewidths=0.6)
cb1 = fig.colorbar(im, ax=ax[:2].tolist(), orientation='horizontal', fraction=0.04, pad=0.01, ticks=[0, 1, 7, 14, 30, 60, 120]); cb1.set_label('flooded days 2020 (black line = overlap zone)')
cb2 = fig.colorbar(imd, ax=ax[2], orientation='horizontal', fraction=0.04, pad=0.01); cb2.set_label('difference in flooded days')
cb3 = fig.colorbar(imc, ax=ax[3], orientation='horizontal', fraction=0.04, pad=0.01, ticks=[0, 1, 2, 3]); cb3.ax.set_xticklabels(['neither', f'{a} only', f'{b} only', 'both']); cb3.set_label('flooded on the shared date')
fig.savefig(sys.argv[2], dpi=140); print(sys.argv[2])
