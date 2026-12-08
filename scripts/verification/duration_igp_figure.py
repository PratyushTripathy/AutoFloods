"""duration_igp_figure.py

One figure from duration_igp_compare.py's maps_<year>.npz: AutoFloods vs IGP flooded days (300 m means) for the
given years side by side, plus the per-pixel difference (AF - IGP). Legend only, no title.
usage: duration_igp_figure.py <compare_dir> <out_png> <year> [<year> ...]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

BOUNDS = [1, 7, 14, 30, 60, 120]
RAMP = ListedColormap(['#dbe9f6', '#9ecae1', '#4292c6', '#08519c', '#08306b'])


def main():
    cdir, out = sys.argv[1], sys.argv[2]
    years = [int(y) for y in sys.argv[3:]]
    fig, axes = plt.subplots(len(years), 3, figsize=(15, 4.6 * len(years)), constrained_layout=True)
    axes = np.atleast_2d(axes)
    norm = BoundaryNorm(BOUNDS, RAMP.N)
    for r, y in enumerate(years):
        z = np.load(os.path.join(cdir, f'maps_{y}.npz'))
        for c, key in enumerate(('af', 'igp')):
            a = z[key]
            show = np.ma.masked_invalid(np.where(a >= 1, a, np.nan))
            axes[r, c].imshow(np.where(np.isnan(a), np.nan, 1.0), cmap=ListedColormap(['#f3f3f3']), interpolation='nearest')
            im = axes[r, c].imshow(show, cmap=RAMP, norm=norm, interpolation='nearest')
            axes[r, c].text(0.01, 0.98, f'{"AutoFloods" if key == "af" else "IGP"} {y}', transform=axes[r, c].transAxes, va='top', fontsize=11)
        d = z['diff']
        axes[r, 2].imshow(np.where(np.isnan(d), np.nan, 1.0), cmap=ListedColormap(['#f3f3f3']), interpolation='nearest')
        imd = axes[r, 2].imshow(np.ma.masked_invalid(d), cmap='RdBu_r', vmin=-20, vmax=20, interpolation='nearest')
        axes[r, 2].text(0.01, 0.98, f'AutoFloods minus IGP {y}', transform=axes[r, 2].transAxes, va='top', fontsize=11)
        for ax in axes[r]:
            ax.set_axis_off()
    cb = fig.colorbar(im, ax=axes[:, :2].ravel().tolist(), orientation='horizontal', fraction=0.03, pad=0.01, ticks=BOUNDS)
    cb.set_label('Flooded days, 15 Jul to 31 Oct (300 m mean; grey = valid, < 1 day)')
    cb2 = fig.colorbar(imd, ax=axes[:, 2].ravel().tolist(), orientation='horizontal', fraction=0.03, pad=0.01, extend='both')
    cb2.set_label('Difference in flooded days (AutoFloods minus IGP)')
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == '__main__':
    main()
