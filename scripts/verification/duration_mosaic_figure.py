"""duration_mosaic_figure.py: multi-year flood-duration figure from the state-wide mosaics written by
duration_state_mosaic.py (band 1 = flood days x day_scale). One panel per year, a year label per panel,
one shared discrete colorbar (1/7/14/30/60/120 days; grey = valid, < 1 day), nothing else. Panels show
the mean of valid 30 m pixels per `cell_m` cell (default 300 m).
usage: duration_mosaic_figure.py <mosaic_dir> <state_name> <y0-y1> <out_png> [cell_m] [ncols]
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap

BOUNDS = [1, 7, 14, 30, 60, 120]
RAMP = ListedColormap(['#dbe9f6', '#9ecae1', '#4292c6', '#08519c', '#08306b'])


def main():
    mdir, state, years, out = sys.argv[1:5]
    cell = float(sys.argv[5]) if len(sys.argv) > 5 else 300.0
    ncols = int(sys.argv[6]) if len(sys.argv) > 6 else 3
    y0, y1 = map(int, years.split('-')); years = list(range(y0, y1 + 1))
    panels = {}
    for y in years:
        with rasterio.open(os.path.join(mdir, f'{state.lower()}_flood_duration_{y}_30m.tif')) as s:
            a = s.read(1).astype(np.float32); scale = float(s.tags().get('day_scale', 2)); nd = s.nodata; res = s.res[0]
        M = np.where(a == nd, np.nan, a / scale)
        k = max(1, int(round(cell / res))); H, W = M.shape[0] // k, M.shape[1] // k
        with np.errstate(all='ignore'):
            panels[y] = np.nanmean(M[:H * k, :W * k].reshape(H, k, W, k), axis=(1, 3))
    H, W = panels[years[0]].shape
    nrows = int(np.ceil(len(years) / ncols)); pw = 6.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, pw * H / W * nrows + 1.0))
    fig.subplots_adjust(left=0.003, right=0.997, top=0.997, bottom=0.085, wspace=0.01, hspace=0.01)
    norm = BoundaryNorm(BOUNDS, RAMP.N)
    for ax, y in zip(np.ravel(axes), years + [None] * (nrows * ncols - len(years))):
        ax.set_axis_off()
        if y is None:
            continue
        C = panels[y]
        ax.imshow(np.where(np.isnan(C), np.nan, 1.0), cmap=ListedColormap(['#e6e6e6']), interpolation='nearest')
        im = ax.imshow(np.ma.masked_invalid(np.where(C >= 1, C, np.nan)), cmap=RAMP, norm=norm, interpolation='nearest')
        ax.text(0.01, 0.97, str(y), transform=ax.transAxes, va='top', ha='left', fontsize=15, fontweight='bold')
    cax = fig.add_axes([0.3, 0.045, 0.4, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal', ticks=BOUNDS)
    cb.set_label(f'Flooded days per season ({cell:.0f} m mean of 30 m pixels; grey = valid, < 1 day)', fontsize=11)
    fig.savefig(out, dpi=130); print(out)


if __name__ == '__main__':
    main()
