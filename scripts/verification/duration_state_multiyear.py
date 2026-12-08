"""duration_state_multiyear.py: one panel per year of flooded days for a whole campaign record, mosaicked
from the per-tile duration rasters (band 1 / day_scale, first valid tile wins) at a coarse cell (default
300 m mean of valid 30 m pixels) in the grid's dominant UTM zone, clipped to a state polygon. Layout and
classes follow edge-flood-crop-impact's 27_bihar_flood_duration_grid.py: a grid of small maps, a year label
per panel, one shared discrete colorbar (1/7/14/30/60/120 days; grey = valid, < 1 day), nothing else.
Also prints, per year, the share of state pixels >= 1/7/14/30/60 days and the count and bounding box of
state pixels that are nodata in every tile (the gap check).
usage: duration_state_multiyear.py <record_dir> <grid_gpkg> <state_gpkg> <state_name> <y0-y1> <out_png> [cell_m] [ncols]
"""
import glob
import os
import sys

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import BoundaryNorm, ListedColormap
from rasterio.features import geometry_mask
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject

BOUNDS = [1, 7, 14, 30, 60, 120]
RAMP = ListedColormap(['#dbe9f6', '#9ecae1', '#4292c6', '#08519c', '#08306b'])


def year_mosaic(rec, year, tf, w, h, crs):
    M = np.full((h, w), np.nan, np.float32)
    for p in sorted(glob.glob(os.path.join(rec, str(year), 'tile*', f'duration_*_{year}.tif'))):
        with rasterio.open(p) as s:
            a = s.read(1).astype(np.float32); a = np.where(a == 65535, np.nan, a / float(s.tags().get('day_scale', 2)))
            d = np.full((h, w), np.nan, np.float32)
            reproject(a, d, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=tf, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.nearest, init_dest_nodata=True)
        fill = np.isnan(M) & ~np.isnan(d); M[fill] = d[fill]
    return M


def main():
    rec, grid_gpkg, state_gpkg, state, years, out = sys.argv[1:7]
    cell = float(sys.argv[7]) if len(sys.argv) > 7 else 300.0
    ncols = int(sys.argv[8]) if len(sys.argv) > 8 else 3
    y0, y1 = map(int, years.split('-')); years = list(range(y0, y1 + 1))
    epsg = int(gpd.read_file(grid_gpkg, ignore_geometry=True).epsg.astype(int).mode().iloc[0]); crs = f'EPSG:{epsg}'
    st = gpd.read_file(state_gpkg); poly = st[st.State_Name.str.strip() == state].to_crs(crs)
    xmin, ymin, xmax, ymax = poly.total_bounds; res = 30.0
    xmin, ymax = np.floor(xmin / res) * res, np.ceil(ymax / res) * res
    w, h = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res)); tf = from_origin(xmin, ymax, res, res)
    inside = ~geometry_mask(poly.geometry, (h, w), tf, invert=False)
    k = int(cell / res); H, W = h // k, w // k
    panels = {}
    for y in years:
        M = year_mosaic(rec, y, tf, w, h, crs)
        v = inside & ~np.isnan(M); gap = inside & np.isnan(M)
        line = f'{state} {y}: valid {100 * v.sum() / inside.sum():.3f} %; ' + ', '.join(
            f'>={t}d {100 * float((M[v] >= t).mean()):.2f}%' for t in (1, 7, 14, 30, 60)) + f'; nodata-in-all px {int(gap.sum())}'
        if gap.sum():
            ys, xs = np.nonzero(gap)
            line += f' at x {xmin + xs.min() * res:.0f}-{xmin + xs.max() * res:.0f}, y {ymax - ys.max() * res:.0f}-{ymax - ys.min() * res:.0f} ({crs})'
        print(line, flush=True)
        with np.errstate(all='ignore'):
            panels[y] = np.nanmean(np.where(inside, M, np.nan)[:H * k, :W * k].reshape(H, k, W, k), axis=(1, 3))
    nrows = int(np.ceil(len(years) / ncols))
    pw = 6.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(pw * ncols, pw * H / W * nrows + 0.9))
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
