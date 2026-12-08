"""duration_state_figure.py: one year's flooded-days map for a whole campaign record, mosaicked from the
per-tile duration rasters (band 1 / day_scale) at a coarse cell (default 300 m, mean of valid 30 m pixels)
in the grid's dominant UTM zone, clipped to a state polygon. Legend only, no title.
usage: duration_state_figure.py <record_dir> <year> <grid_gpkg> <state_gpkg> <state_name> <out_png> [cell_m]
Also prints the share of state pixels flooded >= 1/7/14/30/60 days for that year."""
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


def main():
    rec, year, grid_gpkg, state_gpkg, state, out = sys.argv[1:7]
    cell = float(sys.argv[7]) if len(sys.argv) > 7 else 300.0
    epsg = int(gpd.read_file(grid_gpkg, ignore_geometry=True).epsg.astype(int).mode().iloc[0]); crs = f'EPSG:{epsg}'
    st = gpd.read_file(state_gpkg); poly = st[st.State_Name.str.strip() == state].to_crs(crs)
    xmin, ymin, xmax, ymax = poly.total_bounds
    res = 30.0
    xmin, ymax = np.floor(xmin / res) * res, np.ceil(ymax / res) * res
    w, h = int(np.ceil((xmax - xmin) / res)), int(np.ceil((ymax - ymin) / res)); tf = from_origin(xmin, ymax, res, res)
    inside = ~geometry_mask(poly.geometry, (h, w), tf, invert=False)
    M = np.full((h, w), np.nan, np.float32)
    for p in sorted(glob.glob(os.path.join(rec, str(year), 'tile*', f'duration_*_{year}.tif'))):
        with rasterio.open(p) as s:
            a = s.read(1).astype(np.float32); a = np.where(a == 65535, np.nan, a / float(s.tags().get('day_scale', 2)))
            d = np.full((h, w), np.nan, np.float32)
            reproject(a, d, src_transform=s.transform, src_crs=s.crs, src_nodata=np.nan, dst_transform=tf, dst_crs=crs,
                      dst_nodata=np.nan, resampling=Resampling.nearest, init_dest_nodata=True)
        fill = np.isnan(M) & ~np.isnan(d); M[fill] = d[fill]
    v = inside & ~np.isnan(M)
    print(f'{state} {year}: valid {100 * v.sum() / inside.sum():.2f} % of state; ' +
          ', '.join(f'>= {k} d: {100 * float((M[v] >= k).mean()):.2f} %' for k in (1, 7, 14, 30, 60)), flush=True)
    k = int(cell / res); H, W = h // k, w // k
    with np.errstate(all='ignore'):
        C = np.nanmean(np.where(inside, M, np.nan)[:H * k, :W * k].reshape(H, k, W, k), axis=(1, 3))
    ramp = ListedColormap(['#dbe9f6', '#9ecae1', '#4292c6', '#08519c', '#08306b']); norm = BoundaryNorm([1, 7, 14, 30, 60, 120], ramp.N)
    fig, ax = plt.subplots(figsize=(14, 14 * H / W + 1.2), constrained_layout=True)
    ax.imshow(np.where(np.isnan(C), np.nan, 1.0), cmap=ListedColormap(['#f3f3f3']), interpolation='nearest')
    im = ax.imshow(np.ma.masked_invalid(np.where(C >= 1, C, np.nan)), cmap=ramp, norm=norm, interpolation='nearest')
    ax.set_axis_off()
    cb = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=0.04, pad=0.01, ticks=[1, 7, 14, 30, 60, 120])
    cb.set_label(f'Flooded days {year} ({cell:.0f} m mean; grey = valid, < 1 day)')
    fig.savefig(out, dpi=150); print(out)


if __name__ == '__main__':
    main()
