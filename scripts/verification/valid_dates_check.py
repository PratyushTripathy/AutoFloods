"""valid_dates_check.py: read-only check of the per-year valid-date counts (band 2) in the state-wide
duration mosaics written by duration_state_mosaic.py. Reports, per year: median and 5th percentile of valid
dates and the share of state pixels with < 5 valid dates; the same for named district zones (dissolved from
the SHRUG village layer by Census-2011 district id, with centroid/area printed so the ids can be checked);
and the flooded share (band 1 >= 1 day) among pixels with < 5 vs >= 5 valid dates. Writes one PNG of band 2
per year (3x3, 300 m mean, shared colorbar, year labels only) and a JSON of the numbers next to it.
usage: valid_dates_check.py <mosaic_dir> <state_gpkg> <state_name> <village_gpkg> <y0-y1> <out_png>
"""
import json
import os
import sys

import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from rasterio.features import geometry_mask, rasterize

NODATA = 65535
# Census-2011 district codes, Assam (state 18). West Karbi Anglong (2016) is inside Karbi Anglong's 2011 polygon.
ZONES = {'barak_valley': {'316': 'Cachar', '317': 'Karimganj', '318': 'Hailakandi'},
         'hill_districts': {'314': 'Karbi Anglong (incl. West Karbi Anglong)', '315': 'Dima Hasao'}}


def main():
    mdir, state_gpkg, state, village_gpkg, years, out = sys.argv[1:7]
    y0, y1 = map(int, years.split('-')); years = list(range(y0, y1 + 1))
    f0 = os.path.join(mdir, f'{state.lower()}_flood_duration_{years[0]}_30m.tif')
    with rasterio.open(f0) as s:
        crs, tf, shape = s.crs, s.transform, (s.height, s.width)
    st = gpd.read_file(state_gpkg); poly = st[st.State_Name.str.strip() == state].to_crs(crs)
    inside = ~geometry_mask(poly.geometry, shape, tf, invert=False)
    # district zones from SHRUG villages
    vil = gpd.read_file(village_gpkg, where="pc11_state_id = '18'")
    vil['d'] = vil.pc11_district_id.astype(str).str.lstrip('0')
    print('assam villages', len(vil), 'district ids', sorted(vil.d.unique(), key=int), flush=True)
    dist = vil.dissolve(by='d').to_crs(crs)
    zone_masks = {}; zone_info = {}
    for z, ids in ZONES.items():
        g = dist.loc[[i for i in ids if i in dist.index]]
        zone_info[z] = {i: dict(name=ids[i], area_km2=round(float(dist.loc[i].geometry.area) / 1e6, 0),
                                centroid_lonlat=[round(c, 3) for c in dist.loc[[i]].to_crs('EPSG:4326').geometry.centroid.iloc[0].coords[0]])
                        for i in ids if i in dist.index}
        zone_masks[z] = inside & rasterize([(geom, 1) for geom in g.geometry], out_shape=shape, transform=tf, fill=0, dtype='uint8').astype(bool)
        print(z, json.dumps(zone_info[z]), 'pixels', int(zone_masks[z].sum()), flush=True)
    res = {'zones': zone_info, 'years': {}}
    panels = {}
    k = 10; H, W = shape[0] // k, shape[1] // k
    for y in years:
        with rasterio.open(os.path.join(mdir, f'{state.lower()}_flood_duration_{y}_30m.tif')) as s:
            fd = s.read(1); nv = s.read(2)
        valid = inside & (nv != NODATA)
        def stats(m):
            v = nv[m].astype(np.float32)
            return dict(n=int(m.sum()), median=float(np.median(v)), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)),
                        share_lt5_pct=round(100 * float((v < 5).mean()), 2), mean=round(float(v.mean()), 2))
        r = {'state': stats(valid)}
        for z, zm in zone_masks.items():
            r[z] = stats(valid & zm)
        lo = valid & (nv < 5); hi = valid & (nv >= 5)
        r['flooded_ge1d_pct'] = {'nv_lt5': round(100 * float((fd[lo] >= 2).mean()), 2) if lo.any() else None, 'n_lt5': int(lo.sum()),
                                 'nv_ge5': round(100 * float((fd[hi] >= 2).mean()), 2), 'n_ge5': int(hi.sum())}
        for z, zm in zone_masks.items():
            zl = valid & zm
            r['flooded_ge1d_pct'][z] = round(100 * float((fd[zl] >= 2).mean()), 2)
        res['years'][y] = r
        print(y, json.dumps(r), flush=True)
        A = np.where(valid, nv, np.nan).astype(np.float32)
        with np.errstate(all='ignore'):
            panels[y] = np.nanmean(A[:H * k, :W * k].reshape(H, k, W, k), axis=(1, 3))
    json.dump(res, open(out.replace('.png', '.json'), 'w'), indent=1)
    vmax = max(float(np.nanpercentile(p, 99)) for p in panels.values())
    fig, axes = plt.subplots(3, 3, figsize=(18, 6 * H / W * 3 + 1.0))
    fig.subplots_adjust(left=0.003, right=0.997, top=0.997, bottom=0.085, wspace=0.01, hspace=0.01)
    for ax, y in zip(np.ravel(axes), years):
        ax.set_axis_off()
        im = ax.imshow(np.ma.masked_invalid(panels[y]), cmap='viridis', vmin=0, vmax=vmax, interpolation='nearest')
        ax.text(0.01, 0.97, str(y), transform=ax.transAxes, va='top', ha='left', fontsize=15, fontweight='bold')
    cax = fig.add_axes([0.3, 0.045, 0.4, 0.016])
    cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.set_label('Valid Sentinel-1 dates in the wet window (300 m mean)', fontsize=11)
    fig.savefig(out, dpi=130); print(out)


if __name__ == '__main__':
    main()
