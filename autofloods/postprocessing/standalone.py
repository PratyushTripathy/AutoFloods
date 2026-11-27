# autofloods/postprocessing/standalone.py

"""
Post-processing that runs on WRITTEN per-date class rasters, so the core
pipeline only ever writes those rasters. Each function takes a raster
path (or a list of them), writes its own output next to it or where told,
and returns the output path(s). They can also be composed into a
flood_mapper.run_streaming(per_date_hook=...) callable.

- smooth_class_raster(path, kernel_size=3, out_path=None): majority-vote
  smoothing (postprocessing.smoothen_flood_raster) of a class raster,
  written as a new uint8 COG with the same tags plus `smoothed`.
- polygonize_class_raster(path, flood_classes=(1,), out_path=None):
  polygons of the flood classes, GeoPackage in EPSG:4326.
- render_class_raster(path, out_png=None, to_wgs84=True): quick-look PNG
  (mapfloods.flood_images).
- monthly_summary(stack_path, flood_classes=(1,), out_path=None):
  monthly count of flood dates under a chosen flood definition
  (postprocessing.aggregate_monthly with flood_classes).
- tile_year_summary(date_paths, out_path, flood_classes=(1,)): one
  5-band float32 COG: n_valid_dates, n_flood_dates, share_flooded,
  n_vv_only_dates, n_vh_only_dates (the IGP summary product).
- hook(...): build a per_date_hook that runs any of the above after each
  written date.
"""
import os

import numpy as np
import rasterio
import rioxarray  # noqa: F401
import xarray as xr

from .. import utils
from ..detectors import CLASS_BOTH, CLASS_DESC, CLASS_NODATA


def _read_class(path):
    """(array float32 with NaN nodata, DataArray with CRS, tags)."""
    da = rioxarray.open_rasterio(path, masked=False).squeeze('band', drop=True)
    arr = da.values.astype('float32')
    arr[arr == CLASS_NODATA] = np.nan
    with rasterio.open(path) as s:
        tags = dict(s.tags())
    return arr, da, tags


def _sibling(path, suffix, ext):
    stem, _ = os.path.splitext(path)
    return f'{stem}{suffix}{ext}'


def smooth_class_raster(path, kernel_size=3, out_path=None):
    from . import smoothen_flood_raster
    arr, da, tags = _read_class(path)
    sm = smoothen_flood_raster(arr, kernel_size=kernel_size)
    out = xr.DataArray(np.asarray(sm, dtype='float32'), dims=da.dims, coords=da.coords).rio.write_crs(da.rio.crs)
    out_path = out_path or _sibling(path, f'_smooth{kernel_size}', '.tif')
    tags = dict(tags, smoothed=f'majority kernel {kernel_size}', source=os.path.basename(path))
    utils.export_xarray(out, out_path, bandnames=[CLASS_DESC], dtype='uint8', nodata=CLASS_NODATA, tags=tags)
    return out_path


def polygonize_class_raster(path, flood_classes=(CLASS_BOTH,), out_path=None):
    from rasterio.features import shapes
    from shapely.geometry import shape
    import geopandas as gpd
    arr, da, _ = _read_class(path)
    mask = np.isin(np.nan_to_num(arr, nan=-1), list(flood_classes))
    with rasterio.open(path) as s:
        transform, crs = s.transform, s.crs
    geoms = [shape(g) for g, v in shapes(mask.astype('uint8'), mask=mask, transform=transform) if v == 1]
    gdf = gpd.GeoDataFrame({'geometry': geoms}, crs=crs)
    out_path = out_path or _sibling(path, '', '.gpkg')
    if len(gdf):
        gdf.to_crs('EPSG:4326').to_file(out_path, index=False)
    return out_path if len(gdf) else None


def render_class_raster(path, out_png=None, to_wgs84=True):
    from ..mapfloods import flood_images
    arr, da, _ = _read_class(path)
    out = xr.DataArray(arr, dims=da.dims, coords=da.coords).rio.write_crs(da.rio.crs)
    out_png = out_png or _sibling(path, '', '.png')
    flood_images(flood_xarray=out, outfile_flood=out_png, to_wgs84=to_wgs84)
    return out_png


def monthly_summary(stack_path, flood_classes=(CLASS_BOTH,), out_path=None):
    from . import aggregate_monthly
    return aggregate_monthly(stack_path, outfile=out_path, flood_classes=flood_classes)


def tile_year_summary(date_paths, out_path, flood_classes=(CLASS_BOTH,)):
    """5-band float32 COG over the written per-date rasters of one tile-year."""
    n_valid = n_flood = n_vv = n_vh = None
    template = None
    for p in sorted(date_paths):
        with rasterio.open(p) as s:
            a = s.read(1)
            if template is None:
                template = dict(crs=s.crs, transform=s.transform, width=s.width, height=s.height)
        if n_valid is None:
            n_valid = np.zeros(a.shape, np.uint16); n_flood = np.zeros(a.shape, np.uint16)
            n_vv = np.zeros(a.shape, np.uint16); n_vh = np.zeros(a.shape, np.uint16)
        valid = a != CLASS_NODATA
        n_valid += valid; n_flood += np.isin(a, list(flood_classes)) & valid; n_vv += (a == 2); n_vh += (a == 3)
    share = np.where(n_valid > 0, n_flood / np.maximum(n_valid, 1), np.nan).astype('float32')
    bands = [n_valid.astype('float32'), n_flood.astype('float32'), share, n_vv.astype('float32'), n_vh.astype('float32')]
    names = ['n_valid_dates', 'n_flood_dates', 'share_flooded', 'n_vv_only_dates', 'n_vh_only_dates']
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with rasterio.open(out_path, 'w', driver='COG', dtype='float32', count=5, nodata=np.nan, compress='DEFLATE',
                       predictor=3, overview_resampling='nearest', **template) as dst:
        for i, (nm, b) in enumerate(zip(names, bands), 1):
            dst.write(np.where(n_valid > 0, b, np.nan).astype('float32'), i)
            dst.set_band_description(i, nm)
        dst.update_tags(flood_classes=','.join(map(str, flood_classes)), n_dates=str(len(date_paths)),
                        class_codes='per-date rasters: 0=neither;1=both VV and VH;2=VV only;3=VH only;255=nodata')
    return out_path


def hook(smooth=False, kernel_size=3, polygonize=False, render=False, flood_classes=(CLASS_BOTH,)):
    """Build a flood_mapper.run_streaming(per_date_hook=...) callable that
    runs the chosen steps on each written per-date raster."""
    def _hook(path, date, row):
        if smooth:
            smooth_class_raster(path, kernel_size=kernel_size)
        if polygonize:
            polygonize_class_raster(path, flood_classes=flood_classes)
        if render:
            render_class_raster(path)
    return _hook
