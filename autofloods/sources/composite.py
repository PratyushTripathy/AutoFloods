# autofloods/sources/composite.py

"""
Per-date compositing of several co-registered raster files (e.g. OPERA
RTC-S1 bursts) onto one fixed target grid.

Each file is warped straight onto the target grid with rasterio's
WarpedVRT (nearest neighbour, near-exact coordinate transform), reading
only the window it overlaps, and where two or more files cover the same
target pixel their values are AVERAGED in the input's native units
(linear power for RTC backscatter). Nodata (the file's own nodata, NaN,
and non-positive values) never enters an average: a pixel's mean is
taken over the files that actually observed it, and a pixel no file
observed stays NaN.

This replaces building a gdalbuildvrt mosaic of the whole bursts and
reprojecting the mosaic afterwards (first-burst-wins on overlap, two
resamplings, the whole pass resident in memory). The approach is the one
the edge-flood-crop-impact IGP pipeline validated (its
00_floodlib.warp_burst / date_composite); the tolerance of 1e-6 pixels
is deliberate, GDAL's default 0.125-pixel approximation was measured
there to shift up to 4.5% of pixels across a UTM zone boundary.
"""
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds

WARP_TOLERANCE = 1e-6


@dataclass(frozen=True)
class TargetGrid:
    """A fixed output grid: CRS, top-left corner, square pixel size and
    size in pixels. `right`/`bottom`/`transform` follow from those."""
    crs: str
    left: float
    top: float
    res: float
    width: int
    height: int

    @property
    def right(self):
        return self.left + self.width * self.res

    @property
    def bottom(self):
        return self.top - self.height * self.res

    @property
    def transform(self):
        return Affine(self.res, 0.0, self.left, 0.0, -self.res, self.top)

    @property
    def shape(self):
        return (self.height, self.width)

    @classmethod
    def from_bounds(cls, crs, left, bottom, right, top, res):
        """Grid covering [left, right] x [bottom, top] at `res`, with the
        extent rounded outward to a whole number of pixels."""
        width = int(np.ceil((right - left) / res - 1e-9))
        height = int(np.ceil((top - bottom) / res - 1e-9))
        return cls(str(crs), float(left), float(top), float(res), width, height)


def warp_file_to_grid(path, grid, band=1, resampling=Resampling.nearest, src_crs=None):
    """
    Reproject band `band` of the raster at `path` onto `grid`, reading
    only the window the file overlaps. Returns (row0, col0, array) with
    a float32 array (NaN nodata) placed at grid[row0:row0+h, col0:col0+w],
    or None when the file does not overlap the grid at all.
    """
    with rasterio.open(path) as src:
        file_crs = src.crs if src.crs is not None else src_crs
        if file_crs is None:
            raise ValueError(f'{path} has no CRS and no src_crs was given')
        xmin, ymin, xmax, ymax = transform_bounds(file_crs, grid.crs, *src.bounds, densify_pts=21)
        xmin, xmax = max(xmin, grid.left), min(xmax, grid.right)
        ymin, ymax = max(ymin, grid.bottom), min(ymax, grid.top)
        if xmin >= xmax or ymin >= ymax:
            return None
        c0 = max(0, int(np.floor((xmin - grid.left) / grid.res)))
        c1 = min(grid.width, int(np.ceil((xmax - grid.left) / grid.res)))
        r0 = max(0, int(np.floor((grid.top - ymax) / grid.res)))
        r1 = min(grid.height, int(np.ceil((grid.top - ymin) / grid.res)))
        if c1 <= c0 or r1 <= r0:
            return None
        window_transform = Affine(grid.res, 0.0, grid.left + c0 * grid.res,
                                  0.0, -grid.res, grid.top - r0 * grid.res)
        kwargs = {"src_nodata": src.nodata} if src.nodata is not None else {}
        if src.crs is None:
            kwargs['src_crs'] = file_crs
        with WarpedVRT(src, crs=grid.crs, transform=window_transform, width=c1 - c0, height=r1 - r0,
                       resampling=resampling, tolerance=WARP_TOLERANCE, nodata=np.nan,
                       dtype="float32", **kwargs) as vrt:
            arr = vrt.read(band)
    return r0, c0, arr


def composite_files_to_grid(paths, grid, band=1, valid=None):
    """
    Average several co-registered files onto `grid`. `valid(arr)` returns
    the boolean mask of values that may enter the mean; the default
    accepts finite values greater than zero (linear-power backscatter).
    Returns (mean, count): float32 mean with NaN where count == 0, and the
    uint8 number of files that contributed to each pixel.
    """
    if valid is None:
        def valid(a):
            return np.isfinite(a) & (a > 0)
    sums = np.zeros(grid.shape, dtype=np.float64)
    counts = np.zeros(grid.shape, dtype=np.uint8)
    for path in paths:
        placed = warp_file_to_grid(path, grid, band=band)
        if placed is None:
            continue
        r0, c0, arr = placed
        h, w = arr.shape
        ok = valid(arr)
        s_view = sums[r0:r0 + h, c0:c0 + w]
        c_view = counts[r0:r0 + h, c0:c0 + w]
        s_view[ok] += arr[ok]
        c_view[ok] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan).astype(np.float32)
    return mean, counts


def composite_to_dataarray(mean, grid, name=None):
    """Wrap a composite array as a (band, y, x) DataArray with the grid's
    coordinates (pixel centres) and CRS, the shape every downstream
    consumer of read_vv_vh() expects."""
    import rioxarray  # noqa: F401 -- registers the .rio accessor
    import xarray as xr
    y = grid.top - (np.arange(grid.height) + 0.5) * grid.res
    x = grid.left + (np.arange(grid.width) + 0.5) * grid.res
    da = xr.DataArray(mean[np.newaxis, :, :], dims=("band", "y", "x"),
                      coords={"band": [1], "y": y, "x": x}, name=name)
    return da.rio.write_crs(grid.crs).rio.write_transform(grid.transform)
