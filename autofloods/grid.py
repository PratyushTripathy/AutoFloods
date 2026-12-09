# autofloods/grid.py

"""
Grid generation: one preprocessing step that writes the GeoPackage every
later step reads. Three modes:

- mode='s2_mgrs' (default): the exact Sentinel-2 MGRS tile footprints
  that cover a bounding box, taken from the Element 84 Earth Search STAC
  (collection sentinel-2-l2a, assets' proj:transform / proj:shape). Each
  tile is the 100 km MGRS square plus the Sentinel-2 overlap (109.8 km,
  3660 x 3660 px at 30 m), in its own UTM zone, with exact `epsg, left,
  top, right, bottom` bounds. Works for any bounding box on land. This is
  the tiling the edge-flood-crop-impact IGP record was produced on.
- mode='fishnet': a fixed-size fishnet in the bbox's UTM zone(s),
  `tile_size_km` per side (default 100) grown by `overlap_km` on every
  side (default 2), bounds snapped to `res`. Independent of MGRS.
- mode='mgrs_approx': the previous geometric approximation of MGRS
  tiling (100 km squares aligned to UTM eastings/northings, labelled via
  the `mgrs` package). Deprecated; kept for reproducibility. Passing the
  old name mode='mgrs' runs this mode and warns.

Every mode writes the same schema: id_col (default 'ID'; sequential int,
or the MGRS label when id_from_label=True), 'tile_id' (MGRS label or
'fishnet_<zone>_<i>_<j>'), 'zone' (UTM zone number + MGRS band letter),
'epsg', 'left', 'top', 'right', 'bottom', 'res', dry_date_col (default
'dry_month', placeholder "REQUIRED" unless dry_months is given), and
polygon geometry in EPSG:4326. A user-supplied grid without the bounds
columns keeps working: flood_mapper falls back to deriving the tile grid
from the polygon and the `zone` column.
"""

import math
import re
import warnings

import geopandas as gpd
import numpy as np
import shapely.geometry
from shapely.geometry import box
from shapely.ops import unary_union

try:
    import mgrs as _mgrs
except ImportError:  # pragma: no cover
    _mgrs = None

S2_STAC_URL = "https://earth-search.aws.element84.com/v1"
S2_COLLECTION = "sentinel-2-l2a"
GRID_MODES = ('s2_mgrs', 'fishnet', 'mgrs_approx')

# Standard MGRS latitude band letters, south to north, 8 degrees each
# (the X band, 72N-84N, is 12 degrees -- an MGRS-standard
# irregularity). I and O are skipped per the MGRS spec (avoid
# confusion with 1/0).
_LAT_BANDS = 'CDEFGHJKLMNPQRSTUVWX'


def _latitude_band(lat):
    """MGRS latitude band letter for `lat` (degrees, -80 to 84)."""
    if lat < -80 or lat > 84:
        raise ValueError(
            f"Latitude {lat} is outside MGRS's defined range (80S-84N)."
        )
    if lat == 84:
        return 'X'
    band_index = min(int((lat + 80) // 8), len(_LAT_BANDS) - 1)
    return _LAT_BANDS[band_index]


def _utm_zone_number(lon):
    """
    UTM zone number (1-60) for `lon` (degrees). Ignores the Norway/
    Svalbard irregular-zone exceptions (31V, 32V, 31X, 33X, 35X, 37X)
    -- rare for flood-mapping AOIs; not handled in this first cut.
    """
    return int((lon + 180) // 6) + 1


def _resolve_aoi(aoi):
    """Normalize `aoi` (file path, GeoDataFrame, shapely geometry, or a
    (minx, miny, maxx, maxy) bbox in EPSG:4326) into a single shapely
    geometry in EPSG:4326."""
    if isinstance(aoi, (tuple, list)) and len(aoi) == 4 and all(isinstance(v, (int, float)) for v in aoi):
        return box(*aoi)
    if isinstance(aoi, str):
        gdf = gpd.read_file(aoi)
    elif isinstance(aoi, gpd.GeoDataFrame):
        gdf = aoi
    elif isinstance(aoi, shapely.geometry.base.BaseGeometry):
        return aoi
    else:
        raise TypeError(
            "aoi must be a bbox tuple, a file path (str), a GeoDataFrame, or a "
            f"shapely geometry, got {type(aoi)!r}."
        )
    if gdf.crs is not None and gdf.crs.to_epsg() != 4326:
        gdf = gdf.to_crs(epsg=4326)
    return unary_union(gdf.geometry.values)


def _zone_label(epsg, lat):
    """'45R'-style zone label from a UTM EPSG code and a latitude."""
    zone_number = int(str(epsg)[-2:])
    return f"{zone_number}{_latitude_band(lat)}"


# ----------------------------------------------------------------------------
# mode='s2_mgrs'
# ----------------------------------------------------------------------------
def s2_mgrs_tiles(bbox, stac_url=S2_STAC_URL, datetime="2024-01-01/2024-12-31", limit=200, max_items=5000):
    """
    Exact Sentinel-2 MGRS tile footprints covering `bbox`
    ((minx, miny, maxx, maxy), EPSG:4326), from the Element 84 Earth
    Search STAC. One row per distinct tile: tile_id, epsg, left, top,
    right, bottom, res (the asset's native resolution, 10 m), as the
    IGP pipeline's 02_map_uid_to_tiles.py computes them. `datetime` only
    selects items to read footprints from; any year with coverage works.
    Paging continues until every item in the window has been scanned or
    `max_items` is reached.
    """
    import pystac_client
    from .retry import retry_call

    def _fetch_items():
        # Catalog open + paged listing in one retried unit (transient
        # errors only; see autofloods.retry).
        cat = pystac_client.Client.open(stac_url)
        search = cat.search(collections=[S2_COLLECTION], bbox=list(bbox), datetime=datetime, limit=limit)
        out = []
        for it in search.items():
            out.append(it)
            if len(out) > max_items:
                break
        return out

    tiles = {}
    n = 0
    for it in retry_call(_fetch_items, label='Earth Search S2 footprints'):
        n += 1
        if n > max_items:
            break
        code = it.properties.get("grid:code") or ""
        m = re.search(r"(\d{2}[A-Z]{3})$", code) or re.match(r"^S2[A-Z]_(\d{2}[A-Z]{3})_", it.id)
        if not m:
            continue
        tid = m.group(1)
        if tid in tiles:
            continue
        asset = next((it.assets[k] for k in ("red", "green", "blue", "nir")
                      if k in it.assets and "proj:transform" in it.assets[k].extra_fields), None)
        if asset is None:
            continue
        xres, _, left, _, yres, top = asset.extra_fields["proj:transform"][:6]
        h, w = asset.extra_fields["proj:shape"]
        epsg = int(str(it.properties.get("proj:code") or it.properties.get("proj:epsg")).split(":")[-1])
        tiles[tid] = dict(tile_id=tid, epsg=epsg, left=float(left), top=float(top),
                          right=float(left + w * xres), bottom=float(top + h * yres), res=float(xres))
    return list(tiles.values())


def _rows_from_tiles(tiles, aoi_geom):
    """Tile dicts (epsg + bounds) -> rows with EPSG:4326 geometry, zone
    label and MGRS tile_id, keeping only tiles that intersect aoi_geom."""
    rows = []
    for t in tiles:
        geom_utm = box(t['left'], t['bottom'], t['right'], t['top'])
        geom = gpd.GeoSeries([geom_utm], crs=f"EPSG:{t['epsg']}").to_crs(epsg=4326).iloc[0]
        if not geom.intersects(aoi_geom):
            continue
        rows.append(dict(tile_id=t['tile_id'], zone=_zone_label(t['epsg'], geom.centroid.y), epsg=int(t['epsg']),
                         left=float(t['left']), top=float(t['top']), right=float(t['right']), bottom=float(t['bottom']),
                         res=float(t.get('res', 10.0)), geometry=geom))
    return rows


# ----------------------------------------------------------------------------
# mode='fishnet' and mode='mgrs_approx'
# ----------------------------------------------------------------------------
def _tiles_for_zone(zone_number, hemisphere, aoi_geom_4326, tile_size_m, overlap_m=0.0, snap_m=None):
    """
    Fishnet of tile_size_m x tile_size_m squares, aligned to multiples
    of tile_size_m in the UTM CRS for (zone_number, hemisphere),
    covering the part of aoi_geom_4326 that falls inside this UTM
    zone's own longitude strip AND this hemisphere's latitude range.
    Each cell is grown by overlap_m on every side; bounds are snapped
    outward to multiples of snap_m when given.

    Returns (list of (box_in_epsg, i, j), epsg).
    """
    zone_west = -180 + (zone_number - 1) * 6
    zone_east = zone_west + 6
    if hemisphere == 'N':
        lat_min, lat_max = 0, 84
        epsg = f"EPSG:326{zone_number:02d}"
    else:
        lat_min, lat_max = -80, 0
        epsg = f"EPSG:327{zone_number:02d}"

    zone_strip = box(zone_west, lat_min, zone_east, lat_max)
    aoi_in_zone = aoi_geom_4326.intersection(zone_strip)
    if aoi_in_zone.is_empty:
        return [], epsg

    aoi_utm = gpd.GeoSeries([aoi_in_zone], crs='EPSG:4326').to_crs(epsg).iloc[0]
    minx, miny, maxx, maxy = aoi_utm.bounds
    x0 = math.floor(minx / tile_size_m) * tile_size_m
    y0 = math.floor(miny / tile_size_m) * tile_size_m
    x1 = math.ceil(maxx / tile_size_m) * tile_size_m
    y1 = math.ceil(maxy / tile_size_m) * tile_size_m

    def snap(v, up):
        if not snap_m:
            return v
        return (math.ceil(v / snap_m) if up else math.floor(v / snap_m)) * snap_m

    tiles = []
    for i, x in enumerate(np.arange(x0, x1, tile_size_m)):
        for j, y in enumerate(np.arange(y0, y1, tile_size_m)):
            core = box(x, y, x + tile_size_m, y + tile_size_m)
            if not core.intersects(aoi_utm):
                continue
            cell = box(snap(x - overlap_m, False), snap(y - overlap_m, False),
                       snap(x + tile_size_m + overlap_m, True), snap(y + tile_size_m + overlap_m, True))
            tiles.append((cell, i, j))
    return tiles, epsg


def generate_grid(aoi, mode='s2_mgrs', tile_size_km=None, overlap_km=2.0, output_path=None,
                  id_col='ID', dry_date_col='dry_month', dry_months=None, id_from_label=False,
                  res=30, stac_url=S2_STAC_URL):
    """
    Generate a tiling grid for an area of interest, in the schema every
    later step reads (see this module's docstring).

    Parameters
    ----------
    aoi : bbox tuple, str, GeoDataFrame, or shapely geometry
        Area of interest. A 4-tuple is (minx, miny, maxx, maxy) in
        EPSG:4326; a str is read as a file; any input CRS is reprojected
        to EPSG:4326 internally.
    mode : {'s2_mgrs', 'fishnet', 'mgrs_approx'}
        's2_mgrs' (default): exact Sentinel-2 MGRS footprints from the
        Element 84 STAC (network). 'fishnet': fixed-size overlapping
        squares per UTM zone. 'mgrs_approx': the previous local
        approximation of MGRS squares, deprecated. The old name 'mgrs'
        maps to 'mgrs_approx' with a DeprecationWarning.
    tile_size_km : float, optional
        Fishnet tile side (default 100). Ignored by the MGRS modes
        (passing a value with them raises).
    overlap_km : float
        Fishnet only: growth on every side (default 2 km).
    output_path : str, optional
        Also write the grid here (any geopandas-writable format).
    id_col, dry_date_col : str
        Column names flood_mapper reads (defaults 'ID', 'dry_month').
    dry_months : str, optional
        Value stamped into dry_date_col for every tile, e.g. "04,05".
        Left as "REQUIRED" when not given.
    id_from_label : bool
        Use the tile_id label (e.g. "45RVK") as id_col instead of a
        sequential int. flood_mapper accepts string IDs.
    res : float
        Processing pixel size in metres; fishnet bounds snap to it.

    Returns
    -------
    geopandas.GeoDataFrame in EPSG:4326 with columns id_col, tile_id,
    zone, epsg, left, top, right, bottom, res, dry_date_col, geometry.
    """
    if mode == 'mgrs':
        warnings.warn(
            "generate_grid(mode='mgrs') is deprecated: it is a geometric approximation of MGRS tiling, "
            "now called mode='mgrs_approx'. Use mode='s2_mgrs' for the exact Sentinel-2 tile footprints.",
            DeprecationWarning, stacklevel=2)
        mode = 'mgrs_approx'
    if mode == 'utm_fishnet':
        warnings.warn("generate_grid(mode='utm_fishnet') is now mode='fishnet' (with an overlap_km option).",
                      DeprecationWarning, stacklevel=2)
        mode = 'fishnet'
    if mode not in GRID_MODES:
        raise ValueError(f"mode must be one of {GRID_MODES}, got {mode!r}")
    if mode in ('s2_mgrs', 'mgrs_approx') and tile_size_km is not None:
        raise ValueError(f"tile_size_km is not used for mode={mode!r} (MGRS squares are 100 km); omit it.")

    aoi_geom = _resolve_aoi(aoi)
    rows = []

    if mode == 's2_mgrs':
        tiles = s2_mgrs_tiles(aoi_geom.bounds, stac_url=stac_url)
        rows = _rows_from_tiles(tiles, aoi_geom)
    else:
        if mode == 'mgrs_approx':
            if _mgrs is None:
                raise ImportError("mode='mgrs_approx' requires the 'mgrs' package (pip install mgrs).")
            tile_size_m, overlap_m = 100_000, 0.0
            converter = _mgrs.MGRS()
        else:
            tile_size_m = (100 if tile_size_km is None else tile_size_km) * 1000.0
            overlap_m = float(overlap_km) * 1000.0
        minx, miny, maxx, maxy = aoi_geom.bounds
        hemispheres = (['N'] if maxy >= 0 else []) + (['S'] if miny < 0 else [])
        for zone_number in range(_utm_zone_number(minx), _utm_zone_number(maxx) + 1):
            for hemisphere in hemispheres:
                tiles_utm, epsg = _tiles_for_zone(zone_number, hemisphere, aoi_geom, tile_size_m, overlap_m,
                                                  snap_m=(res if mode == 'fishnet' else None))
                if not tiles_utm:
                    continue
                geoms = gpd.GeoSeries([t[0] for t in tiles_utm], crs=epsg).to_crs(epsg=4326)
                for (cell, i, j), geom in zip(tiles_utm, geoms):
                    c = geom.centroid
                    zone = f"{zone_number}{_latitude_band(c.y)}"
                    if mode == 'mgrs_approx':
                        tid = converter.toMGRS(c.y, c.x, MGRSPrecision=0)
                    else:
                        tid = f"fishnet_{zone}_{i}_{j}"
                    l, b, r, t = cell.bounds
                    rows.append(dict(tile_id=tid, zone=zone, epsg=int(epsg.split(':')[1]), left=float(l), top=float(t),
                                     right=float(r), bottom=float(b), res=float(res), geometry=geom))

    if not rows:
        raise ValueError("No tiles generated -- the AOI may be empty, invalid, or outside the catalog's coverage.")

    gdf = gpd.GeoDataFrame(rows, geometry='geometry', crs='EPSG:4326')
    gdf = gdf.sort_values('tile_id').reset_index(drop=True)
    ids = gdf['tile_id'] if id_from_label else np.arange(1, len(gdf) + 1)
    if id_col == 'tile_id':
        gdf['tile_id'] = ids          # the label column doubles as the id column
    else:
        gdf.insert(0, id_col, ids)
    if mode == 'mgrs_approx':
        gdf['mgrs_tile'] = gdf['tile_id']   # previous column name, kept
    gdf[dry_date_col] = dry_months if dry_months is not None else 'REQUIRED'
    if output_path is not None:
        gdf.to_file(output_path)
    return gdf
