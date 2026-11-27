# autofloods/postprocessing/duration.py

"""
Per-pixel flood duration in days from a tile-year's per-date class
rasters, ported from edge-flood-crop-impact's 25_flood_duration.py
(validated there against an independent implementation on 45RVK 2020,
0 mismatches on 1,695 pixels).

Method, per pixel:
- Each valid date gets the interval from the midpoint with the previous
  valid date of that pixel to the midpoint with the next; the first
  valid date's interval starts at the window start and the last one's
  ends at the window end. Acquisitions sit at noon.
- An episode is a run of consecutive flooded valid dates. Runs separated
  by at most `gap_tol` dry valid dates merge (default 1); a bridged dry
  date's interval counts as flooded time. Nodata (255) is neither flooded
  nor dry: it never breaks an episode and adds no time.
- After merging, episodes with fewer than `min_episode_length` flooded
  valid dates are dropped (default 1 = keep all).

Output: five bands, uint16, nodata 65535 where a pixel has no valid date.
  flood_days (x day_scale), n_episodes, longest_episode_days (x day_scale),
  first_flood_doy (0 = never), n_valid_dates. day_scale=2 stores half days
  exactly (the IGP convention); day_scale=1 stores whole days.
"""
import datetime as dt
import os

import numpy as np
import rasterio

from ..detectors import CLASS_BOTH, CLASS_NODATA

NODATA = 65535
BANDS = ['flood_days', 'n_episodes', 'longest_episode_days', 'first_flood_doy', 'n_valid_dates']


def compute_duration(date_paths, window_start, window_end, flood_classes=(CLASS_BOTH,), gap_tol=1,
                     min_episode_length=1):
    """
    date_paths: {datetime.date: raster path}, one uint8 class raster per
    date. window_start/window_end: datetime.date; the window end is taken
    as 00:00 of the day after window_end (Oct 31 -> Nov 1 00:00).
    Returns a dict of arrays in days (not scaled) plus 'have' (any valid
    date).
    """
    dates = sorted(date_paths)
    if not dates:
        raise ValueError('no dates given')
    with rasterio.open(date_paths[dates[0]]) as s:
        H, W = s.height, s.width
    end_excl = window_end + dt.timedelta(days=1)
    T_END = np.float32((end_excl - window_start).days)
    codes = list(flood_classes)
    have = np.zeros((H, W), bool)
    tl = np.zeros((H, W), np.float32)
    lf = np.zeros((H, W), bool)
    inep = np.zeros((H, W), bool)
    dc = np.zeros((H, W), np.uint8)
    pend = np.zeros((H, W), np.float32)
    epd = np.zeros((H, W), np.float32)
    epn = np.zeros((H, W), np.uint16)
    epf = np.zeros((H, W), np.uint16)
    tot = np.zeros((H, W), np.float32)
    cnt = np.zeros((H, W), np.uint16)
    lng = np.zeros((H, W), np.float32)
    first = np.zeros((H, W), np.uint16)
    nv = np.zeros((H, W), np.uint16)
    for d in dates:
        t = np.float32((d - window_start).days + 0.5)
        doy = d.timetuple().tm_yday
        with rasterio.open(date_paths[d]) as s:
            arr = s.read(1)
        valid = arr != CLASS_NODATA
        F = valid & np.isin(arr, codes)
        Dr = valid & ~F
        hp = valid & have
        half = np.where(hp, (t - tl) * np.float32(0.5), np.float32(0)).astype(np.float32)
        epd += np.where(hp & lf, half, np.float32(0))
        pend += np.where(hp & ~lf, half, np.float32(0))
        left = np.where(hp, half, t)
        merge = F & hp & inep & (dc <= gap_tol)
        epd = np.where(merge, epd + pend + left, epd)
        epn = np.where(merge, epn + 1, epn).astype(np.uint16)
        new = F & ~merge
        fin = new & inep
        keep = fin & (epn >= min_episode_length)
        tot = np.where(keep, tot + epd, tot)
        lng = np.where(keep, np.maximum(lng, epd), lng)
        cnt += keep
        first = np.where(keep & (first == 0), epf, first).astype(np.uint16)
        epd = np.where(new, left, epd)
        epn = np.where(new, 1, epn).astype(np.uint16)
        epf = np.where(new, np.uint16(doy), epf).astype(np.uint16)
        inep |= F
        dc = np.where(F, 0, np.where(Dr, np.minimum(dc, 254) + 1, dc)).astype(np.uint8)
        pend = np.where(F, np.float32(0), np.where(Dr & hp, pend + half, pend)).astype(np.float32)
        tl = np.where(valid, t, tl).astype(np.float32)
        lf = np.where(valid, F, lf)
        have |= valid
        nv += valid
    epd = epd + np.where(have & lf, T_END - tl, np.float32(0))
    keep = inep & (epn >= min_episode_length)
    tot = np.where(keep, tot + epd, tot)
    lng = np.where(keep, np.maximum(lng, epd), lng)
    cnt += keep
    first = np.where(keep & (first == 0), epf, first).astype(np.uint16)
    return dict(flood_days=tot, n_episodes=cnt, longest_episode_days=lng, first_flood_doy=first,
                n_valid_dates=nv, have=have)


def write_duration(result, out_path, template_path, day_scale=2, tags=None):
    """Write compute_duration()'s result as a 5-band uint16 COG on the
    template raster's grid. Values in days are stored x day_scale."""
    with rasterio.open(template_path) as t:
        profile = dict(driver='COG', dtype='uint16', count=5, width=t.width, height=t.height, crs=t.crs,
                       transform=t.transform, nodata=NODATA, compress='DEFLATE', predictor=2,
                       overview_resampling='nearest')

    def u16(x):
        return np.clip(np.floor(x * day_scale + 0.5), 0, NODATA - 1).astype(np.uint16)
    have = result['have']
    bands = [u16(result['flood_days']), result['n_episodes'].astype(np.uint16), u16(result['longest_episode_days']),
             result['first_flood_doy'].astype(np.uint16), result['n_valid_dates'].astype(np.uint16)]
    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with rasterio.open(out_path, 'w', **profile) as dst:
        for i, (name, b) in enumerate(zip(BANDS, bands), 1):
            dst.write(np.where(have, b, NODATA).astype(np.uint16), i)
            dst.set_band_description(i, name)
        dst.update_tags(day_scale=str(day_scale), nodata_rule='65535 where a pixel has no valid date',
                        method='valid-date midpoint intervals; episodes merge across <= gap_tol dry valid dates; '
                               'episodes with < min_episode_length flooded valid dates dropped; nodata neither flooded nor dry',
                        **{k: str(v) for k, v in (tags or {}).items()})
    return out_path


def flood_duration(date_paths, window_start, window_end, out_path, flood_classes=(CLASS_BOTH,), gap_tol=1,
                   min_episode_length=1, day_scale=2):
    """compute_duration + write_duration in one call. Returns out_path."""
    res = compute_duration(date_paths, window_start, window_end, flood_classes, gap_tol, min_episode_length)
    tags = dict(flood_classes=','.join(map(str, flood_classes)), gap_tol=gap_tol, min_episode_length=min_episode_length,
                window=f'{window_start:%Y%m%d}-{window_end:%Y%m%d}', n_dates=len(date_paths))
    template = date_paths[sorted(date_paths)[0]]
    return write_duration(res, out_path, template, day_scale=day_scale, tags=tags)
