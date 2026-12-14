"""Turn a folder of CReSIS Snow Radar files (.mat) into a website: a map of the flight lines and an image of every frame.

Steps: read each frame, track the snow surface, flatten and clean the image (consecutive frames together), write the site.

    python build_gallery.py --data my_frames/ --out my_site/
    python build_gallery.py --data my_frames/ --out my_site/ --dem dem.tif --smb smb.csv --outlines glaciers.shp --title "My survey"
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import geopandas
import h5py
import matplotlib
import numpy as np
import rasterio
import scipy.io
from PIL import Image
from rasterio.warp import transform
from rasterio.windows import Window
from scipy.ndimage import map_coordinates, median_filter, uniform_filter, uniform_filter1d
from scipy.spatial import cKDTree

STEPS = ("tracking", "lines", "detrend", "smooth")      # steps that --skip can turn off
FRAME_NAME = re.compile(r"Data_(\d{8}[A-Z]?_\d{2})_(\d{3})\.mat$")      # segment, frame
TEMPLATE = Path(__file__).resolve().parent / "template.html"
SPEED_OF_LIGHT_M_PER_S = 299_792_458.0
EARTH_RADIUS_KM = 6371.0
SHOW_ABOVE_M, SHOW_BELOW_M = 0.5, 8.0   # depth range of the images, around the surface
ELEVATION_ABOVE_M, ELEVATION_BELOW_M, ELEVATION_STEP_M = 3.0, 10.0, 0.05    # unprocessed image: from above the highest to below the lowest surface
IMAGE_SIZE = (900, 340)                 # px
TRACK_POINTS = 60                       # points of each flight line on the map
PROFILE_POINTS = 100                    # elevation and SMB samples along each frame
SMB_COLOURS = ("#b2182b", "#f4a582", "#f7f7f7", "#92c5de", "#2166ac")      # negative to positive
SMB_MAP_WIDTH = 2400                    # px
OUTLINE_TOLERANCE_DEG = 0.004           # glacier outlines are simplified this much
OUTLINE_MIN_KM2 = 0.5                   # smaller glaciers are left out, to keep the page light


@dataclass
class Params:
    dielectric: float = 1.53         # snow/firn, for the depth axis

    # Surface tracking, coarse pass.
    coarse_res_m: float = 0.05
    coarse_band_m: float = 25.0
    coarse_test_m: float = 0.15
    coarse_guard_m: float = 0.05
    coarse_train_m: float = 0.60
    coarse_max_step_m: float = 1.00
    coarse_step_penalty_db_per_m: float = 8.0   # low, to follow steep slopes
    prior_median_cols: int = 31      # along-track median filter on the CReSIS pick
    prior_outlier_m: float = 0.5     # CReSIS picks this far off their median are ignored
    center_smooth_cols: int = 9      # smoothing of the coarse line before the fine pass

    # Surface tracking, fine pass.
    band_m: float = 0.5
    cfar_test_m: float = 0.05        # signal cells just below the candidate row
    cfar_guard_m: float = 0.03       # gap between signal and noise cells
    cfar_train_m: float = 0.30       # noise (air) cells above the candidate row
    max_step_m: float = 0.30
    step_penalty_db_per_m: float = 40.0
    smooth_cols: int = 5             # along-track averaging of the CFAR score, along the band
    min_score_db: float = 2.2        # CFAR detection threshold
    score_median_cols: int = 15

    # Pre-conditioning (the grid of the SRED dataset).
    out_row_spacing_m: float = 0.01
    above_surface_m: float = 2.0
    out_rows: int = 1664
    detrend_order: int = 3
    detrend_start_m: float = 0.30    # trend fitted from here down; the surface return above would bend it and be erased
    filter_rows: int = 5             # moving average, depth (5 cm)
    filter_cols: int = 10            # moving average, along track (stack 10 traces); 25 smears steep layers
    norm_percentiles: tuple[float, float] = (1.0, 99.5)
    detrend_window_cols: int = 500   # along-track window of the detrend profile
    norm_window_cols: int = 500      # along-track window of the normalization limits

    skip: frozenset = frozenset()    # steps from STEPS to turn off


# --- Reading ---

def load_mat(path: Path, names: list[str]) -> dict:
    """Read variables from a classic or v7.3 (HDF5) MATLAB file."""
    with path.open("rb") as fh:
        is_v73 = b"MATLAB 7.3" in fh.read(128)
    if not is_v73:
        raw = scipy.io.loadmat(str(path), squeeze_me=False)
        return {n: raw[n] for n in names if n in raw}
    out = {}
    with h5py.File(path, "r") as hf:
        for n in names:
            if n in hf:
                v = hf[n][()]
                # v7.3 stores 2D arrays transposed relative to loadmat.
                out[n] = v.T if isinstance(v, np.ndarray) and v.ndim == 2 else v
    return out


def to_power(data: np.ndarray) -> np.ndarray:
    """Nonnegative power; NaN (outside the recorded window in some seasons) becomes 0."""
    if np.iscomplexobj(data):
        power = np.abs(data) ** 2
    else:
        # A few real-valued files have small negative values (processing
        # artifacts): clip to 0, i.e. no signal.
        power = np.clip(np.asarray(data, dtype=float), 0, None)
    return np.nan_to_num(power, nan=0.0)


def row_time_axis(n_rows: int, mat: dict) -> np.ndarray:
    """Fast time (s) of each Data row. Truncated files keep 1-based indices into Time in Truncate_Bins."""
    time_full = np.asarray(mat["Time"]).squeeze()
    if "Truncate_Bins" not in mat:
        if len(time_full) != n_rows:
            raise ValueError(f"Time length {len(time_full)} != {n_rows} rows")
        return time_full
    idx = np.round(np.asarray(mat["Truncate_Bins"]).squeeze()).astype(int) - 1
    if idx.shape[0] != n_rows:
        raise ValueError(f"Truncate_Bins length {idx.shape[0]} != {n_rows} rows")
    return time_full[idx]


def prior_surface_rows(mat: dict, row_time: np.ndarray) -> np.ndarray:
    """CReSIS Surface (two-way time) as nearest row index; -1 where missing."""
    surface = np.atleast_1d(np.asarray(mat["Surface"]).squeeze()).astype(float)
    rows = np.searchsorted(row_time, surface).clip(1, len(row_time) - 1)
    rows -= (surface - row_time[rows - 1]) < (row_time[rows] - surface)
    rows[~np.isfinite(surface)] = -1
    return rows


# --- Surface tracking ---

@dataclass
class Surface:
    rows: np.ndarray        # tracked surface row per column (-1 = no surface)
    prior_rows: np.ndarray  # CReSIS pick per column (-1 = missing)
    score_db: np.ndarray    # CFAR statistic on the tracked path
    row_spacing_m: float


def robust_prior(prior: np.ndarray, p: Params, rows_per_m: float) -> np.ndarray:
    """Smooth the CReSIS pick into a band center, ignoring missing and outlier picks."""
    cols = np.arange(len(prior))
    valid = prior >= 0
    if not valid.any():
        raise ValueError("no finite Surface value in file")
    filled = np.interp(cols, cols[valid], prior[valid])
    med = median_filter(filled, p.prior_median_cols, mode="nearest")
    good = valid & (np.abs(prior - med) <= p.prior_outlier_m * rows_per_m)
    if good.sum() >= 2:
        filled = np.interp(cols, cols[good], prior[good])
        med = median_filter(filled, p.prior_median_cols, mode="nearest")
    return np.round(med).astype(int)


def cfar_scores(power: np.ndarray, center: np.ndarray, band: int,
                test: int, guard: int, train: int) -> np.ndarray:
    """Leading-edge CFAR statistic (dB) for rows center-band .. center+band.

    For candidate row r: mean power of [r, r+test) over mean power of the air
    in [r-guard-train, r-guard). It peaks at the air/snow transition and does
    not depend on the absolute return strength.
    """
    n_rows, n_cols = power.shape
    offsets = np.arange(-band, band + 1)
    rows = center[None, :] + offsets[:, None]
    # Zero-power rows are outside the recorded window, not air: averages count
    # only recorded rows, so the start of the window is not taken for the surface.
    recorded = power > 0
    csum = np.vstack([np.zeros((1, n_cols)), np.cumsum(power, axis=0)])
    ccount = np.vstack([np.zeros((1, n_cols)), np.cumsum(recorded, axis=0)])
    c = np.arange(n_cols)[None, :]

    def window_mean(lo, hi):
        lo = lo.clip(0, n_rows); hi = hi.clip(0, n_rows)
        n = ccount[hi, c] - ccount[lo, c]
        return (csum[hi, c] - csum[lo, c]) / np.maximum(n, 1), n

    sig, n_sig = window_mean(rows, rows + test)
    noise, n_noise = window_mean(rows - guard - train, rows - guard)
    # Surface at the very top of the recorded window: no air to measure, so
    # use the file's typical air level.
    above_prior = noise[band][n_noise[band] >= 3]
    air_level = np.median(above_prior) if above_prior.size else np.median(power[recorded])
    noise = np.where(n_noise >= 3, noise, air_level)
    floor = np.percentile(power[recorded], 1) if recorded.any() else 1e-30
    score = 10 * np.log10(np.maximum(sig, floor) / np.maximum(noise, floor))
    score[n_sig < max(1, test // 2)] = -np.inf
    return score


def viterbi(score: np.ndarray, max_step: int, step_penalty: float) -> np.ndarray:
    """Best continuous path through score (n_offsets, n_cols): one offset index per column."""
    n_off, n_cols = score.shape
    acc = np.where(np.isfinite(score[:, 0]), score[:, 0], -1e9)
    back = np.zeros((n_off, n_cols), dtype=np.int16)
    for c in range(1, n_cols):
        best = np.full(n_off, -np.inf)
        arg = np.zeros(n_off, dtype=np.int16)
        for d in range(-max_step, max_step + 1):
            shifted = np.full(n_off, -np.inf)  # came from offset o - d
            if d >= 0:
                shifted[d:] = acc[: n_off - d]
            else:
                shifted[:d] = acc[-d:]
            shifted -= step_penalty * abs(d)
            better = shifted > best
            best[better] = shifted[better]
            arg[better] = d
        acc = best + np.where(np.isfinite(score[:, c]), score[:, c], -1e9)
        back[:, c] = arg
    path = np.zeros(n_cols, dtype=int)
    path[-1] = int(np.argmax(acc))
    for c in range(n_cols - 1, 0, -1):
        path[c - 1] = path[c] - back[path[c], c]
    return path


def track_surface(power: np.ndarray, row_time: np.ndarray, prior: np.ndarray,
                  p: Params) -> Surface:
    dt = float(np.median(np.diff(row_time)))
    row_spacing_m = dt * SPEED_OF_LIGHT_M_PER_S / (2 * np.sqrt(p.dielectric))
    rows_per_m = 1.0 / row_spacing_m

    def along_band(score):
        # Score rows are offsets from a center that follows the surface slope,
        # so averaging along columns here does not smear a sloped edge.
        return uniform_filter1d(np.where(np.isfinite(score), score, -10.0), p.smooth_cols,
                                axis=1, mode="nearest")

    # Coarse pass on blocks of ~coarse_res_m rows, centered on the CReSIS pick.
    k = max(1, int(round(p.coarse_res_m * rows_per_m)))
    n_blocks = power.shape[0] // k
    coarse = power[: n_blocks * k].reshape(n_blocks, k, -1).mean(axis=1)
    coarse_per_m = rows_per_m / k

    def m2c(m):
        return max(1, int(round(m * coarse_per_m)))

    c_center = robust_prior(prior, p, rows_per_m) // k
    c_band = m2c(p.coarse_band_m)
    c_score = along_band(cfar_scores(coarse, c_center, c_band, m2c(p.coarse_test_m),
                                     m2c(p.coarse_guard_m), m2c(p.coarse_train_m)))
    c_path = viterbi(c_score, m2c(p.coarse_max_step_m), p.coarse_step_penalty_db_per_m / coarse_per_m)
    center = (c_center + c_path - c_band) * k + k // 2
    center = np.round(uniform_filter1d(center.astype(float), p.center_smooth_cols,
                                       mode="nearest")).astype(int)

    # Fine pass at full resolution around the coarse line.
    def m2r(m):
        return max(1, int(round(m * rows_per_m)))

    band = m2r(p.band_m)
    score = along_band(cfar_scores(power, center, band, m2r(p.cfar_test_m),
                                   m2r(p.cfar_guard_m), m2r(p.cfar_train_m)))
    path = viterbi(score, m2r(p.max_step_m), p.step_penalty_db_per_m / rows_per_m)

    rows = center + path - band
    path_score = score[path, np.arange(power.shape[1])]
    # No surface where the statistic stays below the threshold along track.
    finite = np.where(np.isfinite(path_score), path_score, -np.inf)
    detected = median_filter(finite, p.score_median_cols, mode="nearest") >= p.min_score_db
    rows = np.where(detected & (rows >= 0) & (rows < power.shape[0]), rows, -1)
    return Surface(rows, prior, path_score, row_spacing_m)


# --- Flattening and pre-conditioning ---

def flatten_resample(db: np.ndarray, surface_rows: np.ndarray, row_spacing_m: float,
                     p: Params) -> np.ndarray:
    """Shift columns so the surface is level, then resample onto the output depth grid."""
    above = int(round(p.above_surface_m / row_spacing_m)) + 2
    below = int(round(p.out_rows * p.out_row_spacing_m / row_spacing_m)) + 2
    n_rows, n_cols = db.shape
    flat = np.full((above + below, n_cols), np.nan)
    for c, s in enumerate(surface_rows):
        if s < 0:
            continue
        lo, hi = s - above, s + below
        src_lo, src_hi = max(lo, 0), min(hi, n_rows)
        if src_hi > src_lo:
            flat[src_lo - lo: src_hi - lo, c] = db[src_lo:src_hi, c]

    out_depth = np.arange(p.out_rows) * p.out_row_spacing_m - p.above_surface_m
    src_pos = above + out_depth / row_spacing_m
    i0 = np.floor(src_pos).astype(int)
    w = (src_pos - i0)[:, None]
    ok = (i0 >= 0) & (i0 + 1 < flat.shape[0])
    out = np.full((p.out_rows, n_cols), np.nan)
    out[ok] = flat[i0[ok]] * (1 - w[ok]) + flat[i0[ok] + 1] * w[ok]
    return out


def along_track_mean(a: np.ndarray, window: int) -> np.ndarray:
    """Moving mean over columns (axis -1), ignoring NaN; NaN where the window has no data."""
    valid = np.isfinite(a)
    num = uniform_filter1d(np.where(valid, a, 0.0), window, axis=-1, mode="nearest")
    den = uniform_filter1d(valid.astype(float), window, axis=-1, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)


def precondition(img: np.ndarray, p: Params) -> np.ndarray:
    """Detrend, 2D moving average in linear power, normalize to [0, 1] (img: one frame or a whole line)."""
    surface_row = int(round(p.above_surface_m / p.out_row_spacing_m))

    # Detrend: polynomial in depth fitted from detrend_start_m down, to the mean
    # profile of the neighbouring columns (steadier where the signal is weak).
    # Above detrend_start_m (top of the snow, surface, air) subtract the trend's value there.
    depth = (np.arange(img.shape[0]) - surface_row) * p.out_row_spacing_m
    below = depth >= p.detrend_start_m
    x = depth[below] / depth[below].max()
    db = img.copy()
    detrend_cols = [] if "detrend" in p.skip else range(img.shape[1])
    profile = along_track_mean(img[below], p.detrend_window_cols)
    for c in detrend_cols:
        col, ref = img[below, c], profile[:, c]
        ok = np.isfinite(ref)
        if ok.sum() <= p.detrend_order + 5 or not np.isfinite(col).any():
            db[:, c] = np.nan
            continue
        trend = np.polyval(np.polyfit(x[ok], ref[ok], p.detrend_order), x)
        trend += np.nanmedian(col - trend)   # the column's own level, so single traces do not stand out as stripes
        db[below, c] = col - trend
        db[~below, c] = img[~below, c] - trend[0]

    # Moving average in linear power, ignoring NaN (normalized convolution).
    if "smooth" not in p.skip:
        lin = np.power(10.0, db / 10.0)
        valid = np.isfinite(lin)
        size = (p.filter_rows, p.filter_cols)
        num = uniform_filter(np.where(valid, lin, 0.0), size, mode="nearest")
        den = uniform_filter(valid.astype(float), size, mode="nearest")
        with np.errstate(invalid="ignore", divide="ignore"):
            db = 10 * np.log10(num / den)
        db[~valid] = np.nan

    # Normalize with limits from the snow only (after detrending the air is far
    # below the snow and would squeeze it into a few gray levels), per column
    # and averaged along track, so the contrast follows slow changes in signal.
    snow = db[surface_row:]
    if not np.isfinite(snow).any():
        return np.zeros_like(db, dtype=np.float32)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns without data
        lo, hi = along_track_mean(np.nanpercentile(snow, p.norm_percentiles, axis=0), p.norm_window_cols)
        out = np.clip((db - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
    return np.nan_to_num(out, nan=0.0).astype(np.float32)


# --- Frames and images ---

@dataclass
class Frame:
    path: Path
    segment: str
    number: int

    @property
    def id(self) -> str:
        return f"{self.segment}_{self.number:03d}"


def find_frames(data_dir: Path) -> list[Frame]:
    """All Snow Radar frames under data_dir, sorted along the flights. A frame found twice is used once."""
    frames = {}
    for path in sorted(data_dir.rglob("*.mat")):
        m = FRAME_NAME.search(path.name)
        if not m:
            continue
        frame = Frame(path, m[1], int(m[2]))
        if frame.id in frames:
            print(f"{path}: skipped, same frame as {frames[frame.id].path}")
        else:
            frames[frame.id] = frame
    return sorted(frames.values(), key=lambda f: (f.segment, f.number))


def flight_lines(frames: list[Frame]) -> list[list[Frame]]:
    """Group consecutive frames of one segment."""
    lines = []
    for f in frames:
        if lines and (lines[-1][-1].segment, lines[-1][-1].number + 1) == (f.segment, f.number):
            lines[-1].append(f)
        else:
            lines.append([f])
    return lines


def on_elevation(db: np.ndarray, row_time: np.ndarray, surface_rows: np.ndarray, aircraft: np.ndarray,
                 p: Params) -> tuple[np.ndarray, list[float]]:
    """The unprocessed dB image on a true elevation axis, and the elevations of its top and bottom."""
    two_way = SPEED_OF_LIGHT_M_PER_S / 2
    surface_time = row_time[surface_rows]
    surface_m = aircraft - surface_time * two_way
    top, bottom = np.nanmax(surface_m) + ELEVATION_ABOVE_M, np.nanmin(surface_m) - ELEVATION_BELOW_M
    grid = np.arange(top, bottom, -ELEVATION_STEP_M)
    img = np.full((len(grid), db.shape[1]), np.nan, dtype=np.float32)
    for c in np.flatnonzero(np.isfinite(surface_m)):
        below = surface_m[c] - grid       # depth under the surface; the wave is slower in snow than in air
        t = surface_time[c] + np.where(below > 0, below * np.sqrt(p.dielectric), below) / two_way
        img[:, c] = np.interp(t, row_time, db[:, c], left=np.nan, right=np.nan)
    return img, [round(float(top), 1), round(float(bottom), 1)]


def read_frame(frame: Frame, p: Params) -> tuple[np.ndarray, dict, dict]:
    """One frame: (dB image flattened on our surface, the two raw dB images, position of every trace)."""
    mat = load_mat(frame.path, ["Data", "Time", "Truncate_Bins", "Surface", "Latitude", "Longitude", "Elevation"])
    power = to_power(np.asarray(mat["Data"]))
    row_time = row_time_axis(power.shape[0], mat)
    prior = prior_surface_rows(mat, row_time)
    if "tracking" in p.skip:
        spacing = float(np.median(np.diff(row_time))) * SPEED_OF_LIGHT_M_PER_S / (2 * np.sqrt(p.dielectric))
        surf = Surface(prior, prior, np.full(len(prior), np.nan), spacing)
    else:
        surf = track_surface(power, row_time, prior, p)

    db = 10 * np.log10(power + 1e-30)
    db[power <= 0] = np.nan  # outside the recorded window
    flat = flatten_resample(db, surf.rows, surf.row_spacing_m, p).astype(np.float32)
    raw = flatten_resample(db, surf.prior_rows, surf.row_spacing_m, p).astype(np.float32)

    lat, lon, aircraft = (np.asarray(mat[k], dtype=float).ravel() for k in ("Latitude", "Longitude", "Elevation"))
    surface_m = np.where(surf.rows >= 0, aircraft - row_time[surf.rows.clip(0)] * SPEED_OF_LIGHT_M_PER_S / 2, np.nan)
    cols = np.arange(len(surf.rows))     # where we found no surface, continue the line from the traces around
    found = surf.rows >= 0 if (surf.rows >= 0).any() else surf.prior_rows >= 0
    line = np.interp(cols, cols[found], np.where(surf.rows >= 0, surf.rows, surf.prior_rows)[found]).round().astype(int)
    elevation, limits = on_elevation(db, row_time, line, aircraft, p)
    return flat, {"raw": raw, "elevation": elevation}, {"lat": lat, "lon": (lon + 180) % 360 - 180, "surface_m": surface_m, "limits": limits}


def shown_depths(img: np.ndarray, p: Params) -> np.ndarray:
    top = int(round((p.above_surface_m - SHOW_ABOVE_M) / p.out_row_spacing_m))
    rows = int(round((SHOW_ABOVE_M + SHOW_BELOW_M) / p.out_row_spacing_m))
    return img[top:top + rows]


def save_image(img: np.ndarray, path: Path, limits: tuple[float, float] | None = None) -> None:
    """Save in viridis, scaled to limits (default: the range of the image); no data is the darkest colour."""
    seen = img[np.isfinite(img)]
    lo, hi = limits or (np.percentile(seen, [1, 99.5]) if seen.size else (0, 1))
    scaled = np.clip((np.nan_to_num(img, nan=lo) - lo) / max(hi - lo, 1e-6), 0, 1)
    rgb = (matplotlib.colormaps["viridis"](scaled)[..., :3] * 255).astype(np.uint8)
    Image.fromarray(rgb).resize(IMAGE_SIZE, Image.BILINEAR).save(path, quality=80, optimize=True)


def rounded(values: np.ndarray, digits: int) -> list[float | None]:
    return [round(v, digits) if math.isfinite(v) else None for v in values.tolist()]


def describe(frame: Frame, pos: dict) -> dict:
    """What the page needs to know about one frame: line on the map, flight direction, elevation profile."""
    ok = np.flatnonzero(np.isfinite(pos["lat"]) & np.isfinite(pos["lon"]))
    if len(ok) < 2:
        raise ValueError("no coordinates")
    pick = lambda n: ok[np.linspace(0, len(ok) - 1, n).round().astype(int)]  # noqa: E731
    track = np.c_[pos["lat"], pos["lon"]][pick(TRACK_POINTS)]
    mid = TRACK_POINTS // 2
    (lat0, lon0), (lat1, lon1) = track[mid - 2], track[mid + 2]
    bearing = math.degrees(math.atan2((lon1 - lon0) * math.cos(math.radians(lat0)), lat1 - lat0)) % 360
    at = pick(PROFILE_POINTS)
    return {"id": frame.id, "segment": frame.segment, "frame": frame.number, "year": frame.segment[:4],
            "track": track.round(5).tolist(), "bearing": round(bearing), "limits": pos["limits"],
            "elevation": rounded(pos["surface_m"][at], 1),
            "points": np.c_[pos["lat"], pos["lon"]][at].tolist()}


def process_line(line: list[Frame], images: Path, p: Params) -> list[dict]:
    """Process consecutive frames together, so their images join without a jump. A frame that fails breaks the line."""
    done, run = [], []

    def finish():
        if not run:
            return
        clean = precondition(np.concatenate([flat for _, flat, _, _ in run], axis=1), p)
        start = 0
        for frame, flat, raw, info in run:
            save_image(shown_depths(clean[:, start:start + flat.shape[1]], p), images / f"{frame.id}.jpg", (0, 1))
            start += flat.shape[1]
            save_image(shown_depths(raw["raw"], p), images / f"{frame.id}_raw.jpg")
            save_image(raw["elevation"], images / f"{frame.id}_elevation.jpg")
            done.append(info)
        run.clear()

    for frame in line:
        try:
            flat, raw, pos = read_frame(frame, p)
            run.append((frame, flat, raw, describe(frame, pos)))
        except Exception as exc:  # noqa: BLE001 - report the frame and go on
            print(f"{frame.path}: failed, {type(exc).__name__}: {exc}", file=sys.stderr)
            finish()
    finish()
    return done


# --- Elevation model ---

def add_dem(frames: list[dict], tif: Path) -> None:
    """Replace the radar surface heights by those of an elevation model, which has no gaps where the radar lost the surface."""
    with rasterio.open(tif) as dem:
        for f in frames:
            lat, lon = np.array(f["points"]).T
            x, y = transform("EPSG:4326", dem.crs, lon, lat)
            col, row = ~dem.transform * (np.array(x), np.array(y))
            left, top = max(0, int(col.min()) - 1), max(0, int(row.min()) - 1)
            right, bottom = min(dem.width, int(col.max()) + 2), min(dem.height, int(row.max()) + 2)
            if left >= right or top >= bottom:      # outside the model
                f["elevation"] = [None] * len(lat)
                continue
            z = dem.read(1, window=Window(left, top, right - left, bottom - top), masked=True).astype(float).filled(np.nan)
            at = [row - top - 0.5, col - left - 0.5]      # pixel centres
            f["elevation"] = rounded(map_coordinates(z, at, order=1, cval=np.nan), 1)


# --- Surface mass balance ---

def xyz(lat_lon: np.ndarray) -> np.ndarray:
    """Positions on the Earth in km, so that distances are right near the poles."""
    lat, lon = np.radians(lat_lon).T
    return EARTH_RADIUS_KM * np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]


def add_smb(frames: list[dict], csv: Path, out: Path) -> dict:
    """SMB along every frame, from the nearest cell of a lat,lon,smb grid, and a map image of the whole grid (smb.png)."""
    grid = np.atleast_2d(np.loadtxt(csv, delimiter=",", skiprows=1))
    cells = xyz(grid[:, :2])
    tree = cKDTree(cells)
    cell_km = np.median(tree.query(cells, k=2)[0][:, 1])

    def at(lat_lon):
        dist, i = tree.query(xyz(lat_lon))
        return np.where(dist <= 1.2 * cell_km, grid[i, 2], np.nan)

    for f in frames:
        f["smb"] = rounded(at(np.array(f["points"])), 0)
    along = np.abs([v for f in frames for v in f["smb"] if v is not None])
    limit = int(np.ceil(max(along.max(initial=1), 1) / 100) * 100)      # colour scale, symmetric around 0

    # Image rows are evenly spaced in Web Mercator, the projection of the map.
    (south, west), (north, east) = grid[:, :2].min(axis=0), grid[:, :2].max(axis=0)
    y_south, y_north = (math.asinh(math.tan(math.radians(v))) for v in (south, north))
    height = max(1, round(SMB_MAP_WIDTH * (y_north - y_south) / math.radians(east - west)))
    lat = np.degrees(np.arctan(np.sinh(np.linspace(y_north, y_south, height))))
    lon = np.linspace(west, east, SMB_MAP_WIDTH)
    smb = np.array([at(np.c_[np.full(len(lon), v), lon]) for v in lat])
    colours = matplotlib.colors.LinearSegmentedColormap.from_list("smb", SMB_COLOURS)
    rgba = colours(np.nan_to_num(smb / (2 * limit) + 0.5), bytes=True)
    rgba[~np.isfinite(smb), 3] = 0
    Image.fromarray(rgba).save(out / "smb.png", optimize=True)
    return {"limit": limit, "bounds": [[south, west], [north, east]], "colours": SMB_COLOURS}


# --- Glacier outlines ---

def write_outlines(files: list[Path], out: Path) -> None:
    """Glacier outlines for the map (outlines.js), neighbouring glaciers merged, small ones left out, simplified."""
    glaciers = [geopandas.read_file(f).to_crs(4326).geometry.make_valid() for f in files]
    ice = geopandas.GeoSeries([g.union_all() for g in glaciers], crs=4326).explode()
    ice = ice[ice.to_crs(6933).area >= OUTLINE_MIN_KM2 * 1e6].simplify(OUTLINE_TOLERANCE_DEG).explode()      # 6933: equal area
    ring = lambda r: np.array(r.coords)[:, 1::-1].round(4).tolist()  # noqa: E731
    shapes = [[ring(g.exterior), *map(ring, g.interiors)] for g in ice if g.geom_type == "Polygon"]
    (out / "outlines.js").write_text("const OUTLINES=" + json.dumps(shapes, separators=(",", ":")) + ";\n")


# --- The run ---

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="folder with CReSIS Snow Radar .mat files (searched with its subfolders)")
    ap.add_argument("--out", type=Path, required=True, help="folder for the website")
    ap.add_argument("--title", default="Snow Radar Gallery")
    ap.add_argument("--dem", type=Path, help="optional elevation model (GeoTIFF) for the height profile; without it the heights come from the radar")
    ap.add_argument("--dem-name", default="elevation model", help="where the elevation model comes from, shown above the profile")
    ap.add_argument("--smb", type=Path, help="optional surface mass balance grid: a CSV with the columns lat,lon,smb (mm w.e. per year)")
    ap.add_argument("--smb-name", default="", help="where the SMB comes from, shown in the legend")
    ap.add_argument("--outlines", type=Path, nargs="+", default=[], help="optional glacier outlines for the map: shapefiles (such as RGI) or GeoJSON")
    ap.add_argument("--outlines-name", default="", help="where the outlines come from, shown in the legend")
    ap.add_argument("--workers", type=int, default=1, help="flight lines processed at the same time")
    ap.add_argument("--skip", nargs="+", default=[], choices=STEPS, metavar="STEP", help=f"steps to turn off: {', '.join(STEPS)}")
    args = ap.parse_args()
    for f in [args.dem, args.smb, *args.outlines]:
        if f and not f.exists():
            ap.error(f"{f} does not exist")

    frames = find_frames(args.data)
    if not frames:
        sys.exit(f"No Snow Radar frames (Data_YYYYMMDD_SS_FFF.mat) in {args.data}")
    lines = [[f] for f in frames] if "lines" in args.skip else flight_lines(frames)
    print(f"{len(frames)} frames in {len(lines)} flight lines")
    images = args.out / "images"
    images.mkdir(parents=True, exist_ok=True)

    p, done = Params(skip=frozenset(args.skip)), []
    with ProcessPoolExecutor(args.workers) as pool:
        for k, infos in enumerate(pool.map(process_line, lines, [images] * len(lines), [p] * len(lines)), 1):
            done += infos
            print(f"line {k}/{len(lines)} done, {len(done)} frames", flush=True)
    if not done:
        sys.exit("No frame could be processed")

    if args.dem:
        add_dem(done, args.dem)
    smb = {"name": args.smb_name, **add_smb(done, args.smb, args.out)} if args.smb else None
    if args.outlines:
        write_outlines(args.outlines, args.out)
    for f in done:
        del f["points"]
    # A script file, not JSON: browsers do not let a page opened from disk fetch JSON.
    gallery = {"title": args.title, "skipped": args.skip, "dem": args.dem_name if args.dem else None, "smb": smb,
               "outlines": {"name": args.outlines_name} if args.outlines else None, "frames": done}
    (args.out / "data.js").write_text("const GALLERY=" + json.dumps(gallery, separators=(",", ":")) + ";\n")
    shutil.copy(TEMPLATE, args.out / "index.html")
    print(f"{len(done)} of {len(frames)} frames -> open {args.out / 'index.html'}")


if __name__ == "__main__":
    main()
