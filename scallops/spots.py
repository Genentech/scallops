"""Spots Analysis Module.

This module provides functionalities for detecting and analyzing spots in imaging data.
It includes tools for identifying spots, calculating their properties, and performing related analyses.

Authors:
    - The SCALLOPS development team
"""

import itertools
import logging
import os
import random
import warnings
from collections.abc import Callable
from numbers import Number
from typing import Any, Literal

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import skimage
import xarray as xr
from array_api_compat import get_namespace
from dask import delayed
from dask_image import ndfilters as dask_ndi
from dask_image.ndfilters._gaussian import _get_border, _get_sigmas
from numpy.typing import NDArray
from scipy import ndimage as ndi
from scipy.spatial import KDTree

from scallops.envir import SCALLOPS_IMAGE_SCALE
from scallops.features.spots import _download_ufish_model, _load_ufish_model
from scallops.reads import decode_max, filter_low_complexity_reads

logger = logging.getLogger("scallops")


def max_filter(data: xr.DataArray, width: int = 3) -> xr.DataArray:
    """Apply a maximum filter in a window of `width`. Conventionally operates on Laplacian-of-
    Gaussian filtered data, dilating channels to compensate for single-pixel alignment error.

    :param data: Image data, expected dimensions of (t,c,z,y,x)
    :param width: Neighborhood size for max filtering
    :return: Maxed `data` with preserved dimensions.
    """
    logger.debug(f"Performing maximum filter in a window of {width}")
    f = (
        dask_ndi.maximum_filter
        if isinstance(data.data, da.Array)
        else ndi.maximum_filter
    )

    maxed = f(
        data.data, size=np.concatenate((np.repeat(1, data.ndim - 2), (width, width)))
    )
    return data.copy(data=maxed)


def std(
    data: xr.DataArray, channel_agg_method: Literal["mean", "median", "sum"] = "mean"
) -> xr.DataArray:
    """Standard deviation over cycles, followed by mean across channels to estimate read locations.
    If only 1 cycle is present, takes standard deviation across channels.

    :param channel_agg_method: Method used to aggregate standard deviation across cycles
    :param data: LoG-ed image data, expected dimensions of (t, c, z, y, x) or (sigma, t, c, z, y,
        x).
    :return: Standard deviation score for each pixel. Reduces only `t` (and `c`, via
        `channel_agg_method`, if present); any `z` or `sigma` dimension is first squeezed if it
        has size 1, but otherwise remains in the output, so the result is `(y, x)` only when every
        other dimension has size 1. NaNs are not skipped: a NaN input gives a NaN output.
    """
    assert channel_agg_method in ["mean", "median", "sum"]
    data = data.squeeze()
    # LoG output has no NaNs; skipping the NaN handling makes the reductions about
    # twice as fast
    if "t" in data.dims:
        x = data.std(dim="t", skipna=False)
        if "c" in data.dims:
            if channel_agg_method == "mean":
                return x.mean(dim="c", skipna=False)
            elif channel_agg_method == "median":
                return x.median(dim="c", skipna=False)
            else:
                return x.sum(dim="c", skipna=False)
        return x
    elif "c" in data.dims:
        return data.std(dim="c", skipna=False)
    else:
        raise ValueError("Unexpected input data.")


def peak_thresholds_from_bases(
    bases_array: xr.DataArray,
    n_reads: int | None = 500_000,
    seed: int = 239753,
    Q_cutoff: float = 60,
    min_unique_bases: int | None = 2,
) -> pd.DataFrame:
    """Calculate recall, precision, f1, and accuracy for different cutoff value of peaks.

    :param bases_array: DataArray containing the bases data.
    :param n_reads: Number of reads to consider.
    :param seed: Seed for random number generator.
    :param Q_cutoff: Threshold for binarization of reads.
    :param min_unique_bases: Remove sampled reads with fewer than this many distinct
        bases across cycles (see
        :func:`~scallops.reads.filter_low_complexity_reads`). The default of 2 removes
        reads with the same base in every cycle.
    :return: One row per threshold quantile, with columns ``threshold``, ``quantile``,
        ``precision``, ``recall``, ``f1``, ``f0.5``, ``accuracy``, ``tp``, ``fp``, ``tn``, and
        ``fn``, sorted descending by ``f0.5`` (unlike :func:`peak_thresholds_from_reads`, which
        sorts by ``f1``), then ``accuracy``, then ``threshold``. All thresholds and metrics are
        NaN if there are no reads.
    """

    if n_reads is not None and 0 < n_reads < bases_array.sizes["read"]:
        rng = random.Random(seed)
        random_reads = rng.sample(range(0, bases_array.sizes["read"]), n_reads)
        random_reads = np.sort(random_reads)
        bases_array = bases_array.isel(read=random_reads)
    if min_unique_bases is not None and min_unique_bases > 1:
        bases_array = filter_low_complexity_reads(
            bases_array, min_unique_bases=min_unique_bases
        )
    df_reads = decode_max(bases_array)
    if isinstance(df_reads, dd.DataFrame):
        df_reads = df_reads.compute()

    return _peak_thresholds_from_reads(df_reads, Q_cutoff).sort_values(
        ["f0.5", "accuracy", "threshold"], ascending=False
    )


def peak_thresholds_from_reads(
    df_reads: pd.DataFrame,
    Q_cutoff: float = 60,
) -> pd.DataFrame:
    """Calculate recall, precision, f1, and accuracy for different cutoff value of peaks.

    :param df_reads: Data frame containing reads.
    :param Q_cutoff: Threshold for binarization of reads.
    :return: One row per threshold quantile, with columns ``threshold``, ``quantile``,
        ``precision``, ``recall``, ``f1``, ``f0.5``, ``accuracy``, ``tp``, ``fp``, ``tn``, and
        ``fn``, sorted descending by ``f1`` (unlike :func:`peak_thresholds_from_bases`, which sorts
        by ``f0.5``), then ``accuracy``, then ``threshold``.
    """
    return _peak_thresholds_from_reads(df_reads, Q_cutoff).sort_values(
        ["f1", "accuracy", "threshold"], ascending=False
    )


def _peak_thresholds_from_reads(
    df_reads: pd.DataFrame, Q_cutoff: float = 60
) -> pd.DataFrame:
    """Calculate recall, precision, f1, and accuracy for different cutoff value of peaks.

    Reads with `Q_mean >= Q_cutoff` are treated as positives. Peaks are sorted once and
    the confusion matrix at each threshold is computed from cumulative counts.

    :param df_reads: Data frame containing reads.
    :param Q_cutoff: Threshold for binarization of reads.
    :return: Result data frame.
    """
    peak = df_reads["peak"].to_numpy(dtype=float)
    good = df_reads["Q_mean"].to_numpy() >= Q_cutoff

    order = np.argsort(peak, kind="stable")
    peak_sorted = peak[order]
    cum_good = np.concatenate([[0], np.cumsum(good[order])])
    n = len(peak_sorted)
    n_good = cum_good[-1]

    q = np.linspace(0, 0.99, 199)  # 0.5% steps
    if n == 0:
        # no reads: NaN thresholds and metrics (np.quantile fails on empty input)
        nan = np.full(len(q), np.nan)
        zeros = np.zeros(len(q), dtype=np.int64)
        return pd.DataFrame(
            {
                "threshold": nan,
                "quantile": q,
                "precision": nan,
                "recall": nan,
                "f1": nan,
                "accuracy": nan,
                "tp": zeros,
                "fp": zeros,
                "tn": zeros,
                "fn": zeros,
                "f0.5": nan,
            }
        )
    thresholds = np.quantile(peak_sorted, q)
    n_under = np.searchsorted(
        peak_sorted, thresholds, side="right"
    )  # peak <= threshold
    fn = cum_good[n_under]
    tn = n_under - fn
    tp = n_good - fn
    fp = (n - n_under) - tp

    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
        recall = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
        f1 = (2 * precision * recall) / (precision + recall)
        b2 = 0.5 * 0.5
        f05 = ((1 + b2) * (precision * recall)) / (b2 * precision + recall)
    accuracy = (tp + tn) / n

    return pd.DataFrame(
        {
            "threshold": thresholds,
            "quantile": q,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "accuracy": accuracy,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "f0.5": f05,
        }
    )


def _find_peaks(
    std_array: xr.DataArray | NDArray | da.Array,
    n: int = 5,
) -> NDArray | da.Array:
    """Finds local maxima in y and x of a standard deviation array.

    A pixel is a peak if it equals the maximum of the `n` x `n` neighborhood around
    it. Its value is that maximum minus the neighborhood's minimum. Peaks in the first
    and last `n` rows and columns are dropped. Leading dimensions (for example sigma
    or z) are processed independently.

    :param std_array: Array containing standard deviation values, y and x last.
    :param n: Width of the neighborhood, at least 2 (default is 5).
    :return: Array of the same shape with the peak values at the peaks and zero
        elsewhere.
    :raises ValueError: If `n` is less than 2.

    :example:
    .. code-block:: python

        # Example usage of _find_peaks
        peaks = _find_peaks(std_array, n=5)
    """
    if n < 2:
        # max - min over a single pixel is zero everywhere
        raise ValueError(f"Peak neighborhood size must be at least 2, got {n}")
    data = std_array.data if isinstance(std_array, xr.DataArray) else std_array
    is_dask = isinstance(data, da.Array)

    neighborhood_size = (1,) * (data.ndim - 2) + (n, n)

    maximum_filter = dask_ndi.maximum_filter if is_dask else ndi.maximum_filter
    minimum_filter = dask_ndi.minimum_filter if is_dask else ndi.minimum_filter

    data_max = maximum_filter(data, neighborhood_size)
    data_min = minimum_filter(data, neighborhood_size)
    peaks = data_max - data_min
    peaks[data != data_max] = 0
    # remove peaks close to the y and x edges; leading dimensions (e.g. z) are kept
    for axis in (data.ndim - 2, data.ndim - 1):
        peaks[(slice(None),) * axis + (slice(None, n),)] = 0
        peaks[(slice(None),) * axis + (slice(data.shape[axis] - n, None),)] = 0
    return peaks


def _suppress_points(
    points: NDArray,
    prob: NDArray,
    image_index: NDArray,
    merge_distance: float,
    max_rounds: int | None = None,
) -> NDArray:
    """Greedy non-maximum suppression of points, solved in rounds.

    Points are ranked by probability, highest first; ties go to the lower image index,
    then the smaller y, then the smaller x. A point
    is kept unless a kept point within `merge_distance` ranks higher. Each round
    keeps the points that outrank every rival not yet suppressed, and suppresses the
    points outranked by a kept rival. With unlimited rounds this gives the same result
    as visiting points from highest to lowest rank and suppressing the neighbors of
    each point kept. Points still undecided after `max_rounds` rounds (the ends of
    unusually long chains of rising points) are kept. A round only looks
    `merge_distance` away, so the decision for a point depends only on the points
    within ``max_rounds * merge_distance`` of it.

    :param points: Point coordinates (y, x), shape (n_points, 2).
    :param prob: Probability of each point.
    :param image_index: Index of the image (cycle and channel) each point was
        detected in, used to break ties.
    :param merge_distance: Points within this distance are merged.
    :param max_rounds: Maximum number of rounds (default: no limit).
    :return: Whether each point is kept.
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    n = len(points)
    if n == 0:
        return np.zeros(0, dtype=bool)
    # rank 0 is the strongest
    order = np.lexsort((points[:, 1], points[:, 0], image_index, -np.asarray(prob)))
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    pairs = KDTree(points).query_pairs(merge_distance, output_type="ndarray")
    # directed edges from a point to each rival that outranks it
    i, j = pairs[:, 0], pairs[:, 1]
    j_wins = rank[j] < rank[i]
    loser = np.where(j_wins, i, j)
    winner = np.where(j_wins, j, i)

    def outranked(by: NDArray) -> NDArray:
        return np.bincount(loser[by[winner]], minlength=n) > 0

    undecided = np.ones(n, dtype=bool)
    kept = np.zeros(n, dtype=bool)
    rounds = 0
    while undecided.any() and (max_rounds is None or rounds < max_rounds):
        keep = undecided & ~outranked(kept | undecided)
        suppress = undecided & outranked(kept)
        kept |= keep
        undecided &= ~(keep | suppress)
        rounds += 1
    return kept | undecided


def _detect_raw(
    image: NDArray,
    offset: tuple[int, int],
    load_model_func: Callable,
    predict_func: Callable,
    core: tuple[tuple[int, int], tuple[int, int]] | None = None,
    **predict_kwargs,
) -> pd.DataFrame:
    """Detect spots in each cycle and channel image of a chunk, without merging.

    :param image: Array with dimensions (t,c,y,x).
    :param offset: Position (y, x) of `image` in the whole image.
    :param load_model_func: Returns the model.
    :param predict_func: Detects spots in one 2-d image with the model.
    :param core: (start, stop) in y and in x, in the whole image, of the area whose
        spots are returned (default: all of `image`).
    :return: Spots with columns `peak`, `y`, `x` (pixel positions in the whole image,
        rounded from the model's positions; positions that round to outside `image`
        are dropped), and `image` (index of the cycle and channel image).
    """
    assert image.ndim == 4
    points = []
    prob = []
    image_index = []
    model = load_model_func()
    for t in range(image.shape[0]):
        for c in range(image.shape[1]):
            points_, prob_ = predict_func(model, image[t, c], **predict_kwargs)
            if len(points_) > 0:
                # round to the pixel the spot is read from, before the core test, so a
                # spot belongs to the chunk of its pixel and never rounds off the image
                yx_ = np.rint(np.asarray(points_, dtype=float).reshape(-1, 2))
                inside = (
                    (yx_ >= 0).all(axis=1)
                    & (yx_[:, 0] < image.shape[2])
                    & (yx_[:, 1] < image.shape[3])
                )
                points.append(yx_[inside].astype(np.int64))
                prob.append(np.asarray(prob_, dtype=float)[inside])
                image_index.append(
                    np.full(inside.sum(), t * image.shape[1] + c, dtype=np.int64)
                )
    if len(points) == 0:
        return pd.DataFrame(
            {
                "peak": pd.Series(dtype="float"),
                "y": pd.Series(dtype="int"),
                "x": pd.Series(dtype="int"),
                "image": pd.Series(dtype="int"),
            }
        )
    yx = np.concatenate(points)
    df = pd.DataFrame(
        {
            "peak": np.concatenate(prob),
            "y": yx[:, 0] + offset[0],
            "x": yx[:, 1] + offset[1],
            "image": np.concatenate(image_index),
        }
    )
    if core is not None:
        df = df[_in_box(df, core)]
    return df


def _in_box(
    df: pd.DataFrame, box: tuple[tuple[float, float], tuple[float, float]]
) -> NDArray:
    """Whether each spot is in `box`, given as (start, stop) in y and in x."""
    (y0, y1), (x0, x1) = box
    y = df["y"].to_numpy()
    x = df["x"].to_numpy()
    return (y >= y0) & (y < y1) & (x >= x0) & (x < x1)


def _spots_output(df: pd.DataFrame) -> pd.DataFrame:
    """Format spots as the output data frame: `peak` (float64), `y` and `x` (int64,
    rounded to the nearest pixel, as used to index images).

    :param df: Spots with `peak`, `y`, and `x` columns.
    :return: Data frame with the output columns and dtypes.
    """
    return pd.DataFrame(
        {
            "peak": df["peak"].to_numpy(dtype=np.float64),
            "y": np.rint(df["y"].to_numpy()).astype(np.int64),
            "x": np.rint(df["x"].to_numpy()).astype(np.int64),
        }
    )


def _merge_spots(
    df: pd.DataFrame, merge_distance: float, max_rounds: int | None
) -> pd.DataFrame:
    """Merge spots (from any cycle and channel) within `merge_distance`, keeping the
    most probable (see :func:`_suppress_points`).

    :param df: Spots from :func:`_detect_raw`.
    :param merge_distance: Spots within this distance in pixels are merged.
    :param max_rounds: Maximum number of rounds of :func:`_suppress_points`.
    :return: Kept spots, from :func:`_spots_output`.
    """
    kept = _suppress_points(
        df[["y", "x"]].to_numpy(),
        df["peak"].to_numpy(),
        df["image"].to_numpy(),
        merge_distance,
        max_rounds,
    )
    return _spots_output(df[kept])


def _merge_spots_chunk(
    own: pd.DataFrame,
    neighbors: list[pd.DataFrame],
    core: tuple[tuple[int, int], tuple[int, int]],
    merge_distance: float,
    max_rounds: int,
) -> pd.DataFrame:
    """Merge the spots of one chunk, taking into account the spots of its neighbors.

    :param own: Raw spots in the chunk.
    :param neighbors: Raw spots of the chunks that may lie within
        ``max_rounds * merge_distance`` of the chunk.
    :param core: (start, stop) in y and in x of the chunk in the whole image.
    :param merge_distance: Spots within this distance in pixels are merged.
    :param max_rounds: Maximum number of rounds of :func:`_suppress_points`; the
        spots used are those within ``max_rounds * merge_distance`` of the chunk.
    :return: The chunk's kept spots, from :func:`_spots_output`.
    """
    radius = max_rounds * merge_distance
    (y0, y1), (x0, x1) = core
    box = ((y0 - radius, y1 + radius), (x0 - radius, x1 + radius))
    others = [df[_in_box(df, box)] for df in neighbors]
    df = pd.concat([own] + others, ignore_index=True)
    kept = _suppress_points(
        df[["y", "x"]].to_numpy(),
        df["peak"].to_numpy(),
        df["image"].to_numpy(),
        merge_distance,
        max_rounds,
    )
    own = df.iloc[: len(own)]  # the chunk's spots come first
    return _spots_output(own[kept[: len(own)]])


def _chunk_neighbors(
    chunks: tuple[tuple[int, ...], tuple[int, ...]], radius: float
) -> list[list[int]]:
    """For each block of a 2-d chunk grid, the other blocks within `radius` pixels of
    it (in y and in x).

    :param chunks: Chunk sizes in y and in x, as in :attr:`dask.array.Array.chunks`.
    :param radius: Distance in pixels.
    :return: For each block, in row-major order, the indices (in the same order) of
        the other blocks that start before its stop plus `radius` and stop after its
        start minus `radius`, on both axes.
    """
    ranges = []
    for sizes in chunks:
        stops = np.cumsum(sizes)
        starts = stops - np.asarray(sizes)
        lo = np.searchsorted(stops, starts - radius, side="right")
        hi = np.searchsorted(starts, stops + radius, side="left")
        ranges.append(list(zip(lo.tolist(), hi.tolist())))
    n_x = len(chunks[1])
    neighbors = []
    for (y_lo, y_hi), (x_lo, x_hi) in itertools.product(ranges[0], ranges[1]):
        neighbors.append(
            [
                y * n_x + x
                for y, x in itertools.product(range(y_lo, y_hi), range(x_lo, x_hi))
            ]
        )
    return [[m for m in blocks if m != k] for k, blocks in enumerate(neighbors)]


def _spot_detect_chunk(
    image: NDArray,
    offset: tuple[int, int],
    merge_distance: float,
    load_model_func: Callable,
    predict_func: Callable,
    max_rounds: int | None = None,
    **predict_kwargs,
) -> pd.DataFrame:
    """Detect spots in each cycle and channel image of an in-memory image, then merge
    them (see :func:`_merge_spots`).

    :param image: Array with dimensions (t,c,y,x).
    :param offset: Position (y, x) of `image` in the whole image.
    :param merge_distance: Spots detected in different images (cycles and channels)
        within this distance in pixels are merged, keeping the most probable.
    :param load_model_func: Returns the model.
    :param predict_func: Detects spots in one 2-d image with the model.
    :param max_rounds: Maximum number of rounds of :func:`_suppress_points`.
    :param predict_kwargs: Keyword arguments for `predict_func`.
    :return: Kept spots, from :func:`_spots_output`.
    """
    df = _detect_raw(
        image,
        offset=offset,
        load_model_func=load_model_func,
        predict_func=predict_func,
        **predict_kwargs,
    )
    return _merge_spots(df, merge_distance, max_rounds)


def _find_peaks_deep(
    iss_image: xr.DataArray,
    method: Literal["spotiflow", "u-fish", "piscis"] = "spotiflow",
    min_distance: int = 2,
    merge_distance: float = 2 * np.sqrt(2),
    overlap: int = 16,
    max_rounds: int = 16,
    **predict_kwargs,
) -> pd.DataFrame | dd.DataFrame:
    """Finds spots with a deep-learning model, run on each cycle and channel image.

    Spots found in different images within `merge_distance` of each other are merged,
    keeping the most probable. u-fish and piscis give every spot probability 1, so
    their merge keeps the spot from the earliest image (cycle, then channel). With
    spotiflow, the defaults resolve spots as finely as :func:`find_peaks` with its
    default neighborhood size (5): spots at least 3 pixels apart are kept.

    :param iss_image: ISS image data with dimensions t,c,y,x. The c dimension should
        only include the sequencing channels and the t dimension only the cycles to
        use.
    :param method: Spot detection method.
    :param min_distance: Spotiflow only: minimum distance between spots in one image.
        A spot is kept if it is the maximum of the (2 * min_distance + 1) square around
        it, so spots more than `min_distance` pixels apart in y or x are resolved.
    :param merge_distance: Spots detected in different images (cycles and channels)
        within this distance in pixels are merged, keeping the most probable. The
        default, 2 * sqrt(2), merges the same pixel offsets as a 5 x 5 square.
    :param overlap: With a dask array, the model sees each chunk with this many pixels
        of the neighboring chunks around it, for context; the chunk's detections are
        those inside the chunk.
    :param max_rounds: Maximum number of rounds of the merge (see
        :func:`_suppress_points`). With a dask array, each chunk is merged together with
        the detections of the other chunks within ``max_rounds * merge_distance``
        pixels, so the merge doesn't depend on the chunks.
    :param predict_kwargs: Keyword arguments for the model's `predict`, overriding the
        defaults set here.
    :return: Data frame of spots with columns `peak` (the model's probability), `y`
        and `x` (pixel positions); a dask data frame if `iss_image` is a dask array.
    """

    def _load_model_spotiflow():
        from spotiflow.model import Spotiflow

        return Spotiflow.from_pretrained("general")

    def _load_model_piscis():
        import piscis

        return piscis.Piscis(model_name="20230905")

    def _predict_ufish(model, img, **predict_args):
        points, enhanced_img = model.predict(img, **predict_args)
        return points.values, np.ones(len(points))

    def _predict_spotiflow(model, img, **predict_args):
        points, details = model.predict(img, **predict_args)
        return points, details.prob

    def _predict_piscis(model, img, **predict_args):
        points = model.predict(img, **predict_args)
        return points.astype(int), np.ones(len(points))

    default_prediction_args: dict[str, Any] = dict()

    if method == "u-fish":
        _download_ufish_model()
        _load_model_func = _load_ufish_model
        _predict_func = _predict_ufish
        default_prediction_args["axes"] = "yx"
    elif method == "spotiflow":
        _load_model_func = _load_model_spotiflow
        _predict_func = _predict_spotiflow
        default_prediction_args["subpix"] = False
        default_prediction_args["min_distance"] = min_distance
        default_prediction_args["verbose"] = False
    elif method == "piscis":
        _load_model_func = _load_model_piscis
        _predict_func = _predict_piscis
        default_prediction_args["intermediates"] = False
        default_prediction_args["threshold"] = 1.0

    default_prediction_args.update(predict_kwargs)
    _load_model_func()
    iss_image = iss_image.data

    if isinstance(iss_image, da.Array):
        # no chunking in t or c
        chunksize_list = list(iss_image.chunksize)
        for i in range(2):
            if iss_image.chunksize[i] != iss_image.shape[i]:
                chunksize_list[i] = -1
        chunksize = tuple(chunksize_list)
        if chunksize != iss_image.chunksize:
            iss_image = iss_image.rechunk(chunksize)
        cores = [
            tuple((sl[i].start, sl[i].stop) for i in (2, 3))
            for sl in da.core.slices_from_chunks(iss_image.chunks)
        ]
        raw = []
        for core in cores:
            # the model sees the chunk plus a margin; detections in the margin are left
            # to the chunk they are in, so each detection comes from one chunk
            extended = tuple(
                slice(max(0, start - overlap), min(iss_image.shape[i], stop + overlap))
                for i, (start, stop) in zip((2, 3), core)
            )
            raw.append(
                delayed(_detect_raw)(
                    image=iss_image[(slice(None), slice(None)) + extended],
                    offset=(extended[0].start, extended[1].start),
                    load_model_func=_load_model_func,
                    predict_func=_predict_func,
                    core=core,
                    **default_prediction_args,
                )
            )
        # merge each chunk's detections with those of the chunks within reach of the
        # merge, before any are dropped, so a spot near an edge is only removed by a
        # spot that is kept
        # t and c are one block each, so blocks are in row-major (y, x) order
        neighbors = _chunk_neighbors(
            (iss_image.chunks[2], iss_image.chunks[3]), max_rounds * merge_distance
        )
        results = [
            delayed(_merge_spots_chunk)(
                raw[k],
                [raw[m] for m in neighbors[k]],
                core,
                merge_distance,
                max_rounds,
            )
            for k, core in enumerate(cores)
        ]
        meta = _spots_output(pd.DataFrame({"peak": [], "y": [], "x": []}))
        return dd.from_delayed(results, meta=meta, verify_meta=False)
    else:
        return _spot_detect_chunk(
            predict_func=_predict_func,
            load_model_func=_load_model_func,
            merge_distance=merge_distance,
            image=iss_image,
            offset=(0, 0),
            max_rounds=max_rounds,
            **default_prediction_args,
        )


def _suppress_across_sigma_block(
    peaks: NDArray, merge_distance: int, max_rounds: int
) -> NDArray:
    """Greedy merge of peaks across sigma (sigma first, y and x last).

    Peaks are ranked by value, ties by smaller sigma index. A peak is kept unless a
    kept peak at another sigma within `merge_distance` pixels (in y and in x) ranks
    higher. Solved by rounds: each round keeps the peaks that outrank every rival not
    yet suppressed and suppresses the peaks outranked by a kept rival. Peaks still
    undecided after `max_rounds` rounds are kept. A round only looks `merge_distance`
    pixels away, so the result at a pixel depends only on the peaks within
    ``max_rounds * merge_distance`` pixels.
    """
    size = (1,) * (peaks.ndim - 3) + (2 * merge_distance + 1,) * 2
    n_sigma = peaks.shape[0]

    def rival_max(values: NDArray) -> list[NDArray]:
        return [
            ndi.maximum_filter(values[j], size, mode="constant", cval=0)
            for j in range(n_sigma)
        ]

    def outranked(maxima: list[NDArray], i: int) -> NDArray:
        # whether a rival at another sigma outranks the peak at sigma i
        result = np.zeros(peaks.shape[1:], dtype=bool)
        for j in range(n_sigma):
            if j != i:
                result |= (maxima[j] >= peaks[i]) if j < i else (maxima[j] > peaks[i])
        return result

    undecided = peaks > 0
    kept = np.zeros_like(undecided)
    for _ in range(max_rounds):
        if not undecided.any():
            break
        live_max = rival_max(np.where(kept | undecided, peaks, 0))
        kept_max = rival_max(np.where(kept, peaks, 0))
        for i in range(n_sigma):
            keep = undecided[i] & ~outranked(live_max, i)
            suppress = undecided[i] & outranked(kept_max, i)
            kept[i] |= keep
            undecided[i] &= ~(keep | suppress)
    return np.where(kept | undecided, peaks, 0)


def _suppress_across_sigma(
    peaks: NDArray | da.Array,
    axis: int,
    merge_distance: int,
    max_rounds: int | None = None,
) -> NDArray | da.Array:
    """Merge peaks at different sigmas within `merge_distance` pixels (in y and in x),
    keeping the largest value (ties: the smaller sigma index). A peak is only removed
    by a peak that is kept, so a chain of merges never drops a distinct spot.

    Decisions are made in at most `max_rounds` rounds, each looking `merge_distance`
    pixels away; peaks still undecided then (the ends of unusually long chains of
    rising peaks that alternate sigma) are kept. This bounds the work and makes the
    result independent of dask chunks.

    :param peaks: Peak values (zero elsewhere), y and x last.
    :param axis: Index of the sigma axis.
    :param merge_distance: Peaks at most this many pixels apart (in y and in x) at
        different sigmas are merged.
    :param max_rounds: Maximum number of rounds (default: twice the number of sigmas).
    :return: `peaks` with the merged peaks set to zero.
    """
    is_dask = isinstance(peaks, da.Array)
    peaks = (da if is_dask else np).moveaxis(peaks, axis, 0)
    if max_rounds is None:
        max_rounds = 2 * peaks.shape[0]
    if not is_dask:
        return np.moveaxis(
            _suppress_across_sigma_block(peaks, merge_distance, max_rounds), 0, axis
        )
    peaks = peaks.rechunk({0: -1})
    depth = {}
    for i in (peaks.ndim - 2, peaks.ndim - 1):
        depth[i] = max_rounds * merge_distance
        if depth[i] >= peaks.shape[i]:
            # the overlap can't exceed the array: use a single chunk on this axis
            peaks = peaks.rechunk({i: -1})
            depth[i] = 0
    peaks = da.map_overlap(
        _suppress_across_sigma_block,
        peaks,
        depth=depth,
        boundary=0,
        dtype=peaks.dtype,
        merge_distance=merge_distance,
        max_rounds=max_rounds,
    )
    return da.moveaxis(peaks, 0, axis)


def _peaks_block_to_dataframe(
    block: NDArray,
    offsets: tuple[int, ...],
    shape: tuple[int, ...],
    dims: tuple[str, ...],
    coords: dict[str, tuple[tuple[str, ...], NDArray]],
) -> pd.DataFrame:
    """Data frame of the nonzero values of one block of a peaks array.

    :param block: Block of the peaks array.
    :param offsets: Position of the block's first element in the whole array.
    :param shape: Shape of the whole array.
    :param dims: Dimension names.
    :param coords: Coordinates as name -> (dimensions, values). A dimension without a
        coordinate gets the index along it.
    :return: One row per nonzero value with a column per dimension and coordinate, then
        `peak`, indexed by the position in the flattened whole array.
    """
    nz = np.nonzero(block)
    index = tuple(i + o for i, o in zip(nz, offsets))
    position = dict(zip(dims, index))
    columns: dict[str, NDArray] = {}
    for d in dims:
        columns[d] = coords[d][1][position[d]] if d in coords else position[d]
    for name, (coord_dims, values) in coords.items():
        if name not in dims:
            columns[name] = np.broadcast_to(
                values[tuple(position[d] for d in coord_dims)], index[0].shape
            )
    columns["peak"] = block[nz]
    return pd.DataFrame(columns, index=np.ravel_multi_index(index, shape))


def _peaks_to_dataframe(
    peaks: NDArray | da.Array, std_array: xr.DataArray
) -> pd.DataFrame | dd.DataFrame:
    """Data frame of the peaks (nonzero values) in `peaks`, built block by block so
    only the peaks, not every pixel, become rows.

    :param peaks: Peak values, zero elsewhere, with the dimensions of `std_array`.
    :param std_array: Array whose dimensions and coordinates label the peaks.
    :return: One row per peak with a column per dimension (its coordinate value, or the
        index if it has no coordinate) and per other coordinate, then `peak`.
    """
    dims = tuple(str(d) for d in std_array.dims)
    coords = {
        str(name): (tuple(str(d) for d in c.dims), np.asarray(c.values))
        for name, c in std_array.coords.items()
    }
    if not isinstance(peaks, da.Array):
        df = _peaks_block_to_dataframe(
            np.asarray(peaks), (0,) * peaks.ndim, peaks.shape, dims, coords
        )
        return df.reset_index(drop=True)
    meta = _peaks_block_to_dataframe(
        np.zeros((0,) * peaks.ndim, dtype=peaks.dtype),
        (0,) * peaks.ndim,
        peaks.shape,
        dims,
        coords,
    )
    starts = [np.cumsum((0,) + c[:-1]) for c in peaks.chunks]
    coords_delayed = delayed(coords, pure=True)  # one copy in the graph
    blocks = peaks.to_delayed()
    parts = [
        delayed(_peaks_block_to_dataframe)(
            blocks[block_index],
            tuple(int(starts[axis][i]) for axis, i in enumerate(block_index)),
            peaks.shape,
            dims,
            coords_delayed,
        )
        for block_index in np.ndindex(*peaks.numblocks)
    ]
    return dd.from_delayed(parts, meta=meta, verify_meta=False)


def find_peaks(
    std_array: xr.DataArray, n: int = 5, merge_distance: int = 1
) -> pd.DataFrame | dd.DataFrame:
    """Finds local maxima in y and x of a standard deviation image.

    A pixel is a peak if it is the maximum of the `n` x `n` neighborhood around it; its
    ``peak`` value is that maximum minus the neighborhood's minimum. Peaks in the first
    and last `n` rows and columns are dropped.

    If `std_array` has a `sigma` dimension with more than one value, peaks are found at
    each sigma, then peaks at different sigmas that lie within `merge_distance` pixels
    of each other (in y and in x) are merged, keeping the one with the largest value
    (``peak``, not the spot's intensity). So a spot found at several sigmas is reported
    once, while peaks at the same sigma are never merged. A peak is only removed by a
    peak that is kept; at the end of an unusually long chain of rising peaks that
    alternate sigma, two peaks within `merge_distance` can both be kept. The sigma of
    each peak is in the `sigma` column, so `std_array` needs a `sigma` coordinate.
    Comparing values across sigma assumes they are on the same scale, as with the
    scale-normalized output of :func:`transform_log`.

    :param std_array: Std image data, y and x last.
    :param n: Width of the neighborhood, at least 2.
    :param merge_distance: Distance in pixels within which peaks at different sigmas
        are merged.
    :return: One row per peak with a column per dimension of `std_array` (its
        coordinate value, or the index if it has no coordinate) and per other
        coordinate, then `peak` (preceded by `sigma` if `std_array` has a `sigma`
        coordinate); a dask data frame if
        `std_array` is backed by a dask array.
    :raises ValueError: If `n` is less than 2, or `std_array` has several sigmas but
        no `sigma` coordinate.
    """
    multi_sigma = "sigma" in std_array.dims and std_array.sizes["sigma"] > 1
    if multi_sigma and "sigma" not in std_array.coords:
        raise ValueError("`std_array` has a sigma dimension but no sigma coordinate")
    peaks = _find_peaks(std_array, n)
    if multi_sigma:
        peaks = _suppress_across_sigma(
            peaks, std_array.get_axis_num("sigma"), merge_distance
        )
    x = _peaks_to_dataframe(peaks, std_array)
    if multi_sigma:
        # same column order as with one sigma, where sigma is a scalar coordinate
        columns = [c for c in x.columns if c not in ("sigma", "peak")]
        x = x[columns + ["sigma", "peak"]]
    return x


def chastity(
    x: NDArray | da.Array,
) -> tuple[NDArray | da.Array, NDArray | da.Array]:
    """Computes the chastity, which is defined as the ratio of the brightest base intensity divided
    by the sum of the brightest and second brightest base intensities after rescaling the intensity
    to between 0 and 1.

    This function is useful for identifying the purity of a signal by comparing the intensity of the
    brightest spot to the combined intensity of the two brightest spots. The result is a measure of
    how dominant the brightest spot is in the given data.

    :param x: Array with dimensions (t, c, y, x) representing the intensity data.
    :return: A tuple containing:
        - Chastity per cycle (np.ndarray | da.Array): The chastity score for each cycle.
        - Min chastity over all cycles (np.ndarray | da.Array): The minimum chastity score across all cycles.

    :example:

    .. code-block:: python

        # Example usage of chastity
        chastity_scores, min_chastity = chastity(intensity_data)
    """
    is_dask = isinstance(x, da.Array)
    if not is_dask:
        x = da.from_array(x)
    xmin = da.min(x)
    xmax = da.max(x)
    x = (x - xmin) / (xmax - xmin)
    top2 = da.topk(x, 2, axis=1)  # (t, c, y, x)
    total = da.sum(top2, axis=1)  # (t,y,x)
    p = da.max(top2, axis=1) / total
    p = da.nan_to_num(p)  # handle case where all values are 0
    if is_dask:
        min_p = da.min(p, axis=0)  # (t,y,x)
    else:
        p = p.compute()
        min_p = np.min(p, axis=0)
    return p, min_p


def transform_log(
    data: xr.DataArray, sigma: float | NDArray = 1, truncate: float = 4.0, **kwargs
) -> xr.DataArray:
    """Apply Laplacian-of-Gaussian filter.

    :param data: Image data with dimensions (t, c, y, x) or (c, y, x).
    :param sigma: Size or list of sizes of gaussian kernel used in Laplacian-of-Gaussian filter
    :param truncate: Truncate the filter at this many standard deviations
    :param kwargs: Keyword arguments to gaussian_laplace
    :return: LoG-ed data with a leading `sigma` dimension prepended to `data`'s dimensions, i.e.
        (sigma, t, c, y, x) or (sigma, c, y, x) depending on whether `data` has a `t` dimension.
    """

    assert data.dims == ("t", "c", "y", "x") or data.dims == ("c", "y", "x"), data.dims

    def process_chunk(
        x,
        s,
        mode="reflect",
        cval=0.0,
        truncate=4.0,
        scale_invariance=True,
        clip=False,
        **kwargs,
    ):
        # the peaks are negative so invert the signal
        # average s**2 provides scale invariance

        if x.ndim == 2:
            image_cube = -ndi.gaussian_laplace(
                x, s, mode=mode, cval=cval, truncate=truncate, **kwargs
            )
            if scale_invariance:
                image_cube = image_cube * np.mean(s) ** 2
        else:
            image_cube = np.empty(x.shape, dtype=x.dtype)
            for index in itertools.product(
                *[range(x.shape[i]) for i in range(x.ndim - 2)]
            ):
                value = -ndi.gaussian_laplace(
                    x[index], s, mode=mode, cval=cval, truncate=truncate, **kwargs
                )
                if scale_invariance:
                    value = value * np.mean(s) ** 2
                image_cube[index] = value

        if clip:
            image_cube = np.clip(image_cube, 0, 65535) / 65535
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_cube = skimage.img_as_uint(image_cube)
        return image_cube

    def process_chunk_sigma_list(
        x,
        sigma_list,
        mode="reflect",
        cval=0.0,
        truncate=4.0,
        scale_invariance=True,
        clip=False,
        **kwargs,
    ):
        # the peaks are negative so invert the signal
        # average s**2 provides scale invariance
        image_cube = np.empty((len(sigma_list),) + x.shape, dtype=x.dtype)
        if x.ndim == 2:
            for sigma_index, s in enumerate(sigma_list):
                value = -ndi.gaussian_laplace(
                    x, s, mode=mode, cval=cval, truncate=truncate, **kwargs
                )
                if scale_invariance:
                    value = value * np.mean(s) ** 2
                image_cube[sigma_index] = value
        else:
            for index in itertools.product(
                *[range(x.shape[i]) for i in range(x.ndim - 2)]
            ):
                for sigma_index, s in enumerate(sigma_list):
                    value = -ndi.gaussian_laplace(
                        x[index], s, mode=mode, cval=cval, truncate=truncate, **kwargs
                    )
                    if scale_invariance:
                        value = value * np.mean(s) ** 2
                    image_cube[(sigma_index,) + index] = value
        if clip:
            image_cube = np.clip(image_cube, 0, 65535) / 65535
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                image_cube = skimage.img_as_uint(image_cube)
        return image_cube

    if isinstance(sigma, Number):
        sigma = [sigma]
    sigma = np.array(sigma)
    match_blainey = os.environ.get(SCALLOPS_IMAGE_SCALE) == "1"
    data = data.copy(data=data.data.astype(float))
    if isinstance(data.data, da.Array):
        dtype = data.data.dtype
        if match_blainey:
            dtype = np.uint16
        depth_list = list(
            _get_border(data.data, _get_sigmas(data.data, np.max(sigma)), truncate)
        )
        for i in range(data.data.ndim - 2):
            depth_list[i] = 0
        depth = tuple(depth_list)
        d = [
            da.map_overlap(
                process_chunk,
                data.data,
                depth=depth,
                boundary="none",
                dtype=dtype,
                meta=np.array((), dtype=dtype),
                s=sigma_,
                clip=match_blainey,
                truncate=truncate,
                **kwargs,
            )
            for sigma_ in sigma
        ]
        log_data = da.stack(d)
    else:
        log_data = process_chunk_sigma_list(
            data.data, sigma_list=sigma, truncate=truncate, clip=match_blainey, **kwargs
        )

    coords = data.coords.copy()
    coords["sigma"] = sigma
    return xr.DataArray(
        data=log_data,
        dims=("sigma",) + data.dims,
        coords=coords,
        attrs=dict(data.attrs),
    )


def _normalize_mi_ma(
    x: NDArray | da.Array,
    mi: NDArray | da.Array,
    ma: NDArray | da.Array,
    clip: bool = False,
    eps: float = 1e-20,
    dtype: np.dtype = np.float32,
) -> NDArray | da.Array:
    if dtype is not None:
        x = x.astype(dtype, copy=False)
        mi = mi.astype(dtype, copy=False)
        ma = ma.astype(dtype, copy=False)
        eps = dtype(eps)

    x = (x - mi) / (ma - mi + eps)

    if clip:
        x = x.clip(0, 1)
    return x


def normalize_base_intensities(
    image: NDArray | da.Array,
    pmin: float | None = 1,
    pmax: float | None = 99.8,
    eps: float = 1e-20,
    clip: bool = False,
    dtype: np.dtype = np.float32,
) -> da.Array | NDArray:
    """Normalize base intensities for every time and channel separately.
    :param image: Array with dimensions (t,c,y,x)
    :param pmin: Minimum percentile for normalization.
    :param pmax: Maximum percentile for normalization.
    :param eps: Small value added to the denominator for normalization.
    :param clip: Whether to clip to (0, 1)
    :param dtype: Data type of the output image.
    :return: Normalized base intensities
    """
    if pmin is None:
        pmin = 0
    if pmax is None:
        pmax = 100

    assert image.ndim == 4
    mi, ma = get_namespace(image).percentile(
        image, [pmin, pmax], axis=[2, 3], keepdims=True
    )
    return _normalize_mi_ma(
        x=image,
        mi=mi,
        ma=ma,
        clip=clip,
        eps=eps,
        dtype=dtype,
    )
