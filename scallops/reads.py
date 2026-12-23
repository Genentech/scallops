"""Reads Processing Module.

This module provides functionalities for processing and analyzing sequencing reads.
It includes tools for filtering, mapping, and summarizing reads, as well as for generating
various quality control metrics.

Authors:
- The SCALLOPS development team
"""

import copy
import itertools
import logging
import math
import random
import threading
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from itertools import product
from typing import Any, Literal, Tuple, overload

import dask
import dask.array as da
import dask.dataframe as dd
import numba
import numpy as np
import pandas as pd
import xarray as xr
from dask import delayed
from dask.utils import cached_cumsum
from numpy import ndarray
from numpy.typing import NDArray
from scipy.special import softmax
from skimage.segmentation import expand_labels
from sklearn.linear_model import QuantileRegressor
from sklearn.neighbors import NearestNeighbors

from scallops.utils import _dask_total_threads

logger = logging.getLogger("scallops")

DEFAULT_MIN_P_ERROR = 1e-6

# dtype pandas infers for a column of strings (object, or str with pandas >= 3)
_STR_DTYPE = pd.Series([""]).dtype


def _encode_barcodes(barcodes: Sequence[str] | NDArray) -> NDArray:
    """Encode equal-length barcodes as a 2-D array of character codes.

    :param barcodes: Barcodes, all of the same length (not checked).
    :return: Array of shape (n_barcodes, barcode_length).
    """
    barcodes = list(barcodes)
    length = len(barcodes[0]) if barcodes else 0
    codes = np.frombuffer("".join(barcodes).encode("utf-32-le"), dtype=np.uint32)
    return codes.reshape(len(barcodes), length)


def _fit_whitelist(whitelist_barcodes: NDArray) -> tuple[NDArray, NearestNeighbors]:
    """Encode the whitelist and fit the nearest neighbors index used by
    :func:`_hamming_distance`.

    :param whitelist_barcodes: Whitelist barcodes (at least one).
    :return: The whitelist as a numpy object array and the fitted index.
    """
    # numpy object array (pandas >= 3 returns a string extension array from .values)
    whitelist_barcodes = np.asarray(whitelist_barcodes, dtype=object)
    nbrs = NearestNeighbors(
        n_neighbors=min(2, len(whitelist_barcodes)), algorithm="brute", metric="hamming"
    ).fit(_encode_barcodes(whitelist_barcodes))
    return whitelist_barcodes, nbrs


def _hamming_distance(
    whitelist_index: tuple[NDArray, NearestNeighbors],
    read_barcodes: NDArray,
) -> pd.DataFrame:
    """Computes the Hamming distance between read barcodes and a whitelist of barcodes.

    :param whitelist_index: The whitelist barcodes and nearest neighbors index fitted
        on them, from :func:`_fit_whitelist`. Fit once and reuse it when calling
        repeatedly with the same whitelist.
    :param read_barcodes: A numpy array of read barcodes to compare against the whitelist.
    :return: A DataFrame containing the mismatches and closest matching barcodes from
        the whitelist. With a single whitelist barcode there is no second closest:
        ``mismatches2`` is the barcode length plus one and ``closest_match2`` is None.
    """
    if len(read_barcodes) == 0:
        # object dtype, as returned by _fit_whitelist
        return pd.DataFrame(
            {
                "mismatches": np.ndarray((0,), dtype=int),
                "closest_match": np.ndarray((0,), dtype=object),
                "mismatches2": np.ndarray((0,), dtype=int),
                "closest_match2": np.ndarray((0,), dtype=object),
            }
        )

    # the barcodes the index was fitted on, so neighbor positions index into them
    whitelist_barcodes, nbrs = whitelist_index
    assert len(whitelist_barcodes[0]) == len(read_barcodes[0]), (
        f"Length of whitelist barcode ({len(whitelist_barcodes[0])}) != length of read ({len(read_barcodes[0])})."
    )
    distances, argmin = nbrs.kneighbors(_encode_barcodes(read_barcodes))
    # hamming distances are fractions of the length; round, since e.g.
    # 15 / 22 * 22 == 14.999... would truncate to 14
    length = len(whitelist_barcodes[0])
    distances = np.rint(distances * length).astype(int)
    if distances.shape[1] > 1:
        mismatches2 = distances[:, 1]
        closest_match2 = whitelist_barcodes[argmin[:, 1]]
    else:  # a single whitelist barcode: nothing is second closest
        mismatches2 = np.full(len(distances), length + 1)
        closest_match2 = np.full(len(distances), None, dtype=object)
    return pd.DataFrame(
        index=read_barcodes,
        data=dict(
            mismatches=distances[:, 0],
            closest_match=whitelist_barcodes[argmin[:, 0]],
            mismatches2=mismatches2,
            closest_match2=closest_match2,
        ),
    )


def summarize_base_call_mismatches(
    reads_df: pd.DataFrame,
    barcodes_df: pd.DataFrame,
    n_mismatches: int = 1,
    delta_mismatches: int = 1,
) -> pd.DataFrame:
    """Summarize base call mismatches in called barcodes in reads_df against whitelist in
    barcodes_df.

    Only reads with ``label > 0`` whose barcode is not in the whitelist are considered.
    For a read with more than one mismatch, only the first mismatched position is
    counted.

    :param reads_df: DataFrame containing called reads
    :param barcodes_df: DataFrame containing whitelisted barcodes
    :param n_mismatches: Include reads where number of mismatches to the closest barcode is less than or equal to
        `n_mismatches`
    :param delta_mismatches: Include reads where number of mismatches to 2nd closest barcode minus number of mismatches
        to the closest barcode is greater than or equal to `delta_mismatches`

    :return: DataFrame containing called_base, whitelist_base, read_position (0-based), count, and
        fraction (of all counted reads); empty, with no columns, if no read mismatches
    """
    reads_df = reads_df.query("label > 0")
    reads_df = reads_df[~reads_df["barcode"].isin(barcodes_df["barcode"])]
    if len(reads_df) == 0:  # no mismatches
        return pd.DataFrame()
    read_value_counts = reads_df.value_counts("barcode")
    df = _hamming_distance(
        whitelist_index=_fit_whitelist(barcodes_df["barcode"].values),
        read_barcodes=read_value_counts.index.values,
    )
    df = df[
        (
            (df["mismatches"] > 0)
            & (df["mismatches"] <= n_mismatches)
            & ((df["mismatches2"] - df["mismatches"]) >= delta_mismatches)
        )
    ]
    barcode_len = len(read_value_counts.index.values[0])
    results = []
    for row_index in range(len(df)):
        closest_match = df["closest_match"].iloc[row_index]
        read = df.index[row_index]
        for str_idx in range(barcode_len):
            if closest_match[str_idx] != read[str_idx]:
                break
        called_base = read[str_idx]
        whitelist_base = closest_match[str_idx]
        count = read_value_counts.loc[read]
        results.append([called_base, whitelist_base, str_idx, count])
    df = pd.DataFrame(
        results, columns=["called_base", "whitelist_base", "read_position", "count"]
    )
    df = (
        df.groupby(["called_base", "whitelist_base", "read_position"])
        .agg("sum")
        .reset_index()
    )
    total = df["count"].sum()
    df["fraction"] = df["count"] / total
    return df


def quality_softmax(x: NDArray, min_error: float = 1e-6) -> NDArray:
    """Computes the phred quality score of transformed data using the softmax function.

    :param x: Array with transformed data (read, cycle, channel).
    :param min_error: Floor on the error probability ``1 - p``, which caps the quality
        at ``-10 log10(min_error)``.
    :return: Array with computed quality scores (higher is better) with shape (read, cycle)
    """

    p = np.max(softmax(x, axis=2), axis=2)

    p_error = 1 - p
    p_error[p_error < min_error] = min_error
    return -10 * np.log10(p_error)


def make_encoding(
    channel_bases: list[str],
    dark_bases: list[str],
) -> tuple[NDArray, NDArray]:
    """Build an encoding matrix in which each bright base fires only its own channel.

    The encoding matrix ``E`` says which channels each base lights up: one row per
    base, one column per channel, with ``E[b, c] = 1`` if base ``b`` fires channel
    ``c`` and 0 otherwise.  Here each base in ``channel_bases`` fires only its own
    channel, and each base in ``dark_bases`` fires none (an all-zero row), e.g.
    G in 3-color NIS-seq:

    >>> E, labels = make_encoding(["A", "T", "C"], dark_bases=["G"])
    >>> labels
    array(['A', 'T', 'C', 'G'], dtype='<U1')
    >>> E
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.],
           [0., 0., 0.]])

    Use at most one dark base: dark bases have identical rows and cannot be told
    apart, so the decoders raise an error for more.

    This function cannot express a base that fires several channels.  For those
    chemistries, write the matrix directly and pass it as ``encoding`` with
    ``base_labels`` instead.  For example, in 2-color chemistry where A fires both
    channels: ``E = [[0, 0], [0, 1], [1, 1], [1, 0]]`` with
    ``base_labels=["G", "T", "A", "C"]``.

    :param channel_bases: Base imaged in each channel, in channel order.
    :param dark_bases: Bases with no channel.
    :return: ``(E, base_labels)``: ``E`` is a float array of shape
        ``(n_bases, n_channels)``, and ``base_labels`` names its rows
        (``channel_bases`` followed by ``dark_bases``).
    """
    all_bases = list(channel_bases) + list(dark_bases)
    E = np.eye(len(all_bases), len(channel_bases), dtype=float)
    return E, np.array(all_bases)


def channel_crosstalk_matrix(
    a: xr.DataArray,
    method: Literal["median", "li_and_speed"] = "median",
    by_t: bool = False,
    **kwargs,
) -> ndarray | da.Array:
    """Estimate the matrix that corrects differences in channel intensity and spectral
    overlap among sequencing channels, using either the median or the Li and Speed method
    (apply it with :func:`apply_channel_crosstalk_matrix`).

    Describe with linear transformation w so that w * a = y, where y is the corrected data.

    :param a: data to compute crosstalk matrix for, with dims (read, t, c) (``c`` last)
    :param by_t: Compute separate matrices per cycle.
    :param method: Either median or li_and_speed
    :param kwargs: Passed to the ``li_and_speed`` estimator (``n_iter_max``,
        ``slope_threshold``, ``quantile_range``, ``normalize_w``).  Must be empty for
        ``median``.
    :return: The inverse matrix, w (c, c), or an array of (t, c, c) if `by_t` — except that with
        `method="median"` on a dask-backed `a`, a single cycle still returns (c, c) even if `by_t`
        is set, since there is nothing to stack.
    """

    method_name = str(method).lower()
    assert method_name in ["median", "li_and_speed"]

    if isinstance(a.data, da.Array) and method_name == "median":
        return _channel_crosstalk_matrix_median_dask(a, by_t=by_t)

    correct_crosstalk = (
        _correct_channel_crosstalk_li_and_speed
        if method_name == "li_and_speed"
        else _correct_channel_crosstalk_median
    )
    if by_t:
        dims = ["t"]
        dim_vals = [a[d].values for d in dims]
        w_arrays = []

        for dim_val in itertools.product(*dim_vals):
            sel = dict(zip(dims, dim_val))
            w = correct_crosstalk(a.sel(sel).data.reshape(-1, a.sizes["c"]), **kwargs)
            w_arrays.append(w)

        return np.array(w_arrays)
    return correct_crosstalk(a.data.reshape(-1, a.sizes["c"]), **kwargs)


def _channel_crosstalk_matrix_median_dask(a: xr.DataArray, by_t: bool) -> da.Array:
    """Exact median crosstalk matrix for a dask-backed array without loading all reads
    into one chunk.

    Each block is split by the channel with the maximum intensity; the parts for each
    channel are then concatenated and reduced with :func:`numpy.median` in a separate
    task. A median depends only on the values, not their order, so the result is the
    same as :func:`_correct_channel_crosstalk_median` on the whole array for any chunking.

    :param a: Data (read, t, c).
    :param by_t: Compute separate matrices per cycle.
    :return: The inverse matrix (c, c), or (t, c, c) if `by_t` and there is more than
        one cycle.
    """
    nchannels = a.sizes["c"]
    data = a.transpose("read", "t", "c").data
    # t and c unchunked, or one cycle per chunk if `by_t`
    data = data.rechunk({1: 1 if by_t else -1, 2: -1})
    blocks = data.to_delayed()[:, :, 0]  # (read blocks, t blocks)
    split = delayed(_split_by_max_channel, nout=nchannels, pure=True)
    concat_median = delayed(_concat_median, pure=True)
    inv_median_ratio = delayed(_inv_median_ratio, pure=True)

    w_inv = []
    for t in range(blocks.shape[1]):
        parts = [split(block, nchannels) for block in blocks[:, t]]
        medians = [concat_median(*[p[i] for p in parts]) for i in range(nchannels)]
        w_inv.append(
            da.from_delayed(
                inv_median_ratio(*medians),
                shape=(nchannels, nchannels),
                dtype=np.float64,
            )
        )
    # a single cycle returns (c, c) even if `by_t`, for backward compatibility
    return da.stack(w_inv, axis=0) if len(w_inv) > 1 else w_inv[0]


def _split_by_max_channel(x: NDArray, nchannels: int) -> tuple[NDArray, ...]:
    """Split rows by the channel with the maximum intensity.

    :param x: Array (..., c).
    :param nchannels: Number of channels.
    :return: Tuple of `nchannels` arrays (rows, c).
    """
    x = x.reshape(-1, nchannels)
    max_indices = x.argmax(axis=1)
    return tuple(x[max_indices == i] for i in range(nchannels))


def _concat_median(*parts: NDArray) -> NDArray:
    """Median over the rows of the concatenated parts.

    :param parts: Arrays (rows, c).
    :return: Median for each channel.
    """
    return np.median(np.concatenate(parts), axis=0)


def _normalize_median_array(median_array: NDArray) -> NDArray:
    """Normalize the columns of the median array to sum to one.

    :param median_array: Array (c, c) where column i holds the channel medians of rows
        where channel i is the maximum.
    :return: Normalized array with NaNs replaced by 1.
    """
    totals = median_array.sum(axis=0)

    with np.errstate(divide="ignore", invalid="ignore"):
        median_array = median_array / totals

    median_array[np.isnan(median_array)] = 1  # Replace NaNs with 1
    return median_array


def _inv_median_ratio(*medians: NDArray) -> NDArray:
    """Inverse crosstalk matrix from per-channel medians.

    :param medians: For each channel i, the channel medians of rows where channel i is
        the maximum.
    :return: The inverse matrix (c, c).
    """
    median_ratio = _normalize_median_array(np.array(medians).T)
    return np.linalg.inv(median_ratio.astype(np.float64, copy=False))


def _correct_channel_crosstalk_median(a: NDArray) -> NDArray:
    """Estimate and correct differences in channel intensity and spectral overlap among
    sequencing channels. For each channel, find points where the largest signal is from
    that channel. Use the median of these points to define new basis vectors.
    Describe with linear transformation w, so that w * a = y, where y is the
    corrected data.

    :param a: raw data to transform (read + t, c)
    :return: The inverse matrix, w
    """

    return np.linalg.inv(_crosstalk_median_ratio(a))


def n_unique_bases(bases_array: xr.DataArray) -> NDArray:
    """Number of distinct bases called (channel with the maximum intensity) across cycles
    for each read.

    :param bases_array: Intensities with dimensions (read, t, c).
    :return: Array with the number of distinct bases for each read.
    """
    data = bases_array.transpose("read", "t", "c").data
    if isinstance(data, da.Array):
        data = data.rechunk({1: -1, 2: -1})
        n_unique = data.map_blocks(
            _n_unique_bases_chunk, drop_axis=[1, 2], dtype=np.int64
        ).compute()
    else:
        n_unique = _n_unique_bases_chunk(data)
    return n_unique


def _n_unique_bases_chunk(x: NDArray) -> NDArray:
    return _n_unique_per_row(x.argmax(axis=2))  # calls (read, t)


def _n_unique_per_row(codes: NDArray) -> NDArray:
    """Number of distinct values in each row of a 2D array.

    :param codes: Array (rows, values).
    :return: Number of distinct values for each row.
    """
    if codes.shape[1] == 0:
        return np.zeros(codes.shape[0], dtype=np.int64)
    codes = np.sort(codes, axis=1)
    return 1 + (np.diff(codes, axis=1) != 0).sum(axis=1)


def barcode_n_unique_bases(barcodes: Sequence[str]) -> NDArray:
    """Number of distinct bases in each barcode.

    Counterpart of :func:`n_unique_bases` for barcode strings, e.g. whitelist barcodes
    or barcodes called by :func:`decode_max`.

    :param barcodes: Barcodes, all of the same length.
    :return: Number of distinct bases for each barcode.

    >>> barcode_n_unique_bases(["AAAA", "ACGT", "AACC"]).tolist()
    [1, 4, 2]
    """
    return _n_unique_per_row(_encode_barcodes(barcodes))


def _longest_run_per_row(codes: NDArray) -> NDArray:
    """Length of the longest run of identical consecutive values in each row.

    :param codes: Array (rows, values).
    :return: Longest run for each row (0 if there are no values).
    """
    n_rows, n_values = codes.shape
    if n_values == 0:
        return np.zeros(n_rows, dtype=np.int64)
    same = codes[:, 1:] == codes[:, :-1]
    cur = np.ones(n_rows, dtype=np.int64)
    best = cur.copy()
    for j in range(same.shape[1]):
        cur = np.where(same[:, j], cur + 1, 1)
        np.maximum(best, cur, out=best)
    return best


def longest_homopolymer_run(bases_array: xr.DataArray) -> NDArray:
    """Longest run of the same called base in consecutive cycles for each read.

    :param bases_array: Intensities with dimensions (read, t, c).
    :return: Array with the longest homopolymer run for each read.

    :example:

        .. code-block:: python

            from scallops.reads import longest_homopolymer_run

            runs = longest_homopolymer_run(bases_array)
    """
    data = bases_array.transpose("read", "t", "c").data
    if isinstance(data, da.Array):
        data = data.rechunk({1: -1, 2: -1})
        return data.map_blocks(
            _longest_run_chunk, drop_axis=[1, 2], dtype=np.int64
        ).compute()
    return _longest_run_chunk(data)


def _longest_run_chunk(x: NDArray) -> NDArray:
    return _longest_run_per_row(x.argmax(axis=2))


def _keep_chunk(x: NDArray, min_unique_bases: int, max_homopolymer_run: int | None):
    codes = x.argmax(axis=2)  # calls (read, t)
    keep = np.ones(codes.shape[0], dtype=bool)
    if min_unique_bases > 1:
        keep &= _n_unique_per_row(codes) >= min_unique_bases
    if max_homopolymer_run is not None:
        keep &= _longest_run_per_row(codes) <= max_homopolymer_run
    return keep


def filter_low_complexity_reads(
    bases_array: xr.DataArray,
    min_unique_bases: int = 2,
    max_homopolymer_run: int | None = None,
) -> xr.DataArray:
    """Remove low complexity reads.

    Reads with the same brightest channel in every cycle are typically
    autofluorescence, debris, or other false positive spots rather than sequencing
    reads.

    :param bases_array: Intensities with dimensions (read, t, c).
    :param min_unique_bases: Minimum number of distinct bases called across cycles. Use
        2 to remove reads with the same base in every cycle, or 1 to disable.
    :param max_homopolymer_run: Maximum allowed run of the same called base in
        consecutive cycles. Reads with a longer run are removed. By default
        (`None`), no filtering on run length is done.
    :return: The filtered array.
    """
    if max_homopolymer_run is not None and max_homopolymer_run < 1:
        raise ValueError("max_homopolymer_run must be at least 1")
    if min_unique_bases <= 1 and max_homopolymer_run is None:
        return bases_array
    data = bases_array.transpose("read", "t", "c").data
    if isinstance(data, da.Array):
        data = data.rechunk({1: -1, 2: -1})
        keep = data.map_blocks(
            _keep_chunk,
            min_unique_bases=min_unique_bases,
            max_homopolymer_run=max_homopolymer_run,
            drop_axis=[1, 2],
            dtype=bool,
        ).compute()
    else:
        keep = _keep_chunk(data, min_unique_bases, max_homopolymer_run)
    return bases_array.isel(read=keep)


def apply_channel_crosstalk_matrix(
    a: xr.DataArray, w: NDArray | da.Array, dtype=np.float32
) -> xr.DataArray:
    """Applies a linear transformation w * a = y, where y is the corrected data.

    :param a: data to correct, with dims (read, t, c) (``c`` last)
    :param w: Crosstalk compensation matrix (c, c), or (t, c, c) for one matrix per
        cycle, from :func:`channel_crosstalk_matrix`
    :param dtype: Corrected data type
    :return: The corrected data
    """

    def _apply(x, w, nchannels, result_dtype):
        if w.ndim == 2:
            return (
                w.dot(x.reshape(-1, nchannels).T)
                .T.reshape(x.shape)
                .astype(result_dtype, copy=False)
            )
        data = []
        for t in range(len(w)):
            x_i = x[:, t, :]
            w_i = w[t]
            data.append(w_i.dot(x_i.reshape(-1, nchannels).T).T.reshape(x_i.shape))
        return np.stack(data, axis=1).astype(result_dtype, copy=False)

    nchannels = a.sizes["c"]
    coords = a.coords.copy()
    dims = a.dims
    attrs = a.attrs.copy()
    a = a.data
    if isinstance(a, da.Array):
        chunksize_list = list(a.chunksize)
        # no chunking in t or c dimensions
        no_chunk_dims = ["c"]
        if w.ndim == 3:
            no_chunk_dims.append("t")
        for i in range(len(dims)):
            if dims[i] in no_chunk_dims and a.chunksize[i] != a.shape[i]:
                chunksize_list[i] = -1
        chunksize = tuple(chunksize_list)
        if chunksize != a.chunksize:
            a = a.rechunk(chunksize)

        vals = da.map_blocks(
            _apply,
            a,
            w=w,
            nchannels=nchannels,
            dtype=dtype,
            result_dtype=dtype,
        )
    else:
        vals = _apply(a, w, nchannels, dtype)
    return xr.DataArray(data=vals, coords=coords, dims=dims, attrs=attrs)


def _crosstalk_median_ratio(a: NDArray) -> NDArray:
    """Compute the median ratio of the input array to quantify crosstalk between channels.

    :param a: Input 2D array where each row represents data for a specific observation, and each
        column corresponds to a channel.
    :return: A normalized 2D array of median ratios for each channel.
    """
    max_indices = a.argmax(axis=1)  # Indices of maximum values per row
    median_array = np.array(
        [np.median(a[max_indices == i], axis=0) for i in range(a.shape[1])]
    ).T
    return _normalize_median_array(median_array)


def _assign_barcodes_to_labels_df(
    df: pd.DataFrame,
    sort_by: list[str],
    agg_columns: list[str],
    top2_columns: list[str],
) -> pd.DataFrame:
    """Call the top two barcodes for each label in an in-memory data frame.

    Labels with at least one perfect match (``mismatches`` is NA) use only perfect
    matches; other labels use their corrected/mismatched reads and are flagged with
    ``mismatch``. Reads are summed per (label, barcode) and barcodes are ranked by the
    summed ``sort_by`` columns in descending order, ties broken by the order in which
    the barcode first appears for the label. Labels are returned in order of first
    appearance in `df`.

    :param df: Reads with `label` and `barcode` columns plus `sort_by`, `agg_columns`,
        and `top2_columns`.
    :param sort_by: Columns to rank barcodes by.
    :param agg_columns: Scalar columns to sum and report for the top two barcodes.
    :param top2_columns: Array-valued columns (e.g. per-cycle `Q`) to sum element-wise
        and report for the top two barcodes.
    :return: One row per label.
    """
    # labels are returned in order of first appearance before filtering
    _, label_order = pd.factorize(df["label"], use_na_sentinel=False)
    if "mismatches" in df.columns:
        perfect = df["mismatches"].isna()
        has_perfect = perfect.groupby(df["label"], sort=False, dropna=False).transform(
            "any"
        )
        keep = (perfect | ~has_perfect).to_numpy()
        df = df[keep]
        label_mismatch = ~has_perfect[keep].to_numpy()
    else:
        label_mismatch = np.zeros(len(df), dtype=bool)

    barcode_dtype = df["barcode"].dtype
    sum_columns = list(dict.fromkeys(agg_columns + sort_by))
    groupby_keys = [df["label"], df["barcode"]]
    groupby = df.groupby(groupby_keys, sort=False, dropna=False)
    # groups are numbered in order of first appearance
    group_ids = groupby.ngroup().to_numpy()
    # sum in float64 (e.g. Q_mean is float32 when computed from float32 intensities)
    sum_df = df[sum_columns].astype(
        {c: np.float64 for c in sum_columns if df[c].dtype.kind == "f"}
    )
    sums = sum_df.groupby(groupby_keys, sort=False, dropna=False).sum()
    n_groups = len(sums)
    group_labels = sums.index.get_level_values("label")
    group_barcodes = sums.index.get_level_values("barcode").to_numpy()
    group_sizes = np.bincount(group_ids, minlength=n_groups)

    # labels numbered in order of first appearance
    label_codes, labels = pd.factorize(group_labels, use_na_sentinel=False)
    n_labels = len(labels)
    label_counts = np.bincount(label_codes, weights=group_sizes, minlength=n_labels)
    # label_mismatch is constant within a label
    mismatch = np.zeros(n_labels, dtype=bool)
    mismatch[label_codes[group_ids]] = label_mismatch

    # rank barcodes within each label (stable, so ties keep first appearance order)
    sort_keys = [np.arange(n_groups)]
    for c in reversed(sort_by):
        # float64 so negation doesn't wrap around for unsigned integer sums
        sort_keys.append(-sums[c].to_numpy(dtype=np.float64))
    sort_keys.append(label_codes)
    order = np.lexsort(sort_keys)
    sorted_label_codes = label_codes[order]
    is_first = np.ones(n_groups, dtype=bool)
    is_first[1:] = sorted_label_codes[1:] != sorted_label_codes[:-1]
    top0 = order[is_first]  # one per label, in label code order
    is_second = np.zeros(n_groups, dtype=bool)
    is_second[1:] = (~is_first[1:]) & is_first[:-1]
    has_second = np.zeros(n_labels, dtype=bool)
    has_second[sorted_label_codes[is_second]] = True
    top1 = np.zeros(n_labels, dtype=np.int64)
    top1[sorted_label_codes[is_second]] = order[is_second]

    top2_sums = {}
    for c in top2_columns:
        values = df[c].to_numpy()
        if len(values) > 0:
            # sum in float64 so results don't depend on the input dtype, which can
            # change from float32 to float64 when dask shuffles the reads
            values = np.stack(values).astype(np.float64, copy=False)
            c_sums = np.zeros((n_groups,) + values.shape[1:], dtype=np.float64)
            np.add.at(c_sums, group_ids, values)
        else:
            c_sums = np.zeros((0,), dtype=np.float64)
        top2_sums[c] = c_sums

    def _to_object_array(values: NDArray, mask: NDArray | None = None) -> NDArray:
        # 1-D object array of the rows of `values` (None where `mask` is False);
        # object dtype even when empty so partitions match the dask meta
        out = np.empty(len(values), dtype=object)
        # slice assignment keeps each row as an array (masked assignment doesn't)
        out[:] = list(values)
        if mask is not None:
            out[~mask] = None
        return out

    result = {
        "label": labels,
        # same dtype as the input (object, or str with pandas >= 3)
        "barcode_0": pd.array(group_barcodes[top0], dtype=barcode_dtype),
        "barcode_1": pd.array(
            np.where(has_second, group_barcodes[top1], ""), dtype=barcode_dtype
        ),
        "mismatch": mismatch,
        "barcode_count": label_counts.astype(np.int64),
        "barcode_count_0": group_sizes[top0].astype(np.int64),
    }
    for c in agg_columns:
        result[f"barcode_{c}_0"] = sums[c].to_numpy(dtype=np.float64)[top0]
    for c in top2_columns:
        result[f"barcode_{c}_0"] = _to_object_array(top2_sums[c][top0])

    result["barcode_count_1"] = np.where(has_second, group_sizes[top1], 0).astype(
        np.int64
    )
    default_values = {"Q_min": 0, "Q_mean": 0, "peak": np.nan}
    for c in agg_columns:
        result[f"barcode_{c}_1"] = np.where(
            has_second,
            sums[c].to_numpy()[top1],
            default_values.get(c, np.nan),
        ).astype(np.float64)
    for c in top2_columns:
        result[f"barcode_{c}_1"] = _to_object_array(
            top2_sums[c][top1] if n_labels > 0 else top2_sums[c], mask=has_second
        )
    result_df = pd.DataFrame(result)
    order = np.argsort(pd.Index(label_order).get_indexer(labels), kind="stable")
    return result_df.take(order).reset_index(drop=True)


def assign_barcodes_to_labels(
    df_reads: pd.DataFrame | dd.DataFrame,
    sort_by: str | list[str] = ["Q_mean", "peak"],
) -> pd.DataFrame | dd.DataFrame:
    """Call the barcode for each label.

    Labels with a read that exactly matches the whitelist use only such reads (this
    needs the ``mismatches`` column from :func:`correct_mismatches`).

    :param df_reads: Table of all called reads from one of the ``decode_*`` functions.
    :param sort_by: Column(s) whose per-barcode sums rank the barcodes (descending).
    :return: One row per label, with columns ``label``, ``barcode_0``/``barcode_1`` (the top two
        barcodes by `sort_by`), ``barcode_count`` (total reads in the label),
        ``barcode_count_0``/``barcode_count_1`` (reads with that barcode), ``mismatch`` (whether no
        read exactly matched a barcode; always False without a ``mismatches`` column), the
        summed per-cycle ``barcode_Q_{0,1}`` (if ``Q`` is present), and, for each
        of ``Q_mean``, ``Q_min``, and ``peak`` present in `df_reads`, a summed
        ``barcode_{column}_{0,1}``. See :ref:`outputs` for the full column reference.
    """
    sort_by = [sort_by] if isinstance(sort_by, str) else list(sort_by)
    top2_columns = ["Q"]
    agg_columns = ["Q_mean", "Q_min", "peak"]
    agg_columns = [c for c in agg_columns if c in df_reads.columns]
    top2_columns = [c for c in top2_columns if c in df_reads.columns]

    columns_needed = list(
        dict.fromkeys(["label", "barcode"] + agg_columns + top2_columns + sort_by)
    )
    if "mismatches" in df_reads.columns:
        columns_needed.append("mismatches")
    df_reads = df_reads[columns_needed]
    kwargs = dict(sort_by=sort_by, agg_columns=agg_columns, top2_columns=top2_columns)
    if not isinstance(df_reads, dd.DataFrame):
        return _assign_barcodes_to_labels_df(df_reads, **kwargs)

    columns = []
    columns.append(("label", df_reads["label"].dtype))
    columns.append(("barcode_0", df_reads["barcode"].dtype))
    columns.append(("barcode_1", df_reads["barcode"].dtype))
    columns.append(("mismatch", bool))
    columns.append(("barcode_count", np.int64))
    columns.append(("barcode_count_0", np.int64))
    # barcode 0
    for c in agg_columns:
        columns.append((f"barcode_{c}_0", np.float64))
    for c in top2_columns:
        columns.append((f"barcode_{c}_0", object))
    # barcode 1
    columns.append(("barcode_count_1", np.int64))
    for c in agg_columns:
        columns.append((f"barcode_{c}_1", np.float64))
    for c in top2_columns:
        columns.append((f"barcode_{c}_1", object))
    meta = dd.utils.make_meta(columns)
    if df_reads.npartitions == 1:
        return df_reads.map_partitions(
            _assign_barcodes_to_labels_df, meta=meta, **kwargs
        )
    # Put all reads for a label in the same partition. Shuffling does not preserve row
    # order, so record each row's position and restore it to keep results identical
    # to the in-memory version (row order breaks ties and sets summation order).
    position_meta = df_reads._meta.assign(
        _partition=np.int64(0), _row=np.int64(0)
    ).iloc[:0]
    df_reads = df_reads.map_partitions(_add_row_position, meta=position_meta).shuffle(
        "label"
    )
    return df_reads.map_partitions(
        _assign_barcodes_to_labels_sorted_df, meta=meta, **kwargs
    )


def _add_row_position(df: pd.DataFrame, partition_info=None) -> pd.DataFrame:
    partition = partition_info["number"] if partition_info is not None else 0
    return df.assign(
        _partition=np.int64(partition), _row=np.arange(len(df), dtype=np.int64)
    )


def _assign_barcodes_to_labels_sorted_df(df: pd.DataFrame, **kwargs) -> pd.DataFrame:
    df = df.sort_values(["_partition", "_row"], kind="stable").drop(
        columns=["_partition", "_row"]
    )
    return _assign_barcodes_to_labels_df(df, **kwargs)


def correct_mismatches(
    reads: pd.DataFrame | dd.DataFrame,
    barcodes: pd.DataFrame,
    n_mismatches: int = 1,
    delta_mismatches: int = 1,
) -> pd.DataFrame | dd.DataFrame:
    """Correct mismatches between called barcodes and barcodes in a whitelist.

    Note that if a read is equidistant to more than one barcode, it will not be corrected
    (with ``delta_mismatches`` of 1 or more).

    :param reads: Reads from one of the ``decode_*`` functions.
    :param barcodes: Data frame of designed barcode sequences. Expected to have column 'barcode'
    :param n_mismatches: Correct mismatch if number of mismatches to the closest barcode is less than or equal to
        `n_mismatches`
    :param delta_mismatches: Correct mismatch if number of mismatches to 2nd closest barcode minus number of mismatches
        to the closest barcode is greater than or equal to `delta_mismatches`
    :return: Adds the columns barcode_uncorrected, mismatches, mismatches2, closest_match, and closest_match2
             (NaN for reads that already match the whitelist; barcode_uncorrected is NaN for reads that
             are not corrected), and `barcode_match` if absent. Updates the `barcode` column to the
             closest match and sets `barcode_match` if `n_mismatches` and `delta_mismatches` criteria
             are satisfied.
    """
    is_dask = isinstance(reads, dd.DataFrame)
    if not is_dask:
        reads = reads.copy()
    if "barcode_match" not in reads.columns:
        reads["barcode_match"] = reads["barcode"].isin(barcodes["barcode"])

    def _single_partition(reads_df, whitelist_index):
        reads_df = reads_df.join(
            _hamming_distance(
                whitelist_index=whitelist_index,
                read_barcodes=reads_df.query("~barcode_match")["barcode"].unique(),
            ),
            on="barcode",
        )

        correct = (
            (reads_df["mismatches"] > 0)
            & (reads_df["mismatches"] <= n_mismatches)
            & ((reads_df["mismatches2"] - reads_df["mismatches"]) >= delta_mismatches)
        )
        reads_df.loc[correct, "barcode_uncorrected"] = reads_df.loc[correct]["barcode"]
        reads_df.loc[correct, "barcode"] = reads_df.loc[correct]["closest_match"]
        reads_df.loc[correct, "barcode_match"] = True  # update after correction
        return reads_df.astype(output_dtypes)

    # mismatches are NaN for reads that exactly match a whitelist barcode
    output_dtypes = {
        "mismatches": np.float64,
        "closest_match": _STR_DTYPE,
        "mismatches2": np.float64,
        "closest_match2": _STR_DTYPE,
        "barcode_uncorrected": _STR_DTYPE,
    }
    # encode the whitelist and fit the index once rather than in every partition
    # unique barcodes: a duplicate would be both nearest neighbors of its reads, tying
    # them, so they would never be corrected (barcodes truncated to the sequenced
    # cycles can collide)
    whitelist_index = _fit_whitelist(pd.unique(barcodes["barcode"].to_numpy()))
    if is_dask:
        meta = reads._meta.copy()
        for c, dtype in output_dtypes.items():
            meta[c] = pd.Series(dtype=dtype)
        return dd.map_partitions(
            _single_partition, reads, delayed(whitelist_index), meta=meta
        )
    else:
        return _single_partition(reads, whitelist_index)


def _decode_max_chunk(
    spots: NDArray,
    bases: list[str],
    meta_df: pd.DataFrame,
    offset: slice | None,
    whitelist: list[str] | None,
    thresholded_bases: Sequence[dict] | None = None,
) -> pd.DataFrame:
    Q = quality_softmax(spots)
    channel_calls = np.argmax(spots, axis=2)
    if thresholded_bases is not None:
        min_error = DEFAULT_MIN_P_ERROR
        bases = list(bases)
        n_bases = len(bases)
        for thresholded_base_index in range(len(thresholded_bases)):
            thresholded_base = thresholded_bases[thresholded_base_index]
            base = thresholded_base["base"]
            channels = thresholded_base["channels"]
            threshold = thresholded_base["threshold"]
            direction = thresholded_base["direction"]
            base_offset = thresholded_base_index + n_bases

            max_spots = np.max(spots[..., channels], axis=2)  # (read, t)
            # clip for the cutoff and the call, so a read with no positive intensity
            # (possible after crosstalk correction) gets cutoff 0 and is not called
            # dark in every cycle; Q uses the unclipped intensities
            max_clipped = np.clip(max_spots, 0, None)
            max_spots_per_read = np.max(max_clipped, axis=1)  # (read,)
            cutoff = max_spots_per_read * threshold  # (read,)

            # create fake 2 channel data with cutoff and max for p value
            p_thresholded = softmax(
                np.concatenate(
                    (
                        np.expand_dims(max_spots, axis=2),
                        np.repeat(
                            np.expand_dims(np.expand_dims(cutoff, axis=1), axis=2),
                            max_spots.shape[1],
                            axis=1,
                        ),
                    ),
                    axis=2,
                ),
                axis=2,
            )  # (read, t, 2)
            # Q is only used where the base is called, i.e. where the called class
            # (cutoff for "<", max_spots for ">") wins the softmax, so take the max
            p_thresholded = np.max(p_thresholded, axis=2)
            p_thresholded_error = 1 - p_thresholded
            p_thresholded_error[p_thresholded_error < min_error] = min_error
            Q_thresholded = -10 * np.log10(p_thresholded_error)
            if direction == "<":
                base_present = max_clipped < np.expand_dims(cutoff, axis=1)
            else:
                base_present = max_clipped > np.expand_dims(cutoff, axis=1)
            channel_calls[base_present] = base_offset
            Q[base_present] = Q_thresholded[base_present]
            bases.append(base)
        bases = np.array(bases)
    calls = bases[channel_calls]

    df = (
        meta_df.iloc[offset.start : offset.stop].copy()
        if offset is not None
        else meta_df.copy()
    )
    df.index.name = None
    df["barcode"] = ["".join(x) for x in calls]
    df["Q"] = list(Q)
    df["Q_mean"] = Q.mean(axis=1)
    df["Q_min"] = Q.min(axis=1)
    if whitelist is not None:
        df["barcode_match"] = df["barcode"].isin(whitelist)
    return df


def _decode(
    spots: xr.DataArray,
    barcodes: pd.DataFrame | None,
    f: Callable,
    **kwargs,
) -> pd.DataFrame | dd.DataFrame:
    """Call reads with the chunk decoder ``f``, per Dask block or on the whole array.

    :param spots: Spots returned from :func:`peaks_to_bases` containing dimensions (read,t,c)
    :param barcodes: Table of designed barcode sequences used for indicating whether a
        barcode is an exact match. Expected to have column 'barcode'.
    :param f: Chunk decoder (e.g. ``_decode_max_chunk``), called with ``spots``,
        ``meta_df``, ``offset``, ``whitelist`` and ``kwargs``.
    :param kwargs: Passed to ``f``, except ``extra_meta``, a list of ``(name, dtype)``
        columns ``f`` adds, for the Dask meta.
    :return: One row per read, with the coordinates of `spots["read"]` (e.g. ``y``, ``x``,
        ``sigma``, ``peak``, ``label``, if present) plus the called ``barcode`` (one base per
        cycle), ``Q`` (per-cycle quality), ``Q_mean``, ``Q_min``, and, when `barcodes` is given,
        ``barcode_match`` (whether `barcode` is in `barcodes`).
    """

    whitelist = barcodes["barcode"].values if barcodes is not None else None
    extra_meta = kwargs.pop("extra_meta", [])
    meta_df = spots["read"].to_dataframe()  # index is read
    decode_args = dict(whitelist=whitelist, meta_df=meta_df)
    decode_args.update(kwargs)
    if not isinstance(spots.data, da.Array):
        decode_args["spots"] = spots.data
        df = f(
            **decode_args,
            offset=None,
        )
    else:
        # no chunking in t or c dimension
        dims = spots.dims
        chunksize_list = list(spots.data.chunksize)
        for i in range(len(dims)):
            if dims[i] in ("c", "t") and spots.data.chunksize[i] != spots.data.shape[i]:
                chunksize_list[i] = -1
        chunksize = tuple(chunksize_list)
        if chunksize != spots.data.chunksize:
            spots.data = spots.data.rechunk(chunksize)

        columns = []
        for col in meta_df.columns:
            columns.append((col, meta_df[col].dtype))
        columns.append(("barcode", _STR_DTYPE))
        columns.append(("Q", object))
        columns.append(("Q_mean", np.float64))
        columns.append(("Q_min", np.float64))
        columns.extend(extra_meta)
        if whitelist is not None:
            columns.append(("barcode_match", bool))
        meta = dd.utils.make_meta(columns)
        f_delayed = delayed(f)
        for key in decode_args.keys():
            decode_args[key] = delayed(decode_args[key])

        starts = [cached_cumsum(bds, initial_zero=True) for bds in spots.data.chunks]
        ndim = len(starts)
        results = []
        for block in spots.data.to_delayed().ravel():
            key = np.array(block.key[1:])
            start = []
            stop = []
            for i in range(ndim):
                start.append(starts[i][key[i]])
                stop.append(starts[i][key[i] + 1])
            decode_args["spots"] = block
            results.append(
                f_delayed(
                    **decode_args,
                    offset=slice(start[0], stop[0]),
                )
            )
        df = dd.from_delayed(results, meta=meta, verify_meta=False)
    return df


def decode_max(
    spots: xr.DataArray,
    barcodes: pd.DataFrame | None = None,
    thresholded_bases: Sequence[dict] | None = None,
) -> pd.DataFrame | dd.DataFrame:
    """Call reads by assigning the base with the highest intensity (softmax argmax).

    :param spots: Spots returned from :func:`peaks_to_bases` containing dimensions (read, t, c).
        The ``c`` coordinate gives the base called for each channel.
    :param barcodes: Table of designed barcode sequences used for indicating whether a
        barcode is an exact match. Expected to have column 'barcode'.
    :param thresholded_bases: Optional list of thresholded bases when number of bases is greater than number of
        imaged channels (e.g. NIS-Seq). Each dict needs keys ``base``, ``channels``, ``threshold`` and
        ``direction``. For example, `dict(base="G", channels=[0,1,2], direction='<', threshold=0.2)`
        calls a `G` in a cycle when the maximum intensity over `channels` is below 20% of the read's
        maximum intensity over `channels` across all cycles (``direction='>'``: above).
    :return: One row per read, with the coordinates of ``spots.read`` (e.g. ``y``,
        ``x``, ``peak``, ``label``) plus ``barcode``, ``Q`` (per-cycle quality scores),
        ``Q_mean``, ``Q_min`` and, with ``barcodes``, ``barcode_match``.  A Dask
        DataFrame if ``spots`` is Dask-backed.
    """
    return _decode(
        spots=spots,
        barcodes=barcodes,
        f=_decode_max_chunk,
        bases=spots.c.values,
        thresholded_bases=thresholded_bases,
    )


def _se_levels(spots: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Clipped intensities and each read's per-channel minimum and maximum over cycles.

    :param spots: ``(read, T, n_ch)`` spot intensities.
    :return: ``(spots_c, lo, hi)``; ``lo`` and ``hi`` are ``(read, 1, n_ch)``.
    """
    spots_c = np.clip(spots, 0.0, None)
    return (
        spots_c,
        spots_c.min(axis=1, keepdims=True),
        spots_c.max(axis=1, keepdims=True),
    )


def _se_offset(spots: NDArray, encoding: NDArray) -> float:
    """Offset ``f = alpha/3`` of the signed-encoding decoder.

    ``alpha`` is the smallest, over channels that some base lights, of the mean over
    reads of the read's brightest cycles in the channel (as many as the encoding
    expects to be bright), after scaling each read's channel to [0, 1].

    :param spots: ``(read, T, n_ch)`` spot intensities.
    :param encoding: ``(n_bases, n_ch)`` binary encoding matrix.
    :return: The offset; 0.5 if no channel is lit or there are no reads.
    """
    bright_fraction = encoding.sum(axis=0) / encoding.shape[0]
    bright_mask = bright_fraction > 0.0
    if not bright_mask.any() or spots.shape[0] == 0:
        return 0.5
    spots_c, lo, hi = _se_levels(spots)
    rng = hi - lo
    x_norm = np.divide(spots_c - lo, rng, out=np.zeros_like(spots_c), where=rng > 0)
    T = spots.shape[1]
    alpha_per_ch = np.zeros(spots.shape[2])
    for c_idx, phi_c in enumerate(bright_fraction):
        if phi_c <= 0.0:
            continue
        k = max(1, int(np.ceil(float(phi_c) * T)))
        alpha_per_ch[c_idx] = np.sort(x_norm[:, :, c_idx], axis=1)[:, -k:].mean()
    return float(alpha_per_ch[bright_mask].min()) / 3.0


def _decode_se_chunk(
    spots: NDArray,
    encoding: NDArray,
    base_labels: NDArray,
    f_offset: float,
    meta_df: pd.DataFrame,
    offset: slice | None,
    whitelist: list[str] | None,
) -> pd.DataFrame:
    """Signed-encoding chunk decoder.

    For each cycle assigns the base that maximizes
    ``score(b,t) = Σ_c (2E[b,c]-1) · (x_ct - l_c - f(h_c-l_c))``, with
    ``f = f_offset``.

    :param spots: ``(read, T, n_ch)`` spot intensities (xtalk-corrected).
    :param encoding: ``(n_bases, n_ch)`` binary encoding matrix; all-zero rows → dark bases.
    :param base_labels: Base label array of length n_bases.
    :param f_offset: Offset from :func:`_se_offset`, estimated once for all chunks so calls
        do not depend on chunking.
    :param meta_df: Metadata DataFrame (index = read integer).
    :param offset: Slice into meta_df for this chunk.
    :param whitelist: Barcode whitelist for barcode_match column.
    :return: DataFrame with barcode, Q, Q_mean, Q_min, optionally barcode_match.
    """
    spots_c, lo, hi = _se_levels(spots)
    log_bp = (spots_c - (lo + f_offset * (hi - lo))) @ (2 * encoding - 1).T
    bp = softmax(log_bp, axis=-1)
    p_best = np.clip(bp.max(axis=2), 1e-6, 1 - 1e-6)
    Q = -10 * np.log10(1 - p_best)
    calls = base_labels[np.argmax(bp, axis=2)]

    df = (
        meta_df.iloc[offset.start : offset.stop].copy()
        if offset is not None
        else meta_df.copy()
    )
    df.index.name = None
    df["barcode"] = ["".join(x) for x in calls]
    df["Q"] = list(Q)
    df["Q_mean"] = Q.mean(axis=1)
    df["Q_min"] = Q.min(axis=1)
    if whitelist is not None:
        df["barcode_match"] = df["barcode"].isin(whitelist)
    return df


def decode_se(
    spots: xr.DataArray,
    barcodes: pd.DataFrame | None = None,
    encoding: NDArray | None = None,
    base_labels: list[str] | NDArray | None = None,
    dark_bases: list[str] | None = None,
    n_reads: int = 500_000,
    seed: int = 0,
) -> pd.DataFrame | dd.DataFrame:
    """Call reads using the signed-encoding (SE) decoder with data-adaptive f = alpha/3.

    Each cycle is called as the base maximizing ``Σ_c (2E[b,c]-1) d_ct``, with
    ``d_ct = x_ct - l_c - f (h_c - l_c)``, where ``l_c`` and ``h_c`` are the read's
    minimum and maximum of channel ``c`` over cycles and ``f`` is estimated from the
    data (see ``n_reads``).  Dark bases (all-zero rows in ``E``) score ``-Σ_c d_ct``,
    which is highest at quiet cycles.

    :param spots: Spots DataArray with dims ``(read, t, c)``.
    :param barcodes: Whitelist DataFrame with column ``'barcode'``; adds ``barcode_match``.
    :param encoding: ``(n_bases, n_channels)`` binary encoding matrix.  All-zero rows
        indicate dark bases; at most one is allowed.  When omitted and ``dark_bases``
        is also omitted, defaults to the identity (one bright base per channel, no
        dark bases).
    :param base_labels: Ordered base labels of length n_bases, required with ``encoding``;
        ignored without it (labels then come from ``spots.c``, plus ``dark_bases``).
    :param dark_bases: Shorthand for 1:1 channel→base chemistry with named dark bases.
        Builds the encoding via :func:`make_encoding`.  Ignored with ``encoding``.
    :param n_reads: The offset ``f`` is estimated once, from all reads or, if there
        are more, a random sample of this many, so calls do not depend on how the
        reads are chunked.
    :param seed: Seed for sampling the reads that estimate ``f``.
    :return: One row per read, with the coordinates of ``spots.read`` (e.g. ``y``,
        ``x``, ``peak``, ``label``) plus ``barcode``, ``Q`` (per-cycle quality scores),
        ``Q_mean``, ``Q_min`` and, with ``barcodes``, ``barcode_match``.  A Dask
        DataFrame if ``spots`` is Dask-backed.
    """
    encoding, base_labels = _resolve_encoding(spots, encoding, base_labels, dark_bases)
    dark_rows = np.where(encoding.sum(axis=1) == 0)[0]
    if len(dark_rows) > 1:
        raise ValueError(
            "decode_se supports at most one dark base, got "
            f"{list(base_labels[dark_rows])}: dark bases have no signal and "
            "cannot be told apart"
        )
    sample = spots.data
    if sample.shape[0] > n_reads:
        rng = np.random.default_rng(seed)
        sample = sample[np.sort(rng.choice(sample.shape[0], n_reads, replace=False))]
    if isinstance(sample, da.Array):
        sample = sample.compute()
    return _decode(
        spots=spots,
        barcodes=barcodes,
        f=_decode_se_chunk,
        encoding=encoding,
        base_labels=base_labels,
        f_offset=_se_offset(np.asarray(sample), encoding),
    )


def _resolve_encoding(
    spots: xr.DataArray,
    encoding: NDArray | None,
    base_labels: list[str] | NDArray | None,
    dark_bases: list[str] | None,
) -> tuple[NDArray, NDArray]:
    """Resolve ``encoding``/``base_labels``/``dark_bases`` as in :func:`decode_se`."""
    if encoding is None and dark_bases is not None:
        encoding, base_labels = make_encoding(
            channel_bases=list(spots.c.values), dark_bases=dark_bases
        )
    if encoding is None:
        encoding = np.eye(len(spots.c.values), dtype=float)
        base_labels = np.array(list(spots.c.values))
    if base_labels is None:
        raise ValueError("base_labels is required with encoding")
    return np.asarray(encoding, dtype=float), np.asarray(base_labels)


def _em_cycle_gain(x: NDArray, q: float = 0.9) -> NDArray:
    """Per-cycle, per-channel gain from the signal alone.

    Every cycle has a similar mix of bases, so the ``q``-quantile of a cycle's
    intensities across reads tracks that cycle's brightness (e.g. a bright first
    cycle).  Returned relative to the median over cycles.

    High quantiles (0.9 to 0.99) give about the same calls; at lower quantiles
    the quantile can fall among off cycles for some channels.

    :param x: ``(read, t, c)`` intensities.
    :return: ``(t, c)`` gain.
    """
    g = np.quantile(x, q, axis=0)  # (t, c)
    med = np.median(g, axis=0, keepdims=True)
    return np.where((g > 0) & (med > 0), g / np.where(med > 0, med, 1.0), 1.0)


def _em_split_levels(x: NDArray, min_snr: float) -> tuple[NDArray, NDArray, NDArray]:
    """Split each read's cycles into low and high groups per channel, without calls.

    For each read and channel, the cycles are split at the point that maximizes the
    between-group variance (Otsu's method on the read's T values).  The split is
    accepted when the gap between the group means is at least ``min_snr`` times
    the pooled within-group standard deviation; otherwise the channel is treated as
    never on in that read.

    :param x: ``(read, t, c)`` intensities.
    :return: ``(b, gap, ok)``, each ``(read, c)``: background (low-group mean, or
        the mean of all cycles when the split is rejected), gap between group means,
        and whether the split was accepted.
    """
    v = np.sort(x, axis=1)  # (read, t, c)
    T = v.shape[1]
    k = np.arange(1, T)[np.newaxis, :, np.newaxis]  # size of the low group
    csum = np.cumsum(v, axis=1)
    total = csum[:, -1:, :]
    lo_mean = csum[:, :-1, :] / k
    hi_mean = (total - csum[:, :-1, :]) / (T - k)
    between = k * (T - k) / T * (hi_mean - lo_mean) ** 2
    best = between.argmax(axis=1)  # (read, c)
    take = best[:, np.newaxis, :]
    b = np.take_along_axis(lo_mean, take, axis=1)[:, 0, :]
    gap = np.take_along_axis(hi_mean, take, axis=1)[:, 0, :] - b
    rank = np.arange(T)[np.newaxis, :, np.newaxis]
    is_lo = rank <= best[:, np.newaxis, :]
    level = np.where(is_lo, b[:, np.newaxis, :], (b + gap)[:, np.newaxis, :])
    pooled_sd = np.sqrt(((v - level) ** 2).sum(axis=1) / max(T - 2, 1))
    ok = gap >= min_snr * np.maximum(pooled_sd, 1e-12)
    b = np.where(ok, b, x.mean(axis=1))
    return b, gap, ok


def _em_global_scale(x: NDArray, min_snr: float) -> NDArray:
    """Global bright scale per channel: median gap over reads whose split is accepted."""
    _, gap, ok = _em_split_levels(x, min_snr)
    S = np.array(
        [
            np.median(gap[ok[:, c], c]) if ok[:, c].any() else 1.0
            for c in range(x.shape[2])
        ]
    )
    return np.where(S > 0, S, 1.0)


def _em_initial_levels(
    x: NDArray, S: NDArray, min_snr: float, min_gap: float, k_low: NDArray
) -> tuple[NDArray, NDArray]:
    """Initial per-read background and bright level from :func:`_em_split_levels`.

    The background is the mean of the read's ``k_low[c]`` lowest cycles in each
    channel (about half the cycles the encoding expects to be off), rather than the
    low group's mean, which can include dim on cycles when a channel is fired by
    several bases with different dye brightness.  The bright level is the high
    group's mean above that background.

    A spot's brightness comes mostly from its size and amplification, which affect
    every dye alike, so each read gets one amplitude ``a`` (the median of ``gap / S``
    over channels whose split is accepted and whose gap is at least ``min_gap * S``).
    Channels whose split is rejected, or whose gap is below ``min_gap * S`` or
    ``min_gap * a * S`` (e.g. channels that are mostly clipped to 0),
    are treated as never on in the read and get ``a * S`` as their bright level, so
    they are neither stretched to look bright nor given another read's scale.

    :return: ``(b, s)``, each ``(read, c)``.
    """
    b_split, gap, ok = _em_split_levels(x, min_snr)
    v = np.sort(x, axis=1)
    rank = np.arange(x.shape[1])[np.newaxis, :, np.newaxis]
    b = np.where(rank < k_low, v, 0.0).sum(axis=1) / k_low  # (read, c)
    gap = np.where(ok, gap + b_split - b, gap)  # high-group mean minus background
    ok &= gap >= min_gap * S
    log_rel = np.where(ok, np.log(np.where(ok, gap, 1.0) / S), np.nan)
    n_ok = ok.sum(axis=1)
    a = np.ones(len(x))
    has = n_ok > 0
    if has.any():
        a[has] = np.exp(np.nanmedian(log_rel[has], axis=1))
    s_read = a[:, np.newaxis] * S
    ok &= gap >= min_gap * s_read
    return b, np.where(ok, gap, s_read)


def _em_update_levels(
    x: NDArray,
    w_on: NDArray,
    b0: NDArray,
    s0: NDArray,
    S: NDArray,
    n0: float,
    min_gap: float,
) -> tuple[NDArray, NDArray]:
    """Per-read background and bright level from the cycles the model calls off/on.

    The background is the posterior-weighted mean of the read's off cycles and the
    bright level the posterior-weighted mean of its on cycles above that background.
    Each is shrunk with ``n0`` pseudo-cycles toward the read's initial levels ``b0`` and
    ``s0`` (which fall back to the read's amplitude times the global scale, ``a * S``,
    for channels that never fire), so reads with few on or off cycles in a channel keep
    sensible values, and the bright level is floored at ``min_gap * S``.

    :param x: ``(read, t, c)`` intensities.
    :param w_on: ``(read, t, c)`` posterior probability that each channel is on.
    :return: ``(b, s)``, each ``(read, c)``.
    """
    w_off = 1 - w_on
    b = ((w_off * x).sum(axis=1) + n0 * b0) / (w_off.sum(axis=1) + n0)
    d = x - b[:, np.newaxis, :]
    s = ((w_on * d).sum(axis=1) + n0 * s0) / (w_on.sum(axis=1) + n0)
    return b, np.maximum(s, min_gap * S)


def _em_update_amplitude(
    x: NDArray,
    post: NDArray,
    model: dict,
    b0: NDArray,
    s0: NDArray,
    n0: float,
) -> tuple[NDArray, NDArray]:
    """Per-read background and one amplitude shared across channels.

    The background is updated as in :func:`_em_update_levels`.  The bright level is
    ``a * S``, with a single amplitude ``a`` per read estimated from all of its on
    channels and cycles, relative to each base's fitted on-state mean.  In encodings
    where a channel is fired by several bases with different dye brightness (e.g.
    2-color, where A and T both fire one channel), a per-channel bright level would
    average over whichever of those bases the read contains, so the same cycle would
    be normalized differently depending on the rest of the read.

    :param x: ``(read, t, c)`` intensities corrected for crosstalk, per-cycle gain
        and carryover (see :func:`_em_correct`).
    :param post: ``(read, t, base)`` posterior.
    :param b0: ``(read, c)`` initial background.
    :param s0: ``(read, c)`` initial bright level; the amplitude is shrunk toward the
        median of ``s0 / S`` with ``n0`` pseudo-observations.
    :return: ``(b, s)``, each ``(read, c)``.
    """
    dt = x.dtype
    E, S = model["encoding"].astype(dt), model["S"].astype(dt)
    w_on = post.astype(dt, copy=False) @ E
    w_off = 1 - w_on
    b = ((w_off * x).sum(axis=1) + n0 * b0) / (w_off.sum(axis=1) + n0)
    log_a0 = np.median(np.log(s0 / S), axis=1)  # (read,)
    d = x - b[:, np.newaxis, :]
    pos = d > 0
    log_d = np.log(np.where(pos, d, 1.0))[..., np.newaxis, :]  # (read, t, 1, c)
    mu_on = np.where(E > 0, np.asarray(model["mu"], dtype=dt), 0.0)  # (base, c), log
    resid = log_d - (np.log(S) + mu_on)  # (read, t, base, c)
    wt = post[..., np.newaxis] * (E > 0) * pos[..., np.newaxis, :]
    log_a = ((wt * resid).sum(axis=(1, 2, 3), dtype=float) + n0 * log_a0) / (
        wt.sum(axis=(1, 2, 3), dtype=float) + n0
    )
    return b, np.exp(log_a)[:, np.newaxis] * S


def _em_signal(x: NDArray, b: NDArray, s: NDArray) -> NDArray:
    """Normalized signal ``(x - b) / s``: on near 1, off near 0."""
    b = b.astype(x.dtype, copy=False)
    s = s.astype(x.dtype, copy=False)
    return (x - b[:, np.newaxis, :]) / s[:, np.newaxis, :]


_EM_U_RANGE = (-1.0, 3.0)  # support of the outlier component, in normalized units


def _em_values(u: NDArray, E: NDArray) -> tuple[NDArray, NDArray]:
    """Values modeled by each base's channel states, ``(read, t, base, c)``.

    Off states model ``u`` directly; on states model ``log u`` (lognormal), since on
    signal varies multiplicatively and a symmetric on state would put spurious
    density near 0, where it captures dark cycles.  ``u`` is clipped to
    :data:`_EM_U_RANGE`.

    :return: ``(val, valid)``: modeled value, and whether it is in the state's
        support (on states need ``u > 0``).
    """
    lo, hi = _EM_U_RANGE
    uc = np.clip(u, lo, hi)[..., np.newaxis, :]
    on = E > 0  # (base, c)
    pos = uc > 0
    val = np.where(on, np.log(np.where(pos, uc, 1.0)), uc)
    valid = np.where(on, pos, True)
    return val, valid


def _em_robust_logpdf(
    val: NDArray,
    valid: NDArray,
    mu: NDArray,
    sd: NDArray,
    jac: NDArray | float,
    eps: float,
) -> tuple[NDArray, NDArray]:
    """Elementwise robust log density ``(1 - eps) * f + eps * U`` and inlier weight.

    ``log f`` is the Gaussian log density of ``val`` (mean ``mu``, standard deviation
    ``sd``) minus the log-Jacobian ``jac`` (``val = log u`` for lognormal on states,
    0 for off states), and ``U`` is
    uniform on :data:`_EM_U_RANGE`.  Values outside a state's support (``~valid``)
    get density ``eps * U`` and inlier weight 0.
    """
    lo, hi = _EM_U_RANGE
    dt = val.dtype
    sd = np.asarray(sd, dtype=dt)  # keep float32 signals in float32
    mu = np.asarray(mu, dtype=dt)
    const = float(np.log1p(-eps)) - np.log(sd) - 0.5 * np.log(2 * np.pi, dtype=dt)
    z = (val - mu) / sd
    z *= z
    z *= -0.5
    z += const
    z -= jac
    log_in = np.where(valid, z, -np.inf)
    log_out = float(np.log(eps) - np.log(hi - lo)) if eps > 0 else -np.inf
    return _em_add_outlier(log_in, log_out)


def _em_add_outlier(log_in: NDArray, log_out: float) -> tuple[NDArray, NDArray]:
    """``log_p = logaddexp(log_in, log_out)`` for a scalar outlier log density, and
    the inlier weight ``exp(log_in - log_p)``.

    With ``p = exp(log_in - log_out)``, ``log_p = log_out + log1p(p)`` and the inlier
    weight is ``p / (1 + p)``: one ``exp`` and one ``log1p`` per value, about 5 times
    faster than :func:`numpy.logaddexp` followed by ``exp``, and equal to them up to
    rounding.  ``log_in - log_out`` above 80 (where ``p`` would overflow in float32)
    gives ``log_p = log_in``.
    """
    if not np.isfinite(log_out):  # no outlier component
        log_p = np.logaddexp(log_in, log_out)
        return log_p, np.exp(log_in - log_p)
    c = log_in.dtype.type(log_out)
    p = log_in - c
    big = p > 80
    np.minimum(p, 80, out=p)
    np.exp(p, out=p)
    log_p = np.log1p(p)
    log_p += c
    if big.any():
        log_p = np.where(big, log_in, log_p)
    return log_p, p / (p + 1)


def _em_channel_logpdf(
    u: NDArray,
    model: dict,
    val: NDArray | None = None,
    valid: NDArray | None = None,
) -> tuple[NDArray, NDArray]:
    """Robust per-channel log densities ``(read, t, base, c)`` and inlier weights.

    Each channel's density is ``(1 - eps) * f + eps * U``, with ``f`` a Gaussian in
    ``u`` for off states and a lognormal for on states (:func:`_em_values`), and
    ``U`` uniform on :data:`_EM_U_RANGE`, so a few outlying values (saturated
    pixels, misestimated read levels) cannot dominate the fit.  The inlier weight is
    the posterior probability of ``f``.

    :param val: ``val, valid`` from :func:`_em_values`, if already computed.
    """
    E = model["encoding"]
    if val is None or valid is None:
        val, valid = _em_values(u, E)
    jac = np.where(E > 0, val, 0.0)  # Jacobian of log u for on states
    return _em_robust_logpdf(
        val, valid, model["mu"], model["sd"], jac, model["outlier"]
    )


def _em_tied_values(u: NDArray) -> tuple[NDArray, NDArray, NDArray]:
    """Modeled values of the on and off states per channel, ``(read, t, c)``.

    The same values as :func:`_em_values`, without the base axis: ``log u`` for on
    states and ``u`` for off states, ``u`` clipped to :data:`_EM_U_RANGE`.

    :return: ``(val_on, valid_on, val_off)``.
    """
    lo, hi = _EM_U_RANGE
    uc = np.clip(u, lo, hi)
    pos = uc > 0
    return np.log(np.where(pos, uc, 1.0)), pos, uc


def _em_tied_params(model: dict) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """Per-channel on and off ``(mu, sd)`` of a tied model, each ``(c,)``.

    Channels without an on (or off) base get the values of the other state; they
    receive no weight.
    """
    on = model["encoding"] > 0
    mu, sd = model["mu"], model["sd"]
    first_on = np.where(on.any(axis=0), on.argmax(axis=0), 0)
    first_off = np.where((~on).any(axis=0), (~on).argmax(axis=0), 0)
    cols = np.arange(on.shape[1])
    return (
        mu[first_on, cols],
        sd[first_on, cols],
        mu[first_off, cols],
        sd[first_off, cols],
    )


def _em_is_tied(model: dict) -> bool:
    """Whether every base shares one on and one off state per channel."""
    if "cov" in model:
        return False
    on = model["encoding"] > 0
    mu_on, sd_on, mu_off, sd_off = _em_tied_params(model)
    return bool(
        np.array_equal(model["mu"], np.where(on, mu_on, mu_off))
        and np.array_equal(model["sd"], np.where(on, sd_on, sd_off))
    )


def _em_tied_logpdf(
    u: NDArray, model: dict, vals: tuple[NDArray, NDArray, NDArray] | None = None
) -> tuple[NDArray, NDArray, NDArray]:
    """:func:`_em_channel_logpdf` for a tied model, computed per state not per base.

    A tied model has one on and one off state per channel, so the densities are
    computed once per state on ``(read, t, c)`` arrays, a factor ``n_bases / 2``
    less work, and summed over channels with the encoding.

    :param vals: Output of :func:`_em_tied_values`, if already computed.
    :return: ``(log_p, inl_on, inl_off)``: ``(read, t, base)`` log densities summed
        over channels and the ``(read, t, c)`` inlier weights of each state.
    """
    E = model["encoding"]
    eps = model["outlier"]
    val_on, valid_on, val_off = _em_tied_values(u) if vals is None else vals
    mu_on, sd_on, mu_off, sd_off = _em_tied_params(model)
    lp_on, inl_on = _em_robust_logpdf(val_on, valid_on, mu_on, sd_on, val_on, eps)
    lp_off, inl_off = _em_robust_logpdf(val_off, True, mu_off, sd_off, 0.0, eps)
    if eps > 0:  # finite densities
        # one 2-D matmul: a stacked (read, t, c) @ (c, base) runs one tiny matmul per
        # (read, t), about 3 times slower
        Ed = E.astype(lp_on.dtype)
        C = lp_on.shape[-1]
        log_p = (
            lp_on.reshape(-1, C) @ Ed.T + lp_off.reshape(-1, C) @ (1 - Ed).T
        ).reshape(lp_on.shape[:-1] + (len(E),))
    else:  # avoid 0 * -inf
        on = E > 0
        log_p = np.where(on, lp_on[..., np.newaxis, :], lp_off[..., np.newaxis, :])
        log_p = log_p.sum(axis=-1)
    return log_p, inl_on, inl_off


def _em_joint_logpdf(
    u: NDArray,
    model: dict,
    val: NDArray | None = None,
    valid: NDArray | None = None,
    fixed: tuple[NDArray, NDArray] | None = None,
) -> tuple[NDArray, NDArray, NDArray]:
    r"""Robust joint log densities ``(read, t, base)``, inlier and t weights.

    Like :func:`_em_channel_logpdf` but with a full covariance ``cov[b]`` across
    channels per base (in the space of :func:`_em_values`), so channels that move
    together for a base (e.g. both channels of a base that fires two) are modeled
    jointly.  With ``t_dof``, each base's density is a multivariate t rather than a
    Gaussian: a single wild channel then inflates the distance to every base but
    the bases stay ranked by the rest of the cycle, whereas a per-cycle outlier
    component alone would make the call uninformative.  A uniform outlier
    component per cycle, with density ``eps / (hi - lo)**C`` on :data:`_EM_U_RANGE`,
    is mixed in too; it is the only density for values outside a state's support.

    :param val: ``val, valid`` from :func:`_em_values`, if already computed.
    :param fixed: :func:`_em_joint_fixed` of ``val, valid``, if already computed
        (they do not change during EM).
    :return: ``(log_p, inlier, tau)``, each ``(read, t, base)``: log densities, the
        posterior probability that each cycle comes from the base's density rather
        than the outlier component, and the t-distribution weight
        :math:`(\nu + C) / (\nu + q)` (1 for a Gaussian).
    """
    from scipy.special import gammaln

    lo, hi = _EM_U_RANGE
    eps = model["outlier"]
    nu = model.get("t_dof")
    E = model["encoding"]
    if val is None or valid is None:
        val, valid = _em_values(u, E)  # (read, t, base, c)
    C = val.shape[-1]
    chol = np.linalg.cholesky(model["cov"])  # (base, c, c)
    # whiten with the inverse factor of each base: one small inverse per base
    # instead of a batched solve per value
    chol_inv = np.linalg.inv(chol).astype(val.dtype)
    diff = val - np.asarray(model["mu"], dtype=val.dtype)
    z = np.einsum("bcd,ntbd->ntbc", chol_inv, diff, optimize=True)
    q = np.einsum("ntbc,ntbc->ntb", z, z)  # squared Mahalanobis distance
    logdet = 2 * np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)  # (base,)
    logdet = logdet.astype(val.dtype)
    if nu is None:
        log_f = -0.5 * q - float(0.5 * C * np.log(2 * np.pi))
        tau = np.ones_like(q)
    else:  # multivariate t
        log_f = float(
            gammaln((nu + C) / 2) - gammaln(nu / 2) - 0.5 * C * np.log(nu * np.pi)
        ) - 0.5 * (nu + C) * np.log1p(q / nu)
        tau = (nu + C) / (nu + q)
    on_sum, all_valid = _em_joint_fixed(val, valid, E) if fixed is None else fixed
    log_f = log_f - 0.5 * logdet - on_sum
    log_f = np.where(all_valid, log_f, -np.inf)
    log_in = float(np.log1p(-eps)) + log_f
    log_out = float(np.log(eps) - C * np.log(hi - lo)) if eps > 0 else -np.inf
    log_p, inlier = _em_add_outlier(log_in, log_out)
    return log_p, inlier, tau


def _em_joint_fixed(
    val: NDArray, valid: NDArray, E: NDArray
) -> tuple[NDArray, NDArray]:
    """Terms of :func:`_em_joint_logpdf` that depend only on the values: the sum of
    each base's on values (the log-normal Jacobian) and whether all of a base's
    channels are valid, each ``(read, t, base)``."""
    on_sum = np.einsum("ntbc,bc->ntb", val, (E > 0).astype(val.dtype))
    return on_sum, valid.all(axis=-1)


@numba.njit(cache=True, nogil=True)
def _em_weighted_cov(val: NDArray, mu: NDArray, w: NDArray) -> NDArray:
    """``sum_{n,t} w[n,t,b] (val[n,t,b] - mu[b]) (val[n,t,b] - mu[b])^T`` per base,
    ``(base, c, c)``, accumulated in float64 in one pass (the einsum it replaces
    made several passes and was about 14 times slower)."""
    N, T, B, C = val.shape
    out = np.zeros((B, C, C))
    d = np.empty(C)
    for n in range(N):
        for t in range(T):
            for b in range(B):
                wt = w[n, t, b]
                for c in range(C):
                    d[c] = val[n, t, b, c] - mu[b, c]
                for c in range(C):
                    wc = wt * d[c]
                    for e in range(C):
                        out[b, c, e] += wc * d[e]
    return out


@numba.njit(cache=True, nogil=True)
def _em_tied_stats(
    w: NDArray, M: NDArray, v: NDArray, inl: NDArray
) -> tuple[NDArray, NDArray, NDArray]:
    """Sufficient statistics of one tied state per channel, in one pass: with
    ``wc = (w @ M) * inl`` (``(read, t, c)``), the sums over reads and cycles of
    ``wc``, ``wc * v`` and ``wc * v**2``, each ``(c,)`` in float64."""
    N, T, B = w.shape
    C = v.shape[2]
    s0 = np.zeros(C)
    s1 = np.zeros(C)
    s2 = np.zeros(C)
    for n in range(N):
        for t in range(T):
            for c in range(C):
                ws = 0.0
                for b in range(B):
                    ws += w[n, t, b] * M[b, c]
                wc = ws * inl[n, t, c]
                x = v[n, t, c]
                s0[c] += wc
                s1[c] += wc * x
                s2[c] += wc * x * x
    return s0, s1, s2


def _em_loglik(u: NDArray, model: dict) -> NDArray:
    """``(read, t, c)`` normalized signal -> ``(read, t, base)`` log P(signal | base).

    Robust per-base off (Gaussian) and on (lognormal) states, with a full covariance
    across channels (:func:`_em_joint_logpdf`) when the model has ``cov``, and
    channels independent given the base (:func:`_em_channel_logpdf`) otherwise.
    With ``cycle_states`` (a list of each cycle's ``mu``, ``sd``, ``cov`` and
    ``outlier``), each cycle uses its own states.
    """
    states = model.get("cycle_states")
    if states is not None:  # each cycle's own states (``cycle_states``)
        shared = {k: v for k, v in model.items() if k != "cycle_states"}
        return np.concatenate(
            [_em_loglik(u[:, [t]], {**shared, **s}) for t, s in enumerate(states)],
            axis=1,
        )
    if "cov" in model:
        return _em_joint_logpdf(u, model)[0]
    if _em_is_tied(model):
        return _em_tied_logpdf(u, model)[0]
    return _em_channel_logpdf(u, model)[0].sum(axis=-1)


def _em_log_posterior(u: NDArray, model: dict) -> NDArray:
    """Unnormalized log posterior ``(read, t, base)``, in the dtype of ``u``."""
    L = _em_loglik(u, model)
    return L + np.log(model["pi"]).astype(L.dtype)[np.newaxis]


def _em_logsumexp_softmax(L: NDArray) -> tuple[NDArray, NDArray]:
    """``logsumexp`` and ``softmax`` of ``L`` over the last axis, in one pass.

    The last axis (bases) is short, and NumPy reduces over a short last axis slowly,
    so its maximum and sum are taken one slice at a time (about 4 times faster, with
    the same result).
    """
    m = L[..., 0].copy()
    for b in range(1, L.shape[-1]):
        np.maximum(m, L[..., b], out=m)
    m = np.where(np.isfinite(m), m, 0.0)[..., np.newaxis]
    e = np.exp(L - m)
    s = e[..., 0].copy()
    for b in range(1, L.shape[-1]):
        s += e[..., b]
    s = s[..., np.newaxis]
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.log(s) + m)[..., 0], e / s


_EM_BLOCK_READS = 16_384  # reads per block of the parallel EM
_BASE_PRIOR_FLOOR = 0.01  # smallest base frequency in a fixed base prior


def _label_lookup(labels: Sequence[str]) -> tuple[bool, dict[str, str]]:
    """Whether to match library bases to ``labels`` ignoring case (unless two labels
    differ only in case), and the map from a (folded) library base to its label."""
    labels = [str(lab) for lab in labels]
    fold = len({lab.upper() for lab in labels}) == len(labels)
    return fold, {(lab.upper() if fold else lab): lab for lab in labels}


def _fixed_base_prior(
    base_prior: str | NDArray,
    library: Sequence[str] | None,
    labels: NDArray,
    n_cycles: int,
) -> NDArray | None:
    """The ``(t, base)`` base prior to hold fixed in fitting, or ``None`` to learn it.

    ``"uniform"`` gives every base the same frequency at every cycle.  ``"library"``
    gives each cycle's base composition among the ``library`` barcodes as long as the
    number of cycles.  Frequencies (from the library or an array) are floored at
    :data:`_BASE_PRIOR_FLOOR` and renormalized, so a base that is rare or absent in
    the library at a cycle can still be called there.
    """
    if isinstance(base_prior, str):
        if base_prior == "learned":
            return None
        if base_prior == "uniform":
            return np.full((n_cycles, len(labels)), 1.0 / len(labels))
        if base_prior != "library":
            raise ValueError(
                "base_prior must be 'learned', 'library', 'uniform' or an array, got "
                f"{base_prior!r}"
            )
        if library is None:
            raise ValueError("base_prior='library' needs library barcodes")
        bcs = np.unique([bc for bc in library if len(bc) == n_cycles])
        if len(bcs) == 0:
            raise ValueError(
                f"base_prior='library' needs library barcodes of length {n_cycles} "
                "(one base per cycle)"
            )
        labels = np.asarray(labels).astype(str)
        # match bases as likelihood decoding does (see _library_index)
        fold, to_label = _label_lookup(labels)
        chars = np.array(
            [[to_label.get(ch.upper() if fold else ch, "") for ch in bc] for bc in bcs]
        )  # (barcode, t)
        prior = (chars[:, :, np.newaxis] == labels).sum(axis=0).astype(float)
        if (prior.sum(axis=1) == 0).any():
            raise ValueError(
                f"Library barcodes have no bases among {list(labels)} at some cycle"
            )
    else:
        prior = np.array(base_prior, dtype=float)
        if prior.shape != (n_cycles, len(labels)):
            raise ValueError(
                f"base_prior must have shape (n_cycles, n_bases) = "
                f"({n_cycles}, {len(labels)}), got {prior.shape}"
            )
        if not np.isfinite(prior).all() or (prior < 0).any():
            raise ValueError("base_prior must be finite and non-negative")
        if (prior.sum(axis=1) == 0).any():
            raise ValueError("Every cycle of base_prior needs a positive frequency")
    prior = prior / prior.sum(axis=1, keepdims=True)
    prior = np.maximum(prior, _BASE_PRIOR_FLOOR)
    return prior / prior.sum(axis=1, keepdims=True)


def _em_n_threads(n_threads: int | None) -> int:
    """Threads for the EM: ``n_threads``, else ``SCALLOPS_EM_THREADS``, else the CPU
    count (:func:`scallops.utils._cpu_count`, which honors ``SCALLOPS_CPU_COUNT``)."""
    if n_threads is None:
        import os

        from scallops.utils import _cpu_count

        env = os.environ.get("SCALLOPS_EM_THREADS")
        n_threads = int(env) if env else _cpu_count()
    return max(1, int(n_threads))


# CPU slots shared by fits run at the same time (see _em_slot), or None
_EM_SLOTS: ContextVar[threading.BoundedSemaphore | None] = ContextVar(
    "_EM_SLOTS", default=None
)


@contextmanager
def _em_slot(slots: threading.BoundedSemaphore) -> Iterator[None]:
    """Run the body holding one of ``slots``, letting :func:`_em_parallel` borrow
    the free ones.

    Fits run at the same time (the candidates of :func:`_select_fit_peak_quantile`
    and :func:`_search_phasing`) each run in one, so together they never use more
    threads than there are slots, and a fit's EM blocks run on any slots the others
    leave free rather than on a fixed share.
    """
    slots.acquire()
    token = _EM_SLOTS.set(slots)
    try:
        yield
    finally:
        _EM_SLOTS.reset(token)
        slots.release()


def _em_parallel(fn: Callable, items: Sequence, n_threads: int) -> list:
    """``fn`` over ``items`` on up to ``n_threads`` threads, results in order.

    Within :func:`_em_slot`, the calling thread (which holds a slot) works on the
    items too, and each helper thread works only while it holds a free slot.
    """
    if n_threads <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    slots = _EM_SLOTS.get()
    if slots is None:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(min(n_threads, len(items))) as pool:
            return list(pool.map(fn, items))
    results: list = [None] * len(items)
    errors: list[BaseException] = []
    lock = threading.Lock()
    todo = iter(range(len(items)))
    done = threading.Event()

    def work() -> None:
        while not errors:
            with lock:
                i = next(todo, None)
            if i is None:
                return
            try:
                results[i] = fn(items[i])
            except BaseException as e:
                errors.append(e)

    def helper() -> None:
        while not done.is_set():
            if slots.acquire(timeout=0.005):
                try:
                    work()
                finally:
                    slots.release()
                return

    helpers = [
        threading.Thread(target=helper, daemon=True)
        for _ in range(min(n_threads, len(items)) - 1)
    ]
    for h in helpers:
        h.start()
    work()  # returns once every item has been taken
    done.set()
    for h in helpers:
        h.join()
    if errors:
        raise errors[0]
    return results


def _em_map(fn: Callable, n: int, n_threads: int) -> list:
    """``fn(slice)`` over blocks of :data:`_EM_BLOCK_READS` of ``n`` reads, in order.

    NumPy releases the GIL in the ufuncs, reductions and matrix products the EM is
    made of, so blocks run in parallel on threads (:func:`_em_parallel`); each
    block's arrays are small enough to stay in cache.
    """
    blocks = [
        slice(i, min(i + _EM_BLOCK_READS, n)) for i in range(0, n, _EM_BLOCK_READS)
    ]
    return _em_parallel(fn, blocks, n_threads)


def _em_run(
    u: NDArray,
    E: NDArray,
    model: dict,
    n_iter: int,
    tol: float,
    var_floor: float,
    tied: bool,
    anneal: bool,
    full: bool = False,
    fixed_w: NDArray | None = None,
    n_threads: int | None = None,
    fixed_pi: NDArray | None = None,
) -> tuple[dict, float]:
    """EM for the encoding-structured mixture from one starting point.

    With ``full``, each base has a full covariance across channels (this overrides
    ``tied``); otherwise, with ``tied``, each channel has one on and one off state
    shared across bases, and without it each base has its own parameters per channel.
    Parameters are weighted by the inlier probability of each value, so outliers barely
    move them.  With ``fixed_w`` (``(read, t, base)``, e.g. one-hot labels from
    whitelist-matched reads), the base posteriors are held fixed; the state parameters,
    their inlier weights and (without ``fixed_pi``) the base prior are re-estimated from
    them.  With ``fixed_pi`` (``(t, base)``), the base prior is held at it instead of
    being re-estimated from the posteriors.

    Each iteration is a sum over reads, so it runs on blocks of reads in parallel
    (``n_threads``, see :func:`_em_n_threads`) and the blocks' sufficient statistics
    are added in float64; results match a single pass up to floating-point rounding.
    """
    model = {
        k: np.array(v, dtype=float) if isinstance(v, np.ndarray) else v
        for k, v in model.items()
    }
    model["encoding"] = E
    on = E > 0
    tied = tied and not full
    n_threads = _em_n_threads(n_threads)
    n = len(u)
    if tied:
        # one on and one off state per channel: work on (read, t, c) arrays
        vals = _em_tied_values(u)
        mu_on, sd_on, mu_off, sd_off = _em_tied_params(model)
        model["mu"] = np.where(on, mu_on, mu_off)
        model["sd"] = np.where(on, sd_on, sd_off)
    else:
        val, valid = _em_values(u, E)
        if full:
            fixed = _em_joint_fixed(val, valid, E)
    Ed = E.astype(u.dtype)
    n_anneal = max(1, n_iter // 4) if anneal else 0
    prev = -np.inf
    ll = -np.inf
    for it in range(n_iter):
        beta = min(1.0, 0.5 + 0.5 * it / n_anneal) if n_anneal else 1.0
        log_pi = np.log(model["pi"]).astype(u.dtype)[np.newaxis]

        def e_step(s: slice) -> dict:
            """Posteriors of a block of reads and its sufficient statistics."""
            if tied:
                log_p, inl_on, inl_off = _em_tied_logpdf(
                    u[s], model, tuple(v[s] for v in vals)
                )
            elif full:
                log_p, inlier, tau = _em_joint_logpdf(
                    u[s], model, val[s], valid[s], tuple(f[s] for f in fixed)
                )
            else:
                log_p, inlier = _em_channel_logpdf(u[s], model, val[s], valid[s])
                log_p = log_p.sum(axis=-1)
            L = log_p + log_pi
            lse, post = _em_logsumexp_softmax(L)
            if fixed_w is not None:
                w = fixed_w[s]
            elif beta == 1.0:
                w = post
            else:
                w = softmax(beta * L, axis=-1)
            out = {"lse": lse.sum(dtype=float)}
            out["w"] = w.sum(axis=0, dtype=float)  # (t, base)
            if full:
                w_in = w * inlier  # (read, t, base)
                wb = w_in * tau
                out["tot"] = wb.sum(axis=(0, 1), dtype=float)
                out["sx"] = np.einsum("ntb,ntbc->bc", wb, val[s], dtype=float)
                out["n_b"] = w_in.sum(axis=(0, 1), dtype=float)
                out["wb"] = wb  # kept for the covariance pass
            elif tied:
                val_on, _, val_off = (v[s] for v in vals)
                for name, M, v_s, inl in (
                    ("on", Ed, val_on, inl_on),
                    ("off", 1 - Ed, val_off, inl_off),
                ):
                    out[name] = _em_tied_stats(
                        np.ascontiguousarray(w), M, v_s, np.ascontiguousarray(inl)
                    )
            else:
                wc = w[..., np.newaxis] * inlier  # (read, t, base, c)
                out["sw"] = wc.sum(axis=(0, 1), dtype=float)
                out["sx"] = np.einsum("ntbc,ntbc->bc", wc, val[s], dtype=float)
                out["sxx"] = np.einsum(
                    "ntbc,ntbc,ntbc->bc", wc, val[s], val[s], dtype=float
                )
            return out

        res = _em_map(e_step, n, n_threads)
        ll = float(sum(r["lse"] for r in res) / (n * u.shape[1]))  # per cycle
        if beta == 1.0 and abs(ll - prev) < tol * max(1.0, abs(prev)):
            break
        prev = ll if beta == 1.0 else -np.inf
        if fixed_pi is None:
            pi: NDArray = sum(r["w"] for r in res) / n + 1e-6
            model["pi"] = pi / pi.sum(axis=1, keepdims=True)
        else:
            model["pi"] = fixed_pi
        if full:
            # ECM for a t mixture with an outlier component: the base's inlier
            # responsibility w * inlier weights everything; the t weight tau enters
            # the mean and the covariance's sum but not its count
            tot: NDArray = sum(r["tot"] for r in res) + 1e-12
            mu = sum(r["sx"] for r in res) / tot[:, np.newaxis]
            n_b: NDArray = sum(r["n_b"] for r in res) + 1e-12
            mu32 = mu.astype(val.dtype)

            def cov_step(s: slice) -> NDArray:
                wb = res[s.start // _EM_BLOCK_READS]["wb"]
                return _em_weighted_cov(val[s], mu32, np.ascontiguousarray(wb))

            covs = _em_map(cov_step, n, n_threads)
            cov = sum(covs) / n_b[:, None, None]
            cov += var_floor * np.eye(val.shape[-1])
            model["mu"], model["cov"] = mu, cov
            model["sd"] = np.sqrt(np.diagonal(cov, axis1=-2, axis2=-1))
            continue
        if tied:  # pool on states and off states across bases, per channel
            mu = np.zeros(E.shape)
            var = np.zeros(E.shape)
            for state, name in ((on, "on"), (~on, "off")):
                n_s = sum(r[name][0] for r in res) + 1e-12
                m_s = sum(r[name][1] for r in res) / n_s
                var_s = sum(r[name][2] for r in res) / n_s - m_s**2
                mu = np.where(state, m_s, mu)
                var = np.where(state, var_s, var)
        else:
            sw = sum(r["sw"] for r in res)
            mu = sum(r["sx"] for r in res) / (sw + 1e-12)
            var = sum(r["sxx"] for r in res) / (sw + 1e-12) - mu**2
        model["mu"] = mu
        model["sd"] = np.sqrt(np.maximum(var, var_floor))
    return model, ll


def _em_posterior(x: NDArray, model: dict, n_rescale: int) -> NDArray:
    """Posterior P(base | signal) with per-read levels refined from the model.

    :param x: ``(read, t, c)`` intensities corrected for crosstalk, per-cycle gain
        and carryover (see :func:`_em_correct`).
    :return: ``(read, t, base)`` posterior.
    """
    return _em_posterior_signal(x, model, n_rescale)[0]


def _em_map_reads(
    fn: Callable[[slice], tuple[NDArray, ...]], n: int, n_threads: int | None
) -> tuple[NDArray, ...]:
    """``fn(slice)``, which returns per-read arrays, over blocks of ``n`` reads in
    parallel (:func:`_em_map`), concatenated.  Each read is computed on its own, so
    the result does not depend on the blocks or ``n_threads``."""
    n_threads = _em_n_threads(n_threads)
    if n_threads == 1 or n <= _EM_BLOCK_READS:
        return fn(slice(0, n))
    res = _em_map(fn, n, n_threads)
    return tuple(np.concatenate(parts) for parts in zip(*res))


def _em_posterior_signal(
    x: NDArray, model: dict, n_rescale: int, n_threads: int | None = 1
) -> tuple[NDArray, NDArray]:
    """:func:`_em_posterior`, also returning the normalized signal ``u``, on blocks
    of reads in parallel (``n_threads``, see :func:`_em_n_threads`; 1 by default,
    for callers that already run in parallel)."""
    post, u = _em_map_reads(
        lambda sl: _em_posterior_signal_block(x[sl], model, n_rescale),
        len(x),
        n_threads,
    )
    return post, u


def _em_refine_levels(
    x: NDArray,
    model: dict,
    b: NDArray,
    s: NDArray,
    b0: NDArray,
    s0: NDArray,
    n_threads: int | None,
) -> tuple[NDArray, NDArray]:
    """One round of per-read level refinement: each read's ``(b, s)`` re-estimated
    from the posteriors of ``model`` at its current levels, on blocks of reads in
    parallel."""
    E = model["encoding"]

    def block(sl: slice) -> tuple[NDArray, NDArray]:
        post = softmax(
            _em_log_posterior(_em_signal(x[sl], b[sl], s[sl]), model), axis=-1
        )
        if model.get("read_scale", "channel") == "shared":
            return _em_update_amplitude(x[sl], post, model, b0[sl], s0[sl], model["n0"])
        return _em_update_levels(
            x[sl], post @ E, b0[sl], s0[sl], model["S"], model["n0"], model["min_gap"]
        )

    b, s = _em_map_reads(block, len(x), n_threads)
    return b, s


def _em_posterior_signal_block(
    x: NDArray, model: dict, n_rescale: int
) -> tuple[NDArray, NDArray]:
    """:func:`_em_posterior`, also returning the normalized signal ``u``.

    :return: ``(post, u)``: ``(read, t, base)`` posterior and ``(read, t, c)``
        signal at the final per-read levels.
    """
    E = model["encoding"]
    b0, s0 = _em_initial_levels(
        x.astype(float, copy=False),
        model["S"],
        model["min_snr"],
        model["min_gap"],
        model["k_low"],
    )
    b, s = b0, s0
    for it in range(n_rescale + 1):
        u = _em_signal(x, b, s)
        post = softmax(_em_log_posterior(u, model), axis=-1)
        if it < n_rescale:
            if model.get("read_scale", "channel") == "shared":
                b, s = _em_update_amplitude(x, post, model, b0, s0, model["n0"])
            else:
                b, s = _em_update_levels(
                    x, post @ E, b0, s0, model["S"], model["n0"], model["min_gap"]
                )
    return post, u


def _adjacent_cycles(cycles: Sequence[int] | NDArray) -> NDArray:
    """Whether each cycle follows the previous one, ``(t - 1,)``.

    Cycles that are not consecutive (a cycle that was not imaged) carry nothing
    over between them.  Cycle labels that cannot be converted to integers are taken
    as consecutive (floats are truncated).
    """
    cycles = np.asarray(cycles)
    try:
        return np.diff(cycles.astype(int)) == 1
    except (TypeError, ValueError):
        return np.ones(max(len(cycles) - 1, 0), dtype=bool)


def _check_phasing(phasing: Sequence[float]) -> tuple[float, float]:
    """A fixed ``phasing=(p, q)``, with negative values taken as 0.

    Negative values are noise in an estimate (e.g. from :func:`estimate_phasing`).
    ``p + q`` must be below 0.5, so that the carryover matrix keeps more of each
    cycle than it mixes in and is always invertible.

    :raises ValueError: If ``phasing`` is not two finite numbers with
        ``p + q < 0.5``.
    """
    try:
        p, q = (float(v) for v in phasing)
    except (TypeError, ValueError):
        raise ValueError(
            f"phasing must be a pair of numbers, None or 'auto', got {phasing!r}"
        ) from None
    if not (np.isfinite(p) and np.isfinite(q)):
        raise ValueError(f"phasing must be finite, got {phasing!r}")
    p, q = max(p, 0.0), max(q, 0.0)
    if p + q >= 0.5:
        raise ValueError(
            f"phasing p + q must be below 0.5 for the correction to be well defined, "
            f"got {p + q:.3g}"
        )
    return p, q


def _phasing_unmix(cycles: Sequence[int] | NDArray, p: float, q: float) -> NDArray:
    """``(t, t)`` matrix that removes first-order carryover between cycles.

    Under carryover, cycle ``t`` keeps ``1 - p - q`` of its own base and receives
    ``p`` from the base at ``t - 1`` (phasing) and ``q`` from the base at ``t + 1``
    (pre-phasing): the cycles of each channel are mixed by the tridiagonal matrix
    ``M``.  Cycles that are not consecutive (a cycle that was not imaged) are not
    mixed.  The rows of ``M`` are normalized to sum to 1 before inverting, so a
    constant background passes through unchanged (rows without a neighbor would
    otherwise sum to less than 1), and the overall scale, which the per-read levels
    absorb, is kept.

    :param cycles: Cycle numbers, e.g. the ``t`` coordinate of the spots.
    :return: ``M^{-1}``, applied to a read's ``(t, c)`` intensities as
        ``unmix @ x`` (see :func:`_apply_unmix`).
    """
    n = len(cycles)
    adjacent = _adjacent_cycles(cycles)
    M = (1 - p - q) * np.eye(n)
    M += np.diag(np.where(adjacent, p, 0.0), k=-1)
    M += np.diag(np.where(adjacent, q, 0.0), k=1)
    M /= M.sum(axis=1, keepdims=True)
    return np.linalg.inv(M)


def _apply_unmix(unmix: NDArray, x: NDArray) -> NDArray:
    """Apply :func:`_phasing_unmix` to ``(read, t, c)`` intensities."""
    return np.einsum("st,rtc->rsc", unmix, x)


def _em_on_level(model: dict) -> NDArray:
    """``(base, c)`` mean normalized signal of each base's on channels (0 if off)."""
    E = model["encoding"]
    sd = np.asarray(model["sd"], dtype=float)
    if "cov" in model:
        sd = np.sqrt(np.diagonal(np.asarray(model["cov"], dtype=float), 0, 1, 2))
    return np.where(E > 0, np.exp(np.asarray(model["mu"], dtype=float) + sd**2 / 2), 0)


def _em_carryover(
    u: NDArray, calls: NDArray, model: dict, cycles: Sequence[int] | NDArray
) -> tuple[float, float, int, int]:
    """Phasing and pre-phasing from the normalized signal and calls of a model.

    The generalization of :func:`estimate_phasing` to any encoding, on the
    normalized signal ``u``, which already has each read's background removed and
    is divided by its brightness.  For each cycle, channel and current base, the
    signal of channels fired by the previous base but not by the current or next
    base, minus the median of channels fired by none of the three, is divided by the
    previous base's on level in the channel (from the model); the median of these
    is the phasing of the group.  Pre-phasing uses the next base.  Groups are
    averaged with weights equal to their number of values, and the estimates are
    rescaled to fractions of the read's total signal, since the on level was
    measured on signal that kept ``1 - p - q`` of it.

    :param u: ``(read, t, c)`` normalized signal.
    :param calls: ``(read, t)`` base indices.
    :param cycles: Cycle numbers; a cycle's neighbor is used only if consecutive.
    :return: ``(p, q, n_p, n_q)``: the estimates (NaN without values) and the
        number of values each was estimated from.
    """
    E = model["encoding"] > 0
    level = _em_on_level(model)  # (base, c)
    n, T, C = u.shape
    adj = _adjacent_cycles(cycles)[np.newaxis, :, np.newaxis]
    on = E[calls]  # (read, t, c)
    prev = np.zeros_like(on)
    prev[:, 1:] = on[:, :-1]
    nxt = np.zeros_like(on)
    nxt[:, :-1] = on[:, 1:]
    control = ~on & ~prev & ~nxt
    # a neighbor across a gap fires nothing in its own right, and is not a control
    has_prev = np.zeros((1, T, 1), dtype=bool)
    has_prev[:, 1:] = adj
    has_next = np.zeros((1, T, 1), dtype=bool)
    has_next[:, :-1] = adj
    control &= (has_prev | (np.arange(T) == 0)[None, :, None]) & (
        has_next | (np.arange(T) == T - 1)[None, :, None]
    )
    prev &= has_prev
    nxt &= has_next
    calls_prev = np.zeros_like(calls)
    calls_prev[:, 1:] = calls[:, :-1]
    calls_next = np.zeros_like(calls)
    calls_next[:, :-1] = calls[:, 1:]

    def offset(mask: NDArray, neighbor: NDArray) -> tuple[float, int]:
        estimates: list[float] = []
        counts: list[int] = []
        for t in range(T):
            for b in range(len(E)):
                rows = calls[:, t] == b
                if not rows.any():
                    continue
                for c in range(C):
                    m = rows & mask[:, t, c]
                    ref = rows & control[:, t, c]
                    if not m.any() or not ref.any():
                        continue
                    lvl = level[neighbor[m, t], c]
                    v = (u[m, t, c] - np.median(u[ref, t, c])) / lvl
                    estimates.append(float(np.median(v)))
                    counts.append(int(m.sum()))
        if not counts:
            return np.nan, 0
        return float(np.average(estimates, weights=counts)), int(sum(counts))

    p, n_p = offset(prev & ~on & ~nxt, calls_prev)
    q, n_q = offset(nxt & ~on & ~prev, calls_next)
    scale = 1 + np.nan_to_num(p) + np.nan_to_num(q)
    return p / scale, q / scale, n_p, n_q


def _em_prepare(
    x: NDArray,
    E: NDArray,
    phi: NDArray,
    xtalk_tol: float | None,
    min_snr: float,
    min_gap: float,
    unmix: NDArray | None = None,
) -> tuple[NDArray, NDArray | None, NDArray, NDArray, NDArray, NDArray, NDArray]:
    """Crosstalk, per-cycle gain, carryover, global scale and initial levels of the
    fit reads.

    :param x: ``(read, t, c)`` raw intensities of the fit reads.
    :param phi: Fraction of bases that fire each channel.
    :param unmix: ``(t, t)`` matrix from :func:`_phasing_unmix` applied to each
        read's cycles after the gain, or ``None``.
    :return: ``(x, xtalk, gain, S, k_low, b0, s0)``: the intensities corrected for
        crosstalk (``xtalk``, ``None`` if not corrected), gain and carryover (with
        ``unmix``), the global scale,
        the number of low cycles per channel used for the background, and the
        initial per-read background and bright levels.
    """
    T, n_c = x.shape[1], x.shape[2]
    xtalk = None
    orthogonal = (E.sum(axis=1) <= 1).all() and (E.sum(axis=0) == 1).all()
    if xtalk_tol is not None and orthogonal and n_c > 1:
        w = _correct_channel_crosstalk_median(x.reshape(-1, n_c))
        resid = np.abs(w / np.diag(w)[:, np.newaxis] - np.eye(n_c)).max()
        if resid > xtalk_tol:
            logger.debug(f"Correcting residual crosstalk ({resid:.2f}) in the spots")
            xtalk = w
            x = x @ w.T
    gain = _em_cycle_gain(x)
    x = x / gain[np.newaxis]
    if unmix is not None:
        x = _apply_unmix(unmix, x)
    S = _em_global_scale(x, min_snr)
    # background from about half the cycles the encoding expects to be off
    k_low = np.maximum(1, np.floor(T * (1 - phi) / 2)).astype(int)
    b0, s0 = _em_initial_levels(x, S, min_snr, min_gap, k_low)
    return x, xtalk, gain, S, k_low, b0, s0


def _em_dominant_fraction(u: NDArray, E: NDArray) -> NDArray:
    """Fraction of cycles taken by each read's most common preliminary call.

    Each cycle is called as the encoding row nearest its normalized signal ``u``
    (``(read, t, c)``, off near 0 and on near 1), which needs no model, handles dark
    bases and bases that fire several channels, and is enough to tell reads with one
    base in nearly every cycle.

    :return: ``(read,)`` fraction of cycles.
    """
    # one base at a time, so no (read, t, base, c) array is held
    d = np.stack([((u - e) ** 2).sum(axis=-1) for e in E], axis=-1)  # (read, t, b)
    calls = d.argmin(axis=-1)  # (read, t)
    counts = (calls[..., np.newaxis] == np.arange(len(E))).sum(axis=1)
    return counts.max(axis=1) / u.shape[1]


_EM_DOMINANT_ALPHA = 0.01  # chance a random barcode is dropped as low complexity


def _em_min_dominant_count(n_t: int, n_bases: int) -> int:
    """Fewest cycles of one base that a random barcode reaches with probability at
    most :data:`_EM_DOMINANT_ALPHA`.

    Bases are taken as uniform and independent across cycles, and the chance that
    any base reaches ``k`` cycles is bounded by ``n_bases`` times the binomial tail.
    For 4 bases this is 9 of 12 cycles and 6 of 6; with 4 cycles none (one base in
    all 4 has probability 1.6 %), so ``n_t + 1`` is returned.
    """
    from scipy.stats import binom

    k = np.arange(1, n_t + 1)
    tail = n_bases * binom.sf(k - 1, n_t, 1.0 / n_bases)  # P(some base >= k cycles)
    ok = k[tail <= _EM_DOMINANT_ALPHA]
    return int(ok[0]) if len(ok) else n_t + 1


def fit_base_mixture(
    spots: xr.DataArray,
    encoding: NDArray | None = None,
    base_labels: list[str] | NDArray | None = None,
    dark_bases: list[str] | None = None,
    n_reads: int = 500_000,
    fit_peak_quantile: float | None = 0.5,
    fit_max_base_fraction: float | None = 0.7,
    n_iter: int = 200,
    n_restarts: int = 4,
    n_rescale: int = 3,
    tied: bool = False,
    covariance: Literal["full", "diag"] = "full",
    t_dof: float | None = 4.0,
    read_scale: Literal["shared", "channel"] = "shared",
    tol: float = 1e-7,
    min_snr: float = 4.0,
    min_gap: float = 0.2,
    outlier: float = 0.01,
    var_floor: float = 1e-3,
    n0: float = 1.0,
    whitelist: Sequence[str] | None = None,
    n_whitelist_rounds: int = 3,
    cycle_states: bool = False,
    xtalk_tol: float | None = 0.15,
    phasing: tuple[float, float] | Literal["auto"] | None = None,
    base_prior: Literal["learned", "library", "uniform"] | NDArray = "learned",
    library: Sequence[str] | None = None,
    seed: int = 0,
    n_threads: int | None = None,
) -> dict:
    """Fit a model of log P(signal | base), unsupervised (a whitelist is optional).

    Each read's signal is normalized as :math:`u_{c,t} = (x_{c,t} / g_{c,t} - b_c) /
    s_c`, with a per-cycle gain :math:`g_{c,t}` and a per-read background
    :math:`b_c` and bright level :math:`s_c` per channel, so on channels sit near 1
    and off channels near 0.  Channels are independent given the base, with a
    Gaussian off state and a lognormal on state (on signal varies
    multiplicatively, and a symmetric on state would put spurious density near 0,
    where it captures dark cycles):

    .. math::

        \\log P(\\mathbf{u} \\mid b) = \\sum_c \\log \\Big[(1 - \\epsilon)\\,
        f_{b,c}(u_c) + \\epsilon\\, U(u_c)\\Big], \\quad
        f_{b,c} = \\begin{cases}
            \\text{LogNormal}(\\mu_{b,c}, \\sigma_{b,c}) & E[b,c] = 1 \\\\
            \\mathcal{N}(\\mu_{b,c}, \\sigma_{b,c}) & E[b,c] = 0
        \\end{cases}

    with a small uniform outlier component :math:`U` so saturated pixels or
    misestimated read levels cannot dominate the fit.  With ``covariance="full"``
    (the default), the per-base stage instead models each base's channels jointly,
    with a full covariance in the same space (log for on channels, linear for off)
    and a multivariate t density (``t_dof``), so channels that move together for a
    base, such as both channels of a base that fires two, are modeled jointly,
    while a single wild channel only lowers the fit of every base instead of making
    the call uninformative.

    The encoding matrix ``E`` gives the structure that makes this identifiable
    without labels: fitting starts from a *tied* model in which each channel has one
    on and one off state shared across bases, and is then released to per-base
    parameters (unless ``tied``) warm-started from it.  Dark bases are the all-off
    rows of ``E`` and need no special handling or radius threshold; the dark/bright
    boundary is where the fitted posteriors cross.

    The unsupervised fit uses no whitelist or other decoder:

    * **Fit reads**: a random sample of up to ``n_reads`` reads, restricted to reads
      with ``peak`` at or above the ``fit_peak_quantile`` quantile when ``spots``
      has a ``peak`` coordinate, since low-peak spots are mostly not real reads.
    * **Low-complexity reads** (``fit_max_base_fraction``): fit reads whose most
      common preliminary call (the encoding row nearest each cycle's normalized
      signal) takes more than this fraction of cycles are dropped, and the
      crosstalk, gain and levels below are estimated again without them.  Bright
      spots that show the same base in nearly every cycle (debris, or dye that
      builds up over cycles) are not reads, but can outnumber reads among bright
      spots in sparse data and pull the base states toward themselves, merging
      two bases.
    * **Crosstalk** (``xtalk_tol``): for orthogonal encodings (each channel fired
      by exactly one base, as in 4-color or 3-color with a dark base), the
      crosstalk matrix of :func:`channel_crosstalk_matrix` (median method) is
      estimated on the fit reads.  It is applied, in fitting and calling, only when
      its largest off-diagonal term relative to the diagonal exceeds
      ``xtalk_tol``, so spots already corrected with
      :func:`apply_channel_crosstalk_matrix` are not corrected twice (which
      lowers the mapping rate).  Non-orthogonal encodings are not corrected, since
      the median method would take a base that fires several channels (2-color A)
      for crosstalk.
    * **Per-cycle gain** (:func:`_em_cycle_gain`): every cycle has a similar mix of
      bases, so a high quantile of each cycle's intensities tracks its brightness.
      Intensities are not clipped at 0, since values pushed negative by xtalk
      correction are off-state noise.
    * **Initial levels** (:func:`_em_initial_levels`): the background is the mean of
      the read's lowest cycles per channel (about half the cycles the encoding
      expects to be off), and the bright level comes from splitting the read's
      cycles into low and high groups (Otsu's method).  Brightness is shared across
      dyes (it comes mostly from spot size and amplification), so channels whose
      split is rejected get the read's amplitude times the channel's scale.
    * **Initialization** from the signal alone: a 1-D two-component mixture per
      channel and a quantile split at the expected on-fraction
      :math:`\\phi_c = \\sum_b E[b,c] / n_\\text{bases}`, plus jittered copies.
      Each is run briefly by annealed EM on a subsample of up to
      :data:`_EM_PROBE_READS` fit reads, and the one with the highest
      log-likelihood is then fit on all fit reads.
    * **Level refinement**: each read's background and bright level are re-estimated
      from the cycles the model calls off and on and the model is refit, ``n_rescale``
      times for the tied model and then ``max(1, n_rescale)`` times for the per-base
      model (unless ``tied``).  With ``read_scale="shared"`` (the default), the bright
      level is one amplitude per read times each channel's scale, estimated relative to
      each base's fitted on-state mean (:func:`_em_update_amplitude`), so a channel
      fired by several bases with different dye brightness is normalized the same way
      whatever else the read contains; ``"channel"`` estimates it per channel
      (:func:`_em_update_levels`).  Calls repeat the same refinement per read, so they
      do not depend on Dask chunking.
    * **Carryover** (``phasing``): signal carried over from the neighboring cycles,
      by phasing (molecules a cycle behind), pre-phasing (a cycle ahead) or dye
      left over from incomplete cleavage.  Under first-order carryover, cycle
      :math:`t` keeps :math:`1 - p - q` of its base's signal and receives
      :math:`p` of the previous cycle's and :math:`q` of the next cycle's, so each
      channel's cycles are mixed by a tridiagonal matrix :math:`M`.  With
      ``phasing``, every read is multiplied by :math:`M^{-1}` after the gain, in
      fitting and calling (cycles that are not consecutive, such as either side of
      a cycle that was not imaged, are not mixed).  With ``phasing="auto"``, a
      model is fit without correction, ``p`` and ``q`` are estimated from its calls
      on the fit reads, and the model is fit again on corrected spots; this is
      repeated once more on what is left (see :func:`_fit_base_mixture_phasing`).
      A correction that leaves more than a tenth fewer fit reads called
      confidently in every cycle is undone, which happens when the fit reads are
      mostly not reads.

    :param spots: Spots DataArray with dims ``(read, t, c)``, with or without xtalk
        correction (see ``xtalk_tol``).
    :param encoding: ``(n_bases, n_channels)`` binary encoding matrix.  All-zero
        rows indicate dark bases.  Rows must be distinct.  Defaults to one base per
        channel, labeled by ``spots.c``.
    :param base_labels: Base labels of length ``n_bases``, required with
        ``encoding``.
    :param dark_bases: Shorthand for 1:1 channel→base chemistry with named dark
        bases, via :func:`make_encoding`.
    :param n_reads: Number of reads sampled to fit the model.
    :param fit_peak_quantile: Fit only on reads whose ``peak`` is at or above this
        quantile (``None`` to use all reads).
    :param fit_max_base_fraction: Drop fit reads whose most common preliminary call
        takes more than this fraction of cycles (``None`` to keep them).  The
        default, 0.7, drops reads with one base in 9 or more of 12 cycles.  Reads
        are dropped only if a uniformly random barcode has that many cycles of
        one base with probability at most 1 %, so with few cycles the cutoff is
        higher than this fraction (with 4 bases: all 6 of 6 cycles, and with 4 or
        fewer cycles none are dropped).  Nothing is dropped (a warning is logged) if
        fewer than ``max(10 * n_bases, 100)`` fit reads would remain.  This affects
        only the fit; every read is called.
    :param n_iter: Maximum EM iterations per fit.
    :param n_restarts: Number of starting points for the tied model (at least the
        mixture and quantile starts; the rest are jittered copies).  The restarts
        run in parallel as tasks on the current Dask scheduler, so peak memory grows
        with the number running at once.
    :param n_rescale: Rounds of per-read level refinement: in fitting, ``n_rescale``
        for the tied model, then ``max(1, n_rescale)`` for the per-base model (unless
        ``tied``); in calling, ``n_rescale``.
    :param tied: Keep one on and one off state per channel shared across bases
        instead of releasing to per-base parameters.
    :param covariance: ``"full"`` to model each base's channels jointly in the
        per-base stage, or ``"diag"`` for channels independent given the base.
    :param t_dof: Degrees of freedom of the multivariate t used with
        ``covariance="full"``; ``None`` for a Gaussian.
    :param read_scale: ``"shared"`` for one amplitude per read across channels, or
        ``"channel"`` for a bright level per read and channel.
    :param tol: Change in mean log-likelihood at which EM stops, relative to its
        magnitude when that exceeds 1.
    :param min_snr: Minimum gap between a read's low and high groups, in units of
        their pooled standard deviation, for a channel to count as on in the read.
    :param min_gap: Minimum gap, as a fraction of the read's expected bright level,
        for a channel to count as on in the read; with ``read_scale="channel"``, it
        also floors refined bright levels at ``min_gap`` times the channel's global
        scale.
    :param outlier: Weight :math:`\\epsilon` of the uniform outlier component.
    :param var_floor: Minimum variance of each state (added to the diagonal of each
        full covariance).
    :param n0: Pseudo-cycles shrinking refined per-read levels toward the initial
        levels.
    :param whitelist: Optional barcode whitelist.  After the unsupervised fit, the
        model is refit ``n_whitelist_rounds`` times on the fit reads whose calls
        match it, holding their calls fixed: those calls are correct by
        construction, so they act as labeled training data.  Only barcodes as long
        as the number of cycles are used.  ``None`` (default) fits without labels.
    :param n_whitelist_rounds: Number of refits on whitelist-matched reads.
    :param cycle_states: After the whitelist refits, refit the base states of each
        cycle on its own, on the whitelist-matched fit reads with their calls held
        fixed, and call each cycle with its own states (``cycle_states`` in the
        model): the states can then follow changes over cycles that the per-cycle
        gain and per-read levels miss, such as a channel's off level in the first
        cycle.  Each cycle's states are refit from the shared states, on signal
        normalized with levels refined using the shared states; a base called by
        fewer than :data:`_CYCLE_STATE_MIN_BASE_READS` matched reads at a cycle keeps
        its shared state.  In calling (and in estimating carryover after them), the
        posteriors that refine each read's levels use the per-cycle states; only the
        reference on levels (in :func:`_em_update_amplitude` and
        :func:`_em_carryover`) come from the shared states.  Needs ``whitelist``
        (and is skipped, with a warning, with fewer than
        :data:`_CYCLE_STATES_MIN_READS` matched reads); not with ``tied``.
    :param xtalk_tol: Largest off-diagonal term of the estimated crosstalk correction
        matrix (as from :func:`channel_crosstalk_matrix`), relative to its diagonal,
        that is left uncorrected; ``None`` to never correct.  Ignored for non-orthogonal
        encodings.
    :param phasing: Carryover to correct (see **Carryover**): ``(p, q)``, the
        fractions of a read's signal carried over from the previous cycle
        (phasing) and the next cycle (pre-phasing), ``"auto"`` to estimate them,
        or ``None`` (default) for no correction (:func:`decode_mixture` also takes
        ``"search"``).  Negative values are taken as 0, and ``p + q`` must be below
        0.5.  A model that corrects carryover can only call spots with the cycles it
        was fit on.  Fitting with ``"auto"`` takes about three times as long.
    :param base_prior: Per-cycle base frequencies ``pi`` used in fitting and calling:
        ``"learned"`` (default) to estimate them by EM, ``"uniform"`` to hold every
        base at the same frequency, ``"library"`` to hold them at each cycle's base
        composition among the ``library`` barcodes, or an array of shape
        ``(n_cycles, n_bases)`` (bases in ``base_labels`` order) to hold them at.
        Library and array frequencies are normalized per cycle, floored at 1 % and
        renormalized, so a base absent from the library at a cycle can still be
        called.  A fixed prior keeps a fit from learning a collapse or drifting toward
        the most common base (see **Base prior** in :func:`decode_mixture`).
    :param library: Barcodes for ``base_prior="library"``; only those as long as the
        number of cycles are used.  Defaults to ``whitelist``.
    :param seed: Random seed for read sampling and jitter.
    :param n_threads: Threads for each EM fit on all fit reads (blocks of reads are
        processed in parallel); ``None`` for ``SCALLOPS_EM_THREADS`` or the CPU count.
        The restarts, run briefly on a subsample, use one thread each since they
        already run in parallel.  Results do not depend on it beyond floating-point
        rounding.
    :return: Model dict with per-base, per-channel ``mu`` and ``sd`` (log space for
        on states), per-base ``cov`` and ``t_dof`` with ``covariance="full"`` and
        ``tied=False``, ``tied``, with ``cycle_states`` each cycle's states
        ``cycle_states`` (a list of per-cycle ``mu``, ``sd``, ``cov`` and
        ``outlier``), per-cycle base frequencies ``pi`` ``(t, base)`` and how they
        were set, ``base_prior`` (``"learned"``, ``"uniform"``, ``"library"`` or
        ``"fixed"``), the
        crosstalk correction matrix ``xtalk`` applied to the spots (``None`` if not
        corrected), the corrected carryover ``phasing`` (``(p, q)`` or ``None``) and
        its matrix ``unmix`` (:math:`M^{-1}`), the ``cycles`` it was fit on
        (``spots.t``), with ``phasing="auto"`` the estimates of every round in
        ``phasing_estimate``, the per-cycle ``gain``, level parameters ``S``,
        ``k_low``, ``min_snr``, ``min_gap``, ``n0``, ``n_rescale``, ``read_scale``,
        ``outlier``, the ``encoding`` and ``base_labels``, the mean per-cycle
        log-likelihood ``loglik`` of the last fit (with ``whitelist``, of the last
        refit, on the matched reads with their calls fixed), and the number of
        whitelist-matched fit reads per refit, ``n_whitelist_matched``.
    """
    from sklearn.mixture import GaussianMixture

    if isinstance(fit_peak_quantile, str):
        raise ValueError(
            f"fit_peak_quantile={fit_peak_quantile!r} is only supported by "
            "decode_mixture, which has the barcodes to choose it with"
        )
    if cycle_states and (whitelist is None or tied):
        raise ValueError(
            "cycle_states needs a whitelist (the cycles' states are refit on "
            "whitelist-matched reads) and per-base states (tied=False)"
        )
    if isinstance(phasing, str):
        if phasing == "search":
            raise ValueError(
                "phasing='search' is only supported by decode_mixture, which has the "
                "barcodes to score carryover with"
            )
        if phasing != "auto":
            raise ValueError(f"phasing must be a pair, None or 'auto', got {phasing!r}")
        args = {k: v for k, v in locals().items() if k != "GaussianMixture"}
        return _fit_base_mixture_phasing(args)
    if phasing is not None:
        phasing = _check_phasing(phasing)
    E, labels = _resolve_encoding(spots, encoding, base_labels, dark_bases)
    if len(np.unique(E, axis=0)) != len(E):
        raise ValueError(
            "Rows of the encoding must be distinct; identical rows (e.g. several "
            "dark bases) cannot be told apart"
        )
    B, n_c = E.shape
    phi = E.sum(axis=0) / B

    sp = _em_fit_sample(spots, fit_peak_quantile, n_reads, seed)
    # not clipped at 0: values pushed negative by xtalk correction are off-state
    # noise, and clipping them would pile them into a spike the off state collapses on
    x = np.asarray(sp, dtype=float)
    T = x.shape[1]
    fixed_pi = _fixed_base_prior(
        base_prior, whitelist if library is None else library, labels, T
    )
    unmix = None
    if phasing is not None:
        unmix = _phasing_unmix(spots.t.values, *phasing)
    x, xtalk, gain, S, k_low, b0, s0 = _em_prepare(
        x, E, phi, xtalk_tol, min_snr, min_gap, unmix
    )
    if fit_max_base_fraction is not None:
        dominant = _em_dominant_fraction(_em_signal(x, b0, s0), E)
        # with few cycles a fixed fraction would drop many real reads, so a read
        # is dropped only when random barcodes rarely have that many of one base
        min_count = _em_min_dominant_count(T, B)
        keep = (dominant <= fit_max_base_fraction) | (np.rint(dominant * T) < min_count)
        n_drop = int((~keep).sum())
        if n_drop and keep.sum() >= max(10 * B, 100):
            logger.debug(
                f"Dropping {n_drop:,} of {len(keep):,} fit reads with one base in "
                f"more than {fit_max_base_fraction:.0%} of cycles"
            )
            x, xtalk, gain, S, k_low, b0, s0 = _em_prepare(
                np.asarray(sp, dtype=float)[keep],
                E,
                phi,
                xtalk_tol,
                min_snr,
                min_gap,
                unmix,
            )
        elif n_drop:
            logger.warning(
                f"{n_drop:,} of {len(keep):,} fit reads have one base in more than "
                f"{fit_max_base_fraction:.0%} of cycles; too few would be left, so "
                "they are kept"
            )
    s = s0
    # float32 from here on: the EM works on (read, t, base, c) arrays, and halving
    # them halves its memory and bandwidth; sums accumulate in float64
    x = x.astype(np.float32)
    u = _em_signal(x, b0, s)

    # Starting points for the tied model, from the signal alone
    rng = np.random.default_rng(seed)

    gm = np.zeros((4, n_c))  # rows: m, z, s_on, s_off
    qt = np.zeros((4, n_c))
    for c in range(n_c):
        v = u[..., c].ravel().astype(float)
        v_fit = rng.choice(v, size=min(len(v), 20_000), replace=False)
        v_fit = v_fit.astype(float)[:, np.newaxis]
        g2 = GaussianMixture(2, random_state=seed).fit(v_fit)
        g1 = GaussianMixture(1, random_state=seed).fit(v_fit)
        if g2.bic(v_fit) >= g1.bic(v_fit):
            logger.warning(
                f"Channel {spots.c.values[c]} does not look bimodal; on and off "
                "states may be hard to separate"
            )
        off, on = np.argsort(g2.means_.ravel())
        sd = np.sqrt(g2.covariances_.ravel())
        gm[:, c] = g2.means_[on, 0], g2.means_[off, 0], sd[on], sd[off]
        cut = np.quantile(v, 1 - phi[c]) if phi[c] > 0 else np.inf
        hi, lo = v[v > cut], v[v <= cut]
        qt[:, c] = (
            hi.mean() if len(hi) else 1.0,
            lo.mean(),
            hi.std() if len(hi) > 1 else 0.3,
            lo.std(),
        )
    starts = [gm, qt]
    for i in range(max(0, n_restarts - 2)):
        jitter = rng.uniform([[0.9], [0.9], [0.8], [0.8]], [[1.1], [1.1], [1.2], [1.2]])
        starts.append(starts[i % 2] * jitter)

    def tied_model(p: NDArray) -> dict:
        m, z, s_on, s_off = p
        # on states are lognormal: match the linear-space mean and sd
        m = np.maximum(m, 0.05)
        s_log = np.sqrt(np.log1p((s_on / m) ** 2))
        m_log = np.log(m) - s_log**2 / 2
        return {
            "mu": E * m_log + (1 - E) * z,
            "sd": np.sqrt(np.maximum((E * s_log + (1 - E) * s_off) ** 2, var_floor)),
            "pi": np.full((T, B), 1.0 / B) if fixed_pi is None else fixed_pi,
            "outlier": outlier,
            "encoding": E,
        }

    # The restarts are independent.  Each is run briefly on a subsample as a task on
    # the current dask scheduler, and only the best is continued on all fit reads,
    # so the full-size arrays exist once instead of once per restart.
    starts = starts[: max(n_restarts, 2)]
    n_probe = min(len(u), _EM_PROBE_READS)
    u_probe = u
    if n_probe < len(u):
        u_probe = u[np.sort(rng.choice(len(u), n_probe, replace=False))]
    n_probe_iter = max(5, n_iter // 4)
    from distributed import get_client

    try:  # send the probe reads to the workers once, rather than in the graph
        u_task = get_client().scatter(u_probe, broadcast=True, hash=False)
    except ValueError:  # no distributed client
        u_task = None
    if u_task is None and _EM_SLOTS.get() is not None:
        # one of several quick fits (_run_quick_fits): borrow their free CPU slots
        fits = _em_parallel(
            lambda p: _em_run(
                u_probe,
                E,
                tied_model(p),
                n_probe_iter,
                tol,
                var_floor,
                tied=True,
                anneal=True,
                n_threads=1,
                fixed_pi=fixed_pi,
            ),
            starts,
            len(starts),
        )
    else:
        if u_task is None:
            u_task = delayed(u_probe)  # one graph node shared by every restart
        em_run = delayed(_em_run, pure=True)
        fits = dask.compute(
            *[
                em_run(
                    u_task,
                    E,
                    tied_model(p),
                    n_probe_iter,
                    tol,
                    var_floor,
                    tied=True,
                    anneal=True,
                    n_threads=1,  # the restarts already run in parallel
                    fixed_pi=fixed_pi,
                )
                for p in starts
            ]
        )
    best, best_ll = max(
        fits, key=lambda fit: fit[1] if np.isfinite(fit[1]) else -np.inf
    )
    best, best_ll = _em_run(
        u,
        E,
        best,
        n_iter,
        tol,
        var_floor,
        tied=True,
        anneal=False,
        n_threads=n_threads,
        fixed_pi=fixed_pi,
    )
    best.update(
        encoding=E,
        S=S,
        gain=gain,
        xtalk=xtalk,
        phasing=phasing,
        unmix=unmix,
        cycles=np.asarray(spots.t.values),
        min_snr=min_snr,
        min_gap=min_gap,
        n0=n0,
        read_scale=read_scale,
        k_low=k_low,
    )

    # Refine per-read levels from the model and refit; then
    # release to per-base parameters
    stages = [True] * n_rescale + ([] if tied else [False] * max(1, n_rescale))
    b = b0
    for stage_tied in stages:
        b, s = _em_refine_levels(x, best, b, s, b0, s0, n_threads)
        if read_scale == "shared":
            # the overall scale is shared with the on-state means: pin its median
            shift = np.median(np.log(s / best["S"])) - np.median(np.log(s0 / best["S"]))
            s = s * np.exp(-shift)
        full = covariance == "full" and not stage_tied
        params = {k: best[k] for k in ("mu", "sd", "pi", "outlier")}
        if full:
            params["cov"] = best.get(
                "cov", np.stack([np.diag(v**2) for v in best["sd"]])
            )
            params["t_dof"] = t_dof
        refit, best_ll = _em_run(
            _em_signal(x, b, s),
            E,
            params,
            n_iter,
            tol,
            var_floor,
            tied=stage_tied,
            anneal=False,
            full=full,
            n_threads=n_threads,
            fixed_pi=fixed_pi,
        )
        best.update(refit)

    best.update(
        base_labels=labels,
        loglik=best_ll,
        n_rescale=n_rescale,
        tied=tied,
        base_prior=base_prior if isinstance(base_prior, str) else "fixed",
    )

    # Optionally refit on reads whose calls match the whitelist: their calls are
    # correct by construction, so they serve as labeled training data
    best["n_whitelist_matched"] = []
    if whitelist is not None:
        wl = {bc for bc in whitelist if len(bc) == T}
        if not wl:
            logger.warning(f"No whitelist barcodes of length {T}; fitting unsupervised")
        for _ in range(n_whitelist_rounds if wl else 0):
            post, u = _em_posterior_signal(x, best, n_rescale, n_threads)
            idx = post.argmax(axis=-1)
            matched = np.isin(_calls_to_strings(labels, idx), np.array(list(wl)))
            best["n_whitelist_matched"].append(int(matched.sum()))
            if matched.sum() < 10:
                logger.warning("Too few whitelist matches to refit on; stopping")
                break
            fixed_w = np.eye(B)[idx[matched]]  # (read, t, base) one-hot
            full = covariance == "full" and not tied
            params = {k: best[k] for k in ("mu", "sd", "pi", "outlier")}
            if full:
                params["cov"] = best.get(
                    "cov", np.stack([np.diag(v**2) for v in best["sd"]])
                )
                params["t_dof"] = t_dof
            refit, best_ll = _em_run(
                u[matched],
                E,
                params,
                n_iter,
                tol,
                var_floor,
                tied=tied,
                anneal=False,
                full=full,
                fixed_w=fixed_w,
                n_threads=n_threads,
                fixed_pi=fixed_pi,
            )
            best.update(refit)
        best["loglik"] = best_ll
        if cycle_states and wl:
            post, u = _em_posterior_signal(x, best, n_rescale, n_threads)
            idx = post.argmax(axis=-1)
            matched = np.isin(_calls_to_strings(labels, idx), np.array(list(wl)))
            if matched.sum() < _CYCLE_STATES_MIN_READS:
                logger.warning(
                    f"Only {int(matched.sum()):,} whitelist-matched fit reads; "
                    "keeping the base states shared by all cycles"
                )
            else:
                best["cycle_states"] = _fit_cycle_states(
                    u[matched],
                    idx[matched],
                    best,
                    full=covariance == "full",
                    n_iter=n_iter,
                    tol=tol,
                    var_floor=var_floor,
                    t_dof=t_dof,
                    n_threads=n_threads,
                    fixed_pi=fixed_pi,
                )
    return best


_CYCLE_STATES_MIN_READS = 1000  # whitelist-matched fit reads to fit cycle states


def _fit_cycle_states(
    u: NDArray,
    calls: NDArray,
    model: dict,
    full: bool,
    n_iter: int,
    tol: float,
    var_floor: float,
    t_dof: float | None,
    n_threads: int | None,
    fixed_pi: NDArray | None,
) -> list[dict]:
    """Each cycle's base states, refit from ``model``'s shared states on that cycle's
    normalized signal ``u`` ``(read, t, c)`` with the ``calls`` ``(read, t)`` held
    fixed.  A base called by fewer than :data:`_CYCLE_STATE_MIN_BASE_READS` reads at
    a cycle keeps its shared state (see ``cycle_states`` in
    :func:`fit_base_mixture`).
    """
    E = model["encoding"]
    B = len(E)
    params = {k: model[k] for k in ("mu", "sd", "outlier")}
    if full:
        params["cov"] = model.get("cov", np.stack([np.diag(v**2) for v in model["sd"]]))
        params["t_dof"] = t_dof
    states = []
    for t in range(u.shape[1]):
        refit, _ = _em_run(
            u[:, [t]],
            E,
            {**params, "pi": model["pi"][[t]]},
            n_iter,
            tol,
            var_floor,
            tied=False,
            anneal=False,
            full=full,
            fixed_w=np.eye(B)[calls[:, [t]]],
            n_threads=n_threads,
            fixed_pi=None if fixed_pi is None else fixed_pi[[t]],
        )
        # a base called by few matched reads at this cycle has no data to refit
        # from: keep its shared state rather than a degenerate one
        sparse = np.bincount(calls[:, t], minlength=B) < _CYCLE_STATE_MIN_BASE_READS
        state = {k: refit[k] for k in ("mu", "sd", "cov", "outlier") if k in refit}
        if sparse.any():
            for k in ("mu", "sd", "cov"):
                if k in state:
                    state[k] = np.where(
                        sparse.reshape((B,) + (1,) * (state[k].ndim - 1)),
                        params[k],
                        state[k],
                    )
        states.append(state)
    return states


_CYCLE_STATE_MIN_BASE_READS = 50  # matched reads of a base to refit it at a cycle


def _em_fit_sample(
    spots: xr.DataArray,
    fit_peak_quantile: float | None,
    n_reads: int,
    seed: int,
) -> NDArray:
    """``(read, t, c)`` intensities of the fit reads of :func:`fit_base_mixture`."""
    candidates = np.arange(spots.sizes["read"])
    has_peak = "peak" in spots.coords
    if fit_peak_quantile is not None and has_peak:
        peak = np.asarray(spots["peak"].values)
        candidates = np.flatnonzero(peak >= np.quantile(peak, fit_peak_quantile))
    rs = random.Random(seed)
    sample = np.sort(rs.sample(list(candidates), min(n_reads, len(candidates))))
    sp = spots.isel(read=sample).data
    if isinstance(sp, da.Array):
        sp = sp.compute()
    return np.asarray(sp)


def _em_correct(x: NDArray, model: dict) -> NDArray:
    """Raw ``(read, t, c)`` intensities corrected as the model's fit reads were:
    crosstalk, per-cycle gain and carryover."""
    x = np.asarray(x, dtype=float)
    if model.get("xtalk") is not None:
        x = x @ model["xtalk"].T
    x = x / model["gain"][np.newaxis]
    if model.get("unmix") is not None:
        x = _apply_unmix(model["unmix"], x)
    return x


_PHASING_MIN_POST = 0.5  # reads used to estimate carryover: every call at least this
_PHASING_ROUNDS = 2  # most rounds of carryover estimation and refitting
_PHASING_TOL = 0.005  # change in p or q below which no further round is run
_PHASING_MAX = 0.4  # largest p + q corrected
_PHASING_MAX_CONFIDENT_DROP = 0.1  # fraction of confident reads a round may lose


def _fit_base_mixture_phasing(args: dict) -> dict:
    """:func:`fit_base_mixture` with ``phasing="auto"``.

    A model is fit without carryover correction, carryover is estimated from its
    calls on the fit reads (:func:`_em_carryover`), using the *confident* reads
    whose every call has posterior at least :data:`_PHASING_MIN_POST`, and the model
    is fit again on spots corrected for it.  The estimate from a model's own calls
    falls short of the carryover (one round leaves about a tenth to a fifth of it),
    so this is repeated up to :data:`_PHASING_ROUNDS` times, each round adding the
    carryover left in the corrected spots to the estimate.  On corrected spots the
    estimate overstates what is left (on simulated spots, the carryover left after
    correcting 20 % too little is 1.5 to 1.8 times the 20 %), so with large
    carryover the second round overshoots: on simulated spots with p + q = 0.3, by
    about a tenth.  Adding only part of it would avoid that, but the correction
    that maps the most reads is usually at or above the estimate, so the full
    amount is added.  It stops early when a
    round would change p and q by less than :data:`_PHASING_TOL`, and p + q is
    capped at :data:`_PHASING_MAX`.

    A correction is kept only if it does not lose more than
    :data:`_PHASING_MAX_CONFIDENT_DROP` of the confident reads; otherwise the
    previous model is returned.  When the fit reads are mostly not reads, the
    estimate keeps growing round after round, and the correction then loses many
    confident reads, while a real correction changes their number little.
    """
    sp = _em_fit_sample(
        args["spots"], args["fit_peak_quantile"], args["n_reads"], args["seed"]
    )
    cycles = args["spots"].t.values
    unphased: dict[str, Any] = {**args, "phasing": None}
    model = fit_base_mixture(**unphased)
    total = np.zeros(2)
    rounds: list[dict] = []
    prev: tuple[dict, NDArray, int] | None = None  # model, total, confident reads
    for i in range(_PHASING_ROUNDS + 1):
        x = _em_correct(sp, model).astype(np.float32)
        post, u = _em_posterior_signal(x, model, model["n_rescale"], args["n_threads"])
        keep = post.max(axis=-1).min(axis=1) >= _PHASING_MIN_POST
        n_confident = int(keep.sum())
        if (
            prev is not None
            and n_confident < (1 - _PHASING_MAX_CONFIDENT_DROP) * (prev[2])
        ):
            logger.warning(
                f"Correcting carryover of {total[0]:.3f}, {total[1]:.3f} leaves "
                f"{n_confident:,} instead of {prev[2]:,} confident fit reads; "
                f"keeping {prev[1][0]:.3f}, {prev[1][1]:.3f}"
            )
            model, total = prev[0], prev[1]
            rounds[-1]["rejected"] = True
            break
        if i == _PHASING_ROUNDS:
            break
        p, q, n_p, n_q = _em_carryover(
            u[keep], post[keep].argmax(axis=-1), model, cycles
        )
        rounds.append(
            dict(
                phasing=p,
                prephasing=q,
                n_phasing=n_p,
                n_prephasing=n_q,
                n_reads=n_confident,
                rejected=False,
            )
        )
        if not (np.isfinite(p) and np.isfinite(q)):
            logger.warning("Could not estimate carryover; not correcting it further")
            break
        # negative carryover is noise: totals are floored at 0
        new = np.maximum(total + [p, q], 0.0)
        if new.sum() > _PHASING_MAX:
            new *= _PHASING_MAX / new.sum()
        if np.abs(new - total).max() < _PHASING_TOL:
            break
        prev = (model, total, n_confident)
        total = new
        logger.debug(
            f"Carryover round {i + 1}: phasing {total[0]:.4f}, "
            f"pre-phasing {total[1]:.4f}"
        )
        model = fit_base_mixture(**{**args, "phasing": (total[0], total[1])})
    model["phasing_estimate"] = dict(
        phasing=float(total[0]), prephasing=float(total[1]), rounds=rounds
    )
    return model


def _calls_to_strings(labels: NDArray, calls: NDArray) -> NDArray:
    """Join per-cycle base indices ``(read, t)`` into one string per read.

    Single-character ASCII labels (the usual case) are joined by viewing the bytes of
    each row as one fixed-width string, instead of a Python ``join`` per read.
    """
    labels = np.asarray(labels).astype(str)
    if (
        calls.ndim == 2
        and calls.shape[1] > 0
        and all(len(lab) == 1 and ord(lab) < 128 for lab in labels)
    ):
        codes = np.array([ord(lab) for lab in labels], dtype=np.uint8)
        rows = np.ascontiguousarray(codes[calls])
        return rows.view(f"S{calls.shape[1]}")[:, 0].astype(str)
    return np.array(["".join(r) for r in labels[calls]], dtype=str)


def _decode_mixture_chunk(
    spots: NDArray,
    model: dict,
    meta_df: pd.DataFrame,
    whitelist: NDArray | None,
    offset: slice | None,
    min_error: float = DEFAULT_MIN_P_ERROR,
    library: dict | None = None,
    n_threads: int = 1,
) -> pd.DataFrame:
    """Call one chunk of spots with a model from :func:`fit_base_mixture`; with
    ``library`` (see :func:`decode_mixture`), also decode calls against it.  Reads
    are called on ``n_threads`` threads."""
    x = _em_correct(spots, model).astype(np.float32)
    post, u = _em_posterior_signal(x, model, model["n_rescale"], n_threads)
    calls = post.argmax(axis=-1)
    p_error = 1 - post.max(axis=-1)
    p_error[p_error < min_error] = min_error
    # float64, as declared in the Dask meta (the EM itself runs in float32)
    Q = -10 * np.log10(p_error.astype(np.float64))

    df = (
        meta_df.iloc[offset.start : offset.stop].copy()
        if offset is not None
        else meta_df.copy()
    )
    df.index.name = None
    df["barcode"] = _calls_to_strings(model["base_labels"], calls).astype(object)
    df["Q"] = list(Q)
    df["Q_mean"] = Q.mean(axis=1)
    df["Q_min"] = Q.min(axis=1)
    if library is not None:
        raw = df["barcode"].to_numpy(dtype=object)
        with_decoys = "is_decoy" in library["lib"]
        out = _library_decode(
            post,
            raw.astype(str),
            library["lib"],
            library["max_cost"],
            library["min_margin"],
            return_decoy_margin=with_decoys,
        )
        barcode, mism, cost, margin = out[:4]
        changed = mism > 0
        df["barcode"] = barcode
        df["barcode_uncorrected"] = np.where(changed, raw, np.nan).astype(object)
        df["mismatches"] = np.where(changed, mism, np.nan)
        df["library_cost"] = cost
        df["library_margin"] = margin
        if with_decoys:
            df["library_decoy_margin"] = out[4]
    if whitelist is not None:
        df["barcode_match"] = df["barcode"].isin(whitelist)
    return df


_MAX_MASKED_SETS = 4096  # most position sets for a masked-key index


def _masked_key_index(codes: NDArray, base: int, n_mismatches: int) -> dict | None:
    """Exact index of equal-length barcodes for lookups within ``n_mismatches``.

    Two barcodes are at most ``n_mismatches`` apart exactly when they agree with
    some set of ``n_mismatches`` positions masked, so lookups are one sorted search
    per set of positions instead of a nearest-neighbor search or a string key per
    set.  Barcodes are packed into integer keys with the masked positions zeroed.

    :param codes: ``(barcode, position)`` integer codes, each ``0 <= code < base``.
    :return: The index for :func:`_masked_pairs` and :func:`_masked_any`, or None
        if the keys would not fit in 64 bits or there are more than
        :data:`_MAX_MASKED_SETS` sets of positions.
    """
    length = codes.shape[1]
    positions = list(itertools.combinations(range(length), min(n_mismatches, length)))
    if base**length >= 2**62 or len(positions) > _MAX_MASKED_SETS:
        return None
    powers = base ** np.arange(length - 1, -1, -1, dtype=np.int64)
    sets = []
    for key in _masked_keys(codes, powers, positions):
        order = np.argsort(key, kind="stable")
        sets.append((key[order], order))
    return dict(powers=powers, positions=positions, sets=sets, n=len(codes))


def _masked_keys(
    codes: NDArray, powers: NDArray, positions: list[tuple[int, ...]]
) -> Iterator[NDArray]:
    """Integer keys of ``codes`` with each set of ``positions`` zeroed, in turn."""
    contrib = codes.astype(np.int64) * powers
    full = contrib.sum(axis=1)
    for pos in positions:
        yield full - contrib[:, list(pos)].sum(axis=1)


def _masked_pairs(index: dict, codes: NDArray) -> tuple[NDArray, NDArray]:
    """Pairs ``(query, indexed)`` of the rows of ``codes`` and the barcodes of
    ``index`` (:func:`_masked_key_index`) within its number of mismatches, each pair
    once, sorted by query and then by indexed barcode."""
    queries, found = [], []
    keys = _masked_keys(codes, index["powers"], index["positions"])
    for key, (sorted_key, order) in zip(keys, index["sets"]):
        lo = np.searchsorted(sorted_key, key, "left")
        count = np.searchsorted(sorted_key, key, "right") - lo
        hit = np.flatnonzero(count)
        count = count[hit]
        queries.append(np.repeat(hit, count))
        found.append(order[_ranges(lo[hit], count)])
    if not queries:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    pair = np.unique(np.concatenate(queries) * index["n"] + np.concatenate(found))
    return pair // index["n"], pair % index["n"]


def _masked_any(index: dict, codes: NDArray) -> NDArray:
    """Whether each row of ``codes`` is within the number of mismatches of
    ``index`` (:func:`_masked_key_index`) of some indexed barcode."""
    within = np.zeros(len(codes), dtype=bool)
    keys = _masked_keys(codes, index["powers"], index["positions"])
    for key, (sorted_key, _) in zip(keys, index["sets"]):
        at = np.minimum(np.searchsorted(sorted_key, key), len(sorted_key) - 1)
        within |= sorted_key[at] == key
    return within


def _ranges(start: NDArray, count: NDArray) -> NDArray:
    """``concatenate([arange(s, s + c) for s, c in zip(start, count)])``."""
    total = int(count.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    offsets = np.arange(total) - np.repeat(np.cumsum(count) - count, count)
    return np.repeat(start, count) + offsets


def _library_index(
    barcodes: Sequence[str], labels: Sequence[str], n_cycles: int, n_mismatches: int
) -> dict:
    """Candidate lookup for :func:`_library_decode`: the barcodes as long as
    ``n_cycles`` (made of ``labels``), their base indices, and an index of them
    within ``n_mismatches`` (:func:`_masked_key_index`, or, for labels longer than
    one character or keys that do not fit in 64 bits, the barcodes keyed by the
    bases left for each set of ``n_mismatches`` positions).

    Bases are matched to ``labels`` ignoring case (unless two labels differ only
    in case), and barcodes are kept as given, so decoded barcodes still match the
    library.  Barcodes of another length or with other bases are dropped with a
    warning."""
    from itertools import combinations

    labels = [str(b) for b in labels]
    fold, to_label = _label_lookup(labels)
    seqs_list: list[str] = []
    normalized: list[str] = []
    n_length = n_bases = 0
    for b in dict.fromkeys(str(b) for b in barcodes):
        if len(b) != n_cycles:
            n_length += 1
            continue
        keys = b.upper() if fold else b
        if not set(keys) <= to_label.keys():
            n_bases += 1
            continue
        seqs_list.append(b)
        normalized.append("".join(to_label[ch] for ch in keys))
    if n_length or n_bases:
        logger.warning(
            f"Dropped {n_length + n_bases:,} of {n_length + n_bases + len(seqs_list):,} "
            f"library barcodes for likelihood decoding: {n_length:,} not "
            f"{n_cycles} bases long, {n_bases:,} with bases other than "
            f"{''.join(labels)}"
        )
    order = np.argsort(seqs_list, kind="stable")
    seqs = np.array(seqs_list, dtype=object)[order].astype(str)
    norm = [normalized[i] for i in order]
    norm_arr = np.array(norm, dtype=object).astype(str)
    idx = np.array(
        [[labels.index(ch) for ch in b] for b in norm], dtype=np.int64
    ).reshape(len(norm), n_cycles)
    positions = list(combinations(range(n_cycles), n_mismatches))
    # integer keys need one character per label (calls are then read per character)
    key_index = (
        _masked_key_index(idx, len(labels), n_mismatches)
        if all(len(lab) == 1 for lab in labels)
        else None
    )
    index: dict | None = None
    if key_index is None:
        index = {}
        for j, b in enumerate(norm):
            for pos in positions:
                key = (pos, "".join(ch for i, ch in enumerate(b) if i not in pos))
                index.setdefault(key, []).append(j)
    return dict(
        seqs=seqs,
        norm=norm_arr,
        idx=idx,
        index=index,
        keys=key_index,
        labels=labels,
        positions=positions,
    )


def _library_decode(
    post: NDArray,
    calls: NDArray,
    lib: dict,
    max_cost: float,
    min_margin: float,
    return_decoy_margin: bool = False,
) -> tuple[NDArray, ...]:
    """Calls decoded against a barcode set by likelihood (see ``library_mismatches``
    in :func:`decode_mixture`).

    :param post: ``(read, t, base)`` posteriors.
    :param calls: ``(read,)`` called barcodes.
    :param return_decoy_margin: Also return each read's target-decoy margin: the
        log likelihood of its best library candidate minus that of its best decoy
        candidate (``lib["is_decoy"]`` marks the decoys), over all candidates within
        the distance whether or not the call is changed.  ``inf`` without a decoy
        candidate, ``-inf`` without a library one, NaN without either.
    :return: ``(barcode, n_mismatches, cost, margin)``: each read's best candidate
        if accepted, else its call; the mismatches to it (0 if unchanged); the
        log-likelihood cost of the best candidate below the call; and its margin over
        the next candidate (``inf`` without one); and, with
        ``return_decoy_margin``, the target-decoy margin.
    """
    n, T = post.shape[:2]
    lp = np.log(np.clip(post, 1e-30, None))
    ll_call = lp.max(axis=-1).sum(axis=-1)
    uniq, inv = np.unique(calls, return_inverse=True)
    inv = inv.reshape(-1)
    codes = _call_codes(uniq, lib["labels"], T) if lib.get("keys") else None
    if codes is not None:
        # each unique call's candidates, in order of library index
        q, found = _masked_pairs(lib["keys"], codes)
        count = np.bincount(q, minlength=len(uniq))
        start = np.cumsum(count) - count
        n_c = count[inv]
        r = np.repeat(np.arange(n), n_c)
        c = found[_ranges(start[inv], n_c)]
    else:
        cands = []
        for u in uniq:
            found_set: set = set()
            for pos in lib["positions"]:
                key = (pos, "".join(ch for i, ch in enumerate(u) if i not in pos))
                found_set.update(lib["index"].get(key, ()))
            cands.append(np.fromiter(sorted(found_set), dtype=np.int64))
        n_c = np.array([len(c) for c in cands], dtype=np.int64)[inv]
        r = np.repeat(np.arange(n), n_c)
        c = np.concatenate([cands[i] for i in inv]) if n else np.zeros(0, np.int64)
    ll = lp[r[:, None], np.arange(T)[None, :], lib["idx"][c]].sum(axis=-1)
    if return_decoy_margin:
        is_decoy = lib["is_decoy"][c]
        best_target_ll = np.full(n, -np.inf)
        best_decoy_ll = np.full(n, -np.inf)
        np.maximum.at(best_target_ll, r[~is_decoy], ll[~is_decoy])
        np.maximum.at(best_decoy_ll, r[is_decoy], ll[is_decoy])
        with np.errstate(invalid="ignore"):
            decoy_margin = best_target_ll - best_decoy_ll  # -inf - -inf is NaN
    best_ll = np.full(n, -np.inf)
    second_ll = np.full(n, -np.inf)
    best = np.full(n, -1, dtype=np.int64)
    if len(r):
        order = np.lexsort((-ll, r))
        r, c, ll = r[order], c[order], ll[order]
        first = np.r_[True, r[1:] != r[:-1]]
        best[r[first]] = c[first]
        best_ll[r[first]] = ll[first]
        nxt = np.flatnonzero(first) + 1
        nxt = nxt[(nxt < len(r))]
        nxt = nxt[~first[nxt]]
        second_ll[r[nxt]] = ll[nxt]
    with np.errstate(invalid="ignore"):
        cost = ll_call - best_ll
        margin = best_ll - second_ll
    margin[best < 0] = np.nan
    found_best = best >= 0
    best_i = np.clip(best, 0, None)
    best_seq = np.where(found_best, lib["seqs"][best_i], calls)
    # compare in label characters: library barcodes are kept as given (any case)
    best_norm = np.where(found_best, lib["norm"][best_i], calls)
    exact = best_norm == calls
    accept = found_best & (exact | ((cost <= max_cost) & (margin >= min_margin)))
    barcode = np.where(accept, best_seq, calls).astype(object)
    mism = np.zeros(n, dtype=np.int64)
    changed = np.flatnonzero(accept & ~exact)
    if codes is not None:
        mism[changed] = (lib["idx"][best[changed]] != codes[inv[changed]]).sum(axis=1)
    else:
        mism[changed] = [
            sum(a != b for a, b in zip(best_norm[i], calls[i])) for i in changed
        ]
    if return_decoy_margin:
        return barcode, mism, cost, margin, decoy_margin
    return barcode, mism, cost, margin


def _call_codes(calls: NDArray, labels: Sequence[str], n_cycles: int) -> NDArray | None:
    """``(call, t)`` label indices of calls made of single-character ``labels``, or
    None if a call has another length or character."""
    calls = np.asarray(calls, dtype=str)
    if len(calls) == 0:
        return np.zeros((0, n_cycles), np.int64)
    if (
        calls.dtype.itemsize != 4 * n_cycles
        or (np.char.str_len(calls) != n_cycles).any()
    ):
        return None
    points = np.ascontiguousarray(calls).view(np.uint32).reshape(len(calls), n_cycles)
    ords = np.array([ord(lab) for lab in labels])
    lut = np.full(max(int(ords.max()), int(points.max())) + 1, -1, np.int64)
    lut[ords] = np.arange(len(labels))
    codes = lut[points]
    return None if (codes < 0).any() else codes


def _decode_no_reads_chunk(
    spots: NDArray,
    meta_df: pd.DataFrame,
    whitelist: NDArray | None,
    offset: slice | None,
) -> pd.DataFrame:
    """Reads data frame with no rows, for spots with no reads."""
    df = meta_df.iloc[:0].copy()
    df.index.name = None
    df["barcode"] = pd.Series(dtype=object)
    df["Q"] = pd.Series(dtype=object)
    df["Q_mean"] = pd.Series(dtype=np.float64)
    df["Q_min"] = pd.Series(dtype=np.float64)
    if whitelist is not None:
        df["barcode_match"] = pd.Series(dtype=bool)
    return df


_EM_PROBE_READS = 50_000  # reads each restart is first run on
# 0 fits on all spots; on dense data the score can keep rising below 0.5
_AUTO_FIT_QUANTILES = (0.0, 0.1, 0.25, 0.4, 0.5, 0.75, 0.9, 0.95, 0.98, 0.99)
_AUTO_FIT_READS = 50_000  # fit reads per candidate quantile
_AUTO_SCORE_READS = 100_000  # reads called to score each candidate
_AUTO_COLLAPSE = 0.5  # final fit scoring below this share of its candidate: refit


def _auto_pick(x: dict[float, NDArray]) -> float:
    """The highest quantile whose score is within one standard error of the best.

    ``x[q]`` is each score read's contribution to candidate ``q``'s score (1 for a
    whitelist match, minus the decoy scaling for a decoy match, else 0).  All
    candidates call the same reads, so the noise in a difference of scores comes
    only from reads whose contribution differs; its variance is estimated from the
    per-read differences (as in McNemar's test), which is much smaller than if the
    scores were independent.  Among candidates within noise of the best, the highest
    quantile fits on fewer dim spots, so it is preferred.
    """
    scores = {q: float(v.sum()) for q, v in x.items()}
    q_best = max(scores, key=lambda q: (scores[q], q))
    # McNemar: the variance of a sum of per-read differences is about the sum of
    # their squares (each read contributes only if the candidates call it differently)
    ok = [
        q
        for q in x
        if scores[q_best] - scores[q]
        <= np.sqrt(np.square(x[q] - x[q_best], dtype=np.float64).sum())
    ]
    return max(ok)


def _run_quick_fits(fit: Callable, items: Sequence, n_threads: int) -> list:
    """``fit(item, n_threads)`` for each of ``items`` at the same time, results in
    order.

    A quick fit has few EM blocks (:data:`_EM_BLOCK_READS` reads) and keeps only a
    few threads busy, so the fits run at once, sharing ``n_threads`` CPU slots
    (:func:`_em_slot`): each fit holds one and borrows free ones for its EM blocks
    and restarts, so no more than ``n_threads`` threads compute at once and none
    idles while blocks are left.  Fits do not depend on how many threads they get.
    """
    if n_threads <= 1 or len(items) <= 1:
        return [fit(item, n_threads) for item in items]
    from concurrent.futures import ThreadPoolExecutor

    slots = threading.BoundedSemaphore(n_threads)

    def run(item: Any) -> Any:
        with _em_slot(slots):
            return fit(item, n_threads)

    with ThreadPoolExecutor(min(n_threads, len(items))) as pool:
        return list(pool.map(run, items))


def _score_targets(whitelist: Sequence[str], n_cycles: int) -> NDArray:
    """The unique whitelist barcodes ``n_cycles`` long: only they can match a call,
    so only they are scored against decoys (:func:`make_decoy_barcodes`)."""
    targets = np.unique(np.asarray(whitelist, dtype=object).astype(str))
    return targets[np.char.str_len(targets) == n_cycles].astype(object)


def _auto_score(
    context: dict, model: dict, n_threads: int | None = 1
) -> tuple[int, int]:
    """Whitelist and decoy matches of ``model``'s calls on the auto score reads."""
    calls = decode_mixture(context["score_spots"], model=model, n_threads=n_threads)[
        "barcode"
    ]
    return int(calls.isin(context["tset"]).sum()), int(
        calls.isin(context["dset"]).sum()
    )


@overload
def _select_fit_peak_quantile(
    spots: xr.DataArray,
    whitelist: Sequence[str],
    encoding_kwargs: dict,
    fit_kwargs: dict,
    return_context: Literal[False] = ...,
) -> tuple[float, dict[float, float]]: ...


@overload
def _select_fit_peak_quantile(
    spots: xr.DataArray,
    whitelist: Sequence[str],
    encoding_kwargs: dict,
    fit_kwargs: dict,
    return_context: Literal[True],
) -> tuple[float, dict[float, float], dict]: ...


def _select_fit_peak_quantile(
    spots: xr.DataArray,
    whitelist: Sequence[str],
    encoding_kwargs: dict,
    fit_kwargs: dict,
    return_context: bool = False,
) -> tuple[float, dict[float, float]] | tuple[float, dict[float, float], dict]:
    """Pick ``fit_peak_quantile`` by the estimated number of real reads it calls.

    Fits a quick model (at most :data:`_AUTO_FIT_READS` fit reads, no whitelist
    refits, and carryover corrected only if ``phasing`` is a known ``(p, q)``) at
    each of :data:`_AUTO_FIT_QUANTILES`, calls the same sample of up to
    :data:`_AUTO_SCORE_READS` reads from all spots with each, and scores it by its
    whitelist matches minus its decoy matches (:func:`make_decoy_barcodes`) scaled
    by the number of whitelist barcodes per decoy, which estimates its correct
    whitelist matches.  The whitelist only picks the quantile; it does not shape the states.

    Every quantile is tried: the score is not unimodal in the quantile (it can dip
    and rise again as the quantile falls, and some candidates collapse, see
    **Choosing the fit reads** in :func:`decode_mixture`), so stopping early can
    miss the best quantile.  The candidates are fit at the same time
    (:func:`_run_quick_fits`).  The fit and score reads of
    every quantile are gathered from ``spots`` in one pass.  The chosen quantile is
    the highest within one standard error of the best score (see :func:`_auto_pick`).

    :param return_context: Also return what is needed to score another model on the
        same reads (:func:`_auto_score`) and the other candidates in order of
        preference (``order``, best score first after the chosen one).
    :return: The chosen quantile and every candidate's score (and the context).
    """
    seed = fit_kwargs.get("seed", 0)
    targets = _score_targets(whitelist, spots.sizes["t"])
    if len(targets) == 0:
        raise ValueError(f"No barcode is {spots.sizes['t']} bases long")
    decoys = make_decoy_barcodes(targets, seed=seed, match_density=False)
    tset, dset = set(targets), set(decoys)
    ratio = len(targets) / max(len(decoys), 1)

    # A known carryover is corrected in the candidate fits too (it costs nothing),
    # so they are scored on the signal the final model calls.  With "auto" it is
    # left uncorrected: estimating it would make each candidate about 3 times
    # slower, and estimating it once for all candidates (at quantile 0.5) hardly
    # changed the chosen quantile.
    phasing = fit_kwargs.get("phasing")
    quick = {
        k: v
        for k, v in fit_kwargs.items()
        if k not in ("fit_peak_quantile", "whitelist", "phasing", "cycle_states")
    }
    if phasing is not None and not isinstance(phasing, str):
        quick["phasing"] = phasing
    n_fit = min(quick.get("n_reads", 500_000), _AUTO_FIT_READS)
    quick["n_reads"] = n_fit
    quantiles = sorted(_AUTO_FIT_QUANTILES, reverse=True)

    # Every read used below (the fit reads of each quantile and the score reads)
    # is gathered in one pass, and peak is read once, rather than once per
    # candidate fit.  Scored on reads from all spots, not only high peaks: a model
    # fit on brighter reads can call them better but dimmer real reads worse.
    rng = np.random.default_rng(seed)
    n_spots = spots.sizes["read"]
    score_idx = np.sort(rng.choice(n_spots, min(n_spots, _AUTO_SCORE_READS), False))
    peak = np.asarray(spots["peak"].values) if "peak" in spots.coords else None
    # one random priority per read, so the samples of nested candidate sets overlap
    priority = rng.random(n_spots)
    fit_idx = {}
    for q in quantiles:
        cand = (
            np.flatnonzero(peak >= np.quantile(peak, q))
            if peak is not None
            else np.arange(n_spots)
        )
        if len(cand) > n_fit:
            cand = cand[np.argpartition(priority[cand], n_fit - 1)[:n_fit]]
        fit_idx[q] = np.sort(cand)
    used = np.unique(np.concatenate([score_idx, *fit_idx.values()]))
    gathered = spots.isel(read=used)
    if isinstance(gathered.data, da.Array):
        gathered = gathered.compute()
    score_spots = gathered.isel(read=np.searchsorted(used, score_idx))
    n_threads = _em_n_threads(fit_kwargs.get("n_threads"))

    def candidate(q: float, n_threads: int) -> NDArray | None:
        try:
            m = fit_base_mixture(
                gathered.isel(read=np.searchsorted(used, fit_idx[q])),
                fit_peak_quantile=None,
                **encoding_kwargs,
                **{**quick, "n_threads": n_threads},
            )
        except Exception as e:  # e.g. too few fit reads at a high quantile
            logger.debug(f"fit_peak_quantile={q}: fit failed ({e})")
            return None
        calls = decode_mixture(score_spots, model=m, n_threads=n_threads)["barcode"]
        return calls.isin(tset).to_numpy(dtype=np.float32) - np.float32(
            ratio
        ) * calls.isin(dset).to_numpy(dtype=np.float32)

    x: dict[float, NDArray] = {}
    for q, r in zip(quantiles, _run_quick_fits(candidate, quantiles, n_threads)):
        if r is None:
            continue
        x[q] = r
        n_t, n_d = int((r > 0).sum()), int((r < 0).sum())
        logger.debug(
            f"fit_peak_quantile={q}: {n_t:,} whitelist and {n_d:,} decoy matches "
            f"of {len(score_idx):,} reads"
        )
    if not x:
        raise ValueError("fit_peak_quantile='auto': every candidate fit failed")
    scores = {q: float(x[q].sum()) for q in quantiles if q in x}
    q_best = _auto_pick(x)
    logger.info(f"Selected fit_peak_quantile={q_best}")
    if not return_context:
        return q_best, scores
    order = [q_best] + sorted(
        (q for q in scores if q != q_best), key=lambda q: -scores[q]
    )
    context = dict(
        score_spots=score_spots, tset=tset, dset=dset, ratio=ratio, order=order
    )
    return q_best, scores, context


def _warn_if_collapsed(
    spots: xr.DataArray, whitelist: Sequence[str], model: dict, fit_kwargs: dict
) -> None:
    """Warn when a fitted model's calls match the whitelist hardly more often than
    decoys: the fit may have converged to a wrong solution (see
    :func:`_fit_auto_guarded`), or few spots are reads."""
    rng = np.random.default_rng(fit_kwargs.get("seed", 0))
    n = spots.sizes["read"]
    idx = np.sort(rng.choice(n, min(n, _AUTO_SCORE_READS), False))
    sample = spots.isel(read=idx)
    if isinstance(sample.data, da.Array):
        sample = sample.compute()
    targets = _score_targets(whitelist, spots.sizes["t"])
    if len(targets) == 0:
        return
    decoys = make_decoy_barcodes(targets, seed=0, match_density=False)
    if len(decoys) == 0:
        return
    context = dict(score_spots=sample, tset=set(targets), dset=set(decoys))
    n_t, n_d = _auto_score(context, model, fit_kwargs.get("n_threads"))
    false = len(targets) / len(decoys) * n_d
    if n_t > 0 and false <= 0.5 * n_t:
        return
    logger.warning(
        f"Only {n_t:,} of {len(idx):,} sampled reads match the whitelist, and about "
        f"{false:,.0f} of those matches are expected by chance (from decoy matches): "
        "the fit may have converged to a wrong solution, or few spots are reads. "
        "Try fit_peak_quantile='auto' (--mixture-fit-peak-quantile auto)."
    )


def _fit_auto_guarded(
    spots: xr.DataArray,
    enc: dict,
    fit_kwargs: dict,
    scores: dict,
    context: dict,
    search_phasing: bool = False,
) -> dict:
    """Fit at the chosen quantile; if the fit collapsed, refit at the next candidate.

    A fit can converge to a wrong solution: at some quantiles a base state can
    merge into a cluster of artifact spots, and almost no calls then match the
    whitelist.  The final fit is scored on
    the same reads as its quick candidate; scoring below :data:`_AUTO_COLLAPSE` of
    the candidate's score, or at most 0, counts as collapsed, and the next
    candidate (by score) is fit instead, up to two more.  If no candidate scored
    above 0, the first fit is kept with a warning: no quantile matched more reads
    than chance.  The kept fit records ``fit_peak_quantile``, the
    candidates' ``fit_peak_quantile_scores`` and the quantiles rejected as
    ``fit_peak_quantile_collapsed``.  If all three collapse, the last is kept with a
    warning and not listed as rejected.

    :param search_phasing: Search the carryover (:func:`_search_phasing`) on the fit
        reads of each quantile fit, rather than use ``fit_kwargs["phasing"]``: a
        carryover searched on the reads of a collapsed fit may be wrong, or may have
        caused the collapse.  The kept fit records its search as ``phasing_search``,
        and ``fit_kwargs["phasing"]`` is set to its carryover.
    """
    collapsed: list[float] = []
    model: dict | None = None
    for q in context["order"][:3]:
        kw = {**fit_kwargs, "fit_peak_quantile": q}
        search = None
        if search_phasing:
            kw["phasing"], search = _search_phasing(spots, enc, kw, context)
        model = fit_base_mixture(spots, **enc, **kw)
        if search is not None:
            model["phasing_search"] = search
        n_t, n_d = _auto_score(context, model, fit_kwargs.get("n_threads"))
        final = n_t - context["ratio"] * n_d
        if max(scores.values()) <= 0:
            # no candidate matched the whitelist more often than chance, so a
            # fraction of its score tells nothing and other quantiles do no better
            logger.warning(
                "No fit_peak_quantile candidate matched the whitelist more often "
                f"than decoys (best score {max(scores.values()):,.0f}): few spots "
                "may be reads, or the barcodes may not fit the encoding."
            )
            break
        if final > 0 and final >= _AUTO_COLLAPSE * scores[q]:
            break
        logger.warning(
            f"The fit at fit_peak_quantile={q} scored {final:,.0f} (whitelist minus "
            f"decoy matches), below {_AUTO_COLLAPSE:.0%} of its candidate's "
            f"{scores[q]:,.0f}: it likely converged to a wrong solution; trying the "
            "next quantile."
        )
        collapsed.append(q)
    else:
        logger.warning(
            f"Fits at fit_peak_quantile={collapsed} all collapsed; keeping the last."
        )
        collapsed.pop()  # the kept quantile is recorded as fit_peak_quantile
    assert model is not None  # context["order"] is never empty
    fit_kwargs["fit_peak_quantile"] = q
    if search_phasing:
        fit_kwargs["phasing"] = kw["phasing"]
    model["fit_peak_quantile"] = q
    model["fit_peak_quantile_scores"] = scores
    model["fit_peak_quantile_collapsed"] = collapsed
    return model


# times the estimate; fit at the same time (see _run_quick_fits)
_PHASING_SEARCH_MULTS = (0.75, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.75, 2.0)
_PHASING_SEARCH_Z = 2.0  # paired standard errors a multiplier must beat 1 by


def _score_context(spots: xr.DataArray, whitelist: Sequence[str], seed: int) -> dict:
    """Score reads, whitelist and decoys as in :func:`_select_fit_peak_quantile`,
    for scoring models when the quantile is not searched."""
    targets = _score_targets(whitelist, spots.sizes["t"])
    if len(targets) == 0:
        raise ValueError(f"No barcode is {spots.sizes['t']} bases long")
    decoys = make_decoy_barcodes(targets, seed=seed, match_density=False)
    rng = np.random.default_rng(seed)
    n = spots.sizes["read"]
    idx = np.sort(rng.choice(n, min(n, _AUTO_SCORE_READS), False))
    score_spots = spots.isel(read=idx)
    if isinstance(score_spots.data, da.Array):
        score_spots = score_spots.compute()
    return dict(
        score_spots=score_spots,
        tset=set(targets),
        dset=set(decoys),
        ratio=len(targets) / max(len(decoys), 1),
    )


def _score_reads(context: dict, model: dict, n_threads: int | None = 1) -> NDArray:
    """Each score read's contribution to ``model``'s score: 1 for a whitelist match,
    minus the decoy scaling for a decoy match, else 0."""
    calls = decode_mixture(context["score_spots"], model=model, n_threads=n_threads)[
        "barcode"
    ]
    return calls.isin(context["tset"]).to_numpy(np.float64) - context[
        "ratio"
    ] * calls.isin(context["dset"]).to_numpy(np.float64)


def _search_phasing(
    spots: xr.DataArray, enc: dict, fit_kwargs: dict, context: dict
) -> tuple[tuple[float, float] | None, dict]:
    """``phasing="search"``: the carryover estimate times the multiplier that scores
    best.

    On up to :data:`_AUTO_FIT_READS` fit reads at ``fit_kwargs["fit_peak_quantile"]``, a
    quick model with ``phasing="auto"`` estimates carryover ``(p, q)``; quick models
    correcting each multiple ``k (p, q)`` of :data:`_PHASING_SEARCH_MULTS` (the
    ``"auto"`` model itself for ``k = 1``, and only those with ``k (p + q)`` at most
    :data:`_PHASING_MAX`) call the score reads of ``context`` and are scored as in
    :func:`_select_fit_peak_quantile`.  The best multiplier is used only if its
    score beats ``k = 1`` by more than :data:`_PHASING_SEARCH_Z` paired standard
    errors (see :func:`_auto_pick`); ties go to the smaller multiplier.

    :return: The carryover to correct (``None`` if none was estimated) and a record
        of the search: ``estimate``, ``multiplier`` and each multiplier's
        ``scores``.
    """
    q = fit_kwargs.get("fit_peak_quantile")
    seed = fit_kwargs.get("seed", 0)
    quick = {
        k: v
        for k, v in fit_kwargs.items()
        if k not in ("fit_peak_quantile", "whitelist", "phasing", "cycle_states")
    }
    n_fit = min(quick.get("n_reads", 500_000), _AUTO_FIT_READS)
    quick["n_reads"] = n_fit
    # the fit reads are gathered once for every quick fit
    cand = np.arange(spots.sizes["read"])
    if q is not None and "peak" in spots.coords:
        peak = np.asarray(spots["peak"].values)
        cand = np.flatnonzero(peak >= np.quantile(peak, q))
    if len(cand) > n_fit:
        rng = np.random.default_rng(seed)
        cand = np.sort(rng.choice(cand, n_fit, replace=False))
    fit_spots = spots.isel(read=cand)
    if isinstance(fit_spots.data, da.Array):
        fit_spots = fit_spots.compute()
    n_threads = _em_n_threads(fit_kwargs.get("n_threads"))

    est_model = fit_base_mixture(
        fit_spots,
        fit_peak_quantile=None,
        **enc,
        **{**quick, "phasing": "auto", "n_threads": n_threads},
    )
    est = est_model.get("phasing")
    if est is None or est[0] + est[1] <= 0:
        logger.debug("phasing='search': no carryover estimated; not correcting it")
        return None, dict(estimate=(0.0, 0.0), multiplier=None, scores={})
    p, q_ = float(est[0]), float(est[1])
    x = {1.0: _score_reads(context, est_model, n_threads)}
    mults = [
        k for k in _PHASING_SEARCH_MULTS if k != 1.0 and k * (p + q_) <= _PHASING_MAX
    ]

    def candidate(k: float, n_threads: int) -> NDArray | None:
        try:
            m = fit_base_mixture(
                fit_spots,
                fit_peak_quantile=None,
                **enc,
                **{**quick, "phasing": (k * p, k * q_), "n_threads": n_threads},
            )
        except Exception as e:
            logger.debug(
                f"phasing='search': fit at {k} times the estimate failed ({e})"
            )
            return None
        return _score_reads(context, m, n_threads)

    results = _run_quick_fits(candidate, mults, n_threads)
    x.update({k: r for k, r in zip(mults, results) if r is not None})
    scores = {k: float(x[k].sum()) for k in sorted(x)}
    best = max(scores, key=lambda k: (scores[k], -k))
    se = float(np.sqrt(np.square(x[best] - x[1.0]).sum()))
    chosen = best if scores[best] - scores[1.0] > _PHASING_SEARCH_Z * se else 1.0
    for k, v in scores.items():
        logger.debug(
            f"phasing='search': {k} x ({p:.4f}, {q_:.4f}) scored {v:,.0f}"
            f" ({v - scores[1.0]:+,.0f})"
        )
    logger.info(
        f"Selected carryover {chosen} x the estimate: phasing {chosen * p:.4f}, "
        f"pre-phasing {chosen * q_:.4f}"
    )
    info = dict(estimate=(p, q_), multiplier=chosen, scores=scores)
    return (chosen * p, chosen * q_), info


def _mixture_fit_info(model: dict, fit_kwargs: dict) -> dict:
    """The fit settings :func:`decode_mixture` used (see its ``fit_info``)."""
    q = model.get("fit_peak_quantile", fit_kwargs.get("fit_peak_quantile"))
    phasing = model.get("phasing")
    info: dict[str, Any] = dict(
        fit_peak_quantile=None if q is None else float(q),
        phasing=None if phasing is None else [float(v) for v in phasing],
        # fit_base_mixture skips per-cycle states (with a warning) with too few
        # whitelist-matched fit reads, so record whether the model has them
        cycle_states=model.get("cycle_states") is not None,
    )
    if "phasing_search" in model:
        mult = model["phasing_search"]["multiplier"]
        info["phasing_multiplier"] = None if mult is None else float(mult)
    return info


# fit settings decode_mixture uses by default when given barcodes (the CLI, which
# always has them, uses the same): the fit quantile and carryover chosen by scoring
# library matches against decoys
MIXTURE_BARCODE_DEFAULTS = {"fit_peak_quantile": "auto", "phasing": "search"}


def decode_mixture(
    spots: xr.DataArray,
    barcodes: pd.DataFrame | None = None,
    encoding: NDArray | None = None,
    base_labels: list[str] | NDArray | None = None,
    dark_bases: list[str] | None = None,
    model: dict | None = None,
    use_whitelist: bool = True,
    library_mismatches: int | None = None,
    library_max_cost: float = 6.0,
    library_min_margin: float = 2.0,
    library_decoys: Sequence[str] | None = None,
    library_estimation_decoys: Sequence[str] | None = None,
    fit_info: dict | None = None,
    **fit_kwargs,
) -> pd.DataFrame | dd.DataFrame:
    """Call reads with a mixture model of log P(signal | base) fitted to the spots.

    Fits :func:`fit_base_mixture` (unless ``model`` is given) and calls each cycle
    as the base with the highest posterior.  Each base is a combination of channel
    states set by its row of the encoding matrix, off (Gaussian near 0) or on
    (lognormal near 1), fitted by EM after normalizing each read by its background
    and brightness.  Dark bases (all-zero rows) need no threshold, and
    non-orthogonal encodings (a base that fires several channels, as A does in
    2-color chemistry) are handled by modeling each base's channels jointly.  See
    :func:`fit_base_mixture` for the model and fitting details.

    No whitelist or other decoder is needed.

    **Defaults with barcodes.** Given ``barcodes`` (and no ``model``), the fit uses
    them by default, as the ``pooled-sbs reads`` CLI does: ``use_whitelist=True``,
    ``fit_peak_quantile="auto"`` (if ``spots`` has a ``peak`` coordinate) and
    ``phasing="search"`` (``MIXTURE_BARCODE_DEFAULTS``), and with the whitelist
    refit ``cycle_states=True`` (unless ``tied``).  Pass them explicitly to change
    them (``use_whitelist=False``, ``fit_peak_quantile=0.5``, ``phasing=None``,
    ``cycle_states=False``).  Without ``barcodes``, the :func:`fit_base_mixture`
    defaults apply.

    **Inputs.** If ``spots`` has a ``peak`` coordinate (as from
    :func:`peaks_to_bases`), the model is fit without barcodes on the higher-peak
    half of spots (``fit_peak_quantile=0.5``), since low-peak spots are often not
    real reads; with ``barcodes``, ``fit_peak_quantile="auto"`` (the default)
    chooses the quantile per dataset (see **Choosing the fit reads**).  Fit reads
    with one base in most cycles are dropped (``fit_max_base_fraction``).  All reads
    are called.  With ``barcodes`` and a fixed quantile, a warning is logged when
    the calls of a sample of reads match the whitelist hardly more often than decoy
    barcodes (chance matches estimated from the decoys are more than half of the
    whitelist matches, or there are none): the fit may have
    collapsed (see **Choosing the fit reads**), or few spots are reads.

    **Crosstalk.** Spots need not be xtalk-corrected first.  For orthogonal
    encodings (4-color, or 3-color with a dark base), :func:`fit_base_mixture`
    estimates the crosstalk matrix on its fit reads, as
    :func:`channel_crosstalk_matrix` does, and corrects the spots when the estimated
    crosstalk exceeds ``xtalk_tol``; spots already corrected with
    :func:`apply_channel_crosstalk_matrix` are left as they are.  Uncorrected spots
    then map about as well as corrected ones.  The matrix is stored in the model as
    ``xtalk`` and applied to every chunk, so calls do not depend on chunking.

    Crosstalk that remains (non-orthogonal encodings, or residual bleed after
    correction) matters much less than for :func:`decode_se` or
    :func:`decode_max`, because the model absorbs crosstalk itself.  Bleed-through
    from a base's dye into another channel makes that channel's *off* state for the
    base sit above zero, and each base has its own mean (and, with
    ``covariance="full"``, its own covariance) per channel, so the bleed simply
    becomes part of the base's fitted signature: a base is identified by its whole
    pattern across channels, not by which channel is brightest.  Correction is an
    invertible linear transform, so it adds little information for a model that
    learns each base's pattern (it is not exactly neutral, because the model and
    its per-read normalization act on each channel separately); decoders that
    compare channels directly need it.

    Absorbing crosstalk needs per-base off states, which matters when the built-in
    correction is off (``xtalk_tol=None``) or does not apply.  The fit starts from a
    *tied* model, in which each channel has a single off state shared by every base;
    there the bleed cannot be represented (channel T's off state would have to fit
    both A cycles, with bleed, and C and G cycles, without), so it only inflates the
    off state's spread.  The second stage gives each base its own parameters, and
    the bleed becomes part of the base's signature.

    **Carryover.** With ``phasing="auto"`` (a ``fit_kwargs``), signal carried
    over from the neighboring cycles is estimated from the model's calls and
    removed from every read before fitting and calling; ``phasing=(p, q)`` corrects
    a known amount (see ``phasing`` in :func:`fit_base_mixture`, and
    :func:`estimate_phasing` to measure it from a set of calls).  The estimates
    match :func:`estimate_phasing`.  When the fit reads are mostly not reads, the
    correction is undone.  Without ``barcodes`` it is off by default (with them,
    ``phasing="search"`` is); it makes fitting take 2.5 to 3 times as long.

    With ``phasing="search"`` (needs ``barcodes``), the estimate is scaled by the
    multiplier, from 0.75 to 2, whose quick fit scores best (whitelist minus decoy
    matches on the score reads of **Choosing the fit reads**), and the final model
    corrects that fixed amount; a multiplier other than 1 is used only if it beats
    1 by more than two paired standard errors (see :func:`_search_phasing`).  The
    estimate is right for the typical read, but carryover varies between reads,
    and the reads the correction can still rescue (those with an unconfident
    call) carry more of it, so more than the estimate often scores best.  It adds
    one quick fit that estimates the carryover, then up to eight more, in parallel
    (fewer when ``k (p + q)`` would exceed :data:`_PHASING_MAX`).  The
    ``pooled-sbs reads`` CLI uses it by default (``--mixture-phasing``).

    **Whitelist mode.** With ``use_whitelist=True`` and ``barcodes``, the model is
    refit on the fit reads whose calls match the whitelist, holding those calls
    fixed (see ``whitelist`` in :func:`fit_base_mixture`).  It helps most where the
    fit without it is poor.  The whitelist then both trains the model and scores
    it, so mapping rates measured against it could favor this mode; but refitting
    on a random half of the library raised matches to the other half as much as
    to its own, so the gain is not specific to the whitelist, and decoy-based
    estimates stay fair.

    **Base prior** (``base_prior``, a ``fit_kwargs``).  Calls add the log of each
    cycle's base frequencies, ``pi`` ``(t, base)``, to the signal log-likelihood.
    By default (``"learned"``) EM estimates them from the posteriors, so a fit that
    collapses (see **Choosing the fit reads**) learns the collapse too.  With
    ``"library"`` and ``barcodes``, they are held at each cycle's base composition
    in the library, or with an array at the given frequencies (either floored at
    1 %).  This can rescue a collapsed fit (starting from the library composition
    and then learning it does not); with ``fit_peak_quantile="auto"``, which
    already avoids collapsed fits, it changes little.  It is not the default
    because it assumes every barcode is about equally common among the reads.
    With ``"uniform"`` every base is held at the same frequency, which assumes
    nothing about the library.  On a low-complexity library (43 % T, 38 % of
    barcodes one base from another), a learned prior drifted toward T and decoded
    background spots as poly-T sequences that land on the library's T-rich
    barcodes; holding the prior at the library composition did not help, since it
    also favors T.  A uniform prior stopped this and called more than twice as many
    correct cells at a 1 % false rate, and on a balanced library it matched the
    learned prior.  It can under-call barcodes rich in one base.

    **Per-cycle states** (``cycle_states``, a ``fit_kwargs``; on by default with
    ``use_whitelist``): after the whitelist refits, each cycle's base states are
    refit on its own on the whitelist-matched fit reads, and each cycle is called
    with its own (see :func:`_fit_cycle_states`).

    **Decoding against the library** (``library_mismatches``, with ``barcodes``):
    the likelihood counterpart of :func:`correct_mismatches`.  Each read's
    candidates are the barcodes (and ``library_decoys``) within
    ``library_mismatches`` of its call, scored by the sum of their bases' log
    posteriors over cycles.  The best candidate replaces the call if its score is
    at most ``library_max_cost`` below the call's and at least
    ``library_min_margin`` above the next candidate's, so a confident mismatch is
    kept while a read with two uncertain cycles can be rescued.  Reads can be
    decoded to decoys as easily as to library barcodes, so decoy matches still
    estimate false calls.  Adds ``barcode_uncorrected`` (the call, where
    changed), ``mismatches``, ``library_cost`` and ``library_margin``, and, with
    ``library_decoys``, ``library_decoy_margin``: the log likelihood of each read's
    best library candidate minus that of its best decoy candidate.  Real reads fit
    their barcode far better than any decoy, while junk (e.g. low-signal spots
    decoded as poly-T) fits library barcodes and decoys about equally, so this
    ranks reads for target-decoy competition: decoy-called reads with margin at
    most ``-s`` estimate the false library-called reads with margin at least ``s``.
    Use exact calls for this; a corrected read's margin compares two corrections.
    That estimate reuses the decoys that set the margin, which makes it optimistic;
    ``library_estimation_decoys`` are decoded too but scored like library barcodes
    (their reads' margin is also over the best ``library_decoys`` candidate), so
    their reads at any margin cutoff estimate the false library reads at that cutoff
    without that bias.

    **Q.** The phred score of each call's posterior probability given the read's
    signal, ``-10 log10(1 - P(base | signal))``, capped at 60.

    **Choosing the fit reads** (``fit_peak_quantile="auto"``, with ``barcodes``):
    the default of fitting on the higher-peak half suits data where about half the
    spots are reads, but not all data: sparse data needs a high quantile, and
    dense data can do better with a low one.

    With ``"auto"``, a quick model (50 000 fit reads, no whitelist refits, and
    carryover corrected only when ``phasing`` is a known ``(p, q)``) is fit at each
    quantile from 0 (all spots) to 0.99, in parallel, and each calls the same
    sample of 100 000 reads.  Each is scored by its whitelist matches minus its
    matches to decoy barcodes (scaled to the whitelist's size), an estimate of its
    correct whitelist matches, and the highest quantile whose score is within one
    standard error of the best is used (see :func:`_select_fit_peak_quantile`).
    Every quantile is tried, since scores can dip and rise again as the quantile
    falls.

    Some quantiles give a collapsed fit, one that converges to a wrong solution
    with few whitelist matches (for example, a base state merged with artifact
    spots).  The quick fits collapse at the same quantiles, so they score low and
    are not chosen; and if the final fit scores below half of its quick fit on the
    same reads, it is replaced by a fit at the next candidate (by score), up to two
    more, with a warning (if all three collapse, the last is kept).  The chosen
    quantile, every candidate's score and the quantiles whose fits collapsed are
    stored in the model (``fit_peak_quantile``, ``fit_peak_quantile_scores`` and
    ``fit_peak_quantile_collapsed``) and logged.

    Useful ``fit_kwargs``: ``fit_peak_quantile``, ``n_reads`` (reads sampled to fit,
    default 500 000), ``phasing``, ``base_prior``, ``cycle_states``,
    ``covariance`` (``"full"`` or ``"diag"``), ``t_dof``, ``read_scale``,
    ``xtalk_tol``, ``fit_max_base_fraction``, ``n_restarts``, ``n_threads`` (threads
    for the EM and for calling, which process blocks of reads in parallel; calls do
    not depend on it, and Dask-backed ``spots`` are called one chunk per task) and
    ``seed``.  To call several datasets with one model, or to inspect it, fit it
    once with :func:`fit_base_mixture` and pass it as ``model``; ``encoding``,
    ``base_labels``, ``dark_bases``, ``use_whitelist`` and ``fit_kwargs`` other than
    ``n_threads`` are then ignored.

    :example:

    .. code-block:: python

        from scallops.reads import decode_mixture, fit_base_mixture, read_statistics

        # 3-color NIS-seq: A, T and C channels, G dark
        reads = decode_mixture(spots, barcodes=barcodes, dark_bases=["G"])

        # 2-color: rows G (dark), T (ch1), A (both), C (ch0)
        E = [[0, 0], [0, 1], [1, 1], [1, 0]]
        reads = decode_mixture(
            spots_2col,
            barcodes=barcodes,
            encoding=E,
            base_labels=["G", "T", "A", "C"],
            use_whitelist=True,
        )

        # fit once, inspect, and reuse
        model = fit_base_mixture(spots, dark_bases=["G"])
        print(dict(zip(model["base_labels"], model["pi"].mean(axis=0))))
        reads = decode_mixture(spots, barcodes=barcodes, model=model)
        read_statistics(reads)

    :param spots: Spots DataArray with dims ``(read, t, c)``, with or without xtalk
        correction (see **Crosstalk** above).
    :param barcodes: Whitelist DataFrame with column ``'barcode'``.  Adds the
        ``barcode_match`` column.  When fitting, it selects
        ``fit_peak_quantile="auto"`` and ``phasing="search"`` by default (see
        **Defaults with barcodes**), is refit on with ``use_whitelist``, and is the
        library for ``base_prior="library"`` and ``library_mismatches``.
    :param encoding: ``(n_bases, n_channels)`` binary encoding matrix.  All-zero
        rows indicate dark bases (at most one, since dark bases cannot be told
        apart).  When omitted with ``dark_bases`` also omitted, defaults to one base
        per channel, named by ``spots.c``.
    :param base_labels: Base labels of length ``n_bases``, required with
        ``encoding``.
    :param dark_bases: Shorthand for one base per channel (named by ``spots.c``)
        plus the named dark bases, via :func:`make_encoding`.
    :param model: A model from :func:`fit_base_mixture`; fitted if omitted.
    :param use_whitelist: When fitting, also refit the model on reads whose calls
        match ``barcodes`` (see **Whitelist mode**).  On by default, as in the
        ``pooled-sbs reads`` CLI; ``False`` fits without the library.  Ignored
        without ``barcodes`` or with ``model``.
    :param library_mismatches: Decode calls against ``barcodes`` (and
        ``library_decoys``) within this many mismatches, by likelihood (see
        **Decoding against the library**); ``None`` (default) to keep the calls.
        Must be 1 or 2.
    :param library_max_cost: Largest log-likelihood cost of a candidate below the
        call for it to replace the call.
    :param library_min_margin: Smallest log-likelihood margin of the best candidate
        over the next one.
    :param library_decoys: Decoy barcodes added to the decoding candidates alongside
        the library barcodes (only with ``library_mismatches``), so that decoy
        matches still estimate false calls; they are not whitelist matches.
    :param library_estimation_decoys: Decoys also added to the decoding candidates
        (with ``library_decoys``), but counted with the library barcodes rather than
        the decoys in ``library_decoy_margin``, so that their reads estimate the false
        library reads at a margin cutoff.  Barcodes that are library barcodes or
        ``library_decoys`` are dropped, with a warning.  Not whitelist matches.
    :param fit_info: If given, updated with the settings the fit used, after
        ``"auto"`` and ``"search"`` are resolved: ``fit_peak_quantile``,
        ``phasing`` (``[p, q]`` or ``None``), ``phasing_multiplier`` (with
        ``phasing="search"``) and ``cycle_states`` (whether the model has per-cycle
        states; they are skipped with too few matched reads).  Left empty with
        ``model``, or
        when ``spots`` has no reads.
    :param fit_kwargs: Passed to :func:`fit_base_mixture`, except that
        ``fit_peak_quantile`` may also be ``"auto"`` (needs ``barcodes`` and a
        ``peak`` coordinate; see **Choosing the fit reads**), ``phasing`` may also
        be ``"search"`` (needs ``barcodes``; see **Carryover**), and that
        ``base_prior="library"`` takes the library from ``barcodes`` unless
        ``library`` is given.
    :return: DataFrame (Dask DataFrame for Dask-backed ``spots``) with the read
        metadata and columns ``barcode``, ``Q`` (per-cycle quality scores),
        ``Q_mean``, ``Q_min``, ``barcode_match`` when ``barcodes`` is given, and,
        with ``library_mismatches``, ``barcode_uncorrected`` and ``mismatches``
        (NaN where the call is unchanged), ``library_cost`` and ``library_margin``,
        and, with ``library_decoys``, ``library_decoy_margin``.
    """
    if model is None and spots.sizes["read"] == 0:
        # nothing to fit a model to
        return _decode(spots=spots, barcodes=barcodes, f=_decode_no_reads_chunk)
    if model is None:
        if barcodes is not None:
            for key, value in MIXTURE_BARCODE_DEFAULTS.items():
                if key == "fit_peak_quantile" and "peak" not in spots.coords:
                    continue
                fit_kwargs.setdefault(key, value)
        if use_whitelist and barcodes is not None:
            fit_kwargs.setdefault("whitelist", barcodes["barcode"].values)
            if not fit_kwargs.get("tied"):
                fit_kwargs.setdefault("cycle_states", True)
        if (
            isinstance(fit_kwargs.get("base_prior"), str)
            and fit_kwargs["base_prior"] == "library"
            and fit_kwargs.get("library") is None
        ):
            if barcodes is None:
                raise ValueError("base_prior='library' needs barcodes")
            fit_kwargs["library"] = barcodes["barcode"].values
        scores = None
        if isinstance(fit_kwargs.get("fit_peak_quantile"), str):
            if fit_kwargs["fit_peak_quantile"] != "auto":
                raise ValueError(
                    "fit_peak_quantile must be a number, None or 'auto', got "
                    f"{fit_kwargs['fit_peak_quantile']!r}"
                )
            if barcodes is None:
                raise ValueError("fit_peak_quantile='auto' needs barcodes")
            if "peak" not in spots.coords:
                raise ValueError("fit_peak_quantile='auto' needs a 'peak' coordinate")
            fit_kwargs["fit_peak_quantile"], scores, context = (
                _select_fit_peak_quantile(
                    spots,
                    barcodes["barcode"].values,
                    dict(
                        encoding=encoding,
                        base_labels=base_labels,
                        dark_bases=dark_bases,
                    ),
                    fit_kwargs,
                    return_context=True,
                )
            )
        enc: dict[str, Any] = dict(
            encoding=encoding, base_labels=base_labels, dark_bases=dark_bases
        )
        search = None
        if isinstance(fit_kwargs.get("phasing"), str) and (
            fit_kwargs["phasing"] == "search"
        ):
            if barcodes is None:
                raise ValueError("phasing='search' needs barcodes")
            if scores is None:  # else searched per quantile by _fit_auto_guarded
                context = _score_context(
                    spots, barcodes["barcode"].values, fit_kwargs.get("seed", 0)
                )
                fit_kwargs["phasing"], search = _search_phasing(
                    spots, enc, fit_kwargs, context
                )
        if scores is None:
            model = fit_base_mixture(spots, **enc, **fit_kwargs)
            if barcodes is not None:
                _warn_if_collapsed(spots, barcodes["barcode"].values, model, fit_kwargs)
        else:
            model = _fit_auto_guarded(
                spots,
                enc,
                fit_kwargs,
                scores,
                context,
                search_phasing=isinstance(fit_kwargs.get("phasing"), str)
                and fit_kwargs["phasing"] == "search",
            )
        if search is not None:
            model["phasing_search"] = search
        if fit_info is not None:
            fit_info.update(_mixture_fit_info(model, fit_kwargs))
    library = None
    extra_meta: list = []
    if library_mismatches is not None:
        if barcodes is None:
            raise ValueError("library_mismatches needs barcodes")
        if library_mismatches not in (1, 2):
            raise ValueError(
                f"library_mismatches must be 1 or 2, got {library_mismatches}"
            )
        candidates = list(barcodes["barcode"].astype(str))
        decoys: list[str] = []
        if library_decoys is not None:
            # A decoy that is also a library barcode, ignoring case as
            # _library_index matches bases, would be merged with it or share its
            # likelihood, giving every read of that barcode a wrong margin: drop it.
            fold, to_label = _label_lookup([str(b) for b in model["base_labels"]])

            def _bases(b: str) -> str:
                return "".join(
                    to_label.get(ch, ch) for ch in (b.upper() if fold else b)
                )

            targets = {_bases(b) for b in candidates}
            given = list(dict.fromkeys(str(d) for d in library_decoys))
            decoys = [d for d in given if _bases(d) not in targets]
            if len(decoys) < len(given):
                logger.warning(
                    f"Dropped {len(given) - len(decoys):,} of {len(given):,} "
                    "library_decoys that are library barcodes"
                    + (" (ignoring case)" if fold else "")
                )
            candidates += decoys
            if library_estimation_decoys is not None:
                taken = targets | {_bases(d) for d in decoys}
                given = list(dict.fromkeys(str(d) for d in library_estimation_decoys))
                estimation = [d for d in given if _bases(d) not in taken]
                if len(estimation) < len(given):
                    logger.warning(
                        f"Dropped {len(given) - len(estimation):,} of {len(given):,} "
                        "library_estimation_decoys that are library barcodes or "
                        "library_decoys" + (" (ignoring case)" if fold else "")
                    )
                candidates += estimation
        elif library_estimation_decoys is not None:
            raise ValueError("library_estimation_decoys needs library_decoys")
        lib = _library_index(
            candidates, model["base_labels"], spots.sizes["t"], library_mismatches
        )
        if library_decoys is not None:
            # kept candidates are returned as given; no decoy is a library barcode
            lib["is_decoy"] = np.isin(np.asarray(lib["seqs"], dtype=str), decoys)
        if not set(lib["seqs"]) & set(candidates[: len(barcodes)]):
            raise ValueError(
                "library_mismatches: no library barcode is "
                f"{spots.sizes['t']} bases long and made of the base labels "
                f"{''.join(map(str, model['base_labels']))}"
            )
        library = dict(
            lib=lib,
            max_cost=float(library_max_cost),
            min_margin=float(library_min_margin),
        )
        extra_meta = [
            ("barcode_uncorrected", _STR_DTYPE),
            ("mismatches", np.float64),
            ("library_cost", np.float64),
            ("library_margin", np.float64),
        ]
        if library_decoys is not None:
            extra_meta.append(("library_decoy_margin", np.float64))
    if model.get("unmix") is not None:
        fit_cycles = np.asarray(model.get("cycles", []))
        if not np.array_equal(fit_cycles, np.asarray(spots.t.values)):
            raise ValueError(
                "The model corrects carryover between the cycles it was fit on "
                f"({list(fit_cycles)}), but spots has cycles {list(spots.t.values)}"
            )
    return _decode(
        spots=spots,
        barcodes=barcodes,
        f=_decode_mixture_chunk,
        model=model,
        library=library,
        extra_meta=extra_meta,
        # Dask chunks already run in parallel
        n_threads=(
            1
            if isinstance(spots.data, da.Array)
            else _em_n_threads(fit_kwargs.get("n_threads"))
        ),
    )


def estimate_phasing(
    spots: xr.DataArray,
    barcodes: Sequence[str] | NDArray,
    whitelist: pd.DataFrame | Sequence[str] | NDArray | None = None,
    n_mismatches: int = 1,
    delta_mismatches: int = 1,
    by_t: bool = False,
) -> dict[str, float | int] | pd.DataFrame:
    """Estimate phasing and pre-phasing from called barcodes and a barcode library.

    Under first-order carryover, the signal of cycle ``t`` is a mix of the base at
    ``t`` (fraction ``1 - p - q``), the base at ``t - 1`` (phasing, fraction ``p``:
    molecules one cycle behind) and the base at ``t + 1`` (pre-phasing, fraction
    ``q``: molecules one cycle ahead).

    Each read is normalized by its background and amplitude.  The background of a
    channel is the median over the read's cycles in which neither that cycle's base
    nor its neighbors' bases fire the channel, and the amplitude is the median of
    the background-subtracted signal of the channels the read's bases fire.
    Phasing is then estimated from the normalized signal in channels fired by the
    previous base but not by the current or next base, relative to a control of
    channels fired by none of the three.  Pre-phasing uses channels fired by the
    next base but not by the current or previous base.  The difference of medians
    is taken per cycle, channel and current base, so offsets specific to a channel
    or cycle (e.g. background that drifts over cycles) cancel, as does residual
    crosstalk from the current base, which would otherwise bias the estimates when
    the library's neighboring bases are correlated.  The differences are averaged
    with weights equal to the number of values.  Because the amplitude is measured
    on signal that has already lost ``p + q`` to carryover, the estimates are
    rescaled to fractions of the read's total signal.

    Only consecutive cycles are compared: when a cycle was not imaged (e.g. ``t``
    of 5 then 7), the cycles on either side of the gap are not neighbors.

    :func:`decode_mixture` (``phasing="auto"``, see :func:`fit_base_mixture`)
    estimates and corrects carryover itself, from its own calls and for any
    encoding; this function is for measuring carryover from a set of calls, e.g.
    to compare runs or to choose a fixed ``phasing``.

    The estimates measure any signal carried over from the neighboring cycles, not
    only phasing: dye left over from incomplete cleavage also appears as phasing
    (but not as pre-phasing).  Phasing accumulates over cycles, so phasing estimates
    that rise with ``t`` (``by_t=True``) point to phasing rather than leftover dye.
    The estimates assume intensities proportional to the amount of dye.  Linear
    filters such as :func:`scallops.spots.transform_log` (a Laplacian of Gaussian)
    keep this, but a nonlinear transform such as a logarithm would distort them.

    With a `whitelist`, the reads used are those whose called barcode is within
    `n_mismatches` of a library barcode (and at least `delta_mismatches` closer to it
    than to the next closest, as in :func:`correct_mismatches`), and that library
    barcode gives the read's bases.  Reads with a mismatch are worth including:
    carryover causes miscalls, so exact matches alone are biased toward reads with
    little carryover.  Without a `whitelist`, `barcodes` are taken as the bases of
    every read.

    With a `whitelist`, the result also counts perfect reads, whose barcode exactly
    matches the library, before and after correcting carryover.  The correction
    removes the estimated carryover from every read: in each channel, the cycles of
    a read are mixed by the tridiagonal matrix :math:`M` with :math:`1 - p - q` on
    the diagonal, :math:`p` below it and :math:`q` above it, so the spots are
    multiplied by :math:`M^{-1}` (negative estimates are taken as 0; rows of
    :math:`M` are normalized to sum to 1, and cycles across a gap are not mixed).  Each cycle is
    then called as its brightest channel, as in :func:`decode_max`, so compare the
    corrected count with ``n_perfect`` when `barcodes` come from
    :func:`decode_max`.  A library base that is not a channel label cannot be
    called this way, and the corrected count is then None.

    Bases are the channel labels in ``spots.c``, one base per channel, as in
    :func:`decode_max`.  A base in `barcodes` that is not a channel label fires no
    channel (e.g. a dark G).  Correct channel crosstalk first
    (:func:`apply_channel_crosstalk_matrix`): crosstalk from the current base into
    a neighbor's channel would otherwise be counted as carryover.  Spots are loaded
    into memory, so pass a sample of reads (e.g. those that exactly match the
    library).

    :param spots: Spots with dimensions (read, t, c).
    :param barcodes: Called barcode of each read, one character per cycle, in the
        order of `spots` (e.g. the ``barcode`` column of :func:`decode_max`).
        Without a `whitelist`, these must be the reads' true bases.
    :param whitelist: Barcode library, as a data frame with column ``barcode`` or a
        sequence of barcodes.  Barcodes whose length differs from the number of
        cycles are ignored.
    :param n_mismatches: With a `whitelist`, use reads within this many mismatches
        of their closest library barcode (0 for exact matches only).
    :param delta_mismatches: With a `whitelist`, use reads whose second-closest
        library barcode has at least this many more mismatches than the closest.
    :param by_t: Estimate per cycle instead of pooling all cycles.  Phasing is
        undefined (NaN) for the first cycle and any cycle after a gap in ``t``, and
        pre-phasing for the last cycle and any cycle before a gap.
    :return: With ``by_t=False``, a dict with ``phasing`` and ``prephasing``
        (fractions of a read's signal), the number of values each was estimated from
        (``n_phasing``, ``n_prephasing``), and the number of reads used
        (``n_reads``: reads assigned to a library barcode, with a measurable
        background and amplitude).  With a `whitelist`, it also has ``n_perfect``,
        the number of reads in `spots` whose barcode is in the library, and
        ``n_perfect_corrected``, the number after correcting carryover with the
        pooled estimates.  With ``by_t=True``, a DataFrame indexed by ``t`` with
        columns ``phasing``, ``prephasing``, ``n_phasing`` and ``n_prephasing``,
        and, with a `whitelist`, the two counts in its ``attrs``.

    :example:

        .. code-block:: python

            from scallops.reads import (
                apply_channel_crosstalk_matrix,
                channel_crosstalk_matrix,
                decode_max,
                estimate_phasing,
            )

            corrected = apply_channel_crosstalk_matrix(
                spots, channel_crosstalk_matrix(spots)
            )
            reads = decode_max(corrected)
            estimate_phasing(corrected, reads["barcode"].values, whitelist=barcodes_df)
            # {'phasing': 0.012, 'prephasing': 0.021, ...,
            #  'n_perfect': 8022, 'n_perfect_corrected': 8150}
    """
    spots = spots.transpose("read", "t", "c")
    n, T, C = spots.shape
    barcodes = np.asarray(barcodes, dtype=str)
    if len(barcodes) != n:
        raise ValueError(f"{len(barcodes)} barcodes for {n} reads")
    if n and (np.char.str_len(barcodes) != T).any():
        raise ValueError(f"Every barcode must have one base per cycle ({T})")
    channels = [str(c) for c in spots.c.values]
    if any(len(c) != 1 or not c.isascii() for c in channels):
        raise ValueError(f"Channel labels must be single bases, got {channels}")
    all_spots, calls, library = spots, barcodes, None
    if whitelist is not None:
        library = _library(whitelist, T)
        keep, barcodes = _whitelist_bases(
            barcodes, library, n_mismatches, delta_mismatches
        )
        spots = spots.isel(read=keep)
        n = len(keep)

    x = np.asarray(spots.data, dtype=float)  # loads dask-backed spots
    chars = barcodes.astype(f"S{T}").view("S1").reshape(n, T)
    current = np.unique(chars, return_inverse=True)[1].reshape(n, T)  # base codes
    current = np.broadcast_to(current[..., np.newaxis], (n, T, C))
    on = np.stack([chars == c.encode() for c in channels], axis=-1)  # (read, t, c)
    adjacent = _adjacent_cycles(spots.t.values)[np.newaxis, :, np.newaxis]
    on_prev = np.zeros_like(on)
    on_prev[:, 1:] = on[:, :-1] & adjacent
    on_next = np.zeros_like(on)
    on_next[:, :-1] = on[:, 1:] & adjacent
    # channel off at t and at both neighbors, which must be imaged cycles
    has_prev = np.ones((1, T, 1), dtype=bool)
    has_prev[:, 1:] = adjacent
    has_next = np.ones((1, T, 1), dtype=bool)
    has_next[:, :-1] = adjacent
    clean = ~on & ~on_prev & ~on_next & has_prev & has_next

    with warnings.catch_warnings():  # reads without clean or on cycles give NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        background = np.nanmedian(np.where(clean, x, np.nan), axis=1)  # (read, c)
        d = x - background[:, np.newaxis, :]
        amplitude = np.nanmedian(np.where(on, d, np.nan).reshape(n, T * C), axis=1)
    ok = np.isfinite(amplitude) & (amplitude > 0)
    if ok.sum() < 100:
        logger.warning(
            f"Estimating phasing from {int(ok.sum())} reads; estimates are unreliable "
            "with fewer than about 100"
        )
    xn = d / np.where(ok, amplitude, np.nan)[:, np.newaxis, np.newaxis]
    finite = np.isfinite(xn)
    lag = on_prev & ~on & ~on_next & finite
    lead = on_next & ~on & ~on_prev & finite
    control = clean & finite

    def carryover(cycles: slice) -> tuple[float, float, int, int]:
        x_t, ctrl_t, cur_t = xn[:, cycles], control[:, cycles], current[:, cycles]
        p, n_p = _channel_offset(x_t, lag[:, cycles], ctrl_t, cur_t)
        q, n_q = _channel_offset(x_t, lead[:, cycles], ctrl_t, cur_t)
        # the amplitude is measured on signal that kept 1 - p - q of the read
        scale = 1 + np.nan_to_num(p) + np.nan_to_num(q)
        return p / scale, q / scale, n_p, n_q

    p, q, n_p, n_q = carryover(slice(None))
    counts: dict[str, int | None] = {}
    if library is not None:
        counts["n_perfect"] = int(np.isin(calls, library).sum())
        counts["n_perfect_corrected"] = _count_perfect_corrected(
            all_spots, channels, library, p, q
        )
    if not by_t:
        return dict(
            phasing=p,
            prephasing=q,
            n_phasing=n_p,
            n_prephasing=n_q,
            n_reads=int(ok.sum()),
            **counts,
        )
    rows = [carryover(slice(t, t + 1)) for t in range(T)]
    df = pd.DataFrame(
        rows,
        columns=["phasing", "prephasing", "n_phasing", "n_prephasing"],
        index=pd.Index(spots.t.values, name="t"),
    )
    df.attrs.update(counts)
    return df


def _library(whitelist: pd.DataFrame | Sequence[str] | NDArray, length: int) -> NDArray:
    """Unique library barcodes with one base per cycle."""
    if isinstance(whitelist, pd.DataFrame):
        whitelist = whitelist["barcode"].values
    library = np.unique(np.asarray(whitelist, dtype=str))
    return library[np.char.str_len(library) == length]


def _count_perfect_corrected(
    spots: xr.DataArray, channels: list[str], library: NDArray, p: float, q: float
) -> int | None:
    """Reads whose brightest-channel calls match the library after removing carryover.

    :return: The count, or None if a library base is not a channel label.
    """
    T = spots.sizes["t"]
    if set("".join(library)) - set(channels):
        logger.info(
            "Not counting perfect reads after correction: the library has bases that "
            "fire no channel, which brightest-channel calls cannot give"
        )
        return None
    if spots.sizes["read"] == 0:
        return 0
    p, q = max(np.nan_to_num(p), 0.0), max(np.nan_to_num(q), 0.0)
    unmix = _phasing_unmix(spots.t.values, p, q)
    data = spots.data
    if isinstance(data, da.Array):
        idx = da.einsum("st,rtc->rsc", unmix, data).argmax(axis=2).compute()
    else:
        idx = np.einsum("st,rtc->rsc", unmix, np.asarray(data, dtype=float)).argmax(2)
    codes = np.array([ord(c) for c in channels], dtype=np.uint8)
    corrected = np.ascontiguousarray(codes[idx]).view(f"S{T}")[:, 0].astype(str)
    return int(np.isin(corrected, library).sum())


def _whitelist_bases(
    barcodes: NDArray,
    library: NDArray,
    n_mismatches: int,
    delta_mismatches: int,
) -> tuple[NDArray, NDArray]:
    """Reads assigned to a library barcode, and that barcode as each read's bases.

    :param library: Library barcodes from :func:`_library`.
    :return: Indices of the assigned reads, and their library barcodes.
    """
    bases = np.where(np.isin(barcodes, library), barcodes, "")
    unmatched = np.unique(barcodes[bases == ""])
    if n_mismatches > 0 and len(library) and len(unmatched):
        df = _hamming_distance(_fit_whitelist(library), unmatched)
        ok = (df["mismatches"] <= n_mismatches) & (
            df["mismatches2"] - df["mismatches"] >= delta_mismatches
        )
        closest = dict(zip(df.index[ok], df["closest_match"][ok]))
        missing = bases == ""
        bases[missing] = [closest.get(b, "") for b in barcodes[missing]]
    keep = np.flatnonzero(bases != "")
    return keep, bases[keep].astype(str)


def _channel_offset(
    x: NDArray, mask: NDArray, control: NDArray, strata: NDArray
) -> tuple[float, int]:
    """Median of ``x[mask]`` minus median of ``x[control]`` per group, averaged.

    Groups are the combinations of every axis after the first (reads), e.g. each
    (cycle, channel) pair of a ``(read, t, c)`` array, split further by the values
    of `strata` (an integer array of the same shape, e.g. the current base).

    :return: The per-group differences averaged with weights equal to the number of
        masked values, and the total number of masked values (NaN and 0 if no group
        has both masked and control values).
    """
    n, size = x.shape[0], int(np.prod(x.shape[1:]))
    x, mask, control, strata = (a.reshape(n, size) for a in (x, mask, control, strata))
    estimates: list[float] = []
    counts: list[int] = []
    for g in range(x.shape[1]):
        for s in np.unique(strata[:, g]):
            in_s = strata[:, g] == s
            values = x[in_s & mask[:, g], g]
            reference = x[in_s & control[:, g], g]
            if len(values) and len(reference):
                estimates.append(float(np.median(values) - np.median(reference)))
                counts.append(len(values))
    if not counts:
        return np.nan, 0
    return float(np.average(estimates, weights=counts)), int(sum(counts))


def _polar_thresholds_from_wcor(
    w_cor: NDArray,
    E: NDArray,
    base_labels: NDArray,
    bright_rows: NDArray,
    w_cor_bases: Sequence[str] | None = None,
) -> NDArray:
    """Infer the expected polar angle of each bright base from the xtalk matrix.

    Computes the expected signal of each dye via the forward xtalk model
    (``W_fwd = inv(w_cor)``) and projects it onto the 2 data channels. Angle
    boundaries are then placed at the midpoints between adjacent bases by
    :func:`_polar_angle_bins`. Fully parameter-free.

    Two cases, chosen from the size of ``w_cor``:

    * ``w_cor`` is over the 2 data channels: each data channel is one dye, and a
      base's signal is the mixture of the dyes in its encoding row,
      ``E[b] @ e_soft``. If ``w_cor_bases`` is given, ``w_cor`` is reordered to the
      data channel order, otherwise it is assumed to already be in that order.
    * ``w_cor`` is over more physical channels than data channels (e.g. 2-color
      data synthesized from 3 single-base channels): each physical channel is the
      dye of the base named in ``w_cor_bases``, and data channel ``k`` is taken as
      the max over the physical channels of the bases with ``E[b, k] > 0``.

    :param w_cor: ``(n, n)`` xtalk correction matrix from
        :func:`channel_crosstalk_matrix`.
    :param E: ``(n_bases, 2)`` encoding matrix.
    :param base_labels: Base label for each row of ``E``.
    :param bright_rows: Indices of the bright rows of ``E``.
    :param w_cor_bases: Base imaged in each physical channel of ``w_cor``, e.g.
        the ``c`` coordinate of the spots ``w_cor`` was estimated from. Required
        when ``w_cor`` has more channels than ``E``. When ``w_cor`` is over the
        data channels, each named base must fire exactly one data channel.
    :return: Expected angle in degrees of each base in ``bright_rows``.
    """
    n_xtalk = w_cor.shape[0]
    n_data = E.shape[1]
    labels = list(base_labels)

    if w_cor_bases is None:
        if n_xtalk != n_data:
            raise ValueError(
                f"w_cor has {n_xtalk} channels but the data has {n_data}; pass "
                f"w_cor_bases with the base imaged in each of the {n_xtalk} channels"
            )
    else:
        if len(w_cor_bases) != n_xtalk:
            raise ValueError(
                f"w_cor_bases has {len(w_cor_bases)} entries but w_cor has "
                f"{n_xtalk} channels"
            )
        unknown = [b for b in w_cor_bases if b not in labels]
        if unknown:
            raise ValueError(f"w_cor_bases {unknown} are not in the base labels")
        phys_rows = np.array([labels.index(b) for b in w_cor_bases])
        if n_xtalk == n_data:
            # data channel fired by the base in each w_cor channel
            data_ch = []
            for b, row in zip(w_cor_bases, phys_rows):
                fired = np.where(E[row] > 0)[0]
                if len(fired) != 1:
                    raise ValueError(
                        f"Base {b} in w_cor_bases must fire exactly one data "
                        "channel when w_cor is over the data channels"
                    )
                data_ch.append(fired[0])
            if sorted(data_ch) != list(range(n_data)):
                raise ValueError(
                    "w_cor_bases must name one base per data channel when w_cor "
                    "is over the data channels"
                )
            order = np.argsort(data_ch)  # w_cor channel for each data channel
            w_cor = w_cor[np.ix_(order, order)]

    w_fwd = np.linalg.inv(w_cor)
    col_sums = w_fwd.sum(axis=0, keepdims=True).clip(1e-9)
    e_soft = (w_fwd / col_sums).T  # (n_xtalk, n_xtalk): rows = dyes, cols = channels

    if n_xtalk == n_data:
        centroids = E[bright_rows] @ e_soft  # (n_bright, 2)
    else:
        # physical channels that make up each data channel
        groups = [np.where(E[phys_rows, k] > 0)[0] for k in range(n_data)]
        centroids = np.zeros((len(bright_rows), n_data))
        for i, row in enumerate(bright_rows):
            dye = np.where(phys_rows == row)[0]
            if len(dye) != 1:
                raise ValueError(
                    f"Base {labels[row]} must appear exactly once in w_cor_bases"
                )
            for k, group in enumerate(groups):
                centroids[i, k] = e_soft[dye[0], group].max() if len(group) else 0.0

    return np.degrees(np.arctan2(centroids[:, 1] + 1e-9, centroids[:, 0] + 1e-9))


def _rfrac_from_sweep(
    Rn: NDArray,
    bright_calls: NDArray,
    dark_base_idx: int,
    base_labels_arr: NDArray,
    whitelist: NDArray,
    n_grid: int = 20,
) -> float | None:
    """Find the r_frac that maximizes whitelist mapping rate via a vectorized grid sweep.

    All r_frac values in ``[0.05, 0.40]`` are evaluated simultaneously using
    broadcasting — no Python loop over the grid.  Cost is O(n·T·G) in memory
    and O(n·T·G + n·G·log|WL|) in time, where G = ``n_grid``.

    :param Rn: ``(n, T)`` per-read normalized radius ``R / R_max``.
    :param bright_calls: ``(n, T)`` base index (into ``base_labels_arr``) when
        the cycle is classified as bright.
    :param dark_base_idx: Index into ``base_labels_arr`` for the dark base.
    :param base_labels_arr: Ordered base labels (length = alphabet size).
    :param whitelist: 1-D array of barcode strings.
    :param n_grid: Number of evenly-spaced r_frac candidates in ``[0.05, 0.40]``.
    :return: Optimal r_frac as a float, or ``None`` if no whitelist barcode has
        length ``T``.
    """
    T = Rn.shape[1]
    n_bases = len(base_labels_arr)
    powers = (n_bases ** np.arange(T)).astype(np.int64)

    # Encode whitelist as sorted int64 array.
    # Single join+encode avoids one Python .encode() call per barcode.
    char_to_idx = {label: i for i, label in enumerate(base_labels_arr)}
    wl_valid = [s for s in whitelist if len(s) == T]
    if not wl_valid:
        return None
    cmap = np.zeros(256, dtype=np.int64)
    for label, idx in char_to_idx.items():
        cmap[ord(label)] = idx
    bc_bytes = np.frombuffer("".join(wl_valid).encode("ascii"), dtype=np.uint8).reshape(
        -1, T
    )
    wl_ints = np.sort((cmap[bc_bytes] * powers).sum(axis=1))

    # Precompute base barcode (all bright) and per-cycle dark correction
    bright_ints = (bright_calls.astype(np.int64) * powers).sum(axis=1)  # (n,)
    delta = (np.int64(dark_base_idx) - bright_calls.astype(np.int64)) * powers  # (n, T)

    # Vectorized evaluation — search [0.05, 0.40]; optimal is never above 0.35
    rfrac_grid = np.linspace(0.05, 0.40, n_grid)
    mask = Rn[:, :, np.newaxis] < rfrac_grid[np.newaxis, np.newaxis, :]  # (n, T, G)
    corr = (delta[:, :, np.newaxis] * mask).sum(axis=1)  # (n, G)
    bc = bright_ints[:, np.newaxis] + corr  # (n, G)

    pos = np.searchsorted(wl_ints, bc)
    pos = np.clip(pos, 0, len(wl_ints) - 1)
    rates = (wl_ints[pos] == bc).mean(axis=0)  # (G,)

    return float(rfrac_grid[np.argmax(rates)])


def _polar_angle_bins(
    E: NDArray, bright_rows: NDArray, centroid_angles: NDArray | None = None
) -> tuple[NDArray, NDArray]:
    """Map angle bins to bright bases for a non-orthogonal 2-channel encoding.

    Bright rows are ordered by the angle of their encoding vector
    (ch0-only = 0°, both = 45°, ch1-only = 90°), so calls do not depend on the
    row order of ``E``. One bin edge is placed at the midpoint between the
    expected angles of each pair of adjacent bases.

    :param E: ``(n_bases, 2)`` encoding matrix.
    :param bright_rows: Indices of the bright rows of ``E``.
    :param centroid_angles: Expected angle in degrees of each base in
        ``bright_rows``, e.g. from :func:`_polar_thresholds_from_wcor`. Defaults to
        the encoding angles, which are also used, with a warning, if these angles
        are not in the same order as the encoding angles (e.g. very strong
        crosstalk or a ``w_cor_bases`` that does not match ``w_cor``).
    :return: ``(angle_rows, edges)``: bright rows sorted by angle and the
        ``len(angle_rows) - 1`` ascending bin edges in degrees.
    """
    E_bright = E[bright_rows]
    phi = np.degrees(np.arctan2(E_bright[:, 1], E_bright[:, 0]))
    order = np.argsort(phi)
    if np.any(np.isclose(np.diff(phi[order]), 0)):
        raise ValueError("Bright bases in the encoding must have distinct directions")
    centers = phi[order]
    if centroid_angles is not None:
        w_cor_centers = np.asarray(centroid_angles)[order]
        if np.all(np.diff(w_cor_centers) > 0):
            centers = w_cor_centers
        else:
            logger.warning(
                "Expected base angles from w_cor are not in encoding order, using "
                "encoding angles instead; check that w_cor_bases matches the "
                "channels of w_cor"
            )
    return bright_rows[order], (centers[:-1] + centers[1:]) / 2


def _polar_angle_calls(
    d: NDArray, angle_rows: NDArray, edges: NDArray
) -> tuple[NDArray, NDArray]:
    """Call bright bases from the angle of 2-channel background-subtracted spots.

    :param d: ``(read, t, 2)`` background-subtracted intensities.
    :param angle_rows: Bright rows sorted by angle, from :func:`_polar_angle_bins`.
    :param edges: Ascending bin edges in degrees, from :func:`_polar_angle_bins`.
    :return: ``(theta, calls)``: angle in degrees and called row of ``E``, both
        ``(read, t)``.
    """
    theta = np.degrees(np.arctan2(d[..., 1] + 1e-9, d[..., 0] + 1e-9))
    return theta, angle_rows[np.searchsorted(edges, theta)]


def _decode_polar_chunk(
    spots: NDArray,
    E: NDArray,
    base_labels_arr: NDArray,
    bright_rows: NDArray,
    dark_rows: NDArray,
    has_dark: bool,
    r_frac: float,
    non_orthogonal: bool,
    angle_rows: NDArray,
    angle_edges: NDArray,
    meta_df: pd.DataFrame,
    whitelist: NDArray | None,
    offset: slice | None,
    min_error: float = DEFAULT_MIN_P_ERROR,
) -> pd.DataFrame:
    """Process one chunk of spots through the polar decoder (numpy-only).

    Q is the phred score of P(call): P(dark) for a dark call, and
    P(bright) * P(base | bright) for a bright call, where each factor is a two-class
    softmax on the margin of the decision actually made (in intensity units,
    consistent with :func:`quality_softmax`).
    """
    sp = np.clip(spots, 0.0, None)
    lo = sp.min(axis=1, keepdims=True)
    d = sp - lo

    E_bright = E[bright_rows]
    R = np.sqrt((d**2).sum(axis=-1))  # (read, t)
    if non_orthogonal:
        theta, bright_calls = _polar_angle_calls(d, angle_rows, angle_edges)
        if len(angle_edges) == 0:
            p_base = np.ones_like(R)  # single bright base
        else:
            # margin = perpendicular distance to the nearest angle bin edge;
            # 2-class softmax of [margin, -margin] = sigmoid(2 * margin), margin >= 0
            dtheta = np.radians(
                np.abs(theta[..., np.newaxis] - angle_edges).min(axis=-1)
            )
            margin = R * np.sin(dtheta)
            p_base = 1 / (1 + np.exp(-2 * margin))
    else:
        bright_scores = d @ E_bright.T
        bright_calls = bright_rows[bright_scores.argmax(axis=-1)]
        p_base = softmax(bright_scores, axis=-1).max(axis=-1)

    if has_dark:
        R_max = R.max(axis=1, keepdims=True)
        Rn = np.divide(R, R_max, out=np.zeros_like(R), where=R_max > 0)
        dark_mask = Rn < r_frac
        cutoff = r_frac * R_max
        # compare R with the cutoff in intensity units (not Rn with r_frac) so that
        # p is not capped by the [0, 1] range of Rn
        p_bright = softmax(
            np.stack([R, np.broadcast_to(cutoff, R.shape)], axis=-1), axis=-1
        )[..., 0]
        p = np.where(dark_mask, 1 - p_bright, p_bright * p_base)
    else:
        dark_mask = np.zeros(d.shape[:2], dtype=bool)
        p = p_base

    calls = np.where(dark_mask, dark_rows[0] if has_dark else 0, bright_calls)

    p_error = 1 - p
    p_error[p_error < min_error] = min_error
    Q = -10 * np.log10(p_error)
    df = (
        meta_df.iloc[offset.start : offset.stop].copy()
        if offset is not None
        else meta_df.copy()
    )
    df.index.name = None
    df["barcode"] = ["".join(base_labels_arr[row]) for row in calls.astype(int)]
    df["Q"] = list(Q)
    df["Q_mean"] = Q.mean(axis=1)
    df["Q_min"] = Q.min(axis=1)
    if whitelist is not None:
        df["barcode_match"] = df["barcode"].isin(whitelist)
    return df


_PEAK_LABEL_COL = "__peak_label__"


def _peaks_in_labels(peaks: pd.DataFrame, labels: NDArray) -> pd.DataFrame:
    """Keep peaks that fall inside a label.

    :param peaks: Peaks with `y` and `x` columns.
    :param labels: Segmentation array (y,x).
    :return: Peaks where the label is > 0, with the label in column
        `_PEAK_LABEL_COL`.
    """
    peak_labels = labels[peaks["y"].values, peaks["x"].values]
    in_labels = peak_labels > 0
    peaks = peaks[in_labels].copy()
    peaks[_PEAK_LABEL_COL] = peak_labels[in_labels]
    return peaks


def _auto_read_chunk_size(
    n_reads: int,
    n_threads: int,
    chunks_per_thread: int = 3,
    min_chunk_size: int = 50_000,
    max_chunk_size: int = 500_000,
) -> int:
    """Number of reads per chunk giving about `chunks_per_thread` chunks for each thread.

    The size is clamped to [`min_chunk_size`, `max_chunk_size`]: small chunks
    duplicate per-chunk work (e.g. mismatch correction of the same barcodes) and
    create many small output files; large chunks limit parallelism.

    :param n_reads: Total number of reads.
    :param n_threads: Number of threads available for processing.
    :param chunks_per_thread: Target number of chunks per thread.
    :param min_chunk_size: Minimum number of reads per chunk.
    :param max_chunk_size: Maximum number of reads per chunk.
    :return: Number of reads per chunk.

    >>> _auto_read_chunk_size(10_000_000, 32)
    104167
    >>> _auto_read_chunk_size(20_000, 32)
    50000
    >>> _auto_read_chunk_size(100_000_000, 8)
    500000
    """
    chunk_size = math.ceil(n_reads / (max(1, n_threads) * max(1, chunks_per_thread)))
    return int(min(max(chunk_size, min_chunk_size), max_chunk_size))


def decode_polar(
    spots: xr.DataArray,
    barcodes: pd.DataFrame | None = None,
    encoding: NDArray | None = None,
    base_labels: list[str] | NDArray | None = None,
    dark_bases: list[str] | None = None,
    w_cor: NDArray | None = None,
    w_cor_bases: Sequence[str] | None = None,
    r_frac: float | None = None,
    n_reads: int = 50_000,
) -> pd.DataFrame | dd.DataFrame:
    """Call reads using polar-coordinate classification.

    Separates signal into two independent properties:

    * **Radius** :math:`R = \\|\\mathbf{x} - \\mathbf{lo}\\|_2` — detects dark bases
      (all channels quiet below :math:`r_{\\text{frac}} \\cdot R_{\\max}`).
    * **Direction** — determines which bright base fired.

    Here :math:`\\mathbf{x}` is the spot intensities clipped at 0,
    :math:`\\mathbf{lo}` each read's minimum over cycles in each channel,
    :math:`\\mathbf{d} = \\mathbf{x} - \\mathbf{lo}`, and :math:`R_{\\max}` the
    read's largest :math:`R` over cycles.

    Two direction strategies, chosen automatically from the encoding matrix:

    **Orthogonal encoding** (each bright base fires exactly one channel,
    e.g. 4-color identity or 3-color dark-base):

    .. math::

        \\text{calls} = \\arg\\max_b\\; (\\mathbf{x} - \\mathbf{lo}) \\cdot E[b,:]

    **Non-orthogonal encoding** (some bright base fires multiple channels,
    e.g. Illumina 2-color where A fires both red and green):

    .. math::

        \\theta = \\arctan\\!\\left(\\frac{d_{c_1}}{d_{c_0}}\\right),
        \\quad \\text{classified into one angle bin per bright base}

    The branching depends on the **encoding matrix**, not on channel count —
    orthogonal chemistries use the dot-product regardless of dimensionality.

    Non-orthogonal encodings require exactly 2 channels.  Bright bases are
    ordered by the angle of their encoding vector (ch0-only = 0°, both = 45°,
    ch1-only = 90°), so the row order of ``encoding`` does not matter, and the
    :math:`n_{\\text{bright}} - 1` bin edges are placed at the midpoints between
    the expected angles of adjacent bases.  The expected angles are derived
    parameter-free from ``w_cor`` and ``w_cor_bases`` (the signal of each base
    under ``inv(w_cor)``); if ``w_cor`` is ``None``, the encoding
    angles are used, giving edges at 22.5° and 67.5° for the usual 3 bright
    bases.

    **Quality scores.** Per-cycle ``Q`` is the phred score of the probability
    that the call made is correct, factored into the two decisions above:

    .. math::

        p = \\begin{cases}
            p_{\\text{dark}} & \\text{dark call} \\\\
            p_{\\text{bright}} \\cdot p_{\\text{base}} & \\text{bright call}
        \\end{cases},
        \\qquad Q = -10 \\log_{10} \\max(1 - p,\\; 10^{-6})

    so ``Q`` is capped at 60. Each factor is a two-class softmax on the margin of
    its decision, in intensity units (as in :func:`quality_softmax`):

    * **Dark vs. bright** — softmax of :math:`R` against the cutoff
      :math:`r_{\\text{frac}} \\cdot R_{\\max}`; :math:`p_{\\text{dark}}` and
      :math:`p_{\\text{bright}}` are the probabilities of the side called.
      Omitted when there are no dark bases.
    * **Bright base, orthogonal** — :math:`p_{\\text{base}} = \\max_b
      \\operatorname{softmax}_b\\big((\\mathbf{x} - \\mathbf{lo}) \\cdot E[b,:]\\big)`
      over the bright bases.
    * **Bright base, non-orthogonal** — with :math:`\\Delta\\theta` the angle to the
      nearest angle bin edge,
      the margin is the perpendicular distance to that edge,
      :math:`m = R \\sin\\Delta\\theta`, and
      :math:`p_{\\text{base}} = \\operatorname{softmax}(m, -m)_0 = 1 / (1 + e^{-2m})`.

    Cycles near the dark cutoff or a bin edge therefore score low, and clearly
    bright or clearly dark cycles score high. Because the margins are in intensity
    units, ``Q`` depends on the intensity scale of ``spots`` and is a relative
    confidence rather than a calibrated error rate.

    :param spots: Spot DataArray from :func:`peaks_to_bases`, dims ``(read, t, c)``.
    :param barcodes: Whitelist DataFrame with column ``'barcode'``; adds a
        ``barcode_match`` column to the result when provided and, when ``r_frac``
        is ``None`` and there is a dark base, is used to choose ``r_frac``.
    :param encoding: ``(n_bases, n_channels)`` encoding matrix.  All-zero rows
        indicate dark bases; at most one is allowed.  Takes priority over
        ``dark_bases``.  If neither is given, each channel of ``spots.c`` is a base
        and there is no dark base.
    :param base_labels: Base labels of length ``n_bases``, required with
        ``encoding``.
    :param dark_bases: Shorthand for 1:1 channel→base chemistry with a named dark
        base (at most one).  Builds the encoding matrix via :func:`make_encoding`.
    :param w_cor: Xtalk correction matrix from :func:`channel_crosstalk_matrix`.
        Used to derive angle thresholds for non-orthogonal encodings.
    :param w_cor_bases: Base imaged in each channel of ``w_cor``, e.g.
        ``list(spots_used_for_w_cor.c.values)``. Required when ``w_cor`` has more
        channels than ``spots`` (e.g. 2-color data synthesized from 3 channels).
        When ``w_cor`` is over the channels of ``spots``, it is optional and is
        used to reorder ``w_cor`` to the channel order of ``spots``; each named
        base must then fire exactly one channel.
    :param r_frac: Per-read fraction of :math:`R_{\\max}` below which a cycle
        is classified as the dark base.  Ignored when no dark bases exist.
        When ``None`` (default) and there is a dark base, it is the value in
        ``[0.05, 0.40]`` (20 evenly spaced candidates) whose calls exactly match
        ``barcodes`` most often on a sample of ``n_reads`` reads, if ``barcodes``
        has barcodes of length :math:`T`; otherwise :math:`0.11\\sqrt{n_c}`, with
        :math:`n_c` the number of channels.
    :param n_reads: Number of randomly sampled reads used to choose ``r_frac`` when
        it is ``None``.
    :return: One row per read, with the coordinates of ``spots.read`` plus
        ``barcode``, ``Q`` (per-cycle quality scores), ``Q_mean``, ``Q_min``, and,
        with ``barcodes``, ``barcode_match``.  A Dask DataFrame if ``spots`` is
        Dask-backed.
    """
    channel_bases = list(spots.c.values)

    # Build encoding matrix
    if encoding is not None:
        E = np.asarray(encoding, dtype=float)
        base_labels_arr = np.asarray(base_labels)
    elif dark_bases is not None and len(dark_bases) > 0:
        E, base_labels_arr = make_encoding(channel_bases, list(dark_bases))
    else:
        E = np.eye(len(channel_bases), dtype=float)
        base_labels_arr = np.array(channel_bases)

    dark_rows = np.where(E.sum(axis=1) == 0)[0]
    bright_rows = np.where(E.sum(axis=1) > 0)[0]
    has_dark = len(dark_rows) > 0
    if len(dark_rows) > 1:
        raise ValueError(
            "decode_polar supports at most one dark base, got "
            f"{list(base_labels_arr[dark_rows])}: dark bases have no signal and "
            "cannot be told apart"
        )

    # Angle thresholds (non-orthogonal only, parameter-free from w_cor)
    E_bright = E[bright_rows]
    non_orthogonal = bool(np.any(E_bright.sum(axis=1) > 1))
    if non_orthogonal:
        if E.shape[1] != 2:
            raise ValueError(
                "Non-orthogonal encodings are only supported with 2 channels, "
                f"got {E.shape[1]}"
            )
        centroid_angles = (
            _polar_thresholds_from_wcor(
                w_cor, E, base_labels_arr, bright_rows, w_cor_bases
            )
            if w_cor is not None
            else None
        )
        angle_rows, angle_edges = _polar_angle_bins(E, bright_rows, centroid_angles)
    else:
        # unused for orthogonal
        angle_rows, angle_edges = bright_rows, np.array([], dtype=float)

    # r_frac: when not given, the value that maximizes whitelist matches on a sample
    whitelist_arr = barcodes["barcode"].values if barcodes is not None else None
    if r_frac is None and has_dark:
        if whitelist_arr is not None:
            # Use up to n_reads spots for the sweep; materialize only that sample
            rng = random.Random(239753)
            random_reads = rng.sample(
                range(0, spots.sizes["read"]), min(n_reads, spots.sizes["read"])
            )
            random_reads = np.sort(random_reads)
            sp_sample = np.clip(spots.isel(read=random_reads).data, 0.0, None)
            if isinstance(sp_sample, da.Array):
                sp_sample = sp_sample.compute()
            lo_s = sp_sample.min(axis=1, keepdims=True)
            d_s = sp_sample - lo_s
            R_s = np.sqrt((d_s**2).sum(axis=-1))
            Rmax_s = R_s.max(axis=1, keepdims=True)
            Rn_s = np.divide(R_s, Rmax_s, out=np.zeros_like(R_s), where=Rmax_s > 0)
            if non_orthogonal:
                _, bc_s = _polar_angle_calls(d_s, angle_rows, angle_edges)
            else:
                bc_s = bright_rows[(d_s @ E_bright.T).argmax(axis=-1)]
            r_frac = _rfrac_from_sweep(
                Rn_s, bc_s, int(dark_rows[0]), base_labels_arr, whitelist_arr
            )
            if r_frac is None:
                logger.warning(
                    f"No whitelist barcodes of length {Rn_s.shape[1]}, "
                    "using default r_frac."
                )
        if r_frac is None:
            r_frac = 0.11 * np.sqrt(len(channel_bases))

    return _decode(
        spots=spots,
        barcodes=barcodes,
        f=_decode_polar_chunk,
        E=E,
        base_labels_arr=base_labels_arr,
        bright_rows=bright_rows,
        dark_rows=dark_rows,
        has_dark=has_dark,
        r_frac=r_frac if r_frac is not None else 0.0,
        non_orthogonal=non_orthogonal,
        angle_rows=angle_rows,
        angle_edges=angle_edges,
    )


def peaks_to_bases(
    maxed: xr.DataArray,
    peaks: pd.DataFrame | dd.DataFrame,
    labels: NDArray | da.Array | xr.DataArray | None = None,
    labels_only: bool = True,
    bases: Sequence[str] | None = ("G", "T", "A", "C"),
    read_chunk_size: Literal["auto"] | int | None = "auto",
) -> xr.DataArray:
    """Convert peaks to bases.

    Memory usage:

    - ``peaks`` is loaded into memory. If it is a dask data frame and ``labels_only``
      is true, peaks outside labels are dropped per partition before loading, so only
      peaks inside labels are held in memory.
    - ``labels`` is loaded into memory as a numpy array if dask-backed. When a
      distributed client is active and ``peaks`` is a dask data frame, ``labels`` is
      scattered to the workers for filtering.
    - ``maxed`` is not loaded. The returned array is lazy if ``maxed`` is dask-backed;
      computing it reads the ``maxed`` chunks that contain peaks, which is typically
      the whole image.

    :param maxed: Maxed array (sigma,t,c,y,x), (t,c,y,x) or (c,y,x) (a ``t``
        dimension is added). A ``sigma`` dimension of size 1 is dropped; with more
        than one sigma, `peaks` needs a ``sigma`` column whose values are all in
        `maxed`.
    :param peaks: Peaks data frame which has been filtered to retain only peaks of
        interest.
    :param labels: Segmentation array (y,x)
    :param labels_only: If true, only return peaks where labels are present. Ignored
        without `labels`.
    :param bases: Base imaged in each channel, used as the ``c`` coordinate; ``None``
        keeps the ``c`` coordinate of `maxed`.
    :param read_chunk_size: Number of reads per chunk for parallel processing, or
        "auto" to choose from the number of reads and dask worker threads. Use None or
        <= 0 for a single chunk. Ignored when `maxed` is not dask-backed.
    :return: DataArray with dimensions (read, t, c), one read per peak, with a coordinate
        on ``read`` for every column of `peaks` (typically ``y``, ``x``, ``sigma``,
        ``peak``), plus ``label`` when `labels` is given.
    """
    if isinstance(labels, xr.DataArray):
        labels = labels.data
    if isinstance(labels, da.Array):
        labels = labels.compute()
    peak_labels = None
    if isinstance(peaks, dd.DataFrame):
        if labels_only and labels is not None:
            from distributed import get_client

            # drop peaks outside labels before loading them into memory
            try:
                labels_arg = get_client().scatter(labels, hash=False)
            except ValueError:  # no distributed client
                labels_arg = labels
            meta = peaks._meta.copy()
            meta[_PEAK_LABEL_COL] = pd.Series(dtype=labels.dtype)
            peaks = peaks.map_partitions(_peaks_in_labels, labels_arg, meta=meta)
            peaks = peaks.compute()
            peak_labels = peaks.pop(_PEAK_LABEL_COL).values
        else:
            peaks = peaks.compute()
    if labels is not None and peak_labels is None:
        peak_labels = labels[peaks["y"].values, peaks["x"].values]
        if labels_only:
            in_labels = peak_labels > 0
            peaks = peaks[in_labels]
            peak_labels = peak_labels[in_labels]
    if "t" not in maxed.dims:
        maxed = maxed.expand_dims("t")

    assert maxed.dims == ("sigma", "t", "c", "y", "x") or maxed.dims == (
        "t",
        "c",
        "y",
        "x",
    ), f"Found dimensions: {maxed.dims}"

    if "sigma" in maxed.dims and maxed.sizes["sigma"] == 1:
        maxed = maxed.squeeze("sigma", drop=True)

    sigma_indices = None
    if "sigma" in maxed.dims:
        sigma_indices = pd.Index(maxed.coords["sigma"].values).get_indexer(
            peaks["sigma"]
        )
        if (sigma_indices < 0).any():
            raise ValueError("Peaks contain sigma values not found in `maxed`")
    bases_array_reads = (
        (
            maxed.isel(
                y=xr.DataArray(peaks["y"]),
                x=xr.DataArray(peaks["x"]),
                sigma=xr.DataArray(sigma_indices),
            )
        )
        if sigma_indices is not None
        else maxed.isel(y=xr.DataArray(peaks["y"]), x=xr.DataArray(peaks["x"]))
    )
    bases_array_reads = bases_array_reads.rename({"dim_0": "read"}).transpose(
        "read", ...
    )
    bases_array_reads.name = "maxed"

    for c in peaks.columns:
        # add columns in peaks
        bases_array_reads.coords[c] = ("read", peaks[c])
    if peak_labels is not None:
        bases_array_reads.coords["label"] = ("read", peak_labels)
    if bases is not None:
        bases_array_reads = bases_array_reads.assign_coords(c=list(bases))
    if not isinstance(bases_array_reads.data, da.Array):
        return bases_array_reads  # in memory: nothing to split
    # Split the gathered spots along `read` so decoding, crosstalk application, mismatch
    # correction, and writing run in parallel.
    n_reads = bases_array_reads.sizes["read"]
    if read_chunk_size == "auto":
        read_chunk_size = _auto_read_chunk_size(n_reads, _dask_total_threads())
    if isinstance(read_chunk_size, str):
        raise ValueError(f"Invalid read chunk size: {read_chunk_size}")
    if read_chunk_size is None or read_chunk_size <= 0:
        read_chunk_size = -1  # single chunk
    elif read_chunk_size < n_reads:
        logger.info(
            f"Processing reads in chunks of {read_chunk_size:,} "
            f"({math.ceil(n_reads / read_chunk_size)} chunks)."
        )
    # rechunk the data only; `.chunk` would also make the read coords lazy. No-op when
    # the chunks already match.
    bases_array_reads = bases_array_reads.copy(
        data=bases_array_reads.data.rechunk(
            {bases_array_reads.get_axis_num("read"): read_chunk_size}
        )
    )
    return bases_array_reads


def merge_sbs_phenotype(
    df_labels: pd.DataFrame | dd.DataFrame,
    df_phenotype: pd.DataFrame | dd.DataFrame,
    df_barcode: pd.DataFrame,
    sbs_cycles: Sequence[int],
    how: Literal["left", "right", "inner", "outer", "cross"] = "outer",
    barcode_prefix: str | None = None,
) -> pd.DataFrame | dd.DataFrame:
    """Combine sequencing and phenotype tables with one row per label.

    The index must be the same in both tables (e.g., both tables generated from the
    same segmentation).

    The barcode table is then joined using its `barcode` column to the most abundant
    (`barcode_0`) and second-most abundant (`barcode_1`) barcodes for each label.
    The key (prefix) of `barcode` used for joining is its bases at the 1-based
    `sbs_cycles`. For barcodes sharing a prefix, only the first is joined, and a
    boolean `duplicate_prefix` column marks prefixes shared by more than one barcode
    (e.g., if insufficient sequencing is available to disambiguate them).

    :param df_labels: Per-label SBS table with ``barcode_0`` and ``barcode_1`` columns
        (as from :func:`assign_barcodes_to_labels`)
    :param df_phenotype: Data frame with phenotype calls
    :param df_barcode: Barcode information data frame
    :param sbs_cycles: List of cycles used (starting at 1)
    :param how: How to join `df_labels` and `df_phenotype`; the barcode table is then
        left-joined
    :param barcode_prefix: Optional prefix to prepend to the barcode table columns
    :return: Combined table; barcode table columns for ``barcode_1`` have the suffix
        ``_1``
    """

    df_barcode = (
        df_barcode.assign(
            prefix=lambda x: x["barcode"].apply(barcode_to_prefix, args=(sbs_cycles,))
        )
    ).set_index("prefix")
    df_barcode["duplicate_prefix"] = df_barcode.index.duplicated(keep=False)

    if isinstance(df_barcode, pd.DataFrame):
        n_barcodes = len(df_barcode)
    df_barcode = df_barcode[~df_barcode.index.duplicated(keep="first")]
    if isinstance(df_barcode, pd.DataFrame):
        n_barcodes_duplicated = len(df_barcode)
        if n_barcodes_duplicated != n_barcodes:
            from scallops.io import pluralize

            n_removed = n_barcodes - n_barcodes_duplicated
            logger.info(
                f"Removed {n_removed:,} duplicate {pluralize('barcode', n_removed)}"
            )

    if barcode_prefix:
        df_barcode = df_barcode.rename(columns=lambda x: barcode_prefix + x)

    df_combined = (
        df_labels.join(df_phenotype, how=how)
        .join(df_barcode, on="barcode_0", rsuffix="_barcode_0")
        .join(
            df_barcode.rename(columns=lambda x: x + "_1"),
            on="barcode_1",
            rsuffix="_barcode_1",
        )
    )
    return df_combined


def barcode_to_prefix(barcode: str, sbs_cycles: Sequence[int]) -> str:
    """Utility function to generate prefixes based on barcodes.

    Intended to be called per-row via ``Series.apply(barcode_to_prefix, args=(sbs_cycles,))``, so
    `barcode` is a single barcode string, not a Series.

    :param barcode: A single barcode string, one base per cycle.
    :param sbs_cycles: Cycles to work on (starting from 1)
    :return: The bases of `barcode` at `sbs_cycles`, concatenated in that order
    """
    return "".join(barcode[c - 1] for c in sbs_cycles)


def read_statistics(reads_df: pd.DataFrame | dd.DataFrame) -> dict[str, float | int]:
    """Compute read statistics, such as mapped_reads, mapped_reads_within_labels, and
    average_reads_per_label.

    :param reads_df: Reads data frame
    :return: Dictionary with keys ``mapped_reads``, ``number_of_reads``, ``mapping_rate``,
        ``mapping_rate_within_labels``, ``mapped_reads_within_labels``,
        ``average_reads_per_label``, ``average_mapped_reads_per_label``,
        ``number_of_unique_barcodes_in_labels``, ``mean_barcode_count_in_labels``,
        ``labels_with_reads``, and ``labels_with_mapped_reads``; plus, only when `reads_df` has
        reads outside any label (``label == 0``), ``mapping_rate_outside_labels`` and
        ``mapped_reads_outside_labels``.
    """
    unique_cell_col = (
        "label" if "unique_label" not in reads_df.columns else "unique_label"
    )
    in_labels = reads_df.query("label!=0")
    outside_labels = reads_df.query("label==0")
    mapping_rate = reads_df.query("barcode_match").shape[0] / reads_df.shape[0]
    mapping_rate_within_labels = (
        (in_labels.query("barcode_match").shape[0] / in_labels.shape[0])
        if in_labels.shape[0] > 0
        else 0
    )

    barcode_matches = in_labels.query("barcode_match==1")

    data = {
        "mapped_reads": reads_df["barcode_match"].sum(),
        "number_of_reads": reads_df.shape[0],
        "mapping_rate": mapping_rate,
        "mapping_rate_within_labels": mapping_rate_within_labels,
        "mapped_reads_within_labels": in_labels["barcode_match"].sum(),
        "average_reads_per_label": in_labels.pipe(len)
        / reads_df[unique_cell_col].nunique(),
        "average_mapped_reads_per_label": barcode_matches.pipe(len)
        / reads_df[unique_cell_col].nunique(),
        "number_of_unique_barcodes_in_labels": barcode_matches.pipe(
            lambda x: x["barcode"].nunique()
        ),
        "mean_barcode_count_in_labels": barcode_matches.pipe(
            lambda x: x["barcode"].value_counts().mean()
        ),
        "labels_with_reads": in_labels[unique_cell_col].nunique(),
        "labels_with_mapped_reads": barcode_matches[unique_cell_col].nunique(),
    }

    if outside_labels.shape[0] > 0:
        mapping_rate_outside_labels = outside_labels.query("barcode_match").shape[
            0
        ] / max(1, outside_labels.shape[0])
        data["mapping_rate_outside_labels"] = mapping_rate_outside_labels
        data["mapped_reads_outside_labels"] = outside_labels["barcode_match"].sum()
    return data


def base_counts(reads_df: pd.DataFrame, normalize: bool = False) -> pd.DataFrame:
    """Compute base counts per cycle.

    :param reads_df: Data frame containing reads
    :param normalize: Whether to normalize the counts
    :return: One row per base and cycle, with columns ``base``, ``t`` (0-based cycle index), and ``count`` (the
        number of reads with that base at that cycle, or its fraction of the cycle's reads if
        `normalize`).
    """
    read_len = reads_df["barcode"].str.len().max()
    counts_df = pd.DataFrame()
    for i in range(read_len):
        counts_df_ = pd.DataFrame()
        counts_df_["count"] = (
            reads_df["barcode"].str[i].value_counts(normalize=normalize)
        )
        counts_df_["t"] = i
        counts_df = pd.concat((counts_df, counts_df_))
    counts_df.index.name = "base"
    return counts_df.reset_index()


def peaks_to_spot_labels(
    peaks: dd.DataFrame | pd.DataFrame, shape: tuple[int, int]
) -> NDArray:
    """Convert peaks to spot labels.

    :param peaks: Peaks data frame which has been filtered to retain only peaks of interest
    :param shape: Shape of the spots output
    :return: Array with spot labels
    """

    spots_labels = np.zeros(shape, dtype=int)
    spots_labels[peaks["y"], peaks["x"]] = np.arange(1, len(peaks) + 1)
    return spots_labels


def annotated_spots(reads_df, shape, bases_order, expand_width=3):
    """Generate an annotated image of spots based on decoded reads.

    This function takes a DataFrame of decoded reads produced by one of the ``decode_*`` functions
    and generates an annotated image of spots based on the decoded information.

    :param reads_df: DataFrame containing decoded reads with columns 'y', 'x', and 'barcode'.
    :param shape: Output shape ``(t, c, y, x)``.
    :param bases_order: Order of bases for mapping to channels.
    :param expand_width: Width to expand each spot label for better visualization. Default is 3.
    :return: Array of shape ``(t, c, y, x)`` that is 255 around each read's ``(y, x)`` in
        the channel of its base at each cycle, else 0.

    :example:

    .. code-block:: python

        import pandas as pd
        from scallops.reads import annotated_spots

        # Create a synthetic reads DataFrame
        reads_df = pd.DataFrame(
            {"y": [10, 20, 30], "x": [15, 25, 35], "barcode": ["ACGT", "TCGA", "GCTA"]}
        )

        # Define shape and bases order
        shape = (4, 4, 50, 50)  # (t, c, y, x)
        bases_order = ["A", "C", "G", "T"]

        # Generate annotated spots
        annotated_image = annotated_spots(reads_df, shape, bases_order)
    """
    spots = np.zeros(shape, dtype=np.uint16)
    decoded = reads_df[["y", "x", "barcode"]]
    decoded = decoded.set_index(["y", "x"])
    decoded = decoded.barcode.apply(lambda x: list(x)).explode()
    decoded = decoded.reset_index()
    decoded["t"] = decoded.groupby(["y", "x"]).cumcount()
    decoded["c"] = decoded.barcode.map(dict(zip(bases_order, range(len(bases_order)))))
    spots[decoded.t, decoded.c, decoded.y, decoded.x] = 255
    return np.array(
        [
            [
                expand_labels(spots[t, c, ...], distance=expand_width)
                for c in range(spots.shape[1])
            ]
            for t in range(spots.shape[0])
        ]
    )


def query_spots(
    spots_labels: NDArray,
    calls: NDArray | pd.DataFrame,
    query: Sequence[str],
    expand_width: int = 1,
) -> NDArray:
    """Mask of spots whose barcode is in a set of query barcodes, optionally expanded.

    :param spots_labels: Spot labels from :func:`peaks_to_spot_labels` (label
        ``i + 1`` for read ``i``).
    :param calls: An array ``(read, cycle)`` of base calls, or a DataFrame with
        ``barcode`` and ``read`` columns.
    :param query: A sequence of barcode strings to query.
    :param expand_width: The width by which to expand the labels (default is 1).
    :return: An array that is 255 at (expanded) matching spots, else 0.

    :example:

    .. code-block:: python

        # Example usage of query_spots
        expanded_labels = query_spots(
            spots_labels, calls, query=["ACTG", "TGCA"], expand_width=2
        )
    """
    error = f"calls is of type {type(calls)} but array or dataframe were expected"

    assert isinstance(calls, (np.ndarray, pd.DataFrame)), error

    if isinstance(calls, np.ndarray):
        joined = np.apply_along_axis("".join, 1, calls)
        matches = np.where(np.isin(joined, query))[0] + 1
    else:
        matches = calls.query("barcode.isin(@query)").read.values + 1
    return expand_labels(np.where(np.isin(spots_labels, matches), 255, 0), expand_width)


def li_speed_slope(
    x: NDArray, y: NDArray, quantile_range: tuple[float, float] = (0.6, 0.999)
) -> Tuple[pd.DataFrame, float]:
    """Computes the slope using the Li and Speed method for crosstalk correction.

    :param x: The independent variable data (e.g., signal intensity).
    :param y: The dependent variable data (e.g., signal intensity in another channel).
    :param quantile_range: Lower and upper quantiles of `x`; points outside are
        excluded (default is (0.6, 0.999)).
    :return: The per-bin points with minimum `y` (columns ``x``, ``y``, ``bin``,
        ``y_pred``) and the fitted slope.

    :reference:

    This method is based on the work of Li and Speed in their paper on crosstalk correction:
    Li, L., & Speed, T. P. (1999). "An estimate of the crosstalk matrix in four-dye
    fluorescence-based DNA sequencing." Electrophoresis, 20(7), 1433-1442.

    :example:

    .. code-block:: python

        # Example usage of li_speed_slope
        df, slope = li_speed_slope(x_data, y_data, quantile_range=(0.6, 0.999))
    """

    df = pd.DataFrame(data=dict(x=x, y=y))
    quantiles = df["x"].quantile(quantile_range).values
    df = df[(df.x >= quantiles[0]) & (df.x <= quantiles[1])]
    # convert x to bins
    # for each bin, find (x, y) where y is minimum
    n_bins = int(np.ceil(2 * np.power(df.x.size, 2 / 5)))
    df["bin"] = pd.cut(df.x, bins=n_bins, labels=False)

    def get_points(_df):
        return _df.iloc[_df.y.argmin()]

    df = df.groupby("bin").apply(get_points)

    qr = QuantileRegressor(solver="highs", fit_intercept=True)
    X = df.x.values.reshape(-1, 1)
    df["y_pred"] = qr.fit(X, df.y).predict(X)
    slope = qr.coef_[0]
    # intercept = qr.intercept_[0]
    return df, slope


def _correct_channel_crosstalk_li_and_speed(
    a: np.array,
    n_iter_max: int = 15,
    slope_threshold: float = 0.05,
    quantile_range: tuple[float, float] = (0.6, 0.999),
    normalize_w: bool = True,
) -> NDArray:
    """Estimate differences in channel intensity and spectral overlap among sequencing
    channels using the method in Li and Speed.

    Describe with crosstalk matrix w (observed = w * true); the corrected data are
    inv(w) * data.

    :param a: data to transform (read x t, c), reads and cycles flattened
    :param n_iter_max: Maximum number of iterations to perform
    :param slope_threshold: Stop iterating when the maximum of the absolute values of the
        c * (c - 1) estimated slopes <= `slope_threshold`
    :param quantile_range: Lower and upper quantiles to include
    :param normalize_w: Whether to normalize the w matrix on every iteration
    :return: The correction matrix inv(w), (c, c)
    """

    only_inverse = True
    n_channels = a.shape[1]
    working_data = a
    _w = None
    _inverse = None
    for li_speed_iter in range(n_iter_max):
        max_slope = 0.0
        w = np.ones((n_channels, n_channels))
        for i in range(n_channels):
            x = working_data[:, i]
            for j in range(n_channels):
                if i != j:
                    y = working_data[:, j]
                    _, slope = li_speed_slope(x, y, quantile_range=quantile_range)
                    max_slope = max(max_slope, abs(slope))
                    w[j, i] = slope

        if max_slope <= slope_threshold:
            break
        if normalize_w:
            w = w / w.sum(axis=0)
            inverse = np.linalg.inv(w)
            _inverse = inverse @ _inverse if _inverse is not None else inverse
            working_data = inverse.dot(working_data.T).T
        else:
            working_data = np.linalg.inv(w).dot(working_data.T).T
            _w = w @ _w if _w is not None else w

    if normalize_w:
        if _inverse is None:
            _inverse = np.zeros((n_channels, n_channels))
            np.fill_diagonal(_inverse, 1)
        if only_inverse:
            return _inverse
        return working_data, _inverse
    else:
        if _w is None:
            _w = np.zeros((n_channels, n_channels))
            np.fill_diagonal(_w, 1)
        w = _w / _w.sum(axis=0)
        inverse = np.linalg.inv(w)

    if only_inverse:
        return inverse
    return inverse.dot(a.T).T, inverse


def li_and_speed_cc_number(bases: xr.DataArray) -> float:
    """Calculates the maximum of the absolute values of the (12 for 4-channels) estimated slopes
    using the Li and Speed method.

    :param bases: Corrected intensities with a ``c`` dimension and a ``label``
        coordinate; only reads with ``label > 0`` are used.
    :return: The cc number.
    """
    a = bases.where(bases.label > 0, drop=True)
    channels = a.c.values
    max_slope: float = 0
    for i, j in product(range(len(channels)), repeat=2):
        x = a.sel(c=channels[i]).to_numpy().flatten()
        if i != j:
            y = a.sel(c=channels[j]).to_numpy().flatten()
            _, slope = li_speed_slope(x, y)
            max_slope = max(max_slope, abs(slope))
    return max_slope


class _OneMismatchIndex:
    """Exact index of equal-length barcodes for lookups within one mismatch.

    Two barcodes are at most one mismatch apart exactly when they agree with some
    one position masked, so each query is a sorted lookup per position rather than
    a nearest-neighbor search.  Barcodes are packed into integer keys (or byte
    strings, for long barcodes).

    :param codes: ``(barcode, position)`` codes from :func:`_encode_alphabet`.
    :param alphabet: Alphabet used to encode ``codes``.
    """

    def __init__(self, codes: NDArray, alphabet: Sequence[str]):
        self.n_alphabet = len(alphabet)
        self.codes = codes
        self.mask = self.n_alphabet + 2  # codes are 1..A, A + 1 for unknown
        base = self.mask + 1
        self.length = codes.shape[1]
        self.int_keys = base**self.length < 2**62
        self.powers = base ** np.arange(self.length, dtype=np.int64)
        self.n = len(codes)
        sorted_keys, order = [], []
        for k in range(self.length):
            key = self._keys(codes, k)
            o = np.argsort(key)
            sorted_keys.append(key[o])
            order.append(o)
        self._set_keys(np.sort(self._keys(codes)), sorted_keys, order)

    def _set_keys(
        self, exact_keys: NDArray, sorted_keys: list[NDArray], order: list[NDArray]
    ) -> None:
        self.exact_keys = exact_keys
        self.exact = self._runs(exact_keys)
        self.sorted_keys = sorted_keys
        self.order = order
        self.masked = [self._runs(key) for key in sorted_keys]
        self._conflicts: tuple[NDArray, NDArray, NDArray] | None = None

    def extend(self, codes: NDArray) -> "_OneMismatchIndex":
        """A new index of the indexed barcodes followed by ``codes``.

        The new keys are sorted and merged into the existing sorted keys, so the
        indexed barcodes are not sorted again.
        """
        new = copy.copy(self)
        new.codes = np.vstack([self.codes, codes])
        new.n = len(new.codes)

        def merge(old: NDArray, keys: NDArray) -> tuple[NDArray, NDArray, NDArray]:
            o = np.argsort(keys)
            keys = keys[o]
            at = np.searchsorted(old, keys)
            return np.insert(old, at, keys), at, o

        exact_keys = merge(self.exact_keys, self._keys(codes))[0]
        sorted_keys, order = [], []
        for k in range(self.length):
            key, at, o = merge(self.sorted_keys[k], self._keys(codes, k))
            sorted_keys.append(key)
            order.append(np.insert(self.order[k], at, o + self.n))
        new._set_keys(exact_keys, sorted_keys, order)
        return new

    @property
    def n_neighbors(self) -> int:
        """Number of one-mismatch neighbors of each barcode, ``L * (A - 1)``."""
        return self.length * (self.n_alphabet - 1)

    def _keys(self, codes: NDArray, masked: int | list[int] | None = None) -> NDArray:
        if masked is not None:
            codes = codes.copy()
            codes[:, masked] = self.mask
        if self.int_keys:
            return codes.astype(np.int64) @ self.powers
        return np.ascontiguousarray(codes).view(f"S{self.length}").ravel()

    @staticmethod
    def _runs(sorted_keys: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Unique keys with the start and length of each one's run."""
        new = np.ones(len(sorted_keys), dtype=bool)
        new[1:] = sorted_keys[1:] != sorted_keys[:-1]
        start = np.flatnonzero(new)
        return sorted_keys[start], start, np.diff(start, append=len(sorted_keys))

    @staticmethod
    def _count(runs: tuple[NDArray, NDArray, NDArray], q: NDArray) -> NDArray:
        """Number of sorted keys equal to each query."""
        uniq, _, cnt = runs
        if len(uniq) == 0:
            return np.zeros(len(q), dtype=np.int64)
        i = np.minimum(np.searchsorted(uniq, q), len(uniq) - 1)
        return np.where(uniq[i] == q, cnt[i], 0)

    def count_within(self, codes: NDArray) -> NDArray:
        """Number of indexed barcodes at most one mismatch from each query (an
        indexed barcode equal to the query included)."""
        n_exact = self._count(self.exact, self._keys(codes))
        n_within = np.zeros(len(codes), dtype=np.int64)
        for k in range(self.length):
            n_within += self._count(self.masked[k], self._keys(codes, k))
        # an exact match matches every mask
        return n_within - (self.length - 1) * n_exact

    def sole_neighbor(self, codes: NDArray) -> NDArray:
        """For each query, the index of the only indexed barcode exactly one
        mismatch from it, or -1 if there is none or more than one.

        For a query equal to no indexed barcode, this is the barcode one-mismatch
        correction (:func:`correct_mismatches` with ``n_mismatches=1`` and
        ``delta_mismatches=1``) corrects it to.  Queries equal to an indexed barcode
        are not meaningful here; look them up exactly first.

        :param codes: ``(query, position)`` codes from :func:`_encode_alphabet`, with
            the alphabet of the index.
        :return: Integer array of indices into the indexed barcodes.
        """
        result = np.full(len(codes), -1, dtype=np.int64)
        n_hits = np.zeros(len(codes), dtype=np.int64)
        for k in range(self.length):
            uniq, start, cnt = self.masked[k]
            if len(uniq) == 0:
                continue
            q = self._keys(codes, k)
            i = np.minimum(np.searchsorted(uniq, q), len(uniq) - 1)
            hit = uniq[i] == q
            n_hits += np.where(hit, cnt[i], 0)
            result[hit] = self.order[k][start[i[hit]]]
        result[n_hits != 1] = -1
        return result

    @staticmethod
    def _group_pairs(
        order: NDArray, runs: tuple[NDArray, NDArray, NDArray]
    ) -> tuple[NDArray, NDArray]:
        """All ordered pairs of distinct barcodes with equal (sorted) keys."""
        _, start, cnt = runs
        big = cnt > 1
        s, c = start[big], cnt[big]

        def expand(first: NDArray, size: NDArray) -> NDArray:  # first + 0..size-1
            return np.repeat(first - (np.cumsum(size) - size), size) + np.arange(
                size.sum()
            )

        elem = expand(s, c)
        elem_start, elem_cnt = np.repeat(s, c), np.repeat(c, c)
        a = np.repeat(elem, elem_cnt)
        b = expand(elem_start, elem_cnt)
        keep = a != b
        return order[a[keep]], order[b[keep]]

    def _neighbor_conflicts(self) -> tuple[NDArray, NDArray, NDArray]:
        """For each indexed barcode's one-mismatch neighbor, the other indexed
        barcodes within one mismatch of it.

        Barcode ``y`` is within one mismatch of a neighbor of ``x`` exactly when
        ``x`` and ``y`` are at most two mismatches apart: one mismatch, at ``p``,
        blocks all of ``x``'s neighbors at ``p``; two, at ``p`` and ``q``, block the
        neighbors taking ``y``'s base at ``p`` or at ``q``; duplicates block all.
        So conflicts come from grouping barcodes with one or two positions masked.

        :return: ``(neighbor, owner, blocker)``: for each ``(neighbor, blocker)``
            pair, an index into the blocked neighbors, whose ``owner`` is the
            barcode they are a neighbor of.
        """
        A = self.n_alphabet
        m = self.n_neighbors
        codes = self.codes.astype(np.int64)
        # neighbor j * (A - 1) + d - 1 of barcode i (base d steps on at position j)
        # has id i * m + j * (A - 1) + d - 1
        all_d = np.arange(A - 1)
        neighbors, blockers = [], []

        def toward(x: NDArray, y: NDArray, j: int) -> NDArray:
            return x * m + j * (A - 1) + (codes[y, j] - codes[x, j]) % A - 1

        for k in range(self.length):
            x, y = self._group_pairs(self.order[k], self.masked[k])
            one = codes[x, k] != codes[y, k]
            if k == 0:  # duplicates agree at every position
                xd, yd = x[~one], y[~one]
                neighbors.append((xd[:, None] * m + np.arange(m)).ravel())
                blockers.append(np.repeat(yd, m))
            x, y = x[one], y[one]
            neighbors.append((x[:, None] * m + k * (A - 1) + all_d).ravel())
            blockers.append(np.repeat(y, A - 1))
        for p in range(self.length):
            for q in range(p + 1, self.length):
                key = self._keys(self.codes, [p, q])
                o = np.argsort(key)
                x, y = self._group_pairs(o, self._runs(key[o]))
                two = (codes[x, p] != codes[y, p]) & (codes[x, q] != codes[y, q])
                x, y = x[two], y[two]
                neighbors.extend([toward(x, y, p), toward(x, y, q)])
                blockers.extend([y, y])
        ids, neighbor = np.unique(np.concatenate(neighbors), return_inverse=True)
        blocker = np.concatenate(blockers)
        return neighbor.astype(np.int32), ids // m, blocker.astype(np.int32)

    def capture(self, selected: NDArray | None = None) -> NDArray:
        """Number of each indexed barcode's one-mismatch neighbors that are within
        one mismatch of no other indexed barcode, i.e. that one-mismatch correction
        (:func:`correct_mismatches` with ``delta_mismatches=1``) assigns to it.

        The neighbor conflicts are computed once, so capture within many subsets of
        the indexed barcodes is cheap.

        :param selected: Boolean mask of the indexed barcodes to correct against
            (all by default); capture is meaningful only for selected barcodes.
        """
        if self._conflicts is None:
            self._conflicts = self._neighbor_conflicts()
        neighbor, owner, blocker = self._conflicts
        if selected is not None:
            neighbor = neighbor[selected[blocker]]
        blocked = np.zeros(len(owner), dtype=bool)
        blocked[neighbor] = True
        return self.n_neighbors - np.bincount(owner[blocked], minlength=self.n)


def _encode_alphabet(
    barcodes: Sequence[str] | NDArray, alphabet: Sequence[str]
) -> NDArray:
    """``(barcode, position)`` codes, 1 to A for the alphabet, A + 1 otherwise."""
    lut = np.full(256, len(alphabet) + 1, np.uint8)
    for i, a in enumerate(alphabet):
        lut[ord(a)] = i + 1
    chars = _encode_barcodes(barcodes)
    return lut[np.minimum(chars, 255)].astype(np.uint8)


def _barcode_alphabet(*barcode_sets: Sequence[str] | NDArray) -> list[str]:
    return sorted(set().union(*({c for b in bs for c in b} for bs in barcode_sets)))


def _complexity(codes: NDArray) -> tuple[NDArray, NDArray]:
    """Longest run of one letter, and the count of the most common letter, per row."""
    run = np.ones(len(codes), np.int64)
    current = np.ones(len(codes), np.int64)
    for j in range(1, codes.shape[1]):
        current = np.where(codes[:, j] == codes[:, j - 1], current + 1, 1)
        run = np.maximum(run, current)
    top = np.max([(codes == a).sum(1) for a in np.unique(codes)], axis=0)
    return run, top


def make_decoy_barcodes(
    barcodes: Sequence[str],
    n: int | None = None,
    min_mismatches: int = 2,
    max_rounds: int = 100,
    match_density: bool = True,
    seed: int = 0,
    match_complexity: bool = True,
) -> NDArray:
    """Decoy barcodes for estimating how often spots match the whitelist by chance.

    Decoys are made by permuting each position independently across the whitelist,
    so each position has about the same base frequencies as the whitelist.  Each
    permutation keeps them exactly, but dropping candidates shifts them: candidates
    near the whitelist are rich in each position's common bases, so in skewed
    libraries decoys have fewer of them (e.g. by up to 0.18 at a position where
    the whitelist is 70% one base; under 0.03 for uniform libraries).
    Candidates within ``min_mismatches - 1`` mismatches of a whitelist barcode are
    dropped, as are whitelist barcodes and duplicates, and (``match_complexity``)
    candidates simpler than every whitelist barcode.  With the default of 2, a real
    read with one sequencing error cannot match a decoy exactly.

    With ``match_density``, the decoys are also as crowded as the whitelist, so
    one-mismatch correction (:func:`correct_mismatches` with
    ``delta_mismatches=1``) corrects as many one-mismatch neighbors, on average, to
    each decoy as to each target.  A barcode's one-mismatch neighbor is corrected
    to it only if no other barcode is within one mismatch of the neighbor, so
    barcodes with close neighbors collect fewer sequences.  Libraries are often
    more crowded than random barcodes, and permuted decoys can be more or less
    crowded among themselves than the whitelist is.  To match, a pool of
    candidates is drawn:

    - the decoys from permutation,
    - as many more permuted candidates (sparse choices), and
    - as many partners of the first decoys, exactly one or two mismatches away, at
      distinct positions (crowded choices).  Positions are chosen in proportion to
      the chance that redrawing them from the whitelist's base frequencies changes
      them, and each new base is drawn by frequency among the other bases, so
      partners nearly keep the whitelist's frequencies (only one or two positions
      change, and those lean slightly away from common bases).  Positions that
      are constant in the whitelist never change.

    Each batch may come up short when the whitelist leaves little room.  Decoys
    are then sampled from the pool, without replacement, with weights
    ``exp(lam * crowding)``, where crowding is the number of a candidate's
    one-mismatch neighbors that are also within one mismatch of another candidate
    (crowding between targets and decoys affects both alike, so it is not
    counted).  ``lam`` is set by bisection so that, with targets and decoys
    corrected together, the mean number of neighbors corrected to each decoy and
    to each target agree within 0.02; if they cannot, the closest pick is kept and
    a warning is logged.  As many decoys are picked as the first permutation
    made, so neither the extra candidates nor the partners make up a shortfall.

    :param barcodes: Whitelist barcodes, a one-dimensional sequence of strings
        (e.g. a list, array or :class:`pandas.Series`), all of the same length.
        Duplicates are ignored.
    :param n: Number of decoys (at least 1); defaults to the number of unique
        whitelist barcodes.
    :param min_mismatches: Minimum Hamming distance from every whitelist barcode.
        Values of 1 or less only require decoys to differ from the whitelist.
        Values above 2 need at least 2 unique whitelist barcodes.
    :param max_rounds: Maximum rounds of drawing for each batch of candidates
        before giving up.
    :param match_density: Match the whitelist's density of one-mismatch neighbors.
    :param seed: Random seed; the result is deterministic for a given seed.
    :param match_complexity: Drop candidates simpler than every whitelist barcode:
        with a longer run of one base, or more of one base, than any whitelist
        barcode has.  Permuting positions independently makes long runs more often
        than designed libraries have them, and a homopolymer-rich decoy collects
        more low-complexity reads than any target does.
    :return: Object array of unique decoy barcodes (Python strings), fewer than
        ``n`` (with a warning) if the whitelist leaves too little room.  The order
        carries no meaning.
    :raises ValueError: If ``barcodes`` is not one-dimensional (e.g. a
        :class:`pandas.DataFrame`; pass its barcode column), is empty, or the
        barcodes differ in length; if ``n`` is less than 1; or if
        ``min_mismatches`` is above 2 and the whitelist has only one unique
        barcode.
    """

    barcode_array = np.asarray(barcodes, dtype=object)
    if barcode_array.ndim != 1:
        raise ValueError(
            f"barcodes must be one-dimensional, got shape {barcode_array.shape}; "
            "pass a single column (e.g. df['barcode'])"
        )
    targets = np.unique(barcode_array)
    if len(targets) == 0:
        raise ValueError("barcodes is empty")
    lengths = {len(b) for b in targets}
    if len(lengths) != 1:
        raise ValueError(f"Barcodes must have the same length, got {sorted(lengths)}")
    n = len(targets) if n is None else int(n)
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}")
    if min_mismatches > 2 and len(targets) < 2:
        raise ValueError(
            "min_mismatches above 2 needs at least 2 unique whitelist barcodes"
        )
    # candidates only use whitelist bases, so the whitelist's alphabet covers them
    alphabet = _barcode_alphabet(targets)
    letters = np.array(alphabet)
    target_codes = _encode_alphabet(targets, alphabet)  # (barcode, position), 1..A
    length = target_codes.shape[1]

    @cache
    def target_index() -> _OneMismatchIndex:
        """Index of the whitelist, built on first use (for the min_mismatches == 2
        filter and density matching)."""
        return _OneMismatchIndex(target_codes, alphabet)

    def to_str(codes: NDArray) -> list[str]:
        """Barcodes from ``(barcode, position)`` codes (1..A)."""
        rows = np.ascontiguousarray(letters[codes - 1])
        return rows.view(f"<U{length}").ravel().tolist()

    max_run, max_top = (int(x.max()) for x in _complexity(target_codes))

    def simple_enough(codes: NDArray) -> NDArray:
        """No longer runs, nor more of one base, than any whitelist barcode."""
        if not match_complexity:
            return np.ones(len(codes), dtype=bool)
        run, top = _complexity(codes)
        return (run <= max_run) & (top <= max_top)

    # whether each row of candidate codes is far enough from the whitelist
    far_enough: Callable[[NDArray], NDArray]
    if min_mismatches == 2:
        # one sorted lookup per position instead of a nearest-neighbor search
        def far_enough(codes: NDArray) -> NDArray:
            return target_index().count_within(codes) == 0

    elif min_mismatches > 2 and (
        masked := _masked_key_index(target_codes - 1, len(alphabet), min_mismatches - 1)
    ):
        # one sorted lookup per set of min_mismatches - 1 positions
        def far_enough(codes: NDArray) -> NDArray:
            return ~_masked_any(masked, codes.astype(np.int64) - 1)

    elif min_mismatches > 2:
        index = _fit_whitelist(targets)

        def far_enough(codes: NDArray) -> NDArray:
            reads = np.asarray(to_str(codes), dtype=object)
            mismatches = _hamming_distance(index, reads)["mismatches"]
            return mismatches.values >= min_mismatches

    else:

        def far_enough(codes: NDArray) -> NDArray:
            return np.ones(len(codes), dtype=bool)

    rng = np.random.default_rng(seed)
    seen = set(targets)

    def keep_new(codes: NDArray, k: int) -> list[str]:
        """Up to ``k`` of the barcodes encoded in ``codes`` (1..A) that are new and
        far enough from the whitelist, which are then marked as seen.  Codes are
        deduplicated and filtered before any strings are made."""
        # codes are 1..A, never 0, so fixed-width bytes keep every row intact
        uniq = np.unique(np.ascontiguousarray(codes, np.uint8).view(f"S{length}"))
        codes = uniq.view(np.uint8).reshape(-1, length)
        codes = codes[simple_enough(codes)]
        codes = codes[far_enough(codes)]
        cand = [c for c in to_str(codes) if c not in seen]
        cand = [cand[i] for i in rng.permutation(len(cand))[:k]]
        seen.update(cand)
        return cand

    def permuted(k: int) -> list[str]:
        """Up to ``k`` new candidates from permuting each position."""
        out: list[str] = []
        for _ in range(max_rounds):
            if len(out) >= k:
                break
            perm = np.stack(
                [rng.permutation(target_codes[:, j]) for j in range(length)], axis=1
            )
            out.extend(keep_new(perm, k - len(out)))
        return out

    decoys = permuted(n)
    if match_density and decoys:
        # more permuted candidates, so the pool also has sparse candidates to pick
        # from (partners make the candidates they come from crowded too)
        extra = permuted(len(decoys))
        # partners 1 or 2 mismatches from the decoys, so the pool has crowded
        # candidates to pick from (random barcodes rarely have close neighbors)
        decoy_codes = _encode_alphabet(decoys, alphabet)
        freq = _base_frequencies(target_codes, len(alphabet))
        varies = ((freq > 0).sum(axis=1) > 1).any()  # else no partners exist
        partners: list[str] = []
        for _ in range(max_rounds if varies else 0):
            need = len(decoys) - len(partners)
            if need <= 0:
                break
            # partners of a random subset of decoys, twice as many as still
            # needed to allow for duplicates and candidates too close to targets
            rows = rng.permutation(len(decoy_codes))[: 2 * need]
            mut = _decoy_partners(decoy_codes[rows], freq, rng)
            partners.extend(keep_new(mut, need))
        # pick as many decoys as the first permutation made, so neither extra
        # candidates nor partners stand in for missing decoys (partners would make
        # the decoys more crowded than intended)
        n_pick = len(decoys)
        pool = np.array(decoys + extra + partners)
        # Python strings, as without match_density
        decoys = _match_decoy_density(
            target_index(), pool, alphabet, n_pick, rng
        ).tolist()
    if len(decoys) < n:
        logger.warning(
            f"Made {len(decoys)} of {n} decoys at least {min_mismatches} mismatches "
            "from the whitelist"
        )
    return np.array(decoys, dtype=object)


def _draw(weights: NDArray, rng: np.random.Generator) -> NDArray:
    """Column drawn from each row of nonnegative ``weights`` (each row with some
    positive weight), in proportion to the weights; never a zero-weight column."""
    cum = np.cumsum(weights, axis=1)
    u = rng.random(len(cum)) * cum[:, -1]
    idx = (cum <= u[:, None]).sum(axis=1)
    # u can round up to the row total; fall back to the last positive column
    last = weights.shape[1] - 1 - np.argmax(weights[:, ::-1] > 0, axis=1)
    return np.minimum(idx, last)


def _base_frequencies(codes: NDArray, n_alphabet: int) -> NDArray:
    """``(position, base)`` frequencies of ``(barcode, position)`` codes (1..A)."""
    return np.stack(
        [
            np.bincount(codes[:, j] - 1, minlength=n_alphabet)
            for j in range(codes.shape[1])
        ]
    ) / len(codes)


def _decoy_partners(codes: NDArray, freq: NDArray, rng: np.random.Generator) -> NDArray:
    """One partner of each barcode, one or two mismatches away.

    This is equivalent to redrawing a uniformly chosen position from the
    whitelist's base frequencies and keeping only redraws that change the base,
    without the wasted draws: positions are chosen in proportion to how likely a
    redraw changes them, and each new base is drawn by frequency among the other
    bases.  Keeping only changes makes the bases written lean away from common
    bases, but since only one or two positions change, partners nearly keep the
    whitelist's frequencies.  The two positions differ, and positions that are
    constant in the whitelist never change.

    :param codes: ``(barcode, position)`` codes (1..A) of the barcodes, using only
        bases that occur at each position of the whitelist.
    :param freq: The whitelist's base frequencies from :func:`_base_frequencies`;
        some position must have two or more bases.
    :return: Partner codes.
    """
    change = 1 - freq[np.arange(freq.shape[0]), codes - 1]  # (barcode, position)
    n_changeable = (change > 0).sum(axis=1)
    mut = codes.copy()
    n_mut = np.minimum(rng.integers(1, 3, size=len(mut)), n_changeable)
    for i in range(2):
        rows = np.flatnonzero(n_mut > i)
        pos = _draw(change[rows], rng)
        change[rows, pos] = 0  # the second mutation goes elsewhere
        base_w = freq[pos].copy()
        base_w[np.arange(len(rows)), mut[rows, pos] - 1] = 0
        mut[rows, pos] = _draw(base_w, rng) + 1
    return mut


def _match_decoy_density(
    target_index: _OneMismatchIndex,
    pool: NDArray,
    alphabet: Sequence[str],
    n: int,
    rng: np.random.Generator,
    tol: float = 0.02,
) -> NDArray:
    """Pick ``n`` decoys from ``pool`` as crowded as the targets.

    Crowding is the number of a candidate's one-mismatch neighbors that other
    candidates take from it (:meth:`_OneMismatchIndex.capture`).  Decoys are the top ``n``
    candidates by ``lam * crowding + g``, with ``g`` fixed Gumbel noise (sampling
    without replacement with weights ``exp(lam * crowding)``), and ``lam`` is set by
    bisection so the mean capture of decoys and targets, indexed together, agree
    within ``tol``.  If they cannot, the closest pick is returned with a warning.

    :param target_index: Index of the whitelist codes from :func:`_encode_alphabet`.
    :param pool: Candidate decoys, using only bases in ``alphabet``.
    :param alphabet: Alphabet used to encode the whitelist.
    """
    nt = target_index.n
    # targets and the whole pool indexed once (the pool merged into the target
    # index); each lam scores a subset of it
    index = target_index.extend(_encode_alphabet(pool, alphabet))
    codes = index.codes
    # crowding by other candidates only: crowding between targets and decoys is
    # mutual, so it changes both sides' capture alike and cannot close the gap
    in_pool = np.arange(len(codes)) >= nt
    crowd = index.n_neighbors - index.capture(in_pool)[nt:]
    g = rng.gumbel(size=len(pool))

    def pick(lam: float) -> NDArray:
        return np.sort(np.argsort(-(lam * crowd + g), kind="stable")[:n])

    gaps: dict[float, float] = {}

    def gap(lam: float) -> float:
        if lam not in gaps:
            selected = np.zeros(len(codes), dtype=bool)
            selected[:nt] = True
            selected[nt + pick(lam)] = True
            cap = index.capture(selected)
            gaps[lam] = float(cap[nt:][selected[nt:]].mean() - cap[:nt].mean())
        return gaps[lam]

    # gap falls as lam rises (more crowded decoys collect fewer neighbors)
    lo, hi = -1.0, 1.0
    while gap(lo) < 0 and lo > -16:
        lo *= 2
    while gap(hi) > 0 and hi < 16:
        hi *= 2
    if gap(lo) >= 0 and gap(hi) <= 0:  # bracketed
        for _ in range(12):
            mid = (lo + hi) / 2
            if abs(gap(mid)) < tol:
                break
            lo, hi = (mid, hi) if gap(mid) > 0 else (lo, mid)
    logger.debug(f"density gaps by tilt: {sorted(gaps.items())}")
    lam = min(gaps, key=lambda x: abs(gaps[x]))
    if abs(gaps[lam]) >= tol:
        logger.warning(
            "Could not match the whitelist's density of one-mismatch neighbors; "
            f"decoys differ by {gaps[lam]:+.2f} neighbors per barcode"
        )
    return pool[pick(lam)]
