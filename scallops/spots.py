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
from collections.abc import Callable, Sequence
from numbers import Number
from typing import Any, Literal

import dask.array as da
import dask.dataframe as dd
import numba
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
from scipy.special import logsumexp
from scipy.stats import chi2, nbinom, poisson
from sklearn.isotonic import IsotonicRegression

from scallops.envir import SCALLOPS_IMAGE_SCALE
from scallops.features.spots import _download_ufish_model, _load_ufish_model
from scallops.reads import (
    _barcode_alphabet,
    _complexity,
    _encode_alphabet,
    _fit_whitelist,
    _hamming_distance,
    _OneMismatchIndex,
    decode_max,
    filter_low_complexity_reads,
    make_decoy_barcodes,
)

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


# warn when fewer or more than this share of reads have Q_mean >= Q_cutoff
_MIN_GOOD_SHARE = 0.01
_MAX_GOOD_SHARE = 0.99


def _peak_thresholds_from_reads(
    df_reads: pd.DataFrame, Q_cutoff: float = 60
) -> pd.DataFrame:
    """Calculate recall, precision, f1, and accuracy for different cutoff value of peaks.

    Reads with `Q_mean >= Q_cutoff` are treated as positives. Peaks are sorted once and
    the confusion matrix at each threshold is computed from cumulative counts. Logs a
    warning when almost no reads or almost all reads are positives, since the
    thresholds then cannot separate good from bad reads.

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
    good_share = n_good / n
    if good_share < _MIN_GOOD_SHARE or good_share > _MAX_GOOD_SHARE:
        logger.warning(
            f"{good_share:.1%} of reads have Q_mean >= {Q_cutoff}, so the peak "
            "threshold cannot separate good from bad reads and may be arbitrary."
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


def _fit_matcher(
    barcodes: NDArray, n_mismatches: int, delta_mismatches: int, fast: bool = True
) -> tuple[NDArray, Any]:
    """Index for :func:`_match_indices`.

    :param barcodes: Barcodes to match.
    :param n_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :param delta_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :param fast: With ``n_mismatches=1`` and ``delta_mismatches=1``, use a
        one-mismatch index (sorted lookups, same results) instead of a brute-force
        nearest-neighbor search.
    :return: The barcodes and their matcher: None (exact matching only), a
        :class:`~scallops.reads._OneMismatchIndex` with its alphabet, or the
        nearest neighbors index from :func:`~scallops.reads._fit_whitelist`.
    """
    barcodes = np.asarray(barcodes, dtype=object)
    if n_mismatches == 0 or len(barcodes) == 0:
        return barcodes, None
    if fast and n_mismatches == 1 and delta_mismatches == 1:
        # every base that occurs in reads but not in the barcodes is encoded alike,
        # which cannot make a read match a barcode at that position
        alphabet = _barcode_alphabet(barcodes)
        return barcodes, (
            _OneMismatchIndex(_encode_alphabet(barcodes, alphabet), alphabet),
            alphabet,
        )
    return _fit_whitelist(barcodes)


def _match_indices(
    called: NDArray,
    index: tuple[NDArray, Any],
    positions: pd.Index,
    n_mismatches: int,
    delta_mismatches: int,
) -> tuple[NDArray, NDArray]:
    """Position in `positions` of the barcode each called barcode matches, after
    mismatch correction (as :func:`~scallops.reads.correct_mismatches`), or -1.

    :param called: Unique called barcodes.
    :param index: From :func:`_fit_matcher`.
    :param positions: Barcodes whose positions are returned; a superset of the
        barcodes to match.
    :param n_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :param delta_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :return: The positions (integer array), and whether each called barcode is within
        `n_mismatches` of a barcode but matches none (for example a tie between two
        barcodes, which is not corrected).
    """
    barcodes, matcher = index
    # exact matches; hashed lookup, since np.isin on object arrays loops elementwise
    result = positions.get_indexer(called)
    result[~pd.Index(called).isin(barcodes)] = -1
    near = np.zeros(len(called), dtype=bool)
    if matcher is None or len(called) == 0:
        return result, near
    if isinstance(matcher, tuple) and isinstance(matcher[0], _OneMismatchIndex):
        one_index, alphabet = matcher
        other = result < 0
        if not other.any():  # every barcode matches exactly
            return result, near
        codes = _encode_alphabet(called[other], alphabet)
        if codes.shape[1] != one_index.length:
            raise ValueError(
                f"Length of barcodes ({one_index.length}) != length of reads "
                f"({codes.shape[1]})."
            )
        neighbor = one_index.sole_neighbor(codes)
        corrected = np.full(len(neighbor), -1, dtype=result.dtype)
        found = neighbor >= 0
        corrected[found] = positions.get_indexer(barcodes[neighbor[found]])
        result[other] = corrected
        near[other] = ~found & (one_index.count_within(codes) > 0)
        return result, near
    hd = _hamming_distance((barcodes, matcher), called)
    m = hd["mismatches"].to_numpy()
    ok = (m == 0) | (
        (m <= n_mismatches) & (hd["mismatches2"].to_numpy() - m >= delta_mismatches)
    )
    result = positions.get_indexer(hd["closest_match"].to_numpy())
    result[~ok] = -1
    return result, ~ok & (m <= n_mismatches)


# pseudo reads per position pulling a threshold's junk base frequencies toward those
# of all junk reads
_COMPOSITION_PRIOR_READS = 100
# thresholds per bin of peak in which the false match scaling is computed
_RATIO_BIN_THRESHOLDS = 10
# groups of library matches, by peak, for the fit of the local false match rate
_LOCAL_RATE_GROUPS = 1000
# default decoys per library barcode without mismatch correction
_DECOYS_PER_BARCODE = 10


def _capture_mask(
    codes: NDArray, own_index: _OneMismatchIndex, library_index: Any = None
) -> tuple[NDArray, NDArray]:
    """Which one-mismatch neighbors of each barcode one-mismatch correction
    (``delta_mismatches=1``) assigns to it.

    A neighbor is assigned to a barcode when no other barcode of `own_index` is within
    one mismatch of it, and, with `library_index`, no library barcode is either (as
    for decoys, whose reads near the library are left to it).

    :param codes: ``(barcode, position)`` codes (1 to A) of the barcodes of
        `own_index`.
    :param own_index: Index of the barcodes.
    :param library_index: Index of the library, for decoys.
    :return: Boolean ``(barcode, position, letter)`` array, True where the neighbor
        with letter ``letter + 1`` at ``position`` is assigned to the barcode (False
        for the barcode's own letters); and, for counting each sequence near the
        barcodes once, the share of each neighbor to attribute to the barcode: one
        over the number of barcodes within one mismatch of it, or 0 for neighbors
        that are barcodes themselves.
    """
    n_alphabet = own_index.n_alphabet
    mask = np.zeros(codes.shape + (n_alphabet,), dtype=bool)
    share = np.zeros(codes.shape + (n_alphabet,))
    for j in range(codes.shape[1]):
        for step in range(1, n_alphabet):
            letter = (codes[:, j].astype(np.int64) - 1 + step) % n_alphabet
            neighbor = codes.copy()
            neighbor[:, j] = letter + 1
            n_within = own_index.count_within(neighbor)  # the barcode included
            is_barcode = own_index._count(own_index.exact, own_index._keys(neighbor))
            rows = np.arange(len(codes))
            share[rows, j, letter] = np.where(is_barcode > 0, 0.0, 1.0 / n_within)
            ok = n_within == 1  # only the barcode itself
            if library_index is not None:
                ok &= library_index.count_within(neighbor) == 0
            mask[rows[ok], j, letter[ok]] = True
    return mask, share


def _excluded_composition(
    codes: NDArray, share: NDArray | None, freq: NDArray
) -> NDArray:
    """Expected base counts, per junk read, of the junk reads that match the library
    or lie near it (and so are not junk candidates), with bases drawn independently
    per position from `freq`.

    :param codes: ``(barcode, position)`` library codes (1 to A).
    :param share: From :func:`_capture_mask` on the library, or None if only exact
        matches are excluded.
    :param freq: ``(position, letter)`` base frequencies of junk reads.
    :return: ``(position, letter)`` array; each position sums to the probability that
        a junk read is excluded.
    """
    n_positions, n_letters = freq.shape
    positions = np.arange(n_positions)
    own = freq[positions, codes - 1]  # (barcode, position)
    p = np.exp(np.log(own).sum(axis=1))  # (barcode,)
    excluded = np.zeros((n_positions, n_letters))
    weight = p.copy()  # each barcode's own letters: itself, and unchanged positions
    if share is not None:
        # neighbor (j, a) of barcode b: probability p(b) f(j, a) / f(j, b_j)
        q = p[:, None, None] * share * freq[None] / own[:, :, None]
        excluded += q.sum(axis=0)  # the changed position takes letter a
        # every other position keeps the barcode's letter
        unchanged = q.sum(axis=(1, 2))[:, None] - q.sum(axis=2)  # (barcode, position)
    for j in range(n_positions):
        w = weight if share is None else weight + unchanged[:, j]
        excluded[j] += np.bincount(codes[:, j] - 1, weights=w, minlength=n_letters)
    return excluded


def _junk_frequencies(
    counts: NDArray,
    library_codes: NDArray,
    library_share: NDArray | None,
    initial: NDArray | None = None,
    max_iterations: int = 200,
    tol: float = 1e-7,
    history: int = 5,
) -> NDArray:
    """Base frequencies per position of junk reads, from the base counts of junk
    candidates, which leave out the reads that match the library or lie near it.

    Solves ``f = c / N + X(f)`` with ``N = n / (1 - P(f))``: the candidates' base counts
    `c` (``n`` per position) are the junk's minus those of the excluded reads,
    ``X(f)``, a share ``P(f)`` of the junk. Iterating this is EM for bases drawn
    independently per position and observed only outside the excluded reads, so it
    raises the likelihood ``sum(c / n * log(f)) - log(1 - P(f))`` per candidate, but
    slowly when most junk is excluded (junk rich in the bases the library favors): the
    error shrinks by about ``P`` per iteration, so a small step does not mean the
    frequencies are close. It is accelerated with Anderson mixing of the last
    `history` iterates, taking a mixed step only when it does not lower the
    likelihood.

    :param counts: ``(position, letter)`` base counts of junk candidates (may include
        pseudocounts).
    :param library_codes: Library codes (1 to A).
    :param library_share: From :func:`_capture_mask` on the library, or None.
    :param initial: Starting frequencies (default: the candidates').
    :param max_iterations: Most iterations.
    :param tol: Stop once an EM step changes no frequency by more than this.
    :param history: Iterates used for Anderson mixing.
    :return: ``(position, letter)`` frequencies.
    """
    observed = counts / counts.sum(axis=1, keepdims=True)

    def excluded_and_likelihood(f: NDArray) -> tuple[NDArray, NDArray, float]:
        excluded = _excluded_composition(library_codes, library_share, f)
        p_excluded = np.minimum(excluded.sum(axis=1, keepdims=True), 0.99)
        likelihood = (observed * np.log(f)).sum() - np.log1p(-p_excluded.mean())
        return excluded, p_excluded, likelihood

    def normalize(f: NDArray) -> NDArray:
        f = np.maximum(f, 1e-12)
        return f / f.sum(axis=1, keepdims=True)

    freq = observed if initial is None else initial
    excluded, p_excluded, _ = excluded_and_likelihood(freq)
    iterates: list[NDArray] = []
    images: list[NDArray] = []
    for _ in range(max_iterations):
        image = normalize(observed * (1 - p_excluded) + excluded)  # EM step
        if np.abs(image - freq).max() <= tol:
            return image
        iterates = (iterates + [freq.ravel()])[-(history + 1) :]
        images = (images + [image.ravel()])[-(history + 1) :]
        image_state = excluded_and_likelihood(image)
        freq, (excluded, p_excluded, _) = image, image_state
        if len(iterates) > 1:
            g = np.array(images)
            residuals = g - np.array(iterates)
            gamma = np.linalg.lstsq(
                np.diff(residuals, axis=0).T, residuals[-1], rcond=None
            )[0]
            mixed = normalize((g[-1] - gamma @ np.diff(g, axis=0)).reshape(freq.shape))
            mixed_state = excluded_and_likelihood(mixed)
            if mixed_state[2] >= image_state[2]:
                freq, (excluded, p_excluded, _) = mixed, mixed_state
            else:  # mixing went astray: restart it from the EM step
                iterates, images = [], []
    return freq


def _log_weights(codes: NDArray, mask: NDArray | None, freq: NDArray) -> NDArray:
    """Log probability that a junk read matches each barcode: the barcode itself or,
    with mismatch correction, a neighbor assigned to it, with bases drawn
    independently per position from `freq`.

    :param codes: ``(barcode, position)`` codes (1 to A).
    :param mask: From :func:`_capture_mask`, or None without mismatch correction.
    :param freq: ``(position, letter)`` base frequencies of junk reads.
    :return: One log weight per barcode.
    """
    positions = np.arange(codes.shape[1])
    own = freq[positions, codes - 1]  # (barcode, position)
    log_weight = np.log(own).sum(axis=1)
    if mask is not None:
        # a neighbor's probability is the barcode's times f(new) / f(own) at the
        # changed position
        log_weight += np.log1p(
            (np.einsum("nja,ja->nj", mask, freq, dtype=np.float64) / own).sum(axis=1)
        )
    return log_weight


def _decoy_matches_partition(
    df: pd.DataFrame,
    indexes: tuple,
    n_mismatches: int,
    delta_mismatches: int,
) -> pd.DataFrame:
    """Per read: peak, whether it matches the library, the decoy it matches in each
    decoy set (after mismatch correction), whether it is a junk candidate (matches
    neither the library nor a sequence near it), and its bases.

    :param df: Reads with columns ``barcode`` and ``peak``.
    :param indexes: Library, its index, decoys, the index of each decoy set, and the
        alphabet and length for encoding bases.
    :param n_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :param delta_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :return: Data frame with columns ``peak``, ``is_library``, ``decoy_set_<i>``
        (positions in the decoys, -1 for none), ``candidate``, and ``base_<j>``
        (letter index in the alphabet, 255 for other characters).
    """
    library, library_index, decoys, set_indexes, alphabet, length = indexes
    unique, inverse = np.unique(
        df["barcode"].to_numpy(dtype=object).astype(str), return_inverse=True
    )
    unique = unique.astype(object)
    library_match, near_library = _match_indices(
        unique, library_index, library, n_mismatches, delta_mismatches
    )
    is_library = library_match >= 0
    # reads near the library are left to it, even ties it does not correct: they are
    # mostly reads of library barcodes with errors, which could otherwise be
    # corrected to a decoy 2 mismatches from those barcodes
    candidate = ~is_library & ~near_library
    out = {
        "peak": df["peak"].to_numpy(dtype=float),
        "is_library": is_library[inverse],
        "candidate": candidate[inverse],
    }
    for i, set_index in enumerate(set_indexes):
        match = np.full(len(unique), -1, dtype=np.int32)
        match[candidate] = _match_indices(
            unique[candidate], set_index, decoys, n_mismatches, delta_mismatches
        )[0]
        out[f"decoy_set_{i}"] = match[inverse]
    bases = np.full((len(unique), length), 255, dtype=np.uint8)
    if candidate.any():
        codes = _encode_alphabet(unique[candidate], alphabet)
        if codes.shape[1] != length:
            raise ValueError(
                f"Length of barcodes ({length}) != length of reads ({codes.shape[1]})."
            )
        bases[candidate] = np.where(codes <= len(alphabet), codes - 1, 255)
    for j in range(length):
        out[f"base_{j}"] = bases[inverse, j]
    if "filter" in df.columns:  # a second score, for a grid of thresholds
        out["filter"] = df["filter"].to_numpy(dtype=float)
    return pd.DataFrame(out, index=df.index)


def _warn_outlier_decoys(
    counts: pd.Series, weights: NDArray, alpha: float = 1e-3
) -> pd.Index:
    """Decoys matched by many more reads than chance allows, for a warning; their
    matches are still counted.

    Chance matches spread over the decoys in proportion to how likely junk reads are
    to match each one (`weights`), so each decoy's count is about Poisson with mean
    proportional to its weight. A decoy matched by many more reads collects reads
    the chance model does not describe, such as junk whose bases are not independent
    across positions (low-complexity reads). Such junk matches library barcodes as
    well, so dropping these decoys would understate the false match rate. Logs a
    warning naming the outliers.

    :param counts: Number of reads matching each decoy (after mismatch correction, as
        the matches counted for the false match rate), indexed by decoy.
    :param weights: Relative chance of a junk read matching each decoy, aligned with
        `counts`.
    :param alpha: Family-wise significance level over all decoys.
    :return: The outlier decoys.
    """
    n = len(counts)
    is_outlier = np.zeros(n, dtype=bool)
    values = counts.to_numpy()
    for _ in range(10):  # the rate is re-estimated without the outliers
        if is_outlier.all():
            break
        rate = values[~is_outlier].sum() / weights[~is_outlier].sum()
        new = values > poisson.isf(alpha / n, rate * weights)
        if (new == is_outlier).all():
            break
        is_outlier = new
    outliers = counts.index[is_outlier]
    if len(outliers) > 0:
        top = counts[outliers].sort_values(ascending=False)
        examples = ", ".join(f"{b} ({n} reads)" for b, n in top.head(5).items())
        logger.warning(
            f"{len(outliers)} decoy barcode(s) matched by many more reads than "
            f"expected by chance: {examples}."
        )
    return outliers


def _library_min_distance(library: NDArray, cap: int = 3) -> int:
    """Smallest Hamming distance between two library barcodes, capped at `cap` (at
    most 3), found with one-mismatch lookups.

    Two barcodes are within 2 mismatches when a one-mismatch neighbor of one is within
    one mismatch of the other.
    """
    if len(library) < 2:
        return cap
    alphabet = _barcode_alphabet(library)
    codes = _encode_alphabet(library, alphabet)
    index = _OneMismatchIndex(codes, alphabet)
    if (index.count_within(codes) > 1).any():
        return min(1, cap)
    if cap <= 2:
        return cap
    n_alphabet = index.n_alphabet
    for j in range(codes.shape[1]):
        for step in range(1, n_alphabet):
            neighbor = codes.copy()
            neighbor[:, j] = (codes[:, j].astype(np.int64) - 1 + step) % n_alphabet + 1
            if (index.count_within(neighbor) > 1).any():  # the barcode included
                return 2
    return min(3, cap)


def _sequences_within(letters: list[int], radius: int) -> int:
    """Number of sequences within `radius` mismatches of a sequence, with
    ``letters[j]`` letters allowed at position ``j``."""
    # coefficients of prod_j (1 + (letters[j] - 1) x): sequences at each distance
    at_distance = [1]
    for n_letters in letters:
        at_distance = [
            a + (n_letters - 1) * b
            for a, b in zip(at_distance + [0], [0] + at_distance)
        ]
    return sum(at_distance[: radius + 1])


def _default_decoys(library: NDArray, n_mismatches: int, seed: int) -> NDArray:
    """Default decoys for :func:`thresholds_from_decoys`.

    Decoys are as far from the library as library barcodes are from each other (2 or
    3 mismatches), so reads of library barcodes with errors reach a decoy as often as
    another library barcode, and always more than `n_mismatches` mismatches from it.
    Beyond that minimum, there must be room for at least as many decoys as library
    barcodes in half the sequences surely left by the library; otherwise the minimum
    is used.

    With mismatch correction, as many decoys as library barcodes, as crowded as the
    library, so that decoy sets the size of the library collect corrected reads as
    library barcodes do. Without it, exact matches do not depend on how crowded the
    decoys are, so up to `_DECOYS_PER_BARCODE` times as many decoys are made, for
    more decoy matches and a more precise estimate, but no more than half the
    sequences surely left by the library (decoys use the library's letters at each
    position), so the room is not exhausted.
    """
    if len(library) == 0:
        return np.array([], dtype=str)
    letters = [len(set(column)) for column in zip(*library)]
    space = 1
    for n_letters in letters:
        space *= n_letters

    def free(min_mismatches: int) -> int:
        """Sequences surely at least `min_mismatches` from every library barcode."""
        excluded = _sequences_within(letters, min_mismatches - 1)
        return space - len(library) * excluded

    # decoys must be more than n_mismatches from the library, or reads matching them
    # count as library matches (or are left to the library) and never as decoy matches
    required = max(2, n_mismatches + 1)
    min_mismatches = max(required, _library_min_distance(library))
    if min_mismatches > required and free(min_mismatches) // 2 < len(library):
        min_mismatches = required
    if n_mismatches > 0:
        return make_decoy_barcodes(library, min_mismatches=min_mismatches, seed=seed)
    n = min(
        _DECOYS_PER_BARCODE * len(library),
        max(len(library), free(min_mismatches) // 2),
    )
    return make_decoy_barcodes(
        library, n=n, min_mismatches=min_mismatches, match_density=False, seed=seed
    )


@numba.njit(cache=True, nogil=True)
def _neighbor_counts_codes(query: NDArray, ref: NDArray, max_distance: int) -> NDArray:
    """:func:`_neighbor_counts` on ``(barcode, position)`` codes."""
    n_query, length = query.shape
    out = np.zeros((n_query, max_distance + 1), np.int32)
    for i in range(n_query):
        for j in range(ref.shape[0]):
            d = 0
            for k in range(length):
                if query[i, k] != ref[j, k]:
                    d += 1
                    if d > max_distance:
                        break
            if d <= max_distance:
                out[i, d] += 1
    return out


@numba.njit(cache=True, nogil=True)
def _neighbor_counts_packed(
    query: NDArray, ref: NDArray, low: np.uint64, bits: int, max_distance: int
) -> NDArray:
    """:func:`_neighbor_counts` on barcodes packed ``bits`` per position into
    integers; ``low`` has the lowest bit of each position's field set."""
    m1 = np.uint64(0x5555555555555555)
    m2 = np.uint64(0x3333333333333333)
    m4 = np.uint64(0x0F0F0F0F0F0F0F0F)
    h01 = np.uint64(0x0101010101010101)
    out = np.zeros((len(query), max_distance + 1), np.int32)
    for i in range(len(query)):
        q = query[i]
        for j in range(len(ref)):
            x = q ^ ref[j]
            y = x
            for s in range(1, bits):
                y |= x >> np.uint64(s)
            y &= low
            # population count
            y = y - ((y >> np.uint64(1)) & m1)
            y = (y & m2) + ((y >> np.uint64(2)) & m2)
            y = (y + (y >> np.uint64(4))) & m4
            d = int((y * h01) >> np.uint64(56))
            if d <= max_distance:
                out[i, d] += 1
    return out


def _neighbor_counts(query: NDArray, ref: NDArray, max_distance: int) -> NDArray:
    """``(len(query), max_distance + 1)`` counts of ``ref`` rows at each Hamming
    distance up to `max_distance` from each ``query`` row (``(barcode, position)``
    codes of the same width); packed into integers when they fit, about 6x faster."""
    length = query.shape[1]
    top = int(max(query.max(initial=0), ref.max(initial=0)))
    bits = max(1, top.bit_length())
    if length * bits > 64:
        return _neighbor_counts_codes(query, ref, max_distance)
    shifts = (np.arange(length, dtype=np.uint64) * np.uint64(bits))[None]

    def pack(codes: NDArray) -> NDArray:
        return np.bitwise_or.reduce(codes.astype(np.uint64) << shifts, axis=1)

    low = np.uint64(sum(1 << (bits * k) for k in range(length)))
    return _neighbor_counts_packed(pack(query), pack(ref), low, bits, max_distance)


class _PickedIndex:
    """Rows picked so far, to check whether a new row is within `radius` mismatches of
    any of them.

    The positions are split into ``radius + 1`` blocks; two rows within `radius`
    mismatches agree on at least one whole block (pigeonhole), so only the picked rows
    sharing a block with the query are compared.  Exact, and at most linear in the
    picked rows (when blocks are too short to tell rows apart).  ``radius`` 0 or less:
    nothing is within it (rows are assumed distinct).
    """

    def __init__(self, length: int, radius: int, capacity: int, dtype) -> None:
        self.radius = radius
        self.rows = np.zeros((capacity, length), dtype)
        self.n = 0
        self.blocks = (
            np.array_split(np.arange(length), min(radius + 1, length))
            if 0 < radius < length
            else []
        )
        self.index: list[dict[bytes, list[int]]] = [{} for _ in self.blocks]

    def any_within(self, row: NDArray) -> bool:
        if self.radius <= 0 or self.n == 0:
            return False
        if self.radius >= self.rows.shape[1]:  # every row is within it
            return True
        for block, index in zip(self.blocks, self.index):
            ids = index.get(row[block].tobytes())
            # one comparison per bucket; a row in several buckets is just rechecked
            if ids and ((self.rows[ids] != row).sum(1) <= self.radius).any():
                return True
        return False

    def add(self, row: NDArray) -> None:
        self.rows[self.n] = row
        for block, index in zip(self.blocks, self.index):
            index.setdefault(row[block].tobytes(), []).append(self.n)
        self.n += 1


def _spaced_decoys(library: NDArray, seed: int = 0, pool_factor: int = 3) -> NDArray:
    """Decoys spaced like the library, for likelihood decoding
    (``--mismatch-method likelihood``).

    Reads decoded to a decoy estimate the false calls among reads decoded to the
    library only if decoys collect them as library barcodes do.  Most false calls are
    reads of one barcode, with errors, that fit another better, so decoys need as many
    library barcodes near them as library barcodes have.  With ``m`` the smallest
    distance between library barcodes, decoys are picked so that their
    numbers of library barcodes at ``m`` and ``m + 1`` mismatches follow the library's
    own joint distribution, none is closer than ``m`` to a library barcode or another
    decoy, and their sequence complexity matches the library's: the longest run of
    one letter and the count of the most common letter (low-complexity reads are
    common, so a decoy simpler than any library barcode collects far more reads).
    Candidates are library barcodes with ``m`` or ``m + 1`` substitutions
    (letters that position uses in the library; constant positions never change)
    and per-position permutations of the library.  Each library barcode's stratum
    (both neighbor counts, longest run and top count) is matched by a candidate, or,
    if none is left, at successively coarser strata.

    Unlike :func:`_default_decoys` (at least ``max(n_mismatches + 1, m)`` from the
    library, so with 2 mismatches they may have no library barcode at 2 mismatches
    while library barcodes do), these do not depend on the number of mismatches:
    decoding just adds them to the candidates.  Being as close to library barcodes
    as those are to each other, they also compete with them, so somewhat fewer reads
    are decoded to the library.

    :param library: Library barcodes (unique, same length).
    :param seed: Random seed; the result is deterministic for a given seed.
    :param pool_factor: Candidates drawn per library barcode for each substitution
        count.
    :return: Object array of as many decoys as library barcodes (fewer, with a
        warning, if the candidates run out); empty for fewer than 2 library
        barcodes, which have no spacing to match.
    """
    library = np.unique(np.asarray(library, dtype=object))
    n = len(library)
    if n < 2:  # no spacing to match
        return np.array([], dtype=object)
    alphabet = _barcode_alphabet(library)
    letters_array = np.array(alphabet)
    lib = _encode_alphabet(library, alphabet)
    length = lib.shape[1]
    # the library's true smallest distance (not capped at 3, as
    # _library_min_distance is), so decoys are never closer to it than that
    all_counts = _neighbor_counts(lib, lib, length)
    all_counts[:, 0] -= 1  # itself
    m = int(np.flatnonzero(all_counts.sum(0))[0])
    lib_counts = np.zeros((n, m + 2), all_counts.dtype)
    lib_counts[:, : min(m + 2, length + 1)] = all_counts[:, : m + 2]
    rng = np.random.default_rng(seed)
    letters = [np.unique(lib[:, j]) for j in range(length)]
    variable = np.array([j for j in range(length) if len(letters[j]) > 1])
    pools = [np.stack([rng.permutation(lib[:, j]) for j in range(length)], 1)]
    # each position's letters, and each letter's rank among them
    n_letters = np.array([len(x) for x in letters])
    table = np.zeros((length, int(lib.max()) + 1), np.int64)
    rank = np.zeros_like(table)
    for j, x in enumerate(letters):
        table[j, : len(x)] = x
        rank[j, x] = np.arange(len(x))
    for k in (m, m + 1):
        if len(variable) < k:
            continue
        src = lib[rng.integers(0, n, pool_factor * n)]
        rows = np.arange(len(src))[:, None]
        # k distinct variable positions per row, each changed to another letter
        pos = variable[np.argsort(rng.random((len(src), len(variable))), 1)[:, :k]]
        step = rng.integers(1, n_letters[pos])
        new_rank = (rank[pos, src[rows, pos]] + step) % n_letters[pos]
        src[rows, pos] = table[pos, new_rank]
        pools.append(src)
    cand = np.unique(np.concatenate(pools), axis=0)
    cand_counts = _neighbor_counts(cand, lib, m + 1)
    run_l, top_l = _complexity(lib)
    run_c, top_c = _complexity(cand)
    ok = (
        (cand_counts[:, :m].sum(1) == 0)
        & (run_c <= run_l.max())
        & (top_c <= top_l.max())
    )
    cand, cand_counts, run_c, top_c = cand[ok], cand_counts[ok], run_c[ok], top_c[ok]

    near_bins = np.unique(np.quantile(lib_counts[:, m + 1], np.arange(1, 6) / 6))
    run_lo, run_hi = np.quantile(run_l, [0.05, 0.99]).astype(int)
    top_lo, top_hi = np.quantile(top_l, [0.05, 0.99]).astype(int)

    def strata(counts: NDArray, run: NDArray, top: NDArray) -> list[NDArray]:
        """Stratum keys, finest first."""
        at_m = np.minimum(counts[:, m], 8)
        near = np.digitize(counts[:, m + 1], near_bins)
        run_bin = np.clip(run, run_lo, run_hi)
        top_bin = np.clip(top, top_lo, top_hi)
        coarse = run_bin * 100 + top_bin
        return [
            ((coarse * 10 + at_m) * 10 + near).astype(np.int64),
            (coarse * 10 + at_m).astype(np.int64),
            coarse.astype(np.int64),
            np.zeros(len(counts), np.int64),
        ]

    keys_l = strata(lib_counts, run_l, top_l)
    keys_c = strata(cand_counts, run_c, top_c)

    # decoys are no closer to each other than library barcodes are (radius m - 1),
    # checked against the picked decoys through _PickedIndex
    picked_index = _PickedIndex(length, m - 1, n, cand.dtype)
    available = np.ones(len(cand), bool)
    needed = np.ones(n, bool)
    picked: list[int] = []
    order = rng.permutation(len(cand))
    for level in range(len(keys_l)):
        need_keys, need_counts = np.unique(keys_l[level][needed], return_counts=True)
        want = dict(zip(need_keys.tolist(), need_counts.tolist()))
        got = dict.fromkeys(want, 0)
        for i in order:
            if not available[i]:
                continue
            key = int(keys_c[level][i])
            if got.get(key, 0) >= want.get(key, 0):
                continue
            if picked_index.any_within(cand[i]):
                continue
            available[i] = False
            picked_index.add(cand[i])
            picked.append(i)
            got[key] += 1
        # mark the library barcodes whose strata were matched at this level
        for key, count in got.items():
            idx = np.flatnonzero(needed & (keys_l[level] == key))[:count]
            needed[idx] = False
        if not needed.any():
            break
    if needed.any():
        logger.warning(
            f"Only {len(picked):,} decoys spaced like the library for "
            f"{n:,} library barcodes."
        )
    if not picked:  # the library leaves no room (e.g. it fills a short sequence space)
        return np.array([], dtype=object)
    rows = np.ascontiguousarray(letters_array[cand[np.sort(picked)] - 1])
    return np.array(rows.view(f"<U{length}").ravel().tolist(), dtype=object)


def _empty_decoy_thresholds(q: NDArray) -> pd.DataFrame:
    """Result of :func:`thresholds_from_decoys` with NaN thresholds and rates."""
    nan = np.full(len(q), np.nan)
    zeros = np.zeros(len(q), dtype=np.int64)
    return pd.DataFrame(
        {
            "threshold": nan,
            "quantile": q,
            "library_matches": zeros,
            "decoy_matches": zeros,
            "false_match_rate": nan,
            "false_match_rate_upper": nan,
            "decoy_dispersion": nan,
            "local_false_match_rate": nan,
            "false_match_rate_below": nan,
        }
    )


# expected decoy matches per group when estimating their dispersion
_DISPERSION_MIN_EXPECTED = 5
# significance of the overdispersion needed to widen the bound; small, since about
# 200 thresholds are tested and real clumping is far beyond it
_DISPERSION_ALPHA = 0.001


def _decoy_dispersion(
    peak: NDArray, decoy: NDArray, weight: NDArray, thresholds: NDArray
) -> NDArray:
    """Dispersion of the decoy matches among the reads with ``peak > threshold``, for
    each threshold: Pearson's statistic over random groups of decoys (expecting about
    :data:`_DISPERSION_MIN_EXPECTED` matches each) divided by its degrees of freedom,
    or 1 unless the statistic exceeds its chi-square quantile at
    :data:`_DISPERSION_ALPHA`.

    Under the chance model, each decoy's count is Poisson with mean proportional to
    its weight, and the dispersion is about 1. Junk whose false matches clump on a
    few sequences (low-complexity reads) makes the counts more variable, and the
    dispersion is the factor by which the variance of the total exceeds Poisson.

    :param peak: Peak of each decoy match (a read matching decoys in several decoy
        sets counts once per set).
    :param decoy: Decoy of each match.
    :param weight: Relative chance of a junk read matching each decoy.
    :param thresholds: Thresholds, sorted ascending.
    :return: Dispersion per threshold.
    """
    n_decoys = len(weight)
    dispersion = np.ones(len(thresholds))
    if len(peak) == 0 or n_decoys < 2:
        return dispersion
    # Pearson's statistic over single decoys is unstable when their expected counts are
    # tiny and uneven (a large library, few junk reads, or base frequencies that make
    # some decoys far less likely than others): one match to an unlikely decoy adds
    # 1 / mu, which can dwarf the rest. So the decoys are pooled into random groups
    # expecting about _DISPERSION_MIN_EXPECTED matches each, as many as the matches
    # allow; a decoy collecting many reads still inflates its group. With too few
    # matches for two groups, the dispersion is left at 1.
    group_key = np.random.default_rng(0).permutation(n_decoys)
    by_peak = np.argsort(peak, kind="stable")
    peak_sorted = peak[by_peak]
    decoy_sorted = decoy[by_peak]
    n_under = np.searchsorted(peak_sorted, thresholds, side="right")
    total_weight = weight.sum()
    groups: dict[int, tuple[NDArray, NDArray]] = {}
    for i, start in enumerate(n_under):
        n_matches = len(peak) - start
        n_groups = min(n_decoys, int(n_matches // _DISPERSION_MIN_EXPECTED))
        if n_groups < 2:
            continue
        if n_groups not in groups:
            g = group_key % n_groups
            groups[n_groups] = (g, np.bincount(g, weights=weight, minlength=n_groups))
        group, group_weight = groups[n_groups]
        counts = np.bincount(group[decoy_sorted[start:]], minlength=n_groups)
        mu = n_matches * group_weight / total_weight
        ok = mu > 0
        df = ok.sum() - 1
        pearson = (((counts - mu) ** 2)[ok] / mu[ok]).sum()
        # with few groups the ratio wobbles around 1 by chance; widen the bound only
        # for overdispersion the counts show clearly
        if df > 0 and pearson > chi2.isf(_DISPERSION_ALPHA, df):
            dispersion[i] = pearson / df
    return dispersion


def thresholds_from_decoys(
    df_reads: pd.DataFrame | dd.DataFrame,
    barcodes: Sequence[str],
    decoys: Sequence[str] | None = None,
    n_mismatches: int = 0,
    delta_mismatches: int = 1,
    seed: int = 0,
    confidence: float = 0.95,
    column: str = "peak",
    filter_column: str | None = None,
    filter_quantiles: Sequence[float] = tuple(np.linspace(0.1, 0.9, 9)),
    filter_thresholds: Sequence[float] | None = None,
) -> pd.DataFrame:
    """Estimate, for candidate peak thresholds, the share of library matches that are
    false (chance matches), measured with decoy barcodes. Choose a threshold from the
    result with :func:`select_threshold_from_decoys`.

    Decoys look like the library but are not in it. A spot that is not a real
    amplicon (noise, debris) gives a junk read, which matches a decoy about as often
    as a library barcode, so the number of false library matches is estimated from
    the number of decoy matches, scaled by the ratio of the chances that a junk read
    matches the library and a decoy. That chance is computed for each barcode from
    the junk reads' base frequencies at each position, treating positions as
    independent, and includes, with mismatch correction, the one-mismatch neighbors
    corrected to the barcode; so the estimate stays unbiased when junk reads favor
    some bases and the library favors the same or other bases. The base frequencies
    are estimated in bins of peak (about 5% of the reads each), so that junk whose bases
    change with peak (for example dim spots called mostly as one base) is scaled by
    the composition at its own peak; within a bin, the junk reads are assumed to share
    one composition. They are estimated from the reads that neither match the library
    nor lie within `n_mismatches` of it, corrected for the junk reads left out that
    way, and shrunk toward those of all such reads. Each decoy match is scaled by the
    ratio of its bin.
    Decoys are as far from the library as library barcodes are from each other (2 or
    3 mismatches), so reads of library barcodes with errors reach a decoy no more
    often than another library barcode. Decoys matched by many more reads than chance
    allows are named in a warning but still counted: their reads are not described
    by the chance model (for example low-complexity reads), and such reads match
    library barcodes as well. Unlike :func:`peak_thresholds_from_reads`, this does not
    depend on the scale of the quality scores, so it works with every decoder.

    Reads with ``peak > threshold`` are kept. The local rate (false matches per
    library match among the reads just above a threshold) is fitted against peak by
    isotonic regression as non-increasing, pooling neighboring library matches, so it
    needs no window size.

    :param df_reads: Reads with columns ``barcode`` and `column`, not filtered by
        ``barcode_match`` and not mismatch corrected. With a dask data frame, reads are
        matched per partition, and only the scores and match results are collected.
        Reads without a finite score are left out.
    :param barcodes: Library barcodes.
    :param decoys: Decoy barcodes, each more than `n_mismatches` mismatches from
        every library barcode (not checked). Reads matching a decoy closer to the
        library count as library matches or are left to the library, never as decoy
        matches, while the decoy still counts in the scaling, so the false match rate
        is underestimated. Defaults to :func:`~scallops.reads.make_decoy_barcodes`, as
        far from the library as library barcodes are from each other (2 or 3
        mismatches, as room allows, and always more than `n_mismatches`): with
        mismatch correction, as many as library
        barcodes and as crowded as the library; without it, up to 10 times as many
        (fewer when the library leaves little room), since exact matches do not
        depend on how crowded the decoys are, and more decoys give more decoy
        matches and so a more precise estimate.
    :param n_mismatches: Correct reads with at most this many mismatches before counting
        matches, as :func:`~scallops.reads.correct_mismatches` does; use the same value
        as for the reads. Reads are corrected against the library first. Only reads
        that do not match it and are not within `n_mismatches` of a library barcode
        (ties the library does not correct) are corrected against the decoys, in sets
        about the size of the library. The scaling accounts for the corrected
        neighbors exactly with ``n_mismatches=1`` and ``delta_mismatches=1``; other
        settings assume library barcodes and decoys collect corrected reads equally,
        with a warning. Reads of library barcodes with two or more errors can still
        reach a decoy, which makes the estimate slightly high, and count as junk when
        estimating base frequencies.
    :param delta_mismatches: See :func:`~scallops.reads.correct_mismatches`.
    :param seed: Seed for :func:`~scallops.reads.make_decoy_barcodes` and for splitting
        the decoys into sets.
    :param confidence: Confidence level of ``false_match_rate_upper``, an upper
        prediction bound on the number of false library matches. It accounts for
        the noise of the decoy matches, which estimate the expected number, and of
        the false library matches themselves, which vary around it (negative
        binomial given the decoy matches), and is widened by the dispersion of the
        decoy matches across decoys (quasi-Poisson).
        :func:`select_threshold_from_decoys` requires it to meet the target, so
        that thresholds keeping few reads, whose estimates are noisy, are not chosen
        by chance.
    :param column: Column of `df_reads` to threshold, higher meaning more likely a
        real read (default ``peak``). For example, ``Q_min`` with
        :func:`~scallops.reads.decode_mixture`, whose quality scores separate false
        matches better than peak among reads with signal, though they cannot remove
        spots without signal, which it calls as the dark base with high quality.
        The score must not favor reads that match the library, or library and decoy
        matches are not comparable. Quality scores from ``decode_mixture`` given
        ``barcodes`` are fine with its default whitelist refit: they are computed
        per base, without knowing which barcode a read matches, and the refit only
        shapes the base states shared by all reads. On lmna_t24_r1, refitting on a
        random half of the library gave reads matching the held-out half the same
        ``Q_mean`` at every peak as reads matching the refit half (within 0.3), and
        the same threshold as refitting on all of it. All mentions of peak below
        refer to this column.
    :param filter_column: A second score to threshold, for a grid of thresholds on
        both. For each cut on it (all reads, then its `filter_quantiles`), the reads
        with a score above the cut get their own thresholds on `column`, as if they
        were the only reads; reads are matched to the library and decoys once. For
        example, ``column="Q_min", filter_column="peak"`` with
        :func:`~scallops.reads.decode_mixture`: the peak cut removes spots without
        signal and dim junk, and ``Q_min`` removes ambiguous calls. The same requirements as
        for `column` apply. :func:`select_threshold_from_decoys` then chooses the
        pair that keeps the most estimated true library matches. Choosing the best of
        many pairs on the same reads makes the chosen pair's estimated rate somewhat
        optimistic, more so when the scores separate true from false matches weakly
        (as with :func:`~scallops.reads.decode_max`); fewer `filter_quantiles` make
        it less so.
    :param filter_quantiles: Quantiles of `filter_column` used as cuts, after the
        cut that keeps all reads.
    :param filter_thresholds: Fixed cuts on `filter_column` to use instead of
        `filter_quantiles` (``filter_quantile`` is then NaN), after the cut that keeps
        all reads; e.g. ``Q_mean`` cuts, whose scale is comparable across datasets.
    :return: One row per threshold, sorted by threshold: first ``-inf``, which keeps
        all reads (``quantile`` NaN), then the peak quantiles 0 to 0.99 in steps of
        0.005. Columns:

        - ``threshold``, ``quantile``;
        - ``library_matches``, ``decoy_matches``: matches among the kept reads;
        - ``false_match_rate``: estimated share of kept library matches that are
          false, and ``false_match_rate_upper``, its upper confidence bound (see
          `confidence`);
        - ``decoy_dispersion``: dispersion of the kept decoy matches across decoys
          (Pearson's statistic over its degrees of freedom, at least 1), relative to
          the chance model, in which each decoy's count is Poisson with mean
          proportional to its chance of being matched. Above 1 when false matches
          clump on a few sequences, such as low-complexity reads; the upper bound
          treats the decoy and false library matches as independent ones,
          ``decoy_dispersion`` times fewer, each counting ``decoy_dispersion`` times;
        - ``local_false_match_rate``: estimated share of library matches among the
          reads just above the threshold that are false;
        - ``false_match_rate_below``: estimated share of the library matches the
          threshold discards that are false; high when they are mostly junk.

        With `filter_column`, one block of these rows per cut, preceded by the
        columns ``filter_threshold`` (``-inf`` for the first block, which keeps all
        reads) and ``filter_quantile`` (NaN for the first block); reads with
        ``filter_column > filter_threshold`` and ``column > threshold`` are kept.

        All thresholds and rates are NaN if there are no reads with a finite peak (and
        finite `filter_column`) or no decoys.

    :example:

        .. code-block:: python

            from scallops.reads import decode_mixture, decode_max
            from scallops.spots import (
                thresholds_from_decoys,
                select_threshold_from_decoys,
            )

            reads = decode_max(spots, barcodes=barcodes)  # pandas or dask
            thresholds = thresholds_from_decoys(
                reads.query("label > 0"), barcodes["barcode"], n_mismatches=1
            )
            selected = select_threshold_from_decoys(thresholds)
            threshold = None if selected is None else selected["threshold"]

            # decode_mixture: a grid of peak cuts and Q_min thresholds
            reads = decode_mixture(spots, barcodes=barcodes, dark_bases=["G"])
            grid = thresholds_from_decoys(
                reads.query("label > 0"),
                barcodes["barcode"],
                column="Q_min",
                filter_column="peak",
            )
            selected = select_threshold_from_decoys(grid, criterion="overall")
            if selected is not None:
                # thresholds may be -inf (keep all reads), so compare directly
                # rather than formatting them into a query string
                reads = reads[
                    (reads["peak"] > selected["filter_threshold"])
                    & (reads["Q_min"] > selected["threshold"])
                ]
    """
    if column == "barcode" or filter_column == "barcode":
        raise ValueError("column and filter_column must not be 'barcode'")
    if filter_column == column:
        raise ValueError("filter_column must differ from column")
    cut_q = np.asarray(filter_quantiles, dtype=float)
    if filter_column is not None and ((cut_q < 0) | (cut_q > 1)).any():
        raise ValueError("filter_quantiles must be in [0, 1]")
    library = np.unique(np.asarray(barcodes, dtype=str))
    user_decoys = decoys is not None
    if decoys is None:
        decoys = _default_decoys(library, n_mismatches, seed)
    decoys = np.unique(np.asarray(decoys, dtype=str))
    # the first row keeps all reads; then 0.5% steps, as peak_thresholds_from_reads
    q = np.concatenate([[np.nan], np.linspace(0, 0.99, 199)])

    def empty() -> pd.DataFrame:
        out = _empty_decoy_thresholds(q)
        if filter_column is not None:
            out.insert(0, "filter_quantile", np.nan)
            out.insert(0, "filter_threshold", np.nan)
        return out

    is_dask = isinstance(df_reads, dd.DataFrame)
    if len(decoys) == 0 or (not is_dask and len(df_reads) == 0):
        if len(decoys) == 0:
            logger.warning(
                "No decoy barcodes: the library leaves no room for barcodes "
                "that are not near a library barcode (for example, barcodes with few "
                "cycles), so the false match rate cannot be estimated."
            )
        return empty()
    if user_decoys and len(decoys) < len(library):
        logger.warning(
            f"Only {len(decoys):,} decoy barcodes for {len(library):,} library barcodes; "
            "the estimated false match rate may be imprecise."
        )
    # Library matches as the reads pipeline finds them; decoy matches among the other
    # reads, corrected against the decoys alone, so reads of library barcodes with
    # errors are corrected to the library first and never count as decoy matches.
    # With mismatch correction, how often reads are corrected depends on how densely
    # the barcodes are spaced (ties are not corrected), so correct against decoy sets
    # the size of the library and add up the matches.
    n_sets = max(1, round(len(decoys) / len(library))) if n_mismatches > 0 else 1
    rng = np.random.default_rng(seed)
    decoy_sets = np.array_split(rng.permutation(decoys), n_sets)

    alphabet = _barcode_alphabet(library, decoys)
    length = len(library[0])
    indexes = (
        pd.Index(library),
        _fit_matcher(library, n_mismatches, delta_mismatches),
        pd.Index(decoys),
        [_fit_matcher(np.sort(d), n_mismatches, delta_mismatches) for d in decoy_sets],
        alphabet,
        length,
    )
    columns = ["barcode", column]
    rename = {column: "peak"}
    if filter_column is not None:
        columns.append(filter_column)
        rename[filter_column] = "filter"
    if is_dask:
        meta = pd.DataFrame(
            {
                "peak": pd.Series(dtype=float),
                "is_library": pd.Series(dtype=bool),
                "candidate": pd.Series(dtype=bool),
                **{f"decoy_set_{i}": pd.Series(dtype=np.int32) for i in range(n_sets)},
                **{f"base_{j}": pd.Series(dtype=np.uint8) for j in range(length)},
                **(
                    {"filter": pd.Series(dtype=float)}
                    if filter_column is not None
                    else {}
                ),
            }
        )
        matches = (
            df_reads[columns]
            .rename(columns=rename)
            .map_partitions(
                _decoy_matches_partition,
                delayed(indexes),
                n_mismatches,
                delta_mismatches,
                meta=meta,
            )
            .compute()
        )
    else:
        matches = _decoy_matches_partition(
            df_reads[columns].rename(columns=rename),
            indexes,
            n_mismatches,
            delta_mismatches,
        )
    # a read without a finite score passes no threshold, and breaks the fits
    finite = np.isfinite(matches["peak"].to_numpy())
    if filter_column is not None:
        finite &= np.isfinite(matches["filter"].to_numpy())
    matches = matches[finite]

    n_letters = len(alphabet)
    library_codes = _encode_alphabet(library, alphabet)
    decoy_codes = _encode_alphabet(decoys, alphabet)
    library_mask = decoy_mask = library_share = None
    if n_mismatches == 1 and delta_mismatches == 1:
        library_one = _OneMismatchIndex(library_codes, alphabet)
        library_mask, library_share = _capture_mask(library_codes, library_one)
        decoy_mask = np.zeros(decoy_codes.shape + (n_letters,), dtype=bool)
        decoy_index = pd.Index(decoys)
        for decoy_set in decoy_sets:
            set_codes = _encode_alphabet(decoy_set, alphabet)
            decoy_mask[decoy_index.get_indexer(decoy_set)] = _capture_mask(
                set_codes, _OneMismatchIndex(set_codes, alphabet), library_one
            )[0]
    elif n_mismatches > 0:
        logger.warning(
            "With n_mismatches other than 1 or delta_mismatches other than 1, library "
            "and decoy barcodes are assumed to collect corrected reads equally, so "
            "the estimated false match rate may be biased."
        )

    setup = (
        n_sets,
        len(decoys),
        decoys,
        length,
        n_letters,
        library_codes,
        decoy_codes,
        library_mask,
        decoy_mask,
        library_share,
    )
    if filter_column is None:
        return _thresholds_from_matches(matches, q, setup, confidence, warn=True)
    # the first cut keeps all reads
    values = matches["filter"].to_numpy()
    if filter_thresholds is not None:
        fixed = np.asarray(filter_thresholds, dtype=float)
        cut_q = np.full(len(fixed), np.nan)
    cut_quantiles = np.concatenate([[np.nan], cut_q])
    if len(values) == 0:
        return empty()
    cuts = np.concatenate(
        [
            [-np.inf],
            fixed if filter_thresholds is not None else np.quantile(values, cut_q),
        ]
    )
    blocks = []
    for i, (cut, cut_quantile) in enumerate(zip(cuts, cut_quantiles)):
        kept = matches[values > cut]
        # outlier decoys are named once, for all reads
        block = _thresholds_from_matches(kept, q, setup, confidence, warn=i == 0)
        block.insert(0, "filter_quantile", cut_quantile)
        block.insert(0, "filter_threshold", cut)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def _thresholds_from_matches(
    matches: pd.DataFrame,
    q: NDArray,
    setup: tuple,
    confidence: float,
    warn: bool,
) -> pd.DataFrame:
    """Rows of :func:`thresholds_from_decoys` for one set of matched reads.

    :param matches: From :func:`_decoy_matches_partition`, finite peaks only.
    :param q: Quantiles of the thresholds (NaN first, for ``-inf``).
    :param setup: Number of decoy sets, number of decoys, decoys, barcode length,
        alphabet size, library and decoy codes, their capture masks (or None), and
        the library's neighbor shares (or None).
    :param confidence: See :func:`thresholds_from_decoys`.
    :param warn: Name the decoys matched by many more reads than chance allows.
    :return: One row per threshold.
    """
    (
        n_sets,
        n_decoys,
        decoys,
        length,
        n_letters,
        library_codes,
        decoy_codes,
        library_mask,
        decoy_mask,
        library_share,
    ) = setup
    if len(matches) == 0:
        return _empty_decoy_thresholds(q)
    peak = matches["peak"].to_numpy()
    is_library = matches["is_library"].to_numpy()
    order = np.argsort(peak, kind="stable")
    peak_sorted = peak[order]
    thresholds = np.concatenate([[-np.inf], np.quantile(peak_sorted, q[1:])])

    # Junk reads are not uniform (a bright channel, low-complexity spots), so the
    # chance of a junk read matching a barcode depends on its bases, and the bases of
    # junk reads change with peak (dim spots are often called mostly as one base).
    # Base frequencies per position are estimated from the reads that match neither
    # the library nor a sequence near it, in bins of peak (shrunk toward all of them
    # where there are few), and each library barcode and decoy is weighted by its
    # probability of being matched under them. Pooling reads of different peaks
    # would mix compositions, which positions treated as independent cannot describe.
    bases = matches[[f"base_{j}" for j in range(length)]].to_numpy()
    candidate = matches["candidate"].to_numpy()
    # reads above threshold r are those with more than r thresholds below their peak
    n_thresholds_below = np.searchsorted(thresholds, peak, side="left")
    # bin s holds the reads with bin_edges[s] < n_thresholds_below <= bin_edges[s + 1]
    # (the last bin: above the last threshold)
    bin_edges = np.unique(
        np.r_[0 : len(thresholds) : _RATIO_BIN_THRESHOLDS, len(thresholds) - 1]
    )
    read_bin = np.maximum(
        np.searchsorted(bin_edges, n_thresholds_below, side="left") - 1, 0
    )
    bin_counts = np.zeros((len(bin_edges), length, n_letters))
    rows, positions = np.nonzero(candidate[:, None] & (bases < n_letters))
    np.add.at(
        bin_counts,
        (read_bin[rows], positions, bases[rows, positions].astype(np.int64)),
        1,
    )
    all_counts = bin_counts.sum(axis=0) + 1  # pseudocount
    overall_candidates = all_counts / all_counts.sum(axis=1, keepdims=True)

    # reads per decoy, after mismatch correction, since those are the matches counted;
    # each decoy is in one set
    set_matches = [matches[f"decoy_set_{i}"].to_numpy() for i in range(n_sets)]
    counts = np.zeros(len(decoys), dtype=np.int64)
    for m in set_matches:
        counts += np.bincount(m[m >= 0], minlength=n_decoys)
    overall_freq = _junk_frequencies(all_counts, library_codes, library_share)
    decoy_log_weight = _log_weights(decoy_codes, decoy_mask, overall_freq)
    # reported only: their excess may come from junk that reaches library barcodes as
    # well, so dropping them would understate the false match rate
    if warn:
        _warn_outlier_decoys(
            pd.Series(counts, index=decoys),
            np.exp(decoy_log_weight - decoy_log_weight.max()),
        )
    decoy_counts = np.zeros(len(matches), dtype=np.int64)
    for m in set_matches:
        decoy_counts += m >= 0

    # expected false library matches per decoy match, per bin of peak
    log_ratio = np.zeros(len(bin_edges))
    f = overall_freq
    for s in range(len(bin_edges)):
        shrunk = bin_counts[s] + _COMPOSITION_PRIOR_READS * overall_candidates
        f = _junk_frequencies(shrunk, library_codes, library_share, initial=f)
        log_ratio[s] = logsumexp(
            _log_weights(library_codes, library_mask, f)
        ) - logsumexp(_log_weights(decoy_codes, decoy_mask, f))
    read_ratio = np.exp(log_ratio)[read_bin][order]  # sorted by peak
    # estimated false library matches contributed by each read
    false_sorted = decoy_counts[order] * read_ratio

    cum_library = np.concatenate([[0], np.cumsum(is_library[order])])
    cum_decoy = np.concatenate([[0], np.cumsum(decoy_counts[order])])
    cum_false = np.concatenate([[0], np.cumsum(false_sorted)])
    cum_ratio = np.concatenate([[0], np.cumsum(read_ratio)])
    n = len(peak_sorted)
    n_under = np.searchsorted(peak_sorted, thresholds, side="right")  # peak <= t
    library_matches = cum_library[-1] - cum_library[n_under]
    decoy_matches = cum_decoy[-1] - cum_decoy[n_under]
    false_matches = cum_false[-1] - cum_false[n_under]
    # false matches per decoy match among the kept reads; without decoy matches, the
    # mean over the kept reads
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(
            decoy_matches > 0,
            false_matches / decoy_matches,
            (cum_ratio[-1] - cum_ratio[n_under]) / (n - n_under),
        )
    # upper prediction bound on the false library matches, accounting for the noise
    # of both counts: the decoy matches estimate the mean, and the false library
    # matches vary around it. With a flat prior on the mean decoy count, the false
    # matches (mean `ratio` times it) are negative binomial given the decoy count.
    # Widened by the dispersion of the decoy counts across decoys (quasi-Poisson: as if
    # there were decoy_matches / dispersion independent matches, each standing for
    # dispersion of them), so false matches that clump on a few sequences are not
    # taken for precise.
    dispersion = _decoy_dispersion(
        np.concatenate([peak[m >= 0] for m in set_matches]),
        np.concatenate([m[m >= 0] for m in set_matches]),
        np.exp(decoy_log_weight - decoy_log_weight.max()),
        thresholds,
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        false_matches_upper = dispersion * nbinom.ppf(
            confidence, decoy_matches / dispersion + 1, 1 / (1 + ratio)
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        false_match_rate = np.where(
            library_matches > 0, false_matches / library_matches, np.nan
        )
        false_match_rate_upper = np.where(
            library_matches > 0, false_matches_upper / library_matches, np.nan
        )
    # local false match rate, fitted against peak as non-increasing: false matches
    # per library match, pooled over neighboring library matches. Library matches are
    # grouped in runs of `size` by peak, and each group also takes the false matches of
    # the reads between it and the previous group (the reads after the last library
    # match go to the last group), so isotonic regression weighted by library matches
    # pools groups as their total false matches over their library matches. Groups of
    # several library matches keep a few low-peak reads from dominating the fit at the
    # lowest thresholds.
    n_library = int(cum_library[-1])
    local_false_match_rate = np.full(len(thresholds), np.nan)
    if n_library > 0:
        size = max(1, n_library // _LOCAL_RATE_GROUPS)
        n_groups = -(-n_library // size)
        group = np.minimum(cum_library[:-1] // size, n_groups - 1)
        library_group = group[is_library[order]]
        weight = np.bincount(library_group, minlength=n_groups)
        group_peak = (
            np.bincount(
                library_group,
                weights=peak_sorted[is_library[order]],
                minlength=n_groups,
            )
            / weight
        )
        group_false = np.bincount(group, weights=false_sorted, minlength=n_groups)
        rate_per_group = (
            IsotonicRegression(increasing=False, y_min=0, y_max=1)
            .fit(group_peak, group_false / weight, sample_weight=weight)
            .predict(group_peak)
        )
        above = n_under < n
        local_false_match_rate[above] = rate_per_group[group[n_under[above]]]
    library_below = cum_library[n_under]
    with np.errstate(divide="ignore", invalid="ignore"):
        false_match_rate_below = np.where(
            library_below > 0, cum_false[n_under] / library_below, np.nan
        )
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "quantile": q,
            "library_matches": library_matches,
            "decoy_matches": decoy_matches,
            "false_match_rate": false_match_rate,
            "false_match_rate_upper": false_match_rate_upper,
            "decoy_dispersion": dispersion,
            "local_false_match_rate": local_false_match_rate,
            "false_match_rate_below": false_match_rate_below,
        }
    )


def select_threshold_from_decoys(
    thresholds: pd.DataFrame,
    max_false_match_rate: float | None = None,
    criterion: Literal["local", "overall"] = "local",
) -> pd.Series | None:
    """Choose a peak threshold from the estimated false match rates of
    :func:`thresholds_from_decoys`.

    Reads with ``peak > threshold`` are kept. The threshold is chosen by `criterion`:

    - ``"local"``: the lowest threshold where the reads just above it, the ones a
      slightly lower threshold would add, have an estimated false match rate
      (``local_false_match_rate``) of at most `max_false_match_rate`, and all kept
      library matches together do too (``false_match_rate_upper``, the upper
      confidence bound), so that a threshold supported by only a few reads is not
      chosen. A pile of low-peak spots whose library matches are mostly false is cut
      even when it is small next to the rest, which the overall criterion tolerates.
    - ``"overall"``: the lowest threshold where all kept library matches together have
      an estimated false match rate (``false_match_rate_upper``) of at most
      `max_false_match_rate`.

    With a grid (``filter_column`` in :func:`thresholds_from_decoys`), the threshold
    is chosen this way within each cut of the filter, and the cut whose chosen row
    keeps the most estimated true library matches
    (``library_matches * (1 - false_match_rate)``) wins; keep reads with
    ``filter_column > filter_threshold`` and ``column > threshold``.

    :param thresholds: Result of :func:`thresholds_from_decoys`.
    :param max_false_match_rate: Largest acceptable estimated false match rate.
        Defaults to 0.05 for ``"local"`` (which applies it to the reads at the
        threshold and to all kept reads) and 0.01 for ``"overall"``.
    :param criterion: ``"local"`` or ``"overall"``; see above.
    :return: The row of `thresholds` chosen, or None if no threshold meets the
        criterion. Its ``threshold`` is ``-inf`` when all reads meet it, so reads need
        not be filtered by peak. If none does, a warning is logged: either peak does
        not separate true from false matches, so filtering by peak would mostly lose
        reads, or there are too few library matches to show the target is met.

    :example:

        .. code-block:: python

            from scallops.spots import (
                thresholds_from_decoys,
                select_threshold_from_decoys,
            )

            thresholds = thresholds_from_decoys(reads, barcodes["barcode"])
            selected = select_threshold_from_decoys(
                thresholds, max_false_match_rate=0.01
            )
            threshold = None if selected is None else selected["threshold"]
    """
    if criterion not in ("local", "overall"):
        raise ValueError(f"criterion must be 'local' or 'overall', got {criterion!r}")
    if max_false_match_rate is None:
        max_false_match_rate = 0.05 if criterion == "local" else 0.01
    if not 0 < max_false_match_rate <= 1:
        raise ValueError(
            f"max_false_match_rate must be in (0, 1], got {max_false_match_rate}"
        )
    if thresholds["threshold"].isna().all():
        # thresholds_from_decoys logged why the rates could not be estimated
        return None
    if criterion == "local":
        rate_name = "local false match rate"
    else:
        rate_name = "false match rate (upper confidence bound)"
    if "filter_threshold" not in thresholds.columns:
        position = _select_position(thresholds, max_false_match_rate, criterion)
        if position is not None:
            return thresholds.iloc[position]
        _warn_no_threshold(thresholds, max_false_match_rate, criterion, rate_name)
        return None
    # a grid: the criterion within each cut of the filter, then the cut whose chosen
    # row keeps the most estimated true library matches (the lowest cut on ties)
    best_row, best_true = None, -np.inf
    for _, block in thresholds.groupby("filter_threshold", sort=True):
        position = _select_position(block, max_false_match_rate, criterion)
        if position is None:
            continue
        row = block.iloc[position]
        true_matches = row["library_matches"] * (1 - row["false_match_rate"])
        if true_matches > best_true:
            best_row, best_true = row, true_matches
    if best_row is not None:
        return best_row
    rate = thresholds[
        "local_false_match_rate" if criterion == "local" else "false_match_rate_upper"
    ]
    if rate.isna().all():
        logger.warning("No reads match a library barcode; reads are not filtered.")
    else:
        best = thresholds.loc[rate.idxmin()]
        logger.warning(
            f"No pair of thresholds has an estimated {rate_name} <= "
            f"{max_false_match_rate:.2%}; the lowest is {rate.min():.2%} at "
            f"filter > {best['filter_threshold']:.4g} and score > "
            f"{best['threshold']:.4g}, keeping {best['library_matches']:,} library "
            "matches. Reads are not filtered."
        )
    return None


def _select_position(
    thresholds: pd.DataFrame,
    max_false_match_rate: float,
    criterion: str,
) -> int | None:
    """Position of the row :func:`select_threshold_from_decoys` chooses among one
    set of thresholds (sorted ascending), or None."""
    if thresholds["threshold"].isna().all():
        return None
    # all kept matches must meet the target too (upper confidence bound), so the local
    # criterion cannot rest on a few reads above the last decoy match, where the
    # fitted local rate is 0
    ok = thresholds["false_match_rate_upper"].to_numpy() <= max_false_match_rate
    if criterion == "local":
        ok &= thresholds["local_false_match_rate"].to_numpy() <= max_false_match_rate
    return int(np.argmax(ok)) if ok.any() else None


def _warn_no_threshold(
    thresholds: pd.DataFrame,
    max_false_match_rate: float,
    criterion: str,
    rate_name: str,
) -> None:
    """Warn that no peak threshold meets the target, naming the best one."""
    threshold = thresholds["threshold"].to_numpy()
    library_matches = thresholds["library_matches"].to_numpy()
    rate = thresholds[
        "local_false_match_rate" if criterion == "local" else "false_match_rate_upper"
    ].to_numpy()
    if np.isnan(rate).all():
        logger.warning(
            "No reads match a library barcode; reads are not filtered by peak."
        )
    else:
        best = np.nanargmin(rate)
        logger.warning(
            f"No peak threshold has an estimated {rate_name} <= "
            f"{max_false_match_rate:.2%}; the lowest is {rate[best]:.2%} at peak > "
            f"{threshold[best]:.4g}, keeping {library_matches[best]:,} of "
            f"{library_matches[0]:,} library matches. Reads are not filtered by peak: "
            "peak does not separate true from false matches here. Less mismatch "
            "correction, a stricter quality filter, or a different decoder may help."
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
    limits = get_namespace(image).percentile(
        image, [pmin, pmax], axis=[2, 3], keepdims=True
    )
    if isinstance(limits, da.Array):
        # Compute the limits now. Left lazy, every normalized chunk would depend on
        # the percentile of its whole (t, c) plane, so the scheduler would hold all of
        # a plane's input chunks in memory (or read them twice) until it finished.
        limits = limits.compute()
    mi, ma = limits
    return _normalize_mi_ma(
        x=image,
        mi=mi,
        ma=ma,
        clip=clip,
        eps=eps,
        dtype=dtype,
    )
