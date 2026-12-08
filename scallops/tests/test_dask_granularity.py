"""Tests: dask granularity against cp_measure's NumPy backend."""

import os
import sys
from contextlib import nullcontext

import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import scipy.ndimage as ndi
from cp_measure.core.measuregranularity import get_granularity as gran_np
from skimage.segmentation import relabel_sequential

import scallops.features.dask_granularity as dg
from scallops.utils import _MEMORY_FRACTION

TOL = 1e-9


def scene(shape, seed):
    """Smooth blobs plus bright puncta in [0, 1], and labelled squares of 8-59
    pixels on a 70-pixel grid."""
    rng = np.random.default_rng(seed)
    px = ndi.gaussian_filter(rng.random(shape), 6)
    px = (px - px.min()) / np.ptp(px) * 0.4
    spots = np.zeros(shape)
    pts = rng.integers(0, shape, (shape[0] * shape[1] // 400, 2))
    spots[pts[:, 0], pts[:, 1]] = 1
    px = np.clip(px + ndi.gaussian_filter(spots, 2) * 8, 0, 1)
    mask = np.zeros(shape, np.int32)
    n = 0
    for r in range(5, shape[0] - 40, 70):
        for c in range(5, shape[1] - 40, 70):
            n += 1
            s = int(rng.integers(8, 60))
            mask[r : r + s, c : c + s] = n
    return mask, px


def computed(df):
    """The pandas DataFrame behind a result, which must be a dask DataFrame
    sorted by label with known divisions (an empty one has no labels to divide
    at, so its divisions are unknown)."""
    assert isinstance(df, dd.DataFrame)
    out = df.compute()
    assert df.known_divisions or (out.empty and df.npartitions == 1)
    assert out.index.is_monotonic_increasing
    return out


def max_diff(ref: dict, df, suffix: str = "") -> float:
    """Largest difference over all objects and features; NaNs must coincide."""
    worst = 0.0
    for key, want in ref.items():
        got = df[f"{key}{suffix}"].to_numpy()
        np.testing.assert_array_equal(np.isnan(got), np.isnan(want), err_msg=key)
        worst = max(worst, float(np.nanmax(np.abs(got - want), initial=0.0)))
    return worst


# ---------------------------------------------------------------------------
# Backends: each test runs ``dg.dask_get_granularity`` through ``run`` (same
# arguments) on the selected scheduler; it checks that the result is
# a dask DataFrame with known divisions and returns it computed.
# ---------------------------------------------------------------------------


@pytest.fixture(params=["threads", "distributed"])
def run(request):
    if request.param == "distributed":
        request.getfixturevalue("cluster_client")
        scheduler = None  # the client is the default scheduler
    else:
        scheduler = "threads"

    def call(*args, **kwargs):
        # A fresh dask.config.set per call: it applies on creation and restores
        # on the first exit, so one shared context would only cover one call.
        with dask.config.set(scheduler=scheduler) if scheduler else nullcontext():
            return computed(dg.dask_get_granularity(*args, **kwargs))

    return call


# ---------------------------------------------------------------------------
# Values against the NumPy backend
# ---------------------------------------------------------------------------

CASES = {
    # shape, input chunk, subsample, image sample, element, length, grid chunk
    "defaults": ((700, 900), 128, 0.25, 0.25, 10, 16, 32),
    "half-sampling": ((700, 900), 200, 0.5, 0.5, 4, 8, 48),
    "non-dyadic-sampling": ((640, 480), 100, 0.3, 0.7, 3, 6, 40),
    "no-resampling": ((300, 400), 64, 1.0, 1.0, 3, 6, 50),
    "no-background-resampling": ((500, 500), 90, 0.5, 1.0, 5, 10, 33),
}


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
def test_matches_numpy(run, case):
    """Small blocks, so floods and objects cross many block edges."""
    shape, in_chunk, sub, img, es, ng, chunk = case
    mask, px = scene(shape, seed=sum(shape))
    params = {
        "subsample_size": sub,
        "image_sample_size": img,
        "element_size": es,
        "granular_spectrum_length": ng,
    }
    ref = gran_np(mask, px, **params)
    df = run(
        da.from_array(mask, chunks=in_chunk),
        da.from_array(px, chunks=in_chunk),
        chunk=chunk,
        **params,
    )
    assert df.index.name == "label"
    assert list(df.index) == list(range(1, int(mask.max()) + 1))
    assert list(df.columns) == list(ref)
    assert max_diff(ref, df) < TOL


MULTI = {"subsample_size": 0.5, "image_sample_size": 0.5, "element_size": 4}
NAMES = ["DNA", "ER", "Mito"]


def multichannel_scene():
    mask, px = scene((600, 700), seed=1)
    rng = np.random.default_rng(2)
    return mask, np.stack([px, px**2, rng.random(px.shape) * px], axis=-1)


def run_multichannel(run, mask, stack, **kwargs):
    return run(
        da.from_array(mask, chunks=150),
        da.from_array(stack, chunks=(150, 150, 1)),
        chunk=60,
        channel_names=NAMES,
        granular_spectrum_length=8,
        **MULTI,
        **kwargs,
    )


def test_multichannel(run):
    """Several channels against one mask, two channels per pass: each matches
    the NumPy backend on that channel; columns are channel-major."""
    mask, stack = multichannel_scene()
    df = run_multichannel(run, mask, stack, channels_per_pass=2)
    assert list(df.columns) == [
        f"Granularity_{g}_{name}" for name in NAMES for g in range(1, 9)
    ]
    for c, name in enumerate(NAMES):
        ref = gran_np(mask, stack[..., c], granular_spectrum_length=8, **MULTI)
        assert max_diff(ref, df, f"_{name}") < TOL, name


def test_auto_channels_per_pass(run, monkeypatch):
    """A memory budget for exactly one channel's grid copies gives one channel
    per pass, and the same values as all channels in one pass."""
    grid = (300, 350)  # 600 x 700 at subsample_size 0.5
    one = dg._GRID_COPIES_PER_CHANNEL * 8 * grid[0] * grid[1]
    monkeypatch.setattr(dg, "_memory_budget", lambda: (one + 1, "test"))
    assert dg.auto_channels_per_pass(grid, 3)[0] == 1
    mask, stack = multichannel_scene()
    auto = run_multichannel(run, mask, stack)
    together = run_multichannel(run, mask, stack, channels_per_pass=3)
    np.testing.assert_array_equal(auto.to_numpy(), together.to_numpy())


SMALL_GRIDS = {
    # Background grid (8, 25) at the defaults, in 12-wide blocks: its 8 rows are
    # shorter than the opening's radius (element_size=10), so that axis is one
    # chunk without a halo, while the columns keep a halo and the short last
    # block (25 = 12 + 12 + 1) joins its neighbour.
    "narrow-image": ((128, 400), 12, {"granular_spectrum_length": 4}),
    # A 1-sample background axis (ceil(3 * 0.25) = 1), which the NumPy backend
    # still measures.
    "1-sample-background": ((12, 300), 16, {"granular_spectrum_length": 4}),
    # Background grid (32, 16) in 8-wide blocks, all smaller than the radius:
    # joined in pairs into (16, 16) rows with halos and one 16-wide column.
    "blocks-below-radius": (
        (128, 64),
        8,
        {"subsample_size": 1.0, "granular_spectrum_length": 2},
    ),
}


@pytest.mark.parametrize("case", SMALL_GRIDS.values(), ids=SMALL_GRIDS.keys())
def test_small_grids_match_numpy(run, case):
    shape, chunk, params = case
    mask = np.zeros(shape, np.int32)
    mask[2 : shape[0] - 2, 20:120] = 1
    mask[2 : shape[0] - 2, 150:260] = 2
    px = np.random.default_rng(5).random(shape)
    ref = gran_np(mask, px, **params)
    df = run(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        chunk=chunk,
        **params,
    )
    assert max_diff(ref, df) < TOL


def serpentine(shape):
    """A 1-pixel path through every even row, joined alternately at the right and
    left ends, on a 0 background: ``(mask, seed)``. The mask decreases along the
    path from 1 to 0.5, and the seed is the mask at the path's start only, so the
    reconstruction is the whole mask, and getting it right means carrying the
    running minimum across every block edge the path crosses."""
    H, W = shape
    path = []
    for r in range(0, H, 2):
        cols = range(W) if r % 4 == 0 else range(W - 1, -1, -1)
        path += [(r, c) for c in cols]
        if r + 2 < H:  # step down to the next row at the end of this one
            path.append((r + 1, path[-1][1]))
    mask = np.zeros(shape)
    rows, cols = np.array(path).T
    mask[rows, cols] = np.linspace(1.0, 0.5, len(path))
    seed = np.zeros(shape)
    seed[path[0]] = mask[path[0]]
    return mask, seed


@pytest.mark.parametrize("grouping", ["groups", "one-block"])
@pytest.mark.parametrize("backend", ["threads", "distributed"])
def test_reconstruction_serpentine(backend, grouping, monkeypatch, request):
    """Exact reconstruction when one flood crosses block edges 125 times, for
    two independent arrays that share rounds (the serpentine and its
    transpose, which floods across the other axis). Also checks the round
    count and the work, so a stopping rule that quits early, or a regression
    to recomputing every block every round, shows up. ``one-block`` caps the
    group side at one block (as for blocks too large to group), so each later
    round settles single blocks."""
    if backend == "distributed":
        request.getfixturevalue("cluster_client")
    shape, chunk = (48, 48), 8
    if grouping == "one-block":
        monkeypatch.setattr(dg, "_GROUP_MAX_SIDE", chunk)
    mask, seed = serpentine(shape)
    masks, seeds = [mask, mask.T.copy()], [seed, seed.T.copy()]
    with (
        dask.config.set(scheduler="threads")
        if backend != "distributed"
        else nullcontext()
    ):
        outs, rounds, work, _ = dg.reconstruction(
            [da.from_array(s, chunks=chunk) for s in seeds],
            [da.from_array(m, chunks=chunk) for m in masks],
        )
        got = dask.compute(*outs)
    for g, s, m in zip(got, seeds, masks, strict=True):
        want = dg.skimage.morphology.reconstruction(s, m, footprint=dg._CROSS)
        np.testing.assert_array_equal(want, m)  # the scene is what it claims
        np.testing.assert_array_equal(g, want)
    # Block by block, each crossing of a block edge needs its own round: each
    # of the 24 path rows crosses the 5 inner column edges, and the path
    # crosses the 5 inner row edges once each, so 125 rounds after the first.
    # The transposed array's crossings happen in the same rounds.
    crossings = 24 * 5 + 5
    n_blocks = 2 * (shape[0] // chunk) * (shape[1] // chunk)
    if grouping == "one-block":
        assert rounds >= 1 + crossings
        # After round 1 (every block), only a block the flood can enter
        # reruns: one per array per round. Rerunning every block every round
        # would be 72 * 126, about 9100.
        assert work <= n_blocks + 2 * (rounds - 1)
    else:
        # A 3 x 3 group carries the flood across its inner edges in one round
        # (74 rounds here, against 126 block by block) ...
        assert rounds <= 2 * (1 + crossings) // 3
        # ... and settles only the group the flood is in: up to 9 blocks per
        # array per round.
        assert work <= n_blocks + 2 * 9 * (rounds - 1)


def test_group_settling_matches_full_reconstruction():
    """Settling a group from its blocks' edges gives the full reconstruction,
    whether few pixels change or many (the heap flood covers most of the
    group), on random scenes with floods crossing every edge."""
    rng = np.random.default_rng(19)
    for trial in range(20):
        heights, widths = [7, 9, 6], [8, 5, 10]
        H, W = sum(heights), sum(widths)
        M = ndi.gaussian_filter(rng.random((H + 2, W + 2)), 1.5)
        S = np.minimum(M, rng.random(M.shape) * (trial % 4 == 0))  # some empty
        S[0], S[-1], S[:, 0], S[:, -1] = 0, 0, 0, 0
        M_in = M[1:-1, 1:-1]
        r_off, c_off = np.cumsum([0] + heights), np.cumsum([0] + widths)
        # Each block a fixed point on its own (no halo), as after round 1.
        blocks, masks = [], []
        for i in range(3):
            for j in range(3):
                sl = np.s_[r_off[i] : r_off[i + 1], c_off[j] : c_off[j + 1]]
                m = M_in[sl]
                blocks.append(
                    dg.skimage.morphology.reconstruction(
                        S[1:-1, 1:-1][sl], m, footprint=dg._CROSS
                    )
                )
                masks.append(m)
        want = dg.skimage.morphology.reconstruction(
            S[1:-1, 1:-1], M_in, footprint=dg._CROSS
        )
        if trial % 2:
            # Nearly settled, as in most later rounds: every block but the
            # centre one already holds its final values, so few pixels change
            # and the heap flood touches little beyond the centre block.
            for k in range(9):
                if k != 4:
                    i, j = divmod(k, 3)
                    blocks[k] = want[
                        r_off[i] : r_off[i + 1], c_off[j] : c_off[j + 1]
                    ].copy()
        halos = (None, None, None, None)  # the group is the whole image
        *out, flags = dg._rec_group(heights, widths, halos, *blocks, *masks)
        got = np.block([out[0:3], out[3:6], out[6:9]])
        np.testing.assert_array_equal(got, want, err_msg=f"trial {trial}")
        assert flags == ([False] * 3, [False] * 3, [False] * 3, [False] * 3)


def test_group_settling_floods_the_whole_group():
    """One bright seed under a high mask floods the whole group from one block
    (every pixel changes), exactly."""
    rng = np.random.default_rng(20)
    heights, widths = [30, 30, 30], [30, 30, 30]
    M = 0.5 + 0.5 * rng.random((90, 90))
    S = np.zeros((90, 90))
    S[5, 5] = M[5, 5]
    blocks = [
        S[i : i + 30, j : j + 30].copy() for i in (0, 30, 60) for j in (0, 30, 60)
    ]
    masks = [M[i : i + 30, j : j + 30] for i in (0, 30, 60) for j in (0, 30, 60)]
    blocks[0] = dg.skimage.morphology.reconstruction(
        blocks[0], masks[0], footprint=dg._CROSS
    )
    *out, _ = dg._rec_group(heights, widths, (None, None, None, None), *blocks, *masks)
    want = dg.skimage.morphology.reconstruction(S, M, footprint=dg._CROSS)
    np.testing.assert_array_equal(np.block([out[0:3], out[3:6], out[6:9]]), want)


def test_flood_from_matches_full_reconstruction():
    """The max-heap flood, started at pixels where a local fixed point meets
    new values, equals the full reconstruction, including floods that reach a
    pixel along several paths with different values (where a FIFO queue
    raises it repeatedly)."""
    rng = np.random.default_rng(22)
    for trial in range(20):
        M = ndi.gaussian_filter(rng.random((64, 80)), 2)
        M[rng.random(M.shape) < 0.3] = 0  # walls, so floods wind
        S = np.where(rng.random(M.shape) < 0.01, M, 0.0)
        want = dg.skimage.morphology.reconstruction(S, M, footprint=dg._CROSS)
        # Settle each half alone (a fixed point under a zero halo), then flood
        # from the pixels on both sides of the cut.
        got = S.copy()
        for cols in (slice(0, 40), slice(40, 80)):
            got[:, cols] = dg.skimage.morphology.reconstruction(
                S[:, cols], M[:, cols], footprint=dg._CROSS
            )
        starts = np.r_[np.arange(64) * 80 + 39, np.arange(64) * 80 + 40]
        dg._flood_from(got, M, starts)
        np.testing.assert_array_equal(got, want, err_msg=f"trial {trial}")


@pytest.mark.parametrize(
    "chunks, depth, expected",
    [
        ((7,) * 14 + (2,), 10, (14,) * 6 + (16,)),  # joined in pairs; remainder last
        ((12,) * 10 + (5,), 10, (12,) * 9 + (17,)),  # short last chunk
        ((3, 30, 3), 10, (36,)),  # short first and last
        ((8,), 10, (8,)),  # a single chunk stays, even when short
        ((5, 5, 5), 0, (5, 5, 5)),  # no halo: unchanged
    ],
)
def test_axis_chunks(chunks, depth, expected):
    out = dg._axis_chunks(chunks, depth)
    assert out == expected
    assert sum(out) == sum(chunks)
    assert len(out) == 1 or min(out) >= depth


@pytest.mark.parametrize(
    "shape, chunks",
    [
        ((8, 125), (8, 12)),
        ((100, 100), (7, 7)),
        ((3, 50), (1, 5)),
        ((40, 40), (40, 40)),
    ],
    ids=["short-axis", "blocks-below-radius", "both-short", "one-block"],
)
@pytest.mark.parametrize("kind", ["min", "max"])
def test_min_max_filter_matches_whole_array(shape, chunks, kind):
    """The blockwise filter equals skimage on the whole array (mode="nearest")
    for short axes, blocks below the radius, and a single block."""
    x = np.random.default_rng(7).random(shape)
    morph = dg.skimage.morphology
    footprint = morph.disk(10, dtype=bool)
    op = morph.erosion if kind == "min" else morph.dilation
    blockwise = dg._min_max_filter(da.from_array(x, chunks=chunks), footprint, kind)
    with dask.config.set(scheduler="threads"):
        got = blockwise.compute()
    np.testing.assert_array_equal(got, op(x, footprint=footprint, mode="nearest"))


def test_too_small_to_subsample_is_nan(run):
    """As the NumPy backend: a subsampled axis below 2 samples gives NaN."""
    mask = np.zeros((6, 500), np.int32)
    mask[1:5, 10:200] = 7
    px = np.random.default_rng(6).random(mask.shape)
    df = run(da.from_array(mask, chunks=100), da.from_array(px, chunks=100))
    assert list(df.index) == [7]
    assert df.isna().all().all()
    assert np.isnan(gran_np(mask, px)["Granularity_1"]).all()


def test_labels_with_gaps(run):
    """Labels with gaps and IDs above 1e12: the index holds the original labels,
    and values follow ascending label order, as cp_measure's relabelling to
    1..N orders them."""
    mask, px = scene((500, 600), seed=3)
    sparse = np.where(mask > 0, mask.astype(np.int64) * 7919 + 10**12, 0)
    params = {"subsample_size": 0.5, "image_sample_size": 0.5, "element_size": 4}
    df = run(
        da.from_array(sparse, chunks=128),
        da.from_array(px, chunks=128),
        chunk=50,
        granular_spectrum_length=6,
        **params,
    )
    np.testing.assert_array_equal(df.index, np.unique(sparse[sparse > 0]))
    dense, _, _ = relabel_sequential(sparse)
    ref = gran_np(dense, px, granular_spectrum_length=6, **params)
    assert max_diff(ref, df) < TOL


def test_selected_labels(run, monkeypatch):
    """With ``labels``, only the selected objects get rows, with exactly (bit
    for bit) the values they get from the whole mask: the image (unselected
    objects included) is still processed whole, and each object's sums are
    added over its own blocks in block order, whatever the partitions (small
    here, so the selection changes them). Order, duplicates, background and
    labels absent from the mask do not matter."""
    monkeypatch.setattr(dg, "_ROWS_PER_PARTITION", 7)
    mask, px = scene((500, 600), seed=5)
    params = {
        "subsample_size": 0.5,
        "image_sample_size": 0.5,
        "element_size": 4,
        "granular_spectrum_length": 6,
        "chunk": 50,
    }
    ref = gran_np(mask, px, **{k: v for k, v in params.items() if k != "chunk"})
    present = np.unique(mask[mask > 0])
    chosen = present[::3]
    mask_d = da.from_array(mask, chunks=128)
    px_d = da.from_array(px, chunks=(128, 100))
    full = run(mask_d, px_d, **params)
    df = run(
        mask_d,
        px_d,
        labels=np.r_[chosen[::-1], chosen[:2], 0, -4, 10**6],
        **params,
    )
    np.testing.assert_array_equal(df.index, chosen)
    pd.testing.assert_frame_equal(df, full.loc[chosen], check_exact=True)
    rows = np.searchsorted(present, chosen)
    assert max_diff({k: v[rows] for k, v in ref.items()}, df) < TOL


def test_selected_labels_are_the_only_objects(small, monkeypatch):
    """Unselected objects get no readback rows or statistics."""
    mask, px = small
    full = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=2,
    )
    seen = []
    build = dg._readback_operator

    def recording(mask_blk, ids, *args):
        seen.append(ids)
        assert set(np.unique(mask_blk[mask_blk > 0])) <= {2, 5}
        return build(mask_blk, ids, *args)

    monkeypatch.setattr(dg, "_readback_operator", recording)
    df = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=2,
        labels=[5, 2],
    )
    assert list(df.index) == [2, 5]
    assert set(np.concatenate(seen)) == {2, 5}
    pd.testing.assert_frame_equal(df, full.loc[[2, 5]], check_exact=True)


@pytest.mark.parametrize("labels", [[], [0], [10**6]], ids=["empty", "bg", "absent"])
def test_no_selected_labels(small, labels):
    mask, px = small
    df = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=3,
        labels=labels,
    )
    assert df.shape == (0, 3)
    assert df.index.name == "label"


def test_empty_selection_returns_early(small, monkeypatch):
    """No geometry or mask pass when nothing can be selected."""
    mask, px = small

    def fail(*args):
        raise AssertionError("built readback geometry")

    monkeypatch.setattr(dg, "_readback_geometry", fail)
    df = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=2,
        labels=[0, -1],
    )
    assert df.shape == (0, 2)


def test_selection_normalization():
    """Sorted, unique, positive and in the mask's dtype; object-dtype integers
    are accepted; values outside the dtype's range cannot be objects."""
    big = 2**63 + 5  # above int64 and float64's exact integers
    for labels, dtype, want in [
        ([5, 2, 2, 0, -3], np.int32, [2, 5]),
        (np.array([3, 1], dtype=object), np.int32, [1, 3]),
        (pd.Index([7, 4], dtype=object), np.uint16, [4, 7]),
        ([2, 70_000], np.uint16, [2]),
        (np.array([big, big + 1], np.uint64), np.uint64, [big, big + 1]),
        (np.array([big], np.uint64), np.int64, []),
        # Mixed integer types as objects (numpy alone would infer float64).
        (np.array([np.uint64(5), np.int64(3)], dtype=object), np.int32, [3, 5]),
        (np.array([-1, 2**64 - 1, 4], dtype=object), np.uint64, [4, 2**64 - 1]),
        ([], np.int32, []),
    ]:
        got = dg._selection(labels, np.dtype(dtype))
        assert got.dtype == dtype
        np.testing.assert_array_equal(got, np.array(want, dtype))
    for bad in (
        [1.5],
        [1.0],
        np.array(["a"], dtype=object),
        np.array([2, 1.0], dtype=object),
        np.array([True], dtype=object),
        [True],
    ):
        with pytest.raises(ValueError, match="labels must be integers"):
            dg._selection(bad, np.dtype(np.int32))


def test_selected_large_uint64_labels(small):
    """IDs above 2**63 in a uint64 mask are selected exactly: no comparison
    goes through float64 (adjacent IDs here differ by less than its
    precision)."""
    mask, px = small
    base = np.uint64(2**63 + 5)
    big = np.where(mask > 0, mask.astype(np.uint64) + base, np.uint64(0))
    chosen = np.unique(big[big > 0])[[1, 2]]  # adjacent IDs
    df = threads(
        da.from_array(big, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=2,
        labels=chosen,
    )
    np.testing.assert_array_equal(df.index, chosen)
    full = threads(
        da.from_array(big, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=2,
    )
    pd.testing.assert_frame_equal(df, full.loc[chosen], check_exact=True)


def test_non_integer_selected_labels(small):
    mask, px = small
    with pytest.raises(ValueError, match="labels must be integers"):
        threads(
            da.from_array(mask, chunks=100),
            da.from_array(px, chunks=100),
            labels=[1.5],
        )


def touching_borders():
    """Dense objects (nearest-seed regions) covering the whole image, so every
    object touches its neighbours and many touch the image border."""
    rng = np.random.default_rng(14)
    shape = (300, 360)
    seeds = np.zeros(shape, np.int32)
    pts = rng.choice(shape[0] * shape[1], 90, replace=False)
    seeds.flat[pts] = np.arange(1, 91)
    _, (rows, cols) = ndi.distance_transform_edt(seeds == 0, return_indices=True)
    return seeds[rows, cols], rng.random(shape)


def tiny_objects():
    """Single pixels and 2-pixel runs, some in the image corners: at
    ``subsample_size=0.25`` most fall between grid samples."""
    rng = np.random.default_rng(15)
    mask = np.zeros((240, 240), np.int32)
    # Distinct positions on a 3-pixel lattice, so no object overwrites another.
    cells = rng.choice(78 * 78, 60, replace=False)
    for i, k in enumerate(cells, 1):
        r, c = 1 + 3 * (k // 78), 1 + 3 * (k % 78)
        mask[r, c : c + 1 + i % 2] = i
    mask[0, 0], mask[0, 239], mask[239, 0], mask[239, 239] = 61, 62, 63, 64
    return mask, rng.random(mask.shape)


def zero_signal():
    """Objects whose pixels are 0 or below float64 eps: NaN, as cp_measure's
    ``zero_signal_policy="nan"``, while their neighbours are measured."""
    mask, px = scene((300, 400), seed=16)
    px = px.copy()
    px[mask == 1] = 0
    px[mask == 3] = 1e-20
    return mask, px


def quantised():
    """Pixels on 5 levels, so the reconstruction floods across wide plateaus of
    equal values (ties) instead of strictly ordered pixels."""
    mask, px = scene((400, 500), seed=22)
    return mask, np.round(px * 4) / 4


def non_convex_objects():
    """Labelled components of a thresholded smooth field: irregular, non-convex
    objects with holes and concavities, many spanning several blocks."""
    rng = np.random.default_rng(23)
    shape = (400, 500)
    blobs = ndi.binary_opening(ndi.gaussian_filter(rng.random(shape), 4) > 0.5)
    mask, _ = ndi.label(blobs)
    return mask.astype(np.int32), scene(shape, seed=23)[1]


EDGE_CASES = {
    # name: (scene, mask chunks, pixel chunks, grid chunk, parameters)
    "quantised": (quantised, 90, 90, 30, {}),
    "non-convex": (non_convex_objects, 90, 90, 30, {}),
    # subsample_size > 1 does not upsample: as in cp_measure, any value >= 1
    # measures the image at its own size.
    "subsample-above-1": (
        lambda: scene((200, 240), seed=24),
        64,
        64,
        70,
        {"subsample_size": 1.5, "element_size": 4},
    ),
    "touching-borders": (touching_borders, 64, 64, 30, {}),
    "touching-borders-no-subsample": (
        touching_borders,
        64,
        64,
        50,
        {"subsample_size": 1.0, "image_sample_size": 0.5, "element_size": 4},
    ),
    "tiny-objects": (tiny_objects, 64, 64, 25, {}),
    "tiny-objects-no-subsample": (tiny_objects, 64, 64, 40, {"subsample_size": 1.0}),
    "zero-signal": (zero_signal, 100, 100, 40, {}),
    # The mask is rechunked to the pixels' chunks, which don't align with it.
    "mismatched-chunks": (
        lambda: scene((500, 600), seed=17),
        (97, 211),
        (130, 77),
        45,
        {},
    ),
}


@pytest.mark.parametrize("case", EDGE_CASES.values(), ids=EDGE_CASES.keys())
def test_edge_cases_match_numpy(run, case):
    make, mask_chunks, px_chunks, chunk, params = case
    mask, px = make()
    params = {"granular_spectrum_length": 4, **params}
    ref = gran_np(mask, px, **params)
    df = run(
        da.from_array(mask, chunks=mask_chunks),
        da.from_array(px, chunks=px_chunks),
        chunk=chunk,
        **params,
    )
    assert list(df.index) == list(range(1, int(mask.max()) + 1))
    assert max_diff(ref, df) < TOL


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int32])
def test_integer_pixels_match_numpy(run, dtype):
    """Integer pixels are used as float64 values, not rescaled: they match
    cp_measure given the same values as float64."""
    mask, px = scene((300, 400), seed=25)
    ints = (px * min(np.iinfo(dtype).max, 65535)).astype(dtype)
    params = {"granular_spectrum_length": 4}
    df = run(
        da.from_array(mask, chunks=100),
        da.from_array(ints, chunks=100),
        chunk=40,
        **params,
    )
    assert max_diff(gran_np(mask, ints.astype(np.float64), **params), df) < TOL


def test_default_chunk_matches_numpy():
    """The default grid chunk (1536) on a grid of several blocks, as in
    production: without subsampling, a 2100 x 2200 image is a 2 x 2 grid of
    blocks (one group in later rounds), with short last blocks on both axes."""
    mask, px = scene((2100, 2200), seed=21)
    params = {
        "subsample_size": 1.0,
        "image_sample_size": 0.25,
        "element_size": 4,
        "granular_spectrum_length": 3,
    }
    df = threads(
        da.from_array(mask, chunks=512), da.from_array(px, chunks=512), **params
    )
    assert max_diff(gran_np(mask, px, **params), df) < TOL


def test_zero_signal_objects_are_nan(run):
    """Only the zero-signal objects are NaN, in every column."""
    mask, px = zero_signal()
    df = run(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        chunk=40,
        granular_spectrum_length=3,
    )
    nan = df.isna()
    assert nan.loc[[1, 3]].all().all()
    assert not nan.drop(index=[1, 3]).any().any()


def test_float32_pixels_match_float64_precision():
    """float32 pixels are computed in float64: they match cp_measure with
    ``precision="float64"`` (its default keeps float32 and differs by ~1e-6)."""
    mask, px = scene((300, 400), seed=18)
    px32 = px.astype(np.float32)
    params = {"granular_spectrum_length": 4}
    df = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px32, chunks=100),
        chunk=40,
        **params,
    )
    assert max_diff(gran_np(mask, px32, precision="float64", **params), df) < TOL


# ---------------------------------------------------------------------------
# Inputs and edge cases (threaded scheduler)
# ---------------------------------------------------------------------------


@pytest.fixture
def small():
    mask, px = scene((200, 240), seed=4)
    return mask, px


def threads(*args, **kwargs):
    with dask.config.set(scheduler="threads"):
        return computed(dg.dask_get_granularity(*args, **kwargs))


def test_boolean_mask_is_one_object(small):
    _, px = small
    mask = np.zeros(px.shape, bool)
    mask[50:120, 60:150] = True
    df = threads(da.from_array(mask, chunks=100), da.from_array(px, chunks=100))
    ref = gran_np(mask.astype(np.int32), px)
    assert list(df.index) == [1]
    assert max_diff(ref, df) < TOL


def test_empty_mask(small):
    _, px = small
    df = threads(
        da.zeros(px.shape, dtype=np.int32, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=4,
    )
    assert df.shape == (0, 4)
    assert df.index.name == "label"
    assert list(df.columns) == [f"Granularity_{g}" for g in range(1, 5)]


def test_default_channel_names(small):
    """As cp_measure's featurizer: zero-padded to the width of the largest index,
    so 10 channels are ch0..ch9 and 11 are ch00..ch10."""
    mask, px = small
    for n, first, last in [(10, "ch0", "ch9"), (11, "ch00", "ch10")]:
        df = threads(
            da.from_array(mask, chunks=120),
            da.from_array(np.stack([px] * n, axis=-1), chunks=(120, 120, 1)),
            granular_spectrum_length=1,
            channels_per_pass=n,
        )
        assert list(df.columns[[0, -1]]) == [
            f"Granularity_1_{first}",
            f"Granularity_1_{last}",
        ]


def test_shape_mismatch(small):
    mask, px = small
    with pytest.raises(ValueError, match="are required"):
        threads(da.from_array(mask[:100], chunks=50), da.from_array(px, chunks=100))


def test_channel_names_for_one_channel(small):
    mask, px = small
    df = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=2,
        channel_names=["DNA"],
    )
    assert list(df.columns) == ["Granularity_1_DNA", "Granularity_2_DNA"]
    with pytest.raises(ValueError, match="channel_names"):
        threads(
            da.from_array(mask, chunks=100),
            da.from_array(px, chunks=100),
            channel_names=["DNA", "ER"],
        )


def test_lazy_input_is_computed_once_per_chunk():
    """Blocks that read overlapping pieces of a lazy input share its chunks."""
    calls = []

    def costly(b):
        calls.append(1)
        return ndi.gaussian_filter(b, 2)

    base = da.random.default_rng(0).random((2000, 2000), chunks=500)
    px = da.map_overlap(
        costly, base, depth=8, boundary="nearest", meta=np.array((), float)
    )
    grid = dg.Grid(500, 0.25, divide=True)
    with dask.config.set(scheduler="threads"):
        dg.resample(px, grid, grid, chunk=300).sum().compute()
    assert len(calls) == px.npartitions


def test_partitions(small, monkeypatch):
    """Rows are split into partitions of at most ``_ROWS_PER_PARTITION`` labels,
    with divisions at label boundaries, so label lookups touch one partition."""
    mask, px = small
    monkeypatch.setattr(dg, "_ROWS_PER_PARTITION", 3)
    with dask.config.set(scheduler="threads"):
        df = dg.dask_get_granularity(
            da.from_array(mask, chunks=100),
            da.from_array(px, chunks=100),
            granular_spectrum_length=2,
        )
        n = int(mask.max())
        assert df.npartitions == -(-n // 3)
        assert df.divisions[0] == 1 and df.divisions[-1] == n
        full = df.compute()
        pd = pytest.importorskip("pandas")
        pd.testing.assert_frame_equal(df.loc[4:6].compute(), full.loc[4:6])


@pytest.mark.parametrize("dtype", [np.int32, np.uint64])
@pytest.mark.parametrize(
    "orig, new, span_rows, span_cols",
    [
        # Scale rounding puts the last row/column just outside the grid.
        ((160, 160), (64, 64), (0, 160), (0, 160)),
        # An inner block of a larger image (offsets on both grids).
        ((900, 700), (225, 175), (300, 500), (200, 450)),
        # No resampling: integer coordinates, zero weights on the neighbours.
        ((120, 90), (120, 90), (0, 120), (30, 90)),
    ],
    ids=["edge-rounding", "inner-block", "no-resampling"],
)
def test_operator_numba_matches_scipy(dtype, orig, new, span_rows, span_cols):
    """The box build gives the scipy build's matrix: the same stored entries
    (zero weights included) and weights up to summation order. A long diagonal
    object, whose box exceeds the cap, falls back to scipy."""
    H, W = orig
    grids = (
        dg.Grid(H, (new[0] - 1) / (H - 1), divide=False),
        dg.Grid(W, (new[1] - 1) / (W - 1), divide=False),
    )
    a, b = span_rows
    c, d = span_cols
    r_lo, r_hi = grids[0].span(a, b, new[0])
    c_lo, c_hi = grids[1].span(c, d, new[1])
    span = dg.Span(a, b, c, d, r_lo, r_hi, c_lo, c_hi)
    rng = np.random.default_rng(8)
    blk = np.zeros((b - a, d - c), dtype)
    for n in range(1, 30):  # rectangles and single pixels, some touching edges
        r0, c0 = rng.integers(0, blk.shape[0]), rng.integers(0, blk.shape[1])
        blk[r0 : r0 + rng.integers(1, 25), c0 : c0 + rng.integers(1, 25)] = n * 1000
    ids = np.unique(blk[blk > 0])
    rows, cols = grids[0].values(a, b), grids[1].values(c, d)
    want = dg._readback_operator_scipy(
        blk, ids, rows, cols, span, new[0] - 1, new[1] - 1
    )
    got = dg._readback_operator(blk, ids, grids, span, new)
    want.sort_indices()
    np.testing.assert_array_equal(got.indptr, want.indptr)
    np.testing.assert_array_equal(got.indices, want.indices)
    np.testing.assert_allclose(got.data, want.data, rtol=0, atol=1e-12)

    # A long diagonal object (label 7) among the rectangles: its box exceeds
    # the cap, so only it is built by scipy, and the merged matrix still matches.
    n = min(blk.shape)
    blk[np.arange(n), np.arange(n)] = 7
    ids = np.unique(blk[blk > 0])
    *_, large = dg._box_operator_nb(
        blk, ids, rows, cols, r_lo, c_lo, new[0] - 1, new[1] - 1, c_hi - c_lo
    )
    assert large[ids == 7].all()  # (overlapping rectangles' fragments may be too)
    want = dg._readback_operator_scipy(
        blk, ids, rows, cols, span, new[0] - 1, new[1] - 1
    )
    got = dg._readback_operator(blk, ids, grids, span, new)
    want.sort_indices()
    assert got.has_sorted_indices
    np.testing.assert_array_equal(got.indptr, want.indptr)
    np.testing.assert_array_equal(got.indices, want.indices)
    np.testing.assert_allclose(got.data, want.data, rtol=0, atol=1e-12)


def test_readback_skips_blocks_without_objects(monkeypatch):
    """Only mask blocks holding objects are read back at each step."""
    mask = np.zeros((300, 300), np.int32)
    mask[20:80, 30:90] = 1  # block (0, 0) of the 100-pixel blocks only
    px = np.random.default_rng(9).random(mask.shape)
    applied = []
    real = dg._apply_readback

    def counting(readback, *args):
        applied.append(readback[1].shape[0])  # (labels, operator)
        return real(readback, *args)

    monkeypatch.setattr(dg, "_apply_readback", counting)
    df = threads(
        da.from_array(mask, chunks=100),
        da.from_array(px, chunks=100),
        granular_spectrum_length=3,
    )
    assert applied == [1, 1, 1]  # one block, one object, three steps
    assert max_diff(gran_np(mask, px, granular_spectrum_length=3), df) < TOL


@pytest.mark.parametrize("channel_chunk", [1, 2, 3])
def test_label_pass_reads_each_pixel_chunk_once(channel_chunk):
    """A pixel chunk holding several channels is read once by the label pass
    (an empty mask stops after it), and the start means are per channel."""
    calls = []

    def costly(b):
        if b.size:  # not dask's metadata probe on an empty array
            calls.append(1)
        return b

    stack = np.random.default_rng(10).random((200, 200, 3))
    px = da.from_array(stack, chunks=(100, 100, channel_chunk))
    lazy = px.map_blocks(costly, dtype=px.dtype)
    df = threads(da.zeros((200, 200), dtype=np.int32, chunks=100), lazy)
    assert df.empty
    assert len(calls) == lazy.npartitions
    # With objects, every channel still matches the NumPy backend.
    mask, _ = scene((200, 200), seed=11)
    df = threads(
        da.from_array(mask, chunks=100),
        px,
        granular_spectrum_length=3,
        channels_per_pass=3,
    )
    for c in range(3):
        ref = gran_np(mask, stack[..., c], granular_spectrum_length=3)
        assert max_diff(ref, df, f"_ch{c}") < TOL


@pytest.mark.parametrize(
    "source, expected",
    [(dg._AVAILABLE, 2), ("2 workers", 1), ("total system memory", 1)],
)
def test_reserved_memory_counted_once(monkeypatch, source, expected):
    """The operators' bytes come off a budget from worker limits or total
    memory, but not off available memory, which already excludes them."""
    grid = (100, 100)
    per_channel = dg._GRID_COPIES_PER_CHANNEL * 8 * grid[0] * grid[1]
    monkeypatch.setattr(dg, "_memory_budget", lambda: (2 * per_channel, source))
    channels, *_ = dg.auto_channels_per_pass(grid, 3, reserved=per_channel // 2)
    assert channels == expected


def test_many_partitions_match_numpy(run, monkeypatch):
    """Partitions of 7 labels, with gaps in the labels and objects spanning
    blocks: each partition gathers its objects' sums from every block that holds
    them, on every scheduler, and the values match the NumPy backend."""
    monkeypatch.setattr(dg, "_ROWS_PER_PARTITION", 7)
    mask, px = scene((500, 600), seed=12)
    sparse = np.where(mask > 0, mask * 3 + 5, 0)
    df = run(
        da.from_array(sparse, chunks=128),
        da.from_array(px, chunks=128),
        chunk=50,
        granular_spectrum_length=4,
    )
    np.testing.assert_array_equal(df.index, np.unique(sparse[sparse > 0]))
    ref = gran_np(mask, px, granular_spectrum_length=4)
    assert max_diff(ref, df) < TOL


def test_partitions_receive_only_their_labels(monkeypatch):
    """With scattered labels, every block holds labels of several partitions;
    each partition's step is sent only its own labels' sums, so each (block,
    object) pair is sent once per step."""
    monkeypatch.setattr(dg, "_ROWS_PER_PARTITION", 7)
    mask, px = scene((400, 500), seed=13)
    perm = np.concatenate([[0], np.random.default_rng(0).permutation(mask.max()) + 1])
    scattered = perm[mask]
    received = []
    real = dg._partition_step

    def recording(labels_p, start, previous, group, *readbacks):
        for ids, _ in readbacks:
            assert np.isin(ids, labels_p).all()
            received.append(ids.size)
        return real(labels_p, start, previous, group, *readbacks)

    monkeypatch.setattr(dg, "_partition_step", recording)
    chunks = 100
    df = threads(
        da.from_array(scattered, chunks=chunks),
        da.from_array(px, chunks=chunks),
        granular_spectrum_length=2,
    )
    blocks = [
        scattered[i : i + chunks, j : j + chunks]
        for i in range(0, mask.shape[0], chunks)
        for j in range(0, mask.shape[1], chunks)
    ]
    pairs = sum(np.unique(b[b > 0]).size for b in blocks)
    assert sum(received) == 2 * pairs  # two steps
    dense, _, _ = relabel_sequential(scattered)
    assert max_diff(gran_np(dense, px, granular_spectrum_length=2), df) < TOL


def test_join_piece_matches_slicing():
    """A readback piece joined from the grid blocks it lies on equals the
    grid sliced whole, for pieces within one block and across several."""
    rng = np.random.default_rng(3)
    grid = rng.random((50, 61))
    chunks = ((16, 16, 18), (20, 20, 21))
    blocks = da.from_array(grid, chunks=chunks).to_delayed()
    for _ in range(50):
        r_lo, c_lo = int(rng.integers(0, 49)), int(rng.integers(0, 60))
        r_hi = int(rng.integers(r_lo + 1, 51))
        c_hi = int(rng.integers(c_lo + 1, 62))
        span = dg.Span(0, 1, 0, 1, r_lo, r_hi, c_lo, c_hi)
        (layout,) = dg._piece_layouts([span], chunks)
        parts = dask.compute(*dg._grid_blocks([blocks], layout))
        np.testing.assert_array_equal(
            dg._join_piece(layout, parts), grid[r_lo:r_hi, c_lo:c_hi]
        )


def test_partitions_follow_the_blocks():
    """Partitions hold objects in the order they first appear in the blocks,
    so with scattered labels a block still holds labels of few partitions
    (not of every one), and each object is in exactly one partition."""
    rng = np.random.default_rng(1)
    labels = np.arange(1, 1001)
    scattered = rng.permutation(labels)
    block_ids = [np.sort(scattered[a : a + 50]) for a in range(0, 1000, 50)]
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dg, "_ROWS_PER_PARTITION", 100)
        with dask.config.set(scheduler="threads"):
            parts = dg._plan_partitions(labels, block_ids)
    assert max(len(ps) for ps in parts.of_block) == 1
    np.testing.assert_array_equal(np.sort(np.concatenate(parts.local)), labels)
    assert parts.reorder
    assert parts.divisions == tuple(range(1, 1001, 100)) + (1000,)
    for k, ids in enumerate(block_ids):
        (p,) = parts.of_block[k]
        assert np.isin(ids, parts.local[p]).all()
        assert k in parts.blocks[p]


@pytest.mark.parametrize("source", [dg._AVAILABLE, "2 workers"])
def test_upcoming_memory_counted_for_every_source(monkeypatch, source):
    """Memory not yet allocated (the result table) comes off every budget,
    including available memory, which cannot exclude it yet."""
    grid = (100, 100)
    per_channel = dg._GRID_COPIES_PER_CHANNEL * 8 * grid[0] * grid[1]
    monkeypatch.setattr(dg, "_memory_budget", lambda: (3 * per_channel, source))
    assert dg.auto_channels_per_pass(grid, 3)[0] == 3
    channels, *_ = dg.auto_channels_per_pass(grid, 3, upcoming=2 * per_channel)
    assert channels == 1


def test_mask_is_read_once(small):
    """The readback operators are built in the label pass, so a lazily computed
    mask is computed once per chunk for the whole spectrum, not once per step."""
    mask, px = small
    calls = []

    def costly(b):
        if b.size:  # not dask's metadata probe on an empty array
            calls.append(1)
        return b

    lazy = da.from_array(mask, chunks=100).map_blocks(costly, dtype=mask.dtype)
    df = threads(lazy, da.from_array(px, chunks=100), granular_spectrum_length=4)
    assert len(calls) == lazy.npartitions
    assert max_diff(gran_np(mask, px, granular_spectrum_length=4), df) < TOL


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"chunk": 0}, "chunk must be"),
        ({"channels_per_pass": 0}, "channels_per_pass must be"),
        ({"channels_per_pass": -1}, "channels_per_pass must be"),
        ({"subsample_size": 0}, "subsample_size must be"),
        ({"image_sample_size": -0.5}, "image_sample_size must be"),
        ({"element_size": -1}, "element_size must be"),
        ({"granular_spectrum_length": 0}, "granular_spectrum_length must be"),
    ],
    ids=[
        "chunk-0",
        "channels-per-pass-0",
        "channels-per-pass-negative",
        "subsample-size-0",
        "image-sample-size-negative",
        "element-size-negative",
        "spectrum-length-0",
    ],
)
def test_invalid_sizes(small, kwargs, match):
    mask, px = small
    with pytest.raises(ValueError, match=match):
        threads(
            da.from_array(mask, chunks=100), da.from_array(px, chunks=100), **kwargs
        )


@pytest.mark.parametrize("names", [["a"], ["a", "a"]], ids=["count", "duplicate"])
def test_bad_channel_names(small, names):
    mask, px = small
    with pytest.raises(ValueError, match="channel_names"):
        threads(
            da.from_array(mask, chunks=100),
            da.from_array(np.stack([px, px], axis=-1), chunks=(100, 100, 1)),
            channel_names=names,
        )


# ---------------------------------------------------------------------------
# Memory budget
# ---------------------------------------------------------------------------


def test_memory_budget_uses_workers(cluster_client):
    """On a client, the budget is a fraction of the workers' summed limits."""
    budget, source = dg._memory_budget()
    assert source == "2 workers"
    assert budget == int(2 * 2e9 * _MEMORY_FRACTION)


def test_memory_budget_without_psutil(monkeypatch):
    """Without psutil, sysconf names missing on the platform (macOS has no
    SC_AVPHYS_PAGES) fall back to total memory, then to a fixed default."""
    monkeypatch.setitem(sys.modules, "psutil", None)  # import psutil fails
    real = os.sysconf

    def no_available(name):
        if name == "SC_AVPHYS_PAGES":
            raise ValueError("unrecognized configuration name")
        return real(name)

    monkeypatch.setattr(os, "sysconf", no_available)
    with dask.config.set(scheduler="threads"):
        budget, source = dg._memory_budget()
        assert source == "total system memory" and budget > 0

        def nothing(name):
            raise ValueError("unrecognized configuration name")

        monkeypatch.setattr(os, "sysconf", nothing)
        assert dg._memory_budget() == (
            int(4e9 * _MEMORY_FRACTION),
            "4 GB default (memory size unknown)",
        )


def test_memory_budget_ignores_client_when_threads_forced(cluster_client):
    """A client exists, but dask computes on threads: plan for this machine."""
    with dask.config.set(scheduler="threads"):
        assert dg._memory_budget()[1] == "available system memory"
