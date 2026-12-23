import itertools

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.stats import chi2

from scallops.datasets._registry import cache_dir
from scallops.reads import correct_mismatches, make_decoy_barcodes
from scallops.spots import (
    _chunk_neighbors,
    _find_peaks,
    _find_peaks_deep,
    _merge_spots,
    _merge_spots_chunk,
    _peaks_to_dataframe,
    _spot_detect_chunk,
    _suppress_across_sigma,
    _suppress_points,
    chastity,
    find_peaks,
    peak_thresholds_from_reads,
    select_threshold_from_decoys,
    std,
    thresholds_from_decoys,
    transform_log,
)

DATA_DIR = cache_dir()


@pytest.mark.cli_spot
def test_chastity():
    x = np.expand_dims(
        np.array([[1, 4, 3, 2], [1, 2, 10, 10], [0, 0, 0, 0]]), axis=[2, 3]
    )
    p, p_min = chastity(x)
    np.testing.assert_allclose(p.squeeze(), np.array([4 / 7, 0.5, 0]))
    np.testing.assert_array_equal(p_min.squeeze(), np.array([0]))


def _blob_image(
    spots: list[tuple[int, int, float]],
    amplitudes: list[float] | None = None,
    size: int = 64,
) -> xr.DataArray:
    """(t, c, y, x) image of Gaussian spots (y, x, sigma) whose brightest channel
    changes by cycle."""
    yy, xx = np.mgrid[:size, :size]
    image = np.zeros((4, 4, size, size), dtype=np.float32)
    if amplitudes is None:
        amplitudes = [1.0] * len(spots)
    for k, ((y, x, s), a) in enumerate(zip(spots, amplitudes)):
        blob = a * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * s**2))
        for t in range(4):
            image[t, (t + k) % 4] += 100 * blob
    return xr.DataArray(image, dims=("t", "c", "y", "x"))


@pytest.mark.cli_spot
@pytest.mark.parametrize("use_dask", [False, True])
def test_find_peaks_multiple_sigmas(use_dask):
    # a small and a large spot: each found once, at the sigma matching its size
    image = _blob_image([(20, 20, 1.0), (40, 44, 3.0)])
    if use_dask:
        image = image.chunk({"y": 32, "x": 32})
    std_arr = xr.concat(
        [std(transform_log(image, sigma=s)) for s in (1.0, 3.0)], dim="sigma"
    )
    peaks = find_peaks(std_arr, n=5)
    if use_dask:
        peaks = peaks.compute()
    assert list(peaks.columns) == ["y", "x", "sigma", "peak"]
    assert not peaks.duplicated(["y", "x"]).any()
    top = peaks.nlargest(2, "peak").sort_values("y")
    assert top[["y", "x"]].values.tolist() == [[20, 20], [40, 44]]
    assert top["sigma"].tolist() == [1.0, 3.0]


@pytest.mark.cli_spot
@pytest.mark.parametrize("use_dask", [False, True])
def test_find_peaks_multiple_sigmas_keeps_close_spots(use_dask):
    # a dim small spot next to a bright large one: the large spot's response hides the
    # small spot in the maximum over sigma, but each is found at its own sigma
    image = _blob_image([(30, 30, 3.0), (30, 35, 1.0)], amplitudes=[1.0, 0.5])
    if use_dask:
        image = image.chunk({"y": 32, "x": 32})
    std_arr = xr.concat(
        [std(transform_log(image, sigma=s)) for s in (1.0, 3.0)], dim="sigma"
    )
    peaks_max = find_peaks(std_arr.max("sigma"), n=5)
    peaks = find_peaks(std_arr, n=5)
    if use_dask:
        peaks_max = peaks_max.compute()
        peaks = peaks.compute()

    def at(df, y, x):
        return df[(df["y"] == y) & (df["x"] == x)]

    assert len(at(peaks_max, 30, 35)) == 0
    assert at(peaks, 30, 30)["sigma"].tolist() == [3.0]
    assert at(peaks, 30, 35)["sigma"].tolist() == [1.0]
    assert not peaks.duplicated(["y", "x"]).any()


@pytest.mark.cli_spot
@pytest.mark.parametrize("chunk", [None, 11, 12])
def test_suppress_across_sigma_chain(chunk):
    # B (sigma 1) is merged into C (sigma 0), so it must not remove A (sigma 0), which
    # is 2 pixels from C. Likewise D (sigma 2) is merged into E (sigma 1) and must not
    # remove F (sigma 0).
    peaks = np.zeros((3, 24, 24), dtype=np.float32)
    peaks[0, 10, 10] = 5  # A
    peaks[1, 10, 11] = 6  # B
    peaks[0, 10, 12] = 7  # C
    peaks[2, 15, 10] = 3  # D
    peaks[1, 15, 11] = 4  # E
    peaks[0, 15, 9] = 2  # F: next to D, 2 pixels from E
    peaks[1, 20, 20] = 1  # alone
    peaks[2, 20, 20] = 1  # tie at the same pixel: the smaller sigma index is kept
    data = peaks if chunk is None else da.from_array(peaks, chunks=(1, chunk, chunk))
    result = np.asarray(_suppress_across_sigma(data, axis=0, merge_distance=1))
    assert np.argwhere(result > 0).tolist() == [
        [0, 10, 10],
        [0, 10, 12],
        [0, 15, 9],
        [1, 15, 11],
        [1, 20, 20],
    ]


def _greedy_nms(points, prob, image_index, merge_distance):
    # reference: visit points from highest to lowest rank, suppressing the neighbors
    # of each point kept
    from scipy.spatial import KDTree

    order = np.lexsort((points[:, 1], points[:, 0], image_index, -prob))
    tree = KDTree(points)
    suppressed = np.zeros(len(points), dtype=bool)
    kept = np.zeros(len(points), dtype=bool)
    for i in order:
        if not suppressed[i]:
            kept[i] = True
            suppressed[tree.query_ball_point(points[i], merge_distance)] = True
    return kept


@pytest.mark.cli_spot
def test_suppress_points():
    # the strongest point suppresses its neighbors, regardless of input order
    points = np.array([[0, 0], [0, 3], [0, 6], [50, 50]])
    prob = np.array([0.1, 0.9, 0.5, 0.2])
    kept = _suppress_points(points, prob, np.zeros(4), 4)
    assert kept.tolist() == [False, True, False, True]
    # a point suppressed by a point that is itself suppressed is kept
    points = np.array([[0, 0], [0, 2], [0, 4]])
    kept = _suppress_points(points, np.array([0.9, 0.8, 0.7]), np.zeros(3), 2.5)
    assert kept.tolist() == [True, False, True]
    # ties are broken by image index
    kept = _suppress_points(
        np.array([[0, 0], [0, 1]]), np.ones(2), np.array([1, 0]), 2.5
    )
    assert kept.tolist() == [False, True]
    assert _suppress_points(np.zeros((0, 2)), np.zeros(0), np.zeros(0), 2).size == 0


@pytest.mark.cli_spot
def test_suppress_points_matches_greedy():
    rng = np.random.default_rng(0)
    points = rng.uniform(0, 100, size=(2000, 2))
    prob = rng.random(2000).round(2)  # with ties
    image_index = rng.integers(0, 8, 2000)
    kept = _suppress_points(points, prob, image_index, 2 * np.sqrt(2))
    np.testing.assert_array_equal(
        kept, _greedy_nms(points, prob, image_index, 2 * np.sqrt(2))
    )


@pytest.mark.cli_spot
def test_suppress_points_max_rounds():
    # a chain of rising points 1 pixel apart: decisions travel one point per round
    points = np.stack([np.zeros(20), np.arange(20)], axis=1)
    prob = np.arange(20) / 20
    unlimited = _suppress_points(points, prob, np.zeros(20), 1)
    assert unlimited.tolist() == [i % 2 == 1 for i in range(20)]
    # round 1 keeps 19, round 2 suppresses 18; the rest are undecided, so kept
    limited = _suppress_points(points, prob, np.zeros(20), 1, max_rounds=2)
    assert limited.tolist() == [True] * 18 + [False, True]


@pytest.mark.cli_spot
@pytest.mark.parametrize("chunk", [7, 13, 32, 50])
def test_merge_spots_chunk_independent(chunk):
    # dense raw detections, including long chains: merging chunk by chunk with the
    # neighbors' detections gives the whole-image merge
    rng = np.random.default_rng(1)
    n = 3000
    raw = pd.DataFrame(
        {
            "peak": rng.random(n).round(2),
            "y": rng.integers(0, 100, n),
            "x": rng.integers(0, 100, n),
            "image": rng.integers(0, 8, n),
        }
    ).drop_duplicates(["y", "x", "image"])
    merge_distance, max_rounds = 2 * np.sqrt(2), 4
    expected = _merge_spots(raw, merge_distance, max_rounds)
    cores = [
        ((y0, min(y0 + chunk, 100)), (x0, min(x0 + chunk, 100)))
        for y0 in range(0, 100, chunk)
        for x0 in range(0, 100, chunk)
    ]
    own = [raw[_in_core(raw, core)] for core in cores]
    result = pd.concat(
        [
            _merge_spots_chunk(
                own[k],
                [own[m] for m in range(len(cores)) if m != k],
                core,
                merge_distance,
                max_rounds,
            )
            for k, core in enumerate(cores)
        ]
    )
    assert _spot_positions(result) == _spot_positions(expected)


@pytest.mark.cli_spot
@pytest.mark.parametrize(
    "chunks, radius",
    [
        (((32, 32), (32, 32)), 45.0),
        (((10, 10, 10, 7), (5, 20, 3, 3, 30)), 4.5),
        (((7,) * 9 + (3,), (13,) * 4), 15.0),
        (((100,), (100,)), 10.0),
        (((8, 8, 8), (8, 8, 8)), 8.0),  # touching at exactly the radius: excluded
    ],
)
def test_chunk_neighbors(chunks, radius):
    # same as checking every pair of blocks
    def bounds(sizes):
        stops = np.cumsum(sizes)
        return list(zip((stops - np.asarray(sizes)).tolist(), stops.tolist()))

    cores = [(y, x) for y in bounds(chunks[0]) for x in bounds(chunks[1])]

    def near(a, b):
        return all(
            b0 < a1 + radius and a0 - radius < b1 for (a0, a1), (b0, b1) in zip(a, b)
        )

    expected = [
        [m for m in range(len(cores)) if m != k and near(core, cores[m])]
        for k, core in enumerate(cores)
    ]
    assert _chunk_neighbors(chunks, radius) == expected


def _in_core(df, core):
    (y0, y1), (x0, x1) = core
    return (df["y"] >= y0) & (df["y"] < y1) & (df["x"] >= x0) & (df["x"] < x1)


@pytest.mark.cli_spot
def test_suppress_across_sigma_chunk_independent():
    # a long chain of rising peaks that alternate sigma, 1 pixel apart
    peaks = np.zeros((3, 30, 80), dtype=np.float32)
    for k in range(70):
        peaks[k % 3, 15, 5 + k] = k + 1
    expected = _suppress_across_sigma(peaks, axis=0, merge_distance=1)
    assert (expected > 0).sum() < 70  # some peaks are merged
    for chunk in (7, 11, 17, 19, 23, 80):
        result = _suppress_across_sigma(
            da.from_array(peaks, chunks=(1, 30, chunk)), axis=0, merge_distance=1
        )
        np.testing.assert_array_equal(np.asarray(result), expected)


@pytest.mark.cli_spot
def test_suppress_across_sigma_small_image():
    # the overlap needed by the merge is larger than the image
    peaks = np.zeros((3, 5, 30), dtype=np.float32)
    peaks[0, 2, 10] = 1
    peaks[1, 2, 11] = 2
    result = _suppress_across_sigma(
        da.from_array(peaks, chunks=(1, 5, 28)), axis=0, merge_distance=1
    )
    assert np.argwhere(np.asarray(result) > 0).tolist() == [[1, 2, 11]]


@pytest.mark.cli_spot
@pytest.mark.parametrize("use_dask", [False, True])
@pytest.mark.parametrize(
    "dims, coords",
    [
        (("y", "x"), {"sigma": 1.0}),
        (("sigma", "y", "x"), {"sigma": [1.0, 2.0]}),
        (("z", "y", "x"), {}),
        (("y", "x"), {"y": np.arange(64) + 1000, "x": np.arange(80) + 50}),
    ],
)
def test_peaks_to_dataframe(dims, coords, use_dask):
    # same rows, columns, dtypes, and index as xarray's conversion of the dense array
    shape = (2,) * (len(dims) - 2) + (64, 80)
    std_arr = xr.DataArray(
        np.random.default_rng(0).random(shape), dims=dims, coords=coords
    )
    if use_dask:
        std_arr = std_arr.chunk({"y": 30, "x": 30})
    peaks = _find_peaks(std_arr, n=5)
    ds = xr.Dataset({"peak": xr.DataArray(peaks, dims=dims, coords=std_arr.coords)})
    result = _peaks_to_dataframe(peaks, std_arr)
    if use_dask:
        expected = ds.to_dask_dataframe().query("peak>0").compute()
        result = result.compute().sort_index()
    else:
        expected = ds.to_dataframe().query("peak>0").reset_index()
    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.cli_spot
def test_spot_detect_chunk_merge_distance():
    # detections in different cycle/channel images within 2 * sqrt(2) pixels (the
    # offsets of a 5 x 5 square) merge, keeping the most probable; (3, 0) is kept
    detections = {
        (0, 0): (np.array([[10, 10], [20, 20]]), np.array([0.9, 0.8])),
        (0, 1): (np.array([[12, 12], [20, 23]]), np.array([0.95, 0.7])),
    }
    image = np.zeros((1, 2, 40, 40))

    def predict(model, img, **kwargs):
        return detections[(0, int(img[0, 0]))]

    image[0, 1] = 1  # lets the stub tell the channels apart
    df = _spot_detect_chunk(
        image,
        offset=(100, 200),
        merge_distance=2 * np.sqrt(2),
        load_model_func=lambda: None,
        predict_func=predict,
    )
    assert df.sort_values("y")[["y", "x", "peak"]].values.tolist() == [
        [112, 212, 0.95],
        [120, 220, 0.8],
        [120, 223, 0.7],
    ]


class _FakeSpotiflow:
    """Stands in for a spotiflow model: detects local maxima above 0.5 (5 x 5 window).

    With a nonzero `crop_dependent`, probabilities change by ``-crop_dependent`` per
    pixel of distance from the center of the image given to `predict`, so two chunks
    can rank the same pair of spots differently, as spotiflow's per-chunk predictions
    can.
    """

    crop_dependent = 0.0
    subpixel_offset = 0.0  # nonzero: float positions, as with spotiflow's subpix

    @classmethod
    def from_pretrained(cls, name):
        return cls()

    def predict(self, img, **kwargs):
        from types import SimpleNamespace

        from scipy import ndimage as ndi

        points = np.argwhere((img == ndi.maximum_filter(img, 5)) & (img > 0.5))
        prob = img[tuple(points.T)].astype(float)
        if self.crop_dependent:
            center = (np.array(img.shape) - 1) / 2
            prob = prob - self.crop_dependent * np.hypot(*(points - center).T)
        if self.subpixel_offset:
            points = points + self.subpixel_offset
        return points, SimpleNamespace(prob=prob)


@pytest.fixture
def fake_spotiflow(monkeypatch):
    import sys
    from types import ModuleType

    module = ModuleType("spotiflow")
    model_module = ModuleType("spotiflow.model")
    model_module.Spotiflow = _FakeSpotiflow
    module.model = model_module
    monkeypatch.setitem(sys.modules, "spotiflow", module)
    monkeypatch.setitem(sys.modules, "spotiflow.model", model_module)
    monkeypatch.setattr(_FakeSpotiflow, "crop_dependent", 0.0)
    monkeypatch.setattr(_FakeSpotiflow, "subpixel_offset", 0.0)
    return _FakeSpotiflow


def _spot_positions(df) -> list[list[int]]:
    if hasattr(df, "compute"):
        df = df.compute()
    return sorted(df[["y", "x"]].astype(int).values.tolist())


@pytest.mark.cli_spot
def test_find_peaks_deep_chunks_match_whole_image(fake_spotiflow):
    # spots on and next to chunk edges, detected in several cycle/channel images with
    # 1 pixel offsets: chunked detection gives the spots of the whole image, once each
    rng = np.random.default_rng(0)
    image = np.zeros((2, 2, 96, 96), dtype=np.float32)
    centers = rng.integers(6, 90, size=(40, 2)).tolist() + [
        [31, 40],
        [32, 64],
        [63, 63],
    ]
    for k, (y, x) in enumerate(centers):
        for t in range(2):
            dy, dx = (t + k) % 2, (t * k) % 2  # small offsets between cycles
            image[t, (t + k) % 2, y + dy, x + dx] = 0.6 + 0.3 * rng.random()
    whole = _find_peaks_deep(xr.DataArray(image, dims=("t", "c", "y", "x")))
    chunked = _find_peaks_deep(
        xr.DataArray(
            da.from_array(image, chunks=(2, 2, 32, 32)), dims=("t", "c", "y", "x")
        )
    )
    assert _spot_positions(chunked) == _spot_positions(whole)


@pytest.mark.cli_spot
def test_find_peaks_deep_merges_across_chunk_edges(fake_spotiflow, monkeypatch):
    # p (left of the edge at x=32) and q (right of it) are equally bright, in different
    # channels; each chunk ranks the spot nearer its own center higher, so without a
    # final merge both would be kept
    monkeypatch.setattr(fake_spotiflow, "crop_dependent", 1e-3)
    image = np.zeros((1, 2, 64, 64), dtype=np.float32)
    image[0, 0, 20, 31] = 0.8  # p
    image[0, 1, 20, 33] = 0.8  # q
    chunked = _find_peaks_deep(
        xr.DataArray(
            da.from_array(image, chunks=(1, 2, 64, 32)), dims=("t", "c", "y", "x")
        )
    ).compute()
    assert len(chunked) == 1


@pytest.mark.cli_spot
def test_find_peaks_deep_keeps_spot_when_chunks_disagree(fake_spotiflow, monkeypatch):
    # p (left of the edge at x=32) and q (right of it) are equally bright, in different
    # channels; each chunk ranks the spot in the other chunk higher. Merging each
    # chunk on its own, then keeping its own spots, would lose both
    monkeypatch.setattr(fake_spotiflow, "crop_dependent", -1e-3)
    image = np.zeros((1, 2, 64, 64), dtype=np.float32)
    image[0, 0, 20, 31] = 0.8  # p
    image[0, 1, 20, 33] = 0.8  # q
    chunked = _find_peaks_deep(
        xr.DataArray(
            da.from_array(image, chunks=(1, 2, 64, 32)), dims=("t", "c", "y", "x")
        )
    )
    assert len(_spot_positions(chunked)) == 1


@pytest.mark.cli_spot
def test_find_peaks_deep_restores_spot_of_merged_spot(fake_spotiflow, monkeypatch):
    # a' (x=29) and a (x=31) are left of the edge at x=32, b (x=33) right of it, in
    # different images. Each chunk ranks the spot nearer its center higher: the left
    # chunk ranks a over b, the right chunk b over a. Merging each chunk on its own
    # would drop a' for a, then a for b, losing a' though it is 4 pixels from b
    monkeypatch.setattr(fake_spotiflow, "crop_dependent", 1e-3)
    image = np.zeros((2, 2, 64, 64), dtype=np.float32)
    image[0, 0, 20, 29] = 0.7  # a'
    image[0, 1, 20, 31] = 0.8  # a
    image[1, 0, 20, 33] = 0.8  # b
    chunked = _find_peaks_deep(
        xr.DataArray(
            da.from_array(image, chunks=(2, 2, 64, 32)), dims=("t", "c", "y", "x")
        )
    )
    assert _spot_positions(chunked) == [[20, 29], [20, 33]]


@pytest.mark.cli_spot
@pytest.mark.parametrize("subpixel_offset", [0.0, 0.3])
def test_find_peaks_deep_dtypes(fake_spotiflow, monkeypatch, subpixel_offset):
    # partitions match the dask meta and the whole-image result: y and x are int64
    # pixel positions (rounded), usable to index images
    monkeypatch.setattr(fake_spotiflow, "subpixel_offset", subpixel_offset)
    image = np.zeros((1, 1, 64, 64), dtype=np.float32)
    image[0, 0, 20, 10] = 0.8
    image[0, 0, 40, 50] = 0.9
    dims = ("t", "c", "y", "x")
    whole = _find_peaks_deep(xr.DataArray(image, dims=dims))
    chunked = _find_peaks_deep(
        xr.DataArray(da.from_array(image, chunks=(1, 1, 64, 32)), dims=dims)
    )
    expected = {"peak": np.float64, "y": np.int64, "x": np.int64}
    assert whole.dtypes.to_dict() == expected
    assert chunked.dtypes.to_dict() == expected
    computed = chunked.compute()
    assert computed.dtypes.to_dict() == expected
    assert _spot_positions(computed) == [[20, 10], [40, 50]]


@pytest.mark.cli_spot
def test_find_peaks_deep_overlap_gives_context(fake_spotiflow):
    # a wide spot centered 4 pixels right of the chunk edge at x=32: without the
    # neighboring pixels, the left chunk would see only its tail and report a spot at
    # its edge, too far from the center to be merged
    yy, xx = np.mgrid[:64, :64]
    image = np.exp(-((yy - 20) ** 2 + (xx - 36) ** 2) / (2 * 5.0**2))[None, None]
    chunked = _find_peaks_deep(
        xr.DataArray(
            da.from_array(image.astype(np.float32), chunks=(1, 1, 64, 32)),
            dims=("t", "c", "y", "x"),
        )
    )
    assert _spot_positions(chunked) == [[20, 36]]


@pytest.mark.cli_spot
@pytest.mark.parametrize("chunked", [False, True])
def test_find_peaks_deep_rounds_inside_image(fake_spotiflow, monkeypatch, chunked):
    # with an offset of 0.6, a spot at the last row rounds to a row past the image
    # (dropped), and one at the last column of the left chunk rounds into the right
    # chunk, which reports it once
    monkeypatch.setattr(fake_spotiflow, "subpixel_offset", 0.6)
    image = np.zeros((1, 1, 64, 64), dtype=np.float32)
    image[0, 0, 63, 10] = 0.8  # rounds to y=64
    image[0, 0, 20, 31] = 0.8  # rounds to x=32
    data = da.from_array(image, chunks=(1, 1, 64, 32)) if chunked else image
    result = _find_peaks_deep(xr.DataArray(data, dims=("t", "c", "y", "x")))
    assert _spot_positions(result) == [[21, 32]]


@pytest.mark.basecalls
def test_thresholds_from_decoys_single_barcode():
    """With a one-barcode library, the decoy estimate counts library matches as the
    pipeline does, corrections included."""
    rng = np.random.default_rng(0)
    library = np.array(["ACGTACGTAC"])
    reads = _random_barcodes(rng, 2000, 10)
    chars = np.array([list(library[0])] * 200)
    chars[np.arange(200), rng.integers(0, 10, 200)] = rng.choice(list("ACGT"), 200)
    reads = np.concatenate([reads, ["".join(c) for c in chars]])
    df = pd.DataFrame({"barcode": reads, "peak": rng.random(len(reads))})
    expected = correct_mismatches(
        df, pd.DataFrame({"barcode": library}), n_mismatches=1
    )["barcode_match"].sum()
    # one barcode has no permutations to make decoys from, so give some
    decoys = ["TTGGCCAATT", "GATCGATCGA", "CCAATTGGCA"]
    thresholds = thresholds_from_decoys(df, library, decoys=decoys, n_mismatches=1)
    assert expected > 200 * 0.7  # most reads with an error are corrected
    assert thresholds["library_matches"].iloc[0] == expected


@pytest.mark.basecalls
def test_peak_thresholds_from_reads():
    df = pd.read_csv(f"{DATA_DIR}/process_fig4/10X_A1_Tile-102.reads.csv")
    df["Q_mean"] = df["Q_min"].apply(lambda p: -10 * np.log10(p + 1e-6))
    df_cutoff = peak_thresholds_from_reads(df)
    cutoff = df_cutoff.iloc[0]["threshold"]
    assert abs(cutoff - 50) < 1


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "Q_mean,warns", [(0.0, True), (100.0, True), (np.arange(100.0) + 11, False)]
)
def test_peak_thresholds_from_reads_good_share_warning(caplog, Q_mean, warns):
    df = pd.DataFrame({"peak": np.arange(100.0), "Q_mean": Q_mean})
    with caplog.at_level("WARNING", logger="scallops"):
        peak_thresholds_from_reads(df)
    assert ("cannot separate good from bad reads" in caplog.text) == warns


def _random_barcodes(rng, n, length):
    return np.array(["".join(b) for b in rng.choice(list("ACGT"), size=(n, length))])


def _reads_with_noise(rng, library, n_real, n_noise, error_rate=0.0):
    """Real reads of library barcodes (bright) plus noise spots with random
    sequences whose peaks overlap the real reads' low end."""
    length = len(library[0])
    real = rng.choice(library, n_real)
    if error_rate > 0:
        chars = np.array([list(b) for b in real])
        errors = rng.random(chars.shape) < error_rate
        chars[errors] = rng.choice(list("ACGT"), errors.sum())
        real = np.array(["".join(c) for c in chars])
    df = pd.DataFrame(
        {
            "barcode": np.concatenate([real, _random_barcodes(rng, n_noise, length)]),
            "peak": np.concatenate(
                [rng.uniform(40, 1000, n_real), rng.exponential(20, n_noise)]
            ),
            "noise": np.repeat([False, True], [n_real, n_noise]),
        }
    )
    return df


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_thresholds_from_decoys(n_mismatches):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000, error_rate=0.01)
    thresholds = thresholds_from_decoys(df, library, n_mismatches=n_mismatches)
    assert thresholds["threshold"].is_monotonic_increasing
    best = select_threshold_from_decoys(
        thresholds, max_false_match_rate=0.01, criterion="overall"
    )
    assert best is not None
    assert best["false_match_rate_upper"] <= 0.01
    assert (
        thresholds["false_match_rate_upper"] >= thresholds["false_match_rate"]
    ).all()
    # the estimate agrees with the true share of library matches from noise spots
    match = df["barcode"].isin(library)
    if n_mismatches > 0:
        match = correct_mismatches(
            df, pd.DataFrame({"barcode": library}), n_mismatches=n_mismatches
        )["barcode_match"]
    for _, row in thresholds.iloc[::40].iterrows():
        kept = (df["peak"] > row["threshold"]) & match
        true_rate = df.loc[kept, "noise"].mean()
        assert row["library_matches"] == kept.sum()
        assert abs(row["false_match_rate"] - true_rate) < max(0.5 * true_rate, 0.002)
    # the lowest threshold reaching the target is selected
    ok = thresholds["false_match_rate_upper"] <= 0.01
    assert best["threshold"] == thresholds.loc[ok, "threshold"].min()


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_thresholds_from_decoys_dask(n_mismatches):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = _reads_with_noise(rng, library, 5_000, 20_000, error_rate=0.01)
    expected = thresholds_from_decoys(df, library, n_mismatches=n_mismatches)
    actual = thresholds_from_decoys(
        dd.from_pandas(df, npartitions=4), library, n_mismatches=n_mismatches
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
def test_thresholds_from_decoys_more_decoys_without_correction():
    """Without mismatch correction, the default makes 10 times as many decoys as
    library barcodes, giving about 10 times as many decoy matches, the same estimate,
    and a tighter upper bound than as many decoys as library barcodes."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    default = thresholds_from_decoys(df, library).iloc[0]
    few = thresholds_from_decoys(df, library, decoys=make_decoy_barcodes(library)).iloc[
        0
    ]
    assert default["decoy_matches"] > 7 * few["decoy_matches"]
    assert default["false_match_rate"] == pytest.approx(
        few["false_match_rate"], rel=0.3
    )
    gap = default["false_match_rate_upper"] / default["false_match_rate"]
    assert gap < few["false_match_rate_upper"] / few["false_match_rate"]


@pytest.mark.basecalls
def test_default_decoys_capped_by_room():
    """Without mismatch correction, no more decoys than half the room surely left by
    the library; with it, as many as library barcodes."""
    from scallops.spots import _default_decoys

    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 200, 6))  # 4096 sequences
    free = 4**6 - len(library) * (1 + 6 * 3)
    assert len(_default_decoys(library, 0, 0)) <= max(len(library), free // 2)
    assert len(_default_decoys(library, 1, 0)) == len(library)
    big = np.unique(_random_barcodes(rng, 1000, 12))
    assert len(_default_decoys(big, 0, 0)) == 10 * len(big)


@pytest.mark.basecalls
def test_thresholds_from_decoys_dispersion_poisson():
    """Uniformly random junk follows the chance model: dispersion about 1, so the
    upper bound is the Poisson one."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    thresholds = thresholds_from_decoys(df, library)
    assert (thresholds["decoy_dispersion"] >= 1).all()
    assert (thresholds["decoy_dispersion"].iloc[:150] < 1.2).all()


@pytest.mark.basecalls
@pytest.mark.parametrize("seed", range(4))
def test_thresholds_from_decoys_dispersion_clumped(seed):
    """Low-complexity junk clumps its false matches on a few sequences: the
    dispersion is above 1, and the widened upper bound covers the true false match
    rate, which the estimate alone may not."""
    rng = np.random.default_rng(seed)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 9000, 4000)
    first = thresholds_from_decoys(df, library).iloc[0]
    assert first["decoy_dispersion"] > 2
    poisson_upper = (
        chi2.ppf(0.95, 2 * (first["decoy_matches"] + 1))
        / 2
        * first["false_match_rate"]
        / first["decoy_matches"]
    )
    assert first["false_match_rate_upper"] > poisson_upper
    truth = df.loc[df["barcode"].isin(library), "noise"].mean()
    assert first["false_match_rate_upper"] >= truth


def test_decoy_dispersion():
    """Dispersion over random groups of decoys: 1 under the chance model and with
    too few matches, above 1 when matches clump on a decoy, and stable when expected
    counts are tiny and uneven (one match to an unlikely decoy must not inflate it)."""
    from scallops.spots import _decoy_dispersion

    rng = np.random.default_rng(0)
    n_decoys = 2000
    weight = rng.uniform(0.5, 2, n_decoys)
    thresholds = np.array([-np.inf, 0.5, 2.0])
    # chance model: decoys drawn in proportion to their weight
    decoy = rng.choice(n_decoys, 3000, p=weight / weight.sum())
    peak = rng.random(3000)
    chance = _decoy_dispersion(peak, decoy, weight, thresholds)
    assert chance[0] == pytest.approx(1, abs=0.15)
    assert chance[-1] == 1  # no matches above 2.0
    # clumped: one decoy collects 300 extra matches
    clumped = _decoy_dispersion(
        np.r_[peak, rng.random(300)], np.r_[decoy, np.full(300, 7)], weight, thresholds
    )
    assert clumped[0] > 5
    # sparse, uneven: 27 matches over many decoys with weights spanning 1e-4..1, one
    # unlikely decoy matched twice (the per-decoy statistic gave tens of thousands)
    w = np.r_[np.full(10, 1e-4), rng.uniform(0.1, 1, 100_000)]
    d = np.r_[[0, 0], rng.integers(10, len(w), 25)]
    sparse = _decoy_dispersion(rng.random(27), d, w, np.array([-np.inf]))
    assert sparse[0] < 5
    # fewer than two groups' worth of matches: 1
    assert (
        _decoy_dispersion(
            np.array([0.5] * 9), np.arange(9), weight, np.array([-np.inf])
        )[0]
        == 1
    )


@pytest.mark.basecalls
def test_thresholds_from_decoys_first_row_keeps_all_reads():
    """The first row (threshold -inf) counts every read, including reads tied at the
    lowest peak, and is selected when all reads reach the target."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = pd.DataFrame({"barcode": rng.choice(library, 500), "peak": 1.0})
    thresholds = thresholds_from_decoys(df, library)
    first = thresholds.iloc[0]
    assert np.isneginf(first["threshold"]) and np.isnan(first["quantile"])
    assert first["library_matches"] == 500
    assert thresholds.iloc[1]["library_matches"] == 0  # peak > min(peak)
    assert select_threshold_from_decoys(thresholds).name == 0


def _reads_with_junk_pile(rng, library, n_real, n_junk):
    """Bright real reads (some with errors) plus a pile of dim junk spots, mostly
    low-complexity, whose few library matches are by chance."""
    length = len(library[0])
    real = rng.choice(library, n_real)
    chars = np.array([list(b) for b in real])
    errors = rng.random(chars.shape) < 0.02
    chars[errors] = rng.choice(list("ACGT"), errors.sum())
    junk = []
    for u in rng.random(n_junk):
        if u < 0.75:  # one or two bases
            bases = rng.choice(list("ACGT"), 2, replace=False)
            junk.append("".join(rng.choice(bases, length, p=[0.8, 0.2])))
        else:
            junk.append("".join(rng.choice(list("ACGT"), length)))
    return pd.DataFrame(
        {
            "barcode": np.concatenate([["".join(c) for c in chars], junk]),
            "peak": np.concatenate(
                [
                    rng.lognormal(np.log(300), 0.7, n_real),
                    rng.lognormal(np.log(15), 0.6, n_junk),
                ]
            ),
            "noise": np.repeat([False, True], [n_real, n_junk]),
        }
    )


@pytest.mark.basecalls
def test_thresholds_from_decoys_local_cuts_junk_pile():
    """The overall rate tolerates a small pile of dim junk; the local rate cuts it,
    keeping nearly all real matches, and the discarded matches are mostly false."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 9000, 4000)
    match = df["barcode"].isin(library).to_numpy()
    real = match & ~df["noise"].to_numpy()

    local = thresholds_from_decoys(df, library)
    # the junk is low-complexity, so its false matches clump on a few sequences and
    # the estimate is noisy (about 1% here, truly 0.7%; upper bound about 2.3%, as the
    # false library matches clump as well): use a 3% target
    overall = select_threshold_from_decoys(
        local, criterion="overall", max_false_match_rate=0.03
    )
    assert np.isneginf(overall["threshold"])

    best = select_threshold_from_decoys(local)
    assert best["local_false_match_rate"] <= 0.05
    kept = df["peak"].to_numpy() > best["threshold"]
    assert (kept & real).sum() / real.sum() > 0.99
    true_rate = df.loc[kept & match, "noise"].mean()
    assert true_rate < 0.25 * df.loc[match, "noise"].mean()
    assert best["false_match_rate_below"] > 0.25
    # the local rate falls with the threshold (up to small changes in the scaling,
    # which follows the base composition of the reads above the threshold)
    rate = local["local_false_match_rate"].dropna().to_numpy()
    assert (np.diff(rate) <= 1e-2 * rate[:-1]).all()


@pytest.mark.basecalls
def test_thresholds_from_decoys_rate_below():
    """false_match_rate_below is the estimate for the library matches the threshold
    discards: all matches minus the kept ones."""
    rng = np.random.default_rng(1)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 3000, 2000)
    thresholds = thresholds_from_decoys(df, library)
    first = thresholds.iloc[0]
    assert np.isnan(first["false_match_rate_below"])  # nothing discarded
    # false library matches per decoy match, with no filter; the scaling below a
    # threshold follows the base composition of the reads there, so it differs
    # slightly
    ratio = (
        first["false_match_rate"] * first["library_matches"] / first["decoy_matches"]
    )
    for _, row in thresholds.iloc[10::50].iterrows():
        n_library = first["library_matches"] - row["library_matches"]
        n_decoy = first["decoy_matches"] - row["decoy_matches"]
        assert n_library > 0
        assert row["false_match_rate_below"] == pytest.approx(
            ratio * n_decoy / n_library, rel=0.05
        )
    # high for the junk pile, low once it includes many real reads
    assert thresholds["false_match_rate_below"].iloc[10] > 0.5
    assert thresholds["false_match_rate_below"].iloc[-1] < 0.1


@pytest.mark.basecalls
def test_thresholds_from_decoys_exact_matches_only():
    """With one-mismatch correction, a partition whose reads all match the library
    exactly has nothing to correct."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    exact = pd.DataFrame({"barcode": library[:200], "peak": np.arange(200.0)})
    thresholds = thresholds_from_decoys(exact, library, n_mismatches=1)
    assert thresholds["library_matches"].iloc[0] == 200
    # one dask partition with only exact matches, one with noise
    noise = _reads_with_noise(rng, library, 0, 2000)[["barcode", "peak"]]
    df = pd.concat([exact, noise], ignore_index=True)
    expected = thresholds_from_decoys(df, library, n_mismatches=1)
    actual = thresholds_from_decoys(
        dd.from_pandas(df, npartitions=1).repartition(divisions=[0, 200, len(df) - 1]),
        library,
        n_mismatches=1,
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
@pytest.mark.parametrize("n_reads", [500, 2000, 10_000])
@pytest.mark.parametrize("length", [8, 10])
def test_thresholds_from_decoys_local_noise_only(n_reads, length):
    """Every library match is false: above the last decoy match the local rate is 0,
    but too few matches support it, so no threshold is selected."""
    rng = np.random.default_rng(n_reads + length)
    library = np.unique(_random_barcodes(rng, 3000, length))
    df = _reads_with_noise(rng, library, 0, n_reads)
    thresholds = thresholds_from_decoys(df, library)
    assert select_threshold_from_decoys(thresholds) is None


@pytest.mark.basecalls
def test_thresholds_from_decoys_selected_meets_target():
    """The selected row meets the target by both the local rate and the upper bound
    on the rate of all kept matches."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 9000, 4000)
    thresholds = thresholds_from_decoys(df, library)
    best = select_threshold_from_decoys(thresholds)
    assert best["local_false_match_rate"] <= 0.05
    assert best["false_match_rate_upper"] <= 0.05
    below = thresholds[thresholds["threshold"] < best["threshold"]]
    assert not (
        (below["local_false_match_rate"] <= 0.05)
        & (below["false_match_rate_upper"] <= 0.05)
    ).any()


@pytest.mark.basecalls
def test_thresholds_from_decoys_nonfinite_peak():
    """Reads without a finite peak are left out."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = _reads_with_noise(rng, library, 2000, 5000)
    expected = thresholds_from_decoys(df, library)
    extra = pd.DataFrame(
        {"barcode": library[:3], "peak": [np.nan, np.inf, -np.inf], "noise": False}
    )
    actual = thresholds_from_decoys(pd.concat([df, extra]), library)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
@pytest.mark.parametrize("use_dask", [False, True])
def test_thresholds_from_decoys_column(use_dask):
    """Thresholding another column gives the same result as that column named peak,
    whatever the peak column holds."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = _reads_with_noise(rng, library, 2000, 5000)
    expected = thresholds_from_decoys(df, library, n_mismatches=1)
    other = df.rename(columns={"peak": "Q_min"}).assign(peak=rng.random(len(df)))
    if use_dask:
        other = dd.from_pandas(other, npartitions=3)
    actual = thresholds_from_decoys(other, library, n_mismatches=1, column="Q_min")
    pd.testing.assert_frame_equal(actual, expected)
    with pytest.raises(ValueError, match="must not be 'barcode'"):
        thresholds_from_decoys(df, library, column="barcode")


def _reads_with_two_junks(rng, library):
    """Real reads (bright, confident) plus two kinds of junk with random sequences:
    dim spots called confidently, and bright spots called ambiguously, so neither
    score alone removes both."""
    length = len(library[0])
    n_real, n_dim, n_ambiguous = 6000, 3000, 3000
    real = rng.choice(library, n_real)
    junk = _random_barcodes(rng, n_dim + n_ambiguous, length)
    return pd.DataFrame(
        {
            "barcode": np.concatenate([real, junk]),
            "peak": np.concatenate(
                [
                    rng.uniform(50, 1000, n_real),
                    rng.uniform(1, 40, n_dim),
                    rng.uniform(50, 1000, n_ambiguous),
                ]
            ),
            "Q_min": np.concatenate(
                [
                    rng.uniform(20, 40, n_real),
                    rng.uniform(20, 40, n_dim),
                    rng.uniform(0, 15, n_ambiguous),
                ]
            ),
            "noise": np.repeat([False, True], [n_real, n_dim + n_ambiguous]),
        }
    )


@pytest.mark.basecalls
def test_thresholds_from_decoys_grid_blocks():
    """Each block of the grid is the thresholds of the reads above its cut alone; the
    first block keeps all reads."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    df = _reads_with_two_junks(rng, library)
    grid = thresholds_from_decoys(
        df, library, column="Q_min", filter_column="peak", filter_quantiles=[0.3, 0.6]
    )
    assert len(grid) == 3 * 200
    blocks = [b for _, b in grid.groupby("filter_threshold", sort=True)]
    assert np.isneginf(blocks[0]["filter_threshold"].iloc[0])
    assert np.isnan(blocks[0]["filter_quantile"].iloc[0])
    cut = blocks[2]["filter_threshold"].iloc[0]
    assert cut == df["peak"].quantile(0.6)
    for block, kept in ((blocks[0], df), (blocks[2], df[df["peak"] > cut])):
        expected = thresholds_from_decoys(kept, library, column="Q_min")
        actual = block.drop(columns=["filter_threshold", "filter_quantile"])
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected)


@pytest.mark.basecalls
def test_thresholds_from_decoys_grid_dask():
    """A dask data frame gives the same grid."""
    rng = np.random.default_rng(1)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    df = _reads_with_two_junks(rng, library)
    kw = dict(column="Q_min", filter_column="peak", filter_quantiles=[0.5])
    expected = thresholds_from_decoys(df, library, **kw)
    actual = thresholds_from_decoys(dd.from_pandas(df, npartitions=3), library, **kw)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
def test_select_threshold_from_decoys_grid():
    """With junk that each score misses alone, the grid keeps nearly all real matches
    at the target, which neither score alone can."""
    rng = np.random.default_rng(2)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    df = _reads_with_two_junks(rng, library)
    match = df["barcode"].isin(library).to_numpy()
    real = match & ~df["noise"].to_numpy()
    grid = thresholds_from_decoys(df, library, column="Q_min", filter_column="peak")
    selected = select_threshold_from_decoys(
        grid, max_false_match_rate=0.01, criterion="overall"
    )
    assert selected["filter_threshold"] > 1 and selected["threshold"] > 0
    kept = (df["peak"] > selected["filter_threshold"]) & (
        df["Q_min"] > selected["threshold"]
    )
    kept = kept.to_numpy()
    assert (kept & real).sum() / real.sum() > 0.9
    assert df.loc[kept & match, "noise"].mean() < 0.01
    for column in ("peak", "Q_min"):  # each score alone keeps far fewer real matches
        alone = select_threshold_from_decoys(
            thresholds_from_decoys(df, library, column=column),
            max_false_match_rate=0.01,
            criterion="overall",
        )
        n_alone = 0 if alone is None else alone["library_matches"]
        assert n_alone < 0.5 * (kept & real).sum()


def test_thresholds_from_decoys_grid_errors():
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 100, 8))
    df = _reads_with_two_junks(rng, library)
    with pytest.raises(ValueError, match="must differ"):
        thresholds_from_decoys(df, library, filter_column="peak")
    with pytest.raises(ValueError, match="must not be 'barcode'"):
        thresholds_from_decoys(df, library, filter_column="barcode")
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        thresholds_from_decoys(
            df, library, column="Q_min", filter_column="peak", filter_quantiles=[2]
        )


@pytest.mark.basecalls
def test_thresholds_from_decoys_ties_not_decoy_matches():
    """A read the library leaves uncorrected because it ties between two library
    barcodes is not corrected to a decoy instead."""
    library = np.array(["AAAAAAAA", "AAAAAACC"])  # 2 apart
    read = "AAAAAAAC"  # 1 from both: a tie
    decoy = "AAAAATAC"  # 1 from the read, 2 from both library barcodes
    # few reads, so the decoy they would match is not dropped as an outlier
    df = pd.DataFrame({"barcode": [read] * 3 + list(library), "peak": 1.0})
    thresholds = thresholds_from_decoys(
        df, library, decoys=[decoy, "TTTTTTTT"], n_mismatches=1
    )
    assert thresholds["library_matches"].iloc[0] == 2
    assert thresholds["decoy_matches"].iloc[0] == 0


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_thresholds_from_decoys_unbiased_dense_library(n_mismatches):
    """On noise, where every library match is false, the estimated number of false
    matches equals the number of library matches, also with mismatch correction in a
    dense library, where decoys collect fewer corrected reads than library barcodes."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    n = 100_000 if n_mismatches else 400_000
    df = pd.DataFrame({"barcode": _random_barcodes(rng, n, 9), "peak": rng.random(n)})
    first = thresholds_from_decoys(df, library, n_mismatches=n_mismatches).iloc[0]
    assert first["false_match_rate"] == pytest.approx(1, abs=0.07)


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
@pytest.mark.parametrize("read_skew", [0.25, 0.55])
def test_thresholds_from_decoys_unbiased_skewed_composition(n_mismatches, read_skew):
    """The estimate stays unbiased when the library and the junk reads favor some
    bases: library and decoy barcodes are weighted by how likely junk reads with the
    junk's base composition are to match them."""
    rng = np.random.default_rng(1)

    def skewed(n, top):
        p = [top] + [(1 - top) / 3] * 3
        return np.array(["".join(r) for r in rng.choice(list("ACGT"), (n, 9), p=p)])

    library = np.unique(skewed(5000, 0.55))
    n = 200_000
    df = pd.DataFrame({"barcode": skewed(n, read_skew), "peak": rng.random(n)})
    first = thresholds_from_decoys(df, library, n_mismatches=n_mismatches).iloc[0]
    assert first["false_match_rate"] == pytest.approx(1, abs=0.07)


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
@pytest.mark.parametrize("dim_skew", [0.5, 0.1])
def test_thresholds_from_decoys_unbiased_composition_varies_with_peak(
    n_mismatches, dim_skew
):
    """The overall and local estimates stay unbiased when the junk's base composition
    changes with peak (dim spots called mostly as one base, or rarely): pooled over
    peaks, the junk's bases are not independent across positions, so the
    composition is estimated in bins of peak, and the local rate is fitted as
    non-increasing in peak rather than from separate fits of library and decoy match
    rates, which the composition can push the wrong way."""
    rng = np.random.default_rng(2)
    letters = np.array(list("ACGT"))
    p = [0.55] + [0.15] * 3
    library = np.unique(["".join(r) for r in rng.choice(letters, (5000, 9), p=p)])
    n = 300_000
    peak = rng.random(n)
    top = (dim_skew + (0.25 - dim_skew) * peak)[:, None]  # share of A, by peak
    u = rng.random((n, 9))
    codes = np.where(
        u < top, 0, 1 + np.minimum(((u - top) / ((1 - top) / 3)).astype(int), 2)
    )
    df = pd.DataFrame({"barcode": ["".join(r) for r in letters[codes]], "peak": peak})
    thresholds = thresholds_from_decoys(df, library, n_mismatches=n_mismatches)
    # every library match is false
    assert thresholds["false_match_rate"].iloc[0] == pytest.approx(1, abs=0.07)
    middle = thresholds.iloc[20:160]  # thresholds keeping enough reads
    assert middle["false_match_rate"].to_numpy() == pytest.approx(1, abs=0.1)
    assert middle["local_false_match_rate"].to_numpy() == pytest.approx(1, abs=0.15)
    assert select_threshold_from_decoys(thresholds) is None


@pytest.mark.basecalls
def test_select_threshold_from_decoys_invalid_arguments():
    library = ["ACGTACGT", "TTGGCCAA"]
    df = pd.DataFrame({"barcode": library, "peak": [1.0, 2.0]})
    thresholds = thresholds_from_decoys(df, library)
    with pytest.raises(ValueError, match="criterion"):
        select_threshold_from_decoys(thresholds, criterion="Local")
    with pytest.raises(ValueError, match="max_false_match_rate"):
        select_threshold_from_decoys(thresholds, max_false_match_rate=0)


@pytest.mark.basecalls
@pytest.mark.parametrize("length", [6, 10, 30])
def test_one_mismatch_matcher_equals_brute_force(length):
    """The one-mismatch index corrects exactly as the nearest-neighbor search."""
    from scallops.spots import _fit_matcher, _match_indices

    rng = np.random.default_rng(length)
    library = _random_barcodes(rng, 400, length)
    # crowd the library: barcodes one mismatch from others, so ties are common
    chars = np.array([list(b) for b in library[:200]])
    chars[np.arange(200), rng.integers(0, length, 200)] = rng.choice(list("ACGT"), 200)
    library = np.unique(np.concatenate([library, ["".join(c) for c in chars]]))
    reads = rng.choice(library, 5000)
    chars = np.array([list(b) for b in reads])
    n_errors = rng.integers(0, 4, len(reads))
    for i in range(3):
        rows = np.flatnonzero(n_errors > i)
        chars[rows, rng.integers(0, length, len(rows))] = rng.choice(
            list("ACGTN"), len(rows)
        )
    reads = np.concatenate(
        [["".join(c) for c in chars], _random_barcodes(rng, 1000, length)]
    )
    called = np.unique(reads).astype(object)
    # positions may include barcodes that are not matched (as for decoy sets)
    subset = library[::2]
    for barcodes, positions in [(library, library), (subset, library)]:
        positions = pd.Index(positions)
        fast, fast_near = _match_indices(
            called, _fit_matcher(barcodes, 1, 1), positions, 1, 1
        )
        brute, brute_near = _match_indices(
            called, _fit_matcher(barcodes, 1, 1, fast=False), positions, 1, 1
        )
        np.testing.assert_array_equal(fast, brute)
        np.testing.assert_array_equal(fast_near, brute_near)
        assert (fast >= 0).sum() > len(np.intersect1d(called, barcodes))  # corrected
        assert not (fast_near & (fast >= 0)).any()
        if len(barcodes) == len(library):  # the crowded library has ties
            assert fast_near.any()


@pytest.mark.basecalls
def test_thresholds_from_decoys_overmatched_decoy(caplog):
    """A decoy matched by many more reads than chance allows is named in a warning,
    and its matches are still counted."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    decoys = make_decoy_barcodes(library)
    expected = thresholds_from_decoys(df, library, decoys=decoys)
    extra = pd.DataFrame(
        {"barcode": decoys[0], "peak": rng.uniform(40, 1000, 300), "noise": False}
    )
    with caplog.at_level("WARNING", logger="scallops"):
        actual = thresholds_from_decoys(pd.concat([df, extra]), library, decoys=decoys)
    assert decoys[0] in caplog.text
    assert actual["decoy_matches"].iloc[0] == expected["decoy_matches"].iloc[0] + 300
    assert actual["false_match_rate"].iloc[0] > expected["false_match_rate"].iloc[0]


@pytest.mark.basecalls
def test_thresholds_from_decoys_overmatched_decoy_with_errors(caplog):
    """Reads one error from a decoy match it only after mismatch correction; the
    decoy is still named in the warning and its matches counted."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    decoys = make_decoy_barcodes(library)
    expected = thresholds_from_decoys(df, library, decoys=decoys, n_mismatches=1)
    decoy = decoys[0]
    chars = np.array([list(decoy)] * 300)
    position = rng.integers(0, len(decoy), len(chars))
    chars[np.arange(len(chars)), position] = [
        rng.choice([b for b in "ACGT" if b != decoy[p]]) for p in position
    ]
    extra = pd.DataFrame(
        {
            "barcode": ["".join(c) for c in chars],
            "peak": rng.uniform(40, 1000, len(chars)),
            "noise": False,
        }
    )
    assert not extra["barcode"].eq(decoy).any()
    with caplog.at_level("WARNING", logger="scallops"):
        actual = thresholds_from_decoys(
            pd.concat([df, extra]), library, decoys=decoys, n_mismatches=1
        )
    assert decoy in caplog.text
    added = actual["decoy_matches"].iloc[0] - expected["decoy_matches"].iloc[0]
    # most are corrected to the decoy; the rest are ties with other decoys
    assert added > 200


def _barcodes_min_distance(rng, n, length, min_distance):
    """Random barcodes at least `min_distance` mismatches apart, chosen greedily."""
    chosen = np.empty((0, length), dtype="<U1")
    while len(chosen) < n:
        candidate = rng.choice(list("ACGT"), length)
        if len(chosen) == 0 or (chosen != candidate).sum(axis=1).min() >= min_distance:
            chosen = np.vstack([chosen, candidate])
    return np.array(["".join(c) for c in chosen])


@pytest.mark.basecalls
def test_library_min_distance():
    from scallops.spots import _library_min_distance

    rng = np.random.default_rng(0)
    spaced = _barcodes_min_distance(rng, 200, 8, 3)
    assert _library_min_distance(spaced) == 3
    assert _library_min_distance(spaced, cap=2) == 2
    assert _library_min_distance(np.array(["AAAA", "AACC"])) == 2
    assert _library_min_distance(np.array(["AAAA", "AAAC"])) == 1
    assert _library_min_distance(np.array(["AAAA"])) == 3


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_default_decoys_as_far_as_library(n_mismatches):
    """Decoys are as far from the library as library barcodes are from each other,
    so they cannot collect reads with two errors that library barcodes cannot."""
    from scallops.spots import _default_decoys

    rng = np.random.default_rng(0)
    library = _barcodes_min_distance(rng, 300, 10, 3)
    decoys = _default_decoys(library, n_mismatches, 0)
    assert len(decoys) >= len(library)
    lib = np.array([list(b) for b in library])
    for decoy in decoys[:500]:
        assert (lib != np.array(list(decoy))).sum(axis=1).min() >= 3
    # random barcodes have pairs 2 apart (or closer): decoys need only be 2 away
    close = np.unique(_random_barcodes(rng, 3000, 10))
    close_codes = np.array([list(b) for b in close])
    d = _default_decoys(close, n_mismatches, 0)[:200]
    assert min((close_codes != np.array(list(x))).sum(axis=1).min() for x in d) == 2


@pytest.mark.basecalls
@pytest.mark.parametrize("min_distance", [1, 2])
def test_spaced_decoys(min_distance):
    """Spaced decoys have as many library barcodes near them as library barcodes
    have, are no closer to the library or each other than library barcodes are to
    each other, are no simpler than the library, and are deterministic."""
    from scallops.spots import (
        _barcode_alphabet,
        _complexity,
        _encode_alphabet,
        _neighbor_counts,
        _neighbor_counts_codes,
        _spaced_decoys,
    )

    rng = np.random.default_rng(0)
    if min_distance == 1:
        library = np.unique(_random_barcodes(rng, 3000, 9))
    else:
        library = _barcodes_min_distance(rng, 1500, 9, 2)
    decoys = _spaced_decoys(library, 0)
    assert len(decoys) == len(library)
    assert len(set(decoys)) == len(decoys) and not set(decoys) & set(library)
    assert (decoys == _spaced_decoys(library, 0)).all()
    alphabet = _barcode_alphabet(library)
    lib = _encode_alphabet(library, alphabet)
    dec = _encode_alphabet(decoys, alphabet)
    lib_counts = _neighbor_counts(lib, lib, 3).astype(float)
    lib_counts[:, 0] -= 1
    assert lib_counts[:, :min_distance].sum() == 0 or min_distance == 1
    dec_counts = _neighbor_counts(dec, lib, 3)
    assert dec_counts[:, :min_distance].sum() == 0
    for d in (min_distance, min_distance + 1):
        assert dec_counts[:, d].mean() == pytest.approx(
            lib_counts[:, d].mean(), rel=0.1
        )
    if min_distance > 1:
        within = _neighbor_counts(dec, dec, min_distance - 1)
        assert (within[:, 0] == 1).all() and within[:, 1:].sum() == 0
    run_l, top_l = _complexity(lib)
    run_d, top_d = _complexity(dec)
    assert run_d.max() <= run_l.max() and top_d.max() <= top_l.max()
    # packed and per-position counts agree
    assert (
        _neighbor_counts(dec[:100], lib, 3) == _neighbor_counts_codes(dec[:100], lib, 3)
    ).all()


@pytest.mark.basecalls
def test_spaced_decoys_min_distance_4():
    """A library 4 or more apart gets decoys at least as far from it and from each
    other (_library_min_distance stops at 3)."""
    from scallops.spots import (
        _barcode_alphabet,
        _encode_alphabet,
        _library_min_distance,
        _neighbor_counts,
        _spaced_decoys,
    )

    rng = np.random.default_rng(0)
    library = _barcodes_min_distance(rng, 300, 10, 4)
    assert _library_min_distance(library) == 3  # capped
    decoys = _spaced_decoys(library, 0)
    assert len(decoys) > 0 and not set(decoys) & set(library)
    alphabet = _barcode_alphabet(library)
    lib = _encode_alphabet(library, alphabet)
    dec = _encode_alphabet(decoys, alphabet)
    assert _neighbor_counts(dec, lib, 3).sum() == 0
    within = _neighbor_counts(dec, dec, 3)
    assert (within[:, 0] == 1).all() and within[:, 1:].sum() == 0


@pytest.mark.basecalls
def test_spaced_decoys_single_barcode():
    """One library barcode has no spacing to match: no decoys (callers fall back)."""
    from scallops.spots import _spaced_decoys

    assert len(_spaced_decoys(np.array(["ACGTACGT"]), 0)) == 0


@pytest.mark.basecalls
def test_make_decoy_barcodes_complexity():
    """Decoys are no simpler than the whitelist: no longer runs, nor more of one
    base, than any whitelist barcode has (unless match_complexity=False)."""
    from scallops.reads import _complexity, _encode_alphabet, make_decoy_barcodes

    rng = np.random.default_rng(3)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    run, top = _complexity(_encode_alphabet(library, list("ACGT")))
    library = library[(run <= 3) & (top <= 5)]
    for kwargs in ({}, dict(match_density=False), dict(min_mismatches=3)):
        decoys = make_decoy_barcodes(library, seed=0, **kwargs)
        assert len(decoys) > 0
        run_d, top_d = _complexity(_encode_alphabet(decoys, list("ACGT")))
        assert run_d.max() <= 3 and top_d.max() <= 5
    loose = make_decoy_barcodes(library, seed=0, match_complexity=False)
    run_d, top_d = _complexity(_encode_alphabet(loose, list("ACGT")))
    assert run_d.max() > 3 or top_d.max() > 5


@pytest.mark.basecalls
def test_spaced_decoys_full_space():
    """A library that fills its sequence space leaves no room for decoys."""
    from itertools import product

    from scallops.spots import _spaced_decoys

    library = np.array(["".join(p) for p in product("ACGT", repeat=3)])
    assert len(_spaced_decoys(library, 0)) == 0


@pytest.mark.basecalls
def test_spaced_decoys_no_simpler_than_library():
    """A library without long runs gets no decoys with longer runs, even though
    substitutions into library barcodes can make them."""
    from scallops.spots import _complexity, _encode_alphabet, _spaced_decoys

    rng = np.random.default_rng(1)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    run, _ = _complexity(_encode_alphabet(library, list("ACGT")))
    library = library[run <= 2]
    decoys = _spaced_decoys(library, 0)
    run_d, _ = _complexity(_encode_alphabet(decoys, list("ACGT")))
    assert run_d.max() <= 2


@pytest.mark.basecalls
def test_default_decoys_beyond_n_mismatches():
    """Decoys are more than n_mismatches from the library, even when library barcodes
    are closer to each other; reads matching closer decoys would count as library."""
    from scallops.spots import _default_decoys

    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 300, 10))
    lib = np.array([list(b) for b in library])
    decoys = _default_decoys(library, 2, 0)
    assert len(decoys) > 0
    for decoy in decoys[:200]:
        assert (lib != np.array(list(decoy))).sum(axis=1).min() >= 3


@pytest.mark.basecalls
def test_thresholds_from_decoys_no_decoys(caplog):
    library = ["".join(p) for p in itertools.product("ACGT", repeat=2)]
    df = pd.DataFrame({"barcode": library, "peak": np.arange(16.0)})
    with caplog.at_level("WARNING", logger="scallops"):
        thresholds = thresholds_from_decoys(df, library)
    assert "No decoy barcodes" in caplog.text
    assert np.isnan(thresholds["threshold"]).all()
    assert select_threshold_from_decoys(thresholds) is None


@pytest.mark.basecalls
def test_thresholds_from_decoys_target_not_reached(caplog):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 8))
    df = _reads_with_noise(rng, library, 0, 50_000)  # noise only
    with caplog.at_level("WARNING", logger="scallops"):
        thresholds = thresholds_from_decoys(df, library)
        selected = select_threshold_from_decoys(thresholds, max_false_match_rate=0.01)
    assert "Reads are not filtered by peak" in caplog.text
    assert selected is None


@pytest.mark.basecalls
def test_thresholds_from_decoys_few_reads_at_top(caplog):
    """A few real reads at the top, above noise that never reaches the target: the
    estimated rate there is 0, but too few reads show it, so nothing is selected."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 8))
    noise = _reads_with_noise(rng, library, 0, 1_500)  # top 1% of reads are real
    real = pd.DataFrame(
        {"barcode": rng.choice(library, 20), "peak": np.linspace(1000, 1100, 20)}
    )
    df = pd.concat([noise, real])
    thresholds = thresholds_from_decoys(df, library)
    assert (thresholds["false_match_rate"] == 0).any()  # the old rule picked these
    for criterion in ["overall", "local"]:
        caplog.clear()
        with caplog.at_level("WARNING", logger="scallops"):
            selected = select_threshold_from_decoys(
                thresholds, max_false_match_rate=0.01, criterion=criterion
            )
        assert selected is None
        assert "Reads are not filtered by peak" in caplog.text


@pytest.mark.basecalls
def test_thresholds_from_decoys_no_library_matches(caplog):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 100, 10))
    df = pd.DataFrame({"barcode": ["A" * 10] * 50, "peak": np.arange(50.0)})
    with caplog.at_level("WARNING", logger="scallops"):
        thresholds = thresholds_from_decoys(df, library)
        selected = select_threshold_from_decoys(thresholds)
    assert "No reads match a library barcode" in caplog.text
    assert selected is None


@pytest.mark.basecalls
def test_peak_thresholds_from_reads_empty():
    df = pd.DataFrame({"peak": np.zeros(0), "Q_mean": np.zeros(0)})
    df_cutoff = peak_thresholds_from_reads(df)
    assert len(df_cutoff) > 0
    assert np.isnan(df_cutoff["threshold"]).all()
    assert (df_cutoff[["tp", "fp", "tn", "fn"]] == 0).all().all()
