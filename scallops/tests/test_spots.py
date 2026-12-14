import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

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
    std,
    transform_log,
)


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
