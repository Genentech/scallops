import logging
import sys
from subprocess import check_call

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.ndimage as ndi
import xarray as xr
from cp_measure.core.measurecolocalization import (
    get_correlation_pearson,
)
from cp_measure.core.measuregranularity import get_granularity
from cp_measure.multimask.measureobjectneighbors import (
    D_ADJACENT,
    D_EXPAND,
    D_WITHIN,
    measureobjectneighbors,
)

import scallops.features.dask_neighbors as dn
from scallops.__main__ import main as scallops_main
from scallops.experiment.elements import Experiment
from scallops.features.cp_measure_wrapper import cp_size_shape
from scallops.features.dask_neighbors import (
    _halos_from_boxes,
    _nearest_labels,
    _other_label_distance,
    dask_neighbors,
)
from scallops.features.find_objects import find_objects
from scallops.features.generate import label_features
from scallops.segmentation.util import relabel_sequential

_NEIGHBOR_METHODS = [(D_EXPAND, 5), (D_WITHIN, 3), (D_WITHIN, 7), (D_ADJACENT, 5)]


def _cp_neighbors(label_image: np.ndarray, method: str, distance: int) -> pd.DataFrame:
    """cp-measure's neighbors on the whole image, with object numbers as labels."""
    unique_labels = np.unique(label_image)
    unique_labels = unique_labels[unique_labels > 0]
    sequential = relabel_sequential(label_image)
    result = measureobjectneighbors(sequential, sequential, method, distance)
    for key in result:
        if "ObjectNumber" in key:
            result[key] = unique_labels[result[key] - 1].astype(result[key].dtype)
    return pd.DataFrame(result, index=pd.Index(unique_labels, name="label"))


def _feature_names(expected: pd.DataFrame, method: str, distance: int) -> pd.DataFrame:
    """cp-measure's columns renamed as the ``neighbors`` feature names them."""
    name = {
        D_EXPAND: "Expanded",
        D_ADJACENT: "Adjacent",
        D_WITHIN: f"Within_{distance}",
    }[method]
    return expected.rename(columns=lambda c: "_".join(c.split("_")[:2] + [name]))


def _synthetic_labels(dtype=np.int32, max_label: int | None = None) -> np.ndarray:
    """Overlapping discs (some cut by the image edges, some split into several
    pieces by the discs drawn over them, non-sequential labels), with the left
    half empty so the expanded labels need a large halo."""
    rng = np.random.default_rng(0)
    shape = (240, 300)
    image = np.zeros(shape, dtype=dtype)
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    values = np.arange(1, 61) * 7 + 3
    if max_label is not None:
        values[-1] = max_label
    for value in values:
        y, x = rng.integers(0, shape[0]), rng.integers(shape[1] // 2, shape[1])
        r = rng.integers(3, 14)
        image[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = value
    image[:, :20] = 0
    image[100:110, :8] = values[0]  # isolated object far from the others
    return image


@pytest.mark.features
@pytest.mark.parametrize("method,distance", _NEIGHBOR_METHODS)
@pytest.mark.parametrize("chunks", [(-1, -1), (100, 100), (37, 61)])
@pytest.mark.parametrize("max_halo", [0, 1024])
def test_neighbors(
    experiment_c_A1_102_cells, method, distance, chunks, max_halo, caplog
):
    label_image = experiment_c_A1_102_cells.squeeze().data
    expected = _cp_neighbors(label_image, method, distance)
    # max_halo=0: every block expands its labels with the k-d tree
    with caplog.at_level(logging.DEBUG, logger="scallops"):
        df = dask_neighbors(
            da.from_array(label_image, chunks=chunks),
            distance_method=method,
            distance=distance,
            max_halo=max_halo,
        )
    assert df.known_divisions
    pd.testing.assert_frame_equal(df.compute(), expected, check_exact=True)
    # the bounding boxes computed from the image give large enough halos
    assert "need a larger halo" not in caplog.text
    far = "found with a k-d tree" in caplog.text
    assert far == (method == D_EXPAND and max_halo == 0)


def _bounding_boxes(label_image: np.ndarray) -> np.ndarray:
    columns = [
        f"AreaShape_BoundingBox{m}_{a}" for m in ("Minimum", "Maximum") for a in "YX"
    ]
    return find_objects(label_image)[columns].to_numpy()


@pytest.mark.features
@pytest.mark.parametrize("chunks", [(100, 100), (37, 61), (256, 300)])
@pytest.mark.parametrize("every", [1, 4])
def test_neighbors_bounding_box_halos(experiment_c_A1_102_cells, chunks, every, caplog):
    label_image = experiment_c_A1_102_cells.squeeze().data
    boxes = _bounding_boxes(label_image)[::every]  # a subset still gives a bound
    image = da.from_array(label_image, chunks=chunks)
    cores = list(da.core.slices_from_chunks(image.chunks))
    halos = _halos_from_boxes(cores, label_image.shape, boxes)
    # each halo is at least the true need: the distance to the nearest foreground
    # pixel over the block and its 1-pixel ring, plus 1
    dist = ndi.distance_transform_edt(label_image == 0)
    for (ys, xs), halo in zip(cores, halos):
        ring = dist[
            max(ys.start - 1, 0) : ys.stop + 1, max(xs.start - 1, 0) : xs.stop + 1
        ]
        assert halo >= ring.max() + 1
    with caplog.at_level(logging.DEBUG, logger="scallops"):
        df = dask_neighbors(image, bounding_boxes=boxes).compute()
    assert "need a larger halo" not in caplog.text
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, D_EXPAND, 5), check_exact=True
    )


@pytest.mark.features
def test_neighbors_synthetic_bounding_box_halos(caplog):
    # far from every object: the left half is empty
    label_image = _synthetic_labels()
    with caplog.at_level(logging.DEBUG, logger="scallops"):
        df = dask_neighbors(
            da.from_array(label_image, chunks=(23, 41)),
            bounding_boxes=_bounding_boxes(label_image),
        ).compute()
    assert "need a larger halo" not in caplog.text
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, D_EXPAND, 5), check_exact=True
    )


@pytest.mark.features
@pytest.mark.parametrize("method,distance", _NEIGHBOR_METHODS)
@pytest.mark.parametrize(
    "dtype,max_label",
    [(np.int32, None), (np.uint16, None), (np.uint16, 65535), (np.int64, 2**40)],
)
def test_neighbors_synthetic(method, distance, dtype, max_label):
    label_image = _synthetic_labels(dtype, max_label)
    expected = _cp_neighbors(label_image, method, distance)
    assert len(expected) > 50
    if method == D_EXPAND:  # the isolated object's expansion reaches far
        assert expected["Neighbors_PercentTouching_Expanded"].min() > 0
    for chunks in [(-1, -1), (50, 50), (23, 41)]:
        for max_halo in [0, 16, 1024]:
            df = dask_neighbors(
                da.from_array(label_image, chunks=chunks),
                distance_method=method,
                distance=distance,
                max_halo=max_halo,
            ).compute()
            pd.testing.assert_frame_equal(
                df, expected, check_exact=True, obj=f"{chunks}, {max_halo}"
            )


@pytest.mark.features
@pytest.mark.parametrize("method,distance", _NEIGHBOR_METHODS)
def test_neighbors_many_tied_centers(method, distance):
    """More centers than the k-d tree's candidates are equally near an object: the
    second closest is the lowest label, as in cp-measure, not one of the candidates
    the tree happened to return."""
    # 12 centers exactly 20 pixels from (30, 30), and one at (30, 30)
    offsets = [(0, 0)] + [
        (a * sa, b * sb)
        for a, b in [(12, 16), (16, 12)]
        for sa in (1, -1)
        for sb in (1, -1)
    ]
    offsets += [(20, 0), (-20, 0), (0, 20), (0, -20)]
    # the center object is the 9th smallest label: cKDTree's 8 nearest (itself and
    # 7 of the 12 tied) then leave out the smallest label
    ranks = np.argsort(np.random.default_rng(1).permutation(len(offsets)))
    assert ranks[0] == 8
    image = np.zeros((61, 61), dtype=np.int32)
    for (dy, dx), rank in zip(offsets, ranks):
        image[29 + dy : 32 + dy, 29 + dx : 32 + dx] = (rank + 1) * 10
    expected = _cp_neighbors(image, method, distance)
    second = expected.filter(like="SecondClosestObjectNumber").iloc[:, 0]
    assert second[90] == 10
    # the center object's third nearest are tied too: cp-measure's angle picks any
    angle = expected.filter(like="AngleBetweenNeighbors").columns[0]
    expected.loc[90, angle] = np.nan
    for chunks in [(-1, -1), (25, 30)]:
        df = dask_neighbors(
            da.from_array(image, chunks=chunks),
            distance_method=method,
            distance=distance,
        ).compute()
        df.loc[90, angle] = np.nan
        pd.testing.assert_frame_equal(df, expected, check_exact=True, obj=f"{chunks}")


@pytest.mark.features
@pytest.mark.parametrize("method,distance", _NEIGHBOR_METHODS)
@pytest.mark.parametrize("max_halo", [0, 1024])
def test_neighbors_two_objects(method, distance, max_halo):
    # cp-measure has no second closest object or angle with two objects
    label_image = np.zeros((30, 40), dtype=np.int32)
    label_image[2:6, 2:6] = 4
    label_image[20:25, 30:36] = 9
    expected = _cp_neighbors(label_image, method, distance)
    df = dask_neighbors(
        da.from_array(label_image, chunks=(10, 10)),
        distance_method=method,
        distance=distance,
        max_halo=max_halo,
    ).compute()
    pd.testing.assert_frame_equal(df, expected, check_exact=True)


@pytest.mark.features
@pytest.mark.parametrize("max_halo", [0, 1024])
def test_neighbors_no_or_one_object(max_halo):
    # cp-measure fails on these; dask_neighbors gives no rows, or zeros
    df = dask_neighbors(
        da.zeros((30, 30), dtype=np.int32, chunks=10), max_halo=max_halo
    ).compute()
    assert len(df) == 0 and df.shape[1] == 7
    label_image = np.zeros((30, 30), dtype=np.int32)
    label_image[10:15, 12:20] = 3
    df = dask_neighbors(
        da.from_array(label_image, chunks=10), max_halo=max_halo
    ).compute()
    assert df.index.tolist() == [3]
    assert (df.to_numpy() == 0).all()


@pytest.mark.features
@pytest.mark.parametrize("max_halo", [0, 1024])
def test_neighbors_wrong_bounding_boxes(max_halo, caplog):
    # boxes that are not the objects' give halos that are too small: the blocks that
    # fail the check are recomputed with larger ones
    label_image = _synthetic_labels()
    with caplog.at_level(logging.DEBUG, logger="scallops"):
        df = dask_neighbors(
            da.from_array(label_image, chunks=(23, 41)),
            bounding_boxes=np.array([[0, 0, 1, 1]]),
            max_halo=max_halo,
        ).compute()
    assert "need a larger halo" in caplog.text
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, D_EXPAND, 5), check_exact=True
    )


@pytest.mark.features
@pytest.mark.parametrize("density", [0.01, 0.05, 0.3])
def test_nearest_labels_ties(density):
    # among equally near foreground pixels, distance_transform_edt picks the smallest
    # column, then the smallest row; squares and sparse pixels give many ties
    rng = np.random.default_rng(int(density * 100))
    for _ in range(20):
        shape = tuple(rng.integers(5, 60, 2))
        labels = (rng.random(shape) < density) * rng.integers(1, 6, shape)
        if not labels.any():
            continue
        _, (ii, jj) = ndi.distance_transform_edt(labels == 0, return_indices=True)
        bg = np.argwhere(labels == 0)
        fg = np.argwhere(labels != 0)
        nearest, d2 = _nearest_labels(bg, fg, labels[fg[:, 0], fg[:, 1]])
        np.testing.assert_array_equal(nearest, labels[ii, jj][bg[:, 0], bg[:, 1]])
        expected_d2 = (ii - np.arange(shape[0])[:, None]) ** 2 + (
            jj - np.arange(shape[1])[None, :]
        ) ** 2
        np.testing.assert_array_equal(d2, expected_d2[bg[:, 0], bg[:, 1]])


@pytest.mark.features
def test_neighbors_invalid():
    label_image = np.zeros((10, 10), dtype=np.int32)
    with pytest.raises(ValueError, match="Unknown distance method"):
        dask_neighbors(label_image, distance_method="nearest")
    with pytest.raises(ValueError, match="2D"):
        dask_neighbors(label_image[None])
    with pytest.raises(ValueError, match="distance"):
        dask_neighbors(label_image, distance_method=D_WITHIN, distance=0)
    with pytest.raises(ValueError, match="integers"):
        dask_neighbors(label_image.astype(np.float32)).compute()


@pytest.mark.features
def test_neighbors_labels(experiment_c_A1_102_cells):
    label_image = experiment_c_A1_102_cells.squeeze().data
    image = da.from_array(label_image, chunks=(100, 100))
    expected = _cp_neighbors(label_image, D_EXPAND, 5)
    # every third object, plus a label that is not in the image
    subset = expected.index.values[::3]
    df = dask_neighbors(image, labels=np.append(subset, 10**6)).compute()
    pd.testing.assert_frame_equal(df, expected.loc[subset], check_exact=True)


@pytest.mark.features
@pytest.mark.parametrize("numpy_input", [False, True])
def test_neighbors_label_features(
    experiment_c_A1_102_cells, experiment_c_A1_102_pheno, numpy_input, caplog
):
    label_image = experiment_c_A1_102_cells.squeeze().data
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )
    objects_df = find_objects(label_image)
    with caplog.at_level(logging.DEBUG, logger="scallops"):
        df = label_features(
            objects_df=objects_df,
            label_image=label_image
            if numpy_input
            else da.from_array(label_image, chunks=(100, 100)),
            intensity_image=intensity_image
            if numpy_input
            else da.from_array(intensity_image, chunks=(100, 100, -1)),
            features=["neighbors_within_4", "neighbors", "intensity_0"],
            normalize=False,
        )
    # the halos come from the objects' bounding boxes
    assert "need a larger halo" not in caplog.text
    assert isinstance(df, pd.DataFrame) == numpy_input
    if not numpy_input:
        df = df.compute()
    df = df.sort_index()
    expected = _feature_names(
        _cp_neighbors(label_image, D_WITHIN, 4), D_WITHIN, 4
    ).join(_feature_names(_cp_neighbors(label_image, D_EXPAND, 5), D_EXPAND, 5))
    pd.testing.assert_frame_equal(
        df[expected.columns], expected, check_exact=True, check_names=False
    )
    assert df.columns.str.startswith("Intensity_").any()

    # without an intensity image
    df = label_features(
        objects_df=objects_df,
        label_image=da.from_array(label_image, chunks=(100, 100)),
        intensity_image=None,
        features=["neighbors_adjacent"],
    ).compute()
    pd.testing.assert_frame_equal(
        df.sort_index(),
        _feature_names(_cp_neighbors(label_image, D_ADJACENT, 5), D_ADJACENT, 5),
        check_exact=True,
        check_names=False,
    )


@pytest.mark.features
def test_neighbors_label_features_filtered(experiment_c_A1_102_cells, monkeypatch):
    # a filtered objects_df gives rows for its objects only, but the halos are sized
    # from every object in the image: boxes of a few objects give large halos
    label_image = experiment_c_A1_102_cells.squeeze().data
    objects_df = find_objects(label_image)
    n_boxes = []
    halos_from_boxes = dn._halos_from_boxes

    def record(cores, shape, bounding_boxes, *args, **kwargs):
        n_boxes.append(len(bounding_boxes))
        return halos_from_boxes(cores, shape, bounding_boxes, *args, **kwargs)

    monkeypatch.setattr(dn, "_halos_from_boxes", record)
    subset = objects_df.iloc[::10]
    df = label_features(
        objects_df=subset,
        label_image=da.from_array(label_image, chunks=(100, 100)),
        intensity_image=None,
        features=["neighbors"],
    ).compute()
    assert n_boxes == [len(objects_df)]
    expected = _feature_names(_cp_neighbors(label_image, D_EXPAND, 5), D_EXPAND, 5)
    pd.testing.assert_frame_equal(
        df.sort_index(),
        expected.loc[subset.index.sort_values()],
        check_exact=True,
        check_names=False,
    )


@pytest.mark.features
def test_neighbors_label_features_all_bounding_boxes(
    experiment_c_A1_102_cells, monkeypatch
):
    # boxes of every object, given with all_bounding_boxes, are used for the halos
    # (no pass over the label image to compute them) even if objects_df is filtered
    label_image = experiment_c_A1_102_cells.squeeze().data
    objects_df = find_objects(label_image)
    columns = [
        f"AreaShape_BoundingBox{m}_{d}" for m in ("Minimum", "Maximum") for d in "YX"
    ]

    def fail(*args, **kwargs):
        raise AssertionError("bounding boxes computed from the label image")

    monkeypatch.setattr(dn, "_bounding_boxes", fail)
    subset = objects_df.iloc[::10]
    df = label_features(
        objects_df=subset,
        label_image=da.from_array(label_image, chunks=(100, 100)),
        intensity_image=None,
        features=["neighbors"],
        all_bounding_boxes=objects_df[columns].to_numpy(),
    ).compute()
    expected = _feature_names(_cp_neighbors(label_image, D_EXPAND, 5), D_EXPAND, 5)
    pd.testing.assert_frame_equal(
        df.sort_index(),
        expected.loc[subset.index.sort_values()],
        check_exact=True,
        check_names=False,
    )


@pytest.mark.features
def test_neighbors_cli_objects_bounding_boxes(
    tmp_path, experiment_c_A1_102_cells, monkeypatch
):
    # with --objects, the halos are sized from the objects file's boxes, taken before
    # --cell-min-area filters it (no pass over the label image to compute them)
    labels = experiment_c_A1_102_cells.squeeze()
    zarr_path = str(tmp_path / "test.zarr")
    objects_path = str(tmp_path / "objects")
    output_path = str(tmp_path / "features")
    exp = Experiment()
    exp.images["test"] = xr.DataArray(
        np.zeros((1,) + labels.shape, np.uint16), dims=["c", "y", "x"]
    )
    exp.labels["test-cell"] = labels
    exp.save(zarr_path)
    check_call(
        ["scallops", "find-objects", "--labels", zarr_path]
        + ["--label-pattern", "{well}", "--output", objects_path]
    )
    objects_df = find_objects(labels.data)
    min_area = int(objects_df["AreaShape_Area"].median())

    def fail(*args, **kwargs):
        raise AssertionError("bounding boxes computed from the label image")

    n_boxes = []
    halos_from_boxes = dn._halos_from_boxes

    def record(cores, shape, bounding_boxes, *args, **kwargs):
        n_boxes.append(len(bounding_boxes))
        return halos_from_boxes(cores, shape, bounding_boxes, *args, **kwargs)

    monkeypatch.setattr(dn, "_bounding_boxes", fail)
    monkeypatch.setattr(dn, "_halos_from_boxes", record)
    monkeypatch.setattr(
        sys,
        "argv",
        ["scallops", "features", "--images", zarr_path, "--labels", zarr_path]
        + ["--objects", objects_path, "--features-cell", "neighbors"]
        + ["--cell-min-area", str(min_area), "--output", output_path]
        + ["--client", "none"],
    )
    scallops_main()
    assert n_boxes == [len(objects_df)]
    df = pd.read_parquet(f"{output_path}/cell/test.parquet")
    df.columns = df.columns.str.removeprefix("Cells_")
    kept = objects_df.index[objects_df["AreaShape_Area"] >= min_area]
    assert 0 < len(kept) < len(objects_df)
    expected = _feature_names(_cp_neighbors(labels.data, D_EXPAND, 5), D_EXPAND, 5).loc[
        kept.sort_values()
    ]
    pd.testing.assert_frame_equal(
        df.sort_index()[expected.columns],
        expected,
        check_exact=True,
        check_names=False,
    )


@pytest.mark.features
def test_neighbors_label_features_distances(experiment_c_A1_102_cells):
    # within at several distances gives separate columns; expand and adjacent
    # ignore the distance, so requests that differ only in distance are computed once
    label_image = experiment_c_A1_102_cells.squeeze().data
    df = label_features(
        objects_df=find_objects(label_image),
        label_image=da.from_array(label_image, chunks=(100, 100)),
        intensity_image=None,
        features=[
            "neighbors",
            "neighbors_expand_3",
            "neighbors_adjacent",
            "neighbors_adjacent_2",
            "neighbors_within_4",
            "neighbors_within_6",
        ],
    ).compute()
    df = df.sort_index()
    assert df.shape[1] == 4 * 7
    for method, distances in [
        (D_EXPAND, (5, 3)),
        (D_ADJACENT, (5, 2)),
        (D_WITHIN, (4, 6)),
    ]:
        for d in distances:
            # expand and adjacent ignore the distance
            values = _cp_neighbors(label_image, method, 5 if method != D_WITHIN else d)
            expected = _feature_names(values, method, d)
            pd.testing.assert_frame_equal(
                df[expected.columns], expected, check_exact=True, check_names=False
            )


@pytest.mark.features
def test_haralick_features(experiment_c_A1_102_cells, experiment_c_A1_102_pheno):
    """The ``haralick`` feature is cp_measure's texture (numba backend), measured
    per block by label_features: same columns as cp_measure's NumPy texture on the
    whole image, and values equal up to rounding, at the default and another scale."""
    from cp_measure.core.measuretexture import get_texture as numpy_texture
    from skimage.util import img_as_float

    from scallops.features.cp_measure_wrapper import _texture_rename

    label_image = experiment_c_A1_102_cells.squeeze().data
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )
    label_image_dask = da.from_array(label_image, chunks=(200, 200))
    intensity_image_dask = da.from_array(intensity_image, chunks=(200, 200, 1))
    objects_df = find_objects(label_image_dask).compute()
    channel_names = ["c0", "c1"]
    df = (
        label_features(
            objects_df=objects_df,
            label_image=label_image_dask,
            features=["haralick_0,1", "haralick_1_5"],
            intensity_image=intensity_image_dask,
            channel_names={0: "c0", 1: "c1"},
        )
        .compute()
        .sort_index()
    )
    dense = relabel_sequential(label_image)
    expected = {}
    for c, scale in ((0, 3), (1, 3), (1, 5)):
        values = numpy_texture(
            dense, img_as_float(intensity_image[..., c]), scale=scale
        )
        for key, v in values.items():
            expected[_texture_rename(key, channel_names, c)] = v
    assert set(df.columns) == set(expected)
    for key, want in expected.items():
        np.testing.assert_allclose(
            df[key].to_numpy(), want, rtol=1e-12, atol=1e-13, err_msg=key
        )


def _cp_column(module: str, key: str, channels: tuple[str, ...]) -> str:
    """Column name label_features gives cp_measure's `key`, written out here (not
    taken from cp_measure_wrapper) so that renaming bugs fail the test."""
    tokens = key.split("_")
    if module == "sizeshape":
        return f"AreaShape_{key}"
    if module in ("intensity", "granularity"):
        return f"{key}_{channels[0]}"
    if module == "intensitydistribution":
        # RadialDistribution_FracAtD_1of4, RadialDistribution_ZernikePhase_2_0
        return "_".join(tokens[:2] + [channels[0]] + tokens[2:])
    if module == "haralick":
        # AngularSecondMoment_3_00_256
        return "_".join(["Texture", tokens[0], channels[0]] + tokens[1:])
    # colocalization: _1 is the first channel relative to the second, _2 the reverse
    c1, c2 = channels
    if key.endswith("_1"):
        return f"{key[:-2]}_{c1}_{c2}"
    if key.endswith("_2"):
        return f"{key[:-2]}_{c2}_{c1}"
    return f"{key}_{c1}_{c2}"


@pytest.mark.features
def test_cp_measure_features_match_cp_measure(
    experiment_c_A1_102_cells, experiment_c_A1_102_pheno
):
    """Every cp_measure feature label_features computes per block (with
    cp_measure's numba backend, through cp_measure_wrapper) has exactly the
    columns, and up to rounding the values, of cp_measure's NumPy backend run
    directly on the whole image. Neighbors are tested separately."""
    import cp_measure.core.measurecolocalization as cp_coloc
    from cp_measure.core.measureobjectintensity import get_intensity
    from cp_measure.core.measureobjectintensitydistribution import (
        get_radial_distribution,
        get_radial_zernikes,
    )
    from cp_measure.core.measureobjectsizeshape import (
        get_feret,
        get_sizeshape,
        get_zernike,
    )
    from cp_measure.core.measuretexture import get_texture
    from skimage.util import img_as_float

    label_image = experiment_c_A1_102_cells.squeeze().data
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )
    assert intensity_image.dtype == np.uint16  # Costes' scale_max below
    label_image_dask = da.from_array(label_image, chunks=(200, 200))
    objects_df = find_objects(label_image_dask).compute().sort_index()
    df = (
        label_features(
            objects_df=objects_df,
            label_image=label_image_dask,
            features=[
                "intensity_0,1",
                "granularity_0,1",
                "intensitydistribution_0,1",
                "intensitydistributionzernike_0,1",
                "haralick_0,1",
                "colocalization_0_1",
                "sizeshape",
            ],
            intensity_image=da.from_array(intensity_image, chunks=(200, 200, -1)),
            channel_names={0: "c0", 1: "c1"},
        )
        .compute()
        .sort_index()
    )

    dense = relabel_sequential(label_image)
    images = img_as_float(intensity_image)
    expected = {}

    def add(module, results, channels):
        for key, value in results.items():
            expected[_cp_column(module, key, channels)] = value

    for c, name in enumerate(("c0", "c1")):
        image = images[..., c]
        add("intensity", get_intensity(dense, image), (name,))
        add("granularity", get_granularity(dense, image), (name,))
        add("intensitydistribution", get_radial_distribution(dense, image), (name,))
        add("intensitydistribution", get_radial_zernikes(dense, image), (name,))
        add("haralick", get_texture(dense, image), (name,))
    image1, image2 = images[..., 0], images[..., 1]
    add(
        "colocalization",
        cp_coloc.get_correlation_costes(image1, image2, dense, scale_max=65535),
        ("c0", "c1"),
    )
    for func in (
        cp_coloc.get_correlation_manders_fold,
        cp_coloc.get_correlation_overlap,
        cp_coloc.get_correlation_pearson,
        cp_coloc.get_correlation_rwc,
    ):
        add("colocalization", func(image1, image2, dense), ("c0", "c1"))
    for func in (get_sizeshape, get_zernike, get_feret):
        add("sizeshape", func(dense, None), ())

    # sizeshape leaves these to find_objects
    in_objects_df = [
        f"AreaShape_{key}"
        for key in (
            "Area",
            "Center_X",
            "Center_Y",
            "BoundingBoxMinimum_X",
            "BoundingBoxMaximum_X",
            "BoundingBoxMinimum_Y",
            "BoundingBoxMaximum_Y",
        )
    ]
    assert set(df.columns) == set(expected) - set(in_objects_df)
    assert set(objects_df.columns) == set(in_objects_df)
    np.testing.assert_array_equal(df.index.values, objects_df.index.values)

    # (rtol, atol): about 10x the largest differences seen, which come from
    # summation order (per-object crops, numba versus NumPy)
    for key, want in expected.items():
        got = (objects_df if key in in_objects_df else df)[key].to_numpy()
        want = np.asarray(want)
        np.testing.assert_allclose(
            got, want, rtol=1e-9, atol=1e-11, equal_nan=True, err_msg=key
        )


@pytest.mark.features
def test_features_dask(experiment_c_A1_102_cells, experiment_c_A1_102_pheno):
    label_image = experiment_c_A1_102_cells.squeeze().data
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )
    label_image_dask = da.from_array(label_image, chunks=(200, 200))
    intensity_image_dask = da.from_array(intensity_image, chunks=(200, 200, 1))
    objects_df = find_objects(label_image_dask).compute()
    features_scallops = label_features(
        objects_df=objects_df,
        label_image=label_image_dask,
        features=["colocalization_0_1", "sizeshape", "intensity_0", "granularity_0"],
        intensity_image=intensity_image_dask,
        channel_names={0: "c0", "1": "c1"},
    ).compute()
    features_scallops = features_scallops.join(objects_df).sort_index()

    features_cp_correlation = get_correlation_pearson(
        intensity_image[..., 0],
        intensity_image[..., 1],
        relabel_sequential(label_image),
    )
    # values differ only in rounding because arrays are ordered differently
    for key in features_cp_correlation:
        np.testing.assert_allclose(
            features_cp_correlation[key],
            features_scallops[f"{key}_c0_c1"],
            rtol=1e-12,
            atol=1e-14,
            err_msg=key,
        )

    features_cp_size_shape = cp_size_shape(
        channel_names=None,
        unique_labels=None,
        label_image=relabel_sequential(label_image),
        intensity_image=None,
        remove_objects=False,
    )

    check_close = [
        "AreaShape_MajorAxisLength",
        "AreaShape_MinorAxisLength",
        "AreaShape_Eccentricity",
        "AreaShape_Orientation",
        "AreaShape_CentralMoment",
        "AreaShape_NormalizedMoment",
        "AreaShape_HuMoment",
        "AreaShape_InertiaTensor",
        "AreaShape_InertiaTensorEigenvalues",
        "AreaShape_Zernike",
    ]

    # (atol, rtol), about 10x the largest differences seen
    tolerance = {
        "AreaShape_Zernike": (1e-13, 1e-9),
        "AreaShape_CentralMoment": (1e-11, 1e-10),
    }

    for key in features_cp_size_shape:
        close = False
        atol = 1e-13
        rtol = 1e-11

        for check in check_close:
            if key.startswith(check):
                close = True
                if check in tolerance:
                    atol, rtol = tolerance[check]
                break

        if close:
            np.testing.assert_allclose(
                features_cp_size_shape[key],
                features_scallops[key],
                err_msg=key,
                rtol=rtol,
                atol=atol,
            )
        else:
            # numba's summation order depends on the crop: per-block values
            # can differ from the whole image's in the last bit.
            want = np.asarray(features_cp_size_shape[key])
            got = features_scallops[key].to_numpy()
            assert got.dtype == want.dtype, key
            np.testing.assert_allclose(want, got, rtol=1e-12, atol=0, err_msg=key)
    # Measured on the whole image; values differ only in summation order.
    features_cp_granularity = get_granularity(
        relabel_sequential(label_image),
        intensity_image[..., 0],
    )
    for key in features_cp_granularity:
        np.testing.assert_allclose(
            features_cp_granularity[key],
            features_scallops[f"{key}_c0"],
            rtol=1e-9,
            atol=1e-12,
            err_msg=key,
        )


@pytest.mark.features
@pytest.mark.parametrize("size", [53, 56, 59])
def test_neighbors_far_window_spans_axes_not_corners(size, caplog):
    # a halo too small for the boxes gives windows that span every axis but not the
    # far corner, where the dropped boundary pixels are nearer: the check must still
    # catch it
    label_image = np.zeros((200, 200), dtype=np.int32)
    label_image[190:200, 190:200] = 1
    label_image[190:200, 170:180] = 2
    with caplog.at_level(logging.DEBUG, logger="scallops"):
        df = dask_neighbors(
            da.from_array(label_image, chunks=50),
            bounding_boxes=np.array([[0, 0, size, size]]),
            max_halo=0,
        ).compute()
    assert "need a larger halo" in caplog.text
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, D_EXPAND, 5), check_exact=True
    )


@pytest.mark.features
def test_neighbors_far_blocks_share_chunk_reads(monkeypatch):
    # every far block reads the boundary pixels of the chunks within its halo: each
    # chunk is read once per round, not once per far block
    calls = []
    boundary_points = dn._boundary_points

    def record(block, origin, own):
        calls.append(origin)
        return boundary_points(block, origin, own)

    monkeypatch.setattr(dn, "_boundary_points", record)
    label_image = _synthetic_labels()
    image = da.from_array(label_image, chunks=(23, 41))
    with dask.config.set(scheduler="threads"):  # calls are recorded in this process
        df = dask_neighbors(image, max_halo=0).compute()
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, D_EXPAND, 5), check_exact=True
    )
    assert 0 < len(calls) <= image.npartitions
    assert len(set(calls)) == len(calls)


@pytest.mark.features
def test_other_label_distance_batches():
    # batching the queries gives the same distances and labels
    rng = np.random.default_rng(1)
    points = rng.integers(0, 500, (3000, 2))
    values = np.where(points[:, 0] < 450, 1, 2 + (points[:, 1] > 250))
    queries = rng.uniform(0, 500, (2000, 2))
    tree = dn.cKDTree(points)
    expected = _other_label_distance(tree, values, queries)
    for max_elements in [1, 100, 5000]:
        got = _other_label_distance(tree, values, queries, max_elements=max_elements)
        for e, g in zip(expected, got):
            np.testing.assert_array_equal(e, g)


@pytest.mark.features
def test_nearest_labels_ties_wide_image():
    # equally near points in one column: the smallest row wins, even where the
    # column is too large for a float key (>= 2**21) to keep the row exactly
    col = 2**30
    query = np.array([[2, col]])
    for points in [
        np.array([[3, col], [1, col]]),
        np.array([[1, col], [3, col]]),
    ]:
        values = np.where(points[:, 0] == 1, 5, 9)
        labels, d2 = _nearest_labels(query, points, values)
        assert labels.tolist() == [5] and d2.tolist() == [1]


@pytest.mark.features
@pytest.mark.parametrize("method,distance", _NEIGHBOR_METHODS)
def test_neighbors_distributed(client, method, distance):
    # block results stay on the workers; only per-object rows come back
    label_image = _synthetic_labels()
    for max_halo in [0, 1024]:
        df = dask_neighbors(
            da.from_array(label_image, chunks=(37, 61)),
            distance_method=method,
            distance=distance,
            max_halo=max_halo,
        ).compute()
        pd.testing.assert_frame_equal(
            df, _cp_neighbors(label_image, method, distance), check_exact=True
        )


def _random_labels(rng: np.random.Generator) -> np.ndarray:
    """Disks, rectangles and speckled objects of random labels, clustered so that
    parts of the image are far from every object."""
    shape = tuple(int(s) for s in rng.integers(20, 260, 2))
    image = np.zeros(shape, np.int32)
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    values = rng.choice(10**5, rng.integers(2, 80), replace=False) + 1
    cy, cx = rng.uniform(0, shape[0]), rng.uniform(0, shape[1])
    spread = rng.uniform(0.1, 1.0)
    for value in values:
        y = int(np.clip(rng.normal(cy, spread * shape[0]), 0, shape[0] - 1))
        x = int(np.clip(rng.normal(cx, spread * shape[1]), 0, shape[1] - 1))
        kind = rng.integers(3)
        r = rng.integers(1, 12)
        if kind == 0:
            image[(yy - y) ** 2 + (xx - x) ** 2 <= r * r] = value
        elif kind == 1:
            image[y : y + r, x : x + rng.integers(1, 15)] = value
        else:
            m = rng.random((min(r, shape[0] - y), min(r, shape[1] - x))) < 0.3
            image[y : y + m.shape[0], x : x + m.shape[1]][m] = value
    return image


@pytest.mark.features
@pytest.mark.parametrize("seed", [4, 6])
def test_neighbors_random(seed):
    # random images, chunks, methods and max_halo; these seeds have no exactly equal
    # center distances (whose order cp-measure leaves to np.argpartition)
    rng = np.random.default_rng(seed)
    for case in range(50):
        label_image = _random_labels(rng)
        if len(np.unique(label_image)) < 3:
            continue
        method, distance = _NEIGHBOR_METHODS[rng.integers(len(_NEIGHBOR_METHODS))]
        chunks = tuple(int(rng.integers(5, s + 1)) for s in label_image.shape)
        max_halo = int(rng.choice([0, 4, 1024]))
        with dask.config.set(scheduler="threads"):
            df = dask_neighbors(
                da.from_array(label_image, chunks=chunks),
                method,
                distance,
                max_halo=max_halo,
            ).compute()
        pd.testing.assert_frame_equal(
            df,
            _cp_neighbors(label_image, method, distance),
            check_exact=True,
            obj=f"case {case}: {chunks}, {method}, {distance}, {max_halo}",
        )


@pytest.mark.features
@pytest.mark.parametrize("method,distance", _NEIGHBOR_METHODS)
@pytest.mark.parametrize("max_halo", [0, 1024])
def test_neighbors_empty_chunks(method, distance, max_halo):
    # zero-size chunks, as slicing or rechunking can give
    label_image = _synthetic_labels()
    chunks = ((0, 100, 0, 140), (150, 0, 150))
    df = dask_neighbors(
        da.from_array(label_image, chunks=chunks),
        distance_method=method,
        distance=distance,
        max_halo=max_halo,
    ).compute()
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, method, distance), check_exact=True
    )
    # an image with no pixels has no objects
    empty = dask_neighbors(
        da.zeros((0, 10), dtype=np.int32, chunks=5), distance_method=method
    ).compute()
    assert len(empty) == 0
