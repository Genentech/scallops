import logging

import dask.array as da
import numpy as np
import pandas as pd
import pytest
import scipy.ndimage as ndi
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

from scallops.features.cp_measure_wrapper import (
    cp_size_shape,
    cp_texture,
)
from scallops.features.dask_neighbors import (
    _halos_from_boxes,
    _nearest_labels,
    dask_neighbors,
)
from scallops.features.find_objects import find_objects
from scallops.features.generate import label_features
from scallops.features.texture import haralick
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
    with caplog.at_level(logging.INFO, logger="scallops"):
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
    with caplog.at_level(logging.INFO, logger="scallops"):
        df = dask_neighbors(image, bounding_boxes=boxes).compute()
    assert "need a larger halo" not in caplog.text
    pd.testing.assert_frame_equal(
        df, _cp_neighbors(label_image, D_EXPAND, 5), check_exact=True
    )


@pytest.mark.features
def test_neighbors_synthetic_bounding_box_halos(caplog):
    # far from every object: the left half is empty
    label_image = _synthetic_labels()
    with caplog.at_level(logging.INFO, logger="scallops"):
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
    with caplog.at_level(logging.INFO, logger="scallops"):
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
    with caplog.at_level(logging.INFO, logger="scallops"):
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
    # the halos come from objects_df's bounding boxes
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
    label_image = experiment_c_A1_102_cells.squeeze().data
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )
    unique_labels = np.unique(label_image)
    unique_labels = unique_labels[unique_labels > 0]
    channel_names = ["c0", "c1"]

    features_scallops = haralick(
        c=[0, 1],
        channel_names=channel_names,
        unique_labels=unique_labels,
        label_image=label_image,
        intensity_image=intensity_image,
    )

    features_cp = cp_texture(
        c=[0, 1],
        channel_names=channel_names,
        unique_labels=None,
        label_image=relabel_sequential(label_image),
        intensity_image=intensity_image,
    )
    assert len(features_cp) == len(features_scallops)
    for key in features_cp:
        np.testing.assert_array_equal(
            features_cp[key],
            features_scallops[key],
            err_msg=key,
            strict=True,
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
            np.testing.assert_array_equal(
                np.asarray(features_cp_size_shape[key]),
                features_scallops[key].to_numpy(),
                err_msg=key,
                strict=True,
            )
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
