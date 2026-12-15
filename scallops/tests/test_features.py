import glob
import os
from pathlib import Path
from subprocess import check_call

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import shapely
import xarray as xr
import zarr
from skimage.measure import regionprops

from scallops.datasets._registry import cache_dir
from scallops.experiment.elements import Experiment
from scallops.features.bounding_box import bounding_box_to_edge_distance
from scallops.features.constants import (
    _cp_features_mask,
    _cp_features_multichannel,
    _cp_features_single_channel,
    _label_name_to_prefix,
    _other_features_multichannel,
    _other_features_single_channel,
)
from scallops.features.find_objects import find_objects
from scallops.features.generate import _create_funcs, _rewrite_channels, label_features
from scallops.features.spots import spot_count
from scallops.features.texture import pftas
from scallops.io import read_image, to_label_crops

DATA_DIR = cache_dir()

__this__ = Path(__file__).resolve()
__tests__ = __this__.parent
__data__ = DATA_DIR


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.features
def test_extract_crops_cmd(
    tmp_path, experiment_c_A1_102_cells, experiment_c_A1_102_pheno_aligned, mask
):
    image = experiment_c_A1_102_pheno_aligned.isel(t=0, z=0)

    image.data = da.from_array(image.data, chunks=(1, 200, 200))
    labels = experiment_c_A1_102_cells.squeeze().copy()
    labels.values[labels.values != 1523] = 0

    zarr_path = str(tmp_path / "test.zarr")
    crops_output_path = str(tmp_path / "crop-out")
    objects_output_path = str(tmp_path / "objects-out")
    exp = Experiment()
    exp.images["test"] = image
    exp.labels["test-cell"] = labels
    exp.save(zarr_path)

    cmd = [
        "scallops",
        "find-objects",
        "--labels",
        zarr_path,
        "--label-pattern",
        "{well}",
        "--output",
        objects_output_path,
    ]
    check_call(cmd)
    cmd = [
        "scallops",
        "extract-crops",
        "-i",
        zarr_path,
        "--labels",
        zarr_path,
        "--merge",
        objects_output_path,
        "--output",
        crops_output_path,
    ]
    if mask:
        cmd.append("--mask")

    check_call(cmd)
    img = read_image(crops_output_path + "/cell/test/1523.tiff")
    assert img.max() > 0


@pytest.mark.features
def test_to_label_crops(
    tmp_path, experiment_c_A1_102_cells, experiment_c_A1_102_pheno_aligned
):
    label_image = da.from_array(experiment_c_A1_102_cells.squeeze().data)
    intensity_image = experiment_c_A1_102_pheno_aligned.isel(t=0, z=0).data
    output_dir_dask = str(tmp_path / "crops-mask-dask")
    output_dir_zarr = str(tmp_path / "crops-mask-zarr")
    output_dir_no_mask = str(tmp_path / "crops-dask")

    intensity_image = da.from_array(intensity_image).rechunk((-1, -1, 50, 50))
    objects_df = find_objects(label_image).compute()
    crop_size = (30, 30)

    result_df = to_label_crops(
        intensity_image=intensity_image,
        label_image=label_image,
        df=objects_df.query("index==2603|index==17"),
        crop_size=crop_size,
        output_dir=output_dir_dask,
    )
    # 17 should be filtered b/c on tile edge
    assert len(result_df) == 1 and result_df.index.values[0] == 2603

    group = zarr.group()
    intensity_image_zarr = group.create_array(
        name="image", shape=intensity_image.shape, dtype=intensity_image.dtype
    )
    intensity_image_zarr[:] = intensity_image.compute()

    label_image_zarr = group.create_array(
        name="label", shape=label_image.shape, dtype=label_image.dtype
    )
    label_image_zarr[:] = label_image.compute()

    to_label_crops(
        intensity_image=intensity_image_zarr,
        label_image=label_image_zarr,
        df=objects_df.query("index==2603"),
        crop_size=crop_size,
        output_dir=output_dir_zarr,
    )
    img_dask = read_image(os.path.join(output_dir_dask, "2603.tiff")).values.squeeze()
    img_zarr = read_image(os.path.join(output_dir_zarr, "2603.tiff")).values.squeeze()
    np.testing.assert_array_equal(img_dask, img_zarr)
    # centroid: 1007.136364  579.090909
    slice_2603_img = intensity_image[
        ..., slice(1007 - 15, 1007 + 15), slice(579 - 15, 579 + 15)
    ].compute()
    slice_2603_labels = label_image[
        ..., slice(1007 - 15, 1007 + 15), slice(579 - 15, 579 + 15)
    ].compute()
    slice_2603 = slice_2603_img * (slice_2603_labels == 2603)
    assert slice_2603.shape == (2, 30, 30)
    np.testing.assert_array_equal(img_dask, slice_2603, strict=True)

    result_df_no_mask = to_label_crops(
        intensity_image=intensity_image,
        label_image=None,
        df=objects_df.query("index==2603|index==17"),
        crop_size=crop_size,
        output_dir=output_dir_no_mask,
    )
    # 17 should be filtered b/c on tile edge
    assert len(result_df_no_mask) == 1 and result_df_no_mask.index.values[0] == 2603
    img_no_mask = read_image(
        os.path.join(output_dir_no_mask, "2603.tiff")
    ).values.squeeze()
    np.testing.assert_array_equal(img_no_mask, slice_2603_img)


def _label_features(
    intensity_image, label_image, features, label_filter=None, normalize=True
):
    objects_df = find_objects(label_image)
    if isinstance(objects_df, dd.DataFrame):
        objects_df = objects_df.compute()
    if label_filter is not None:
        objects_df = objects_df[objects_df.index.isin(label_filter)]
    features_df = label_features(
        objects_df=objects_df,
        label_image=label_image,
        intensity_image=intensity_image,
        features=features,
        normalize=normalize,
    )
    if isinstance(features_df, dd.DataFrame):
        features_df = features_df.compute()

    return objects_df.join(features_df) if features_df is not None else objects_df


@pytest.mark.features
def test_features_dask(experiment_c_A1_102_cells, experiment_c_A1_102_pheno):
    label_image = experiment_c_A1_102_cells.squeeze().data
    unique_labels = np.unique(label_image)
    unique_labels = unique_labels[unique_labels > 0]
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )

    features = []
    for f in _cp_features_single_channel.keys():
        features.append(f"{f}_*")
    for f in _other_features_single_channel.keys():
        features.append(f"{f}_*")
    for f in _cp_features_multichannel.keys():
        features.append(f"{f}_*_*")
    for f in _other_features_multichannel.keys():
        features.append(f"{f}_*_*")
    for f in _cp_features_mask.keys():
        features.append(f)
    try:
        import ufish  # noqa: F401
    except ImportError:
        features.remove("spots_*")
    objects_df = find_objects(label_image)

    test_df = (
        label_features(
            objects_df=objects_df,
            intensity_image=da.from_array(intensity_image, chunks=(100, 100) + (-1,)),
            label_image=da.from_array(label_image, chunks=(100, 100)),
            features=features,
            normalize=False,
        )
        .compute()
        .sort_index()
    )

    np.testing.assert_array_equal(unique_labels, test_df.index.values)

    test_df_no_chunking = (
        label_features(
            objects_df=objects_df,
            intensity_image=da.from_array(intensity_image, chunks=(-1, -1) + (-1,)),
            label_image=da.from_array(label_image, chunks=(-1, -1)),
            features=features,
            normalize=False,
        )
        .compute()
        .sort_index()
    )
    np.testing.assert_array_equal(unique_labels, test_df_no_chunking.index.values)
    # these are local locations
    location_cols = [
        "Location_MaxIntensity_Y_Channel0",
        "Location_MaxIntensity_X_Channel0",
        "Location_MaxIntensity_Y_Channel1",
        "Location_MaxIntensity_X_Channel1",
        "Location_CenterMassIntensity_X_Channel0",
        "Location_CenterMassIntensity_Y_Channel0",
        "Location_CenterMassIntensity_X_Channel1",
        "Location_CenterMassIntensity_Y_Channel1",
    ]
    # columns that are not equal if computed in chunks

    granularity_cols = test_df.columns[
        test_df.columns.str.contains("Granularity")
    ].tolist()
    zernike_cols = test_df.columns[
        test_df.columns.str.contains("AreaShape_Zernike")
    ].tolist()
    radial_dist_zernike_cols = test_df.columns[
        test_df.columns.str.contains("RadialDistribution_Zernike")
    ].tolist()

    spots_cols = test_df.columns[test_df.columns.str.contains("Spots_Count")].tolist()

    drop_cols = (
        granularity_cols
        + zernike_cols
        + radial_dist_zernike_cols
        + location_cols
        + spots_cols
    )
    for col in spots_cols:
        cor = np.corrcoef(test_df[col], test_df_no_chunking[col])[0, 1]
        assert cor > 0.6, f"{col}, {cor}"

    # Zernike features depend only on each object's pixels, so chunking must not
    # change them beyond floating-point rounding
    assert len(zernike_cols) > 0 and len(radial_dist_zernike_cols) > 0
    for col in zernike_cols + radial_dist_zernike_cols:
        np.testing.assert_allclose(
            test_df[col],
            test_df_no_chunking[col],
            rtol=1e-7,
            atol=1e-10,
            equal_nan=True,
            err_msg=col,
        )

    # Granularity is measured on the whole image, so chunking must not change it
    # beyond the order of the per-object summation
    assert len(granularity_cols) > 0
    for col in granularity_cols:
        np.testing.assert_allclose(
            test_df[col],
            test_df_no_chunking[col],
            rtol=1e-9,
            atol=1e-12,
            equal_nan=True,
            err_msg=col,
        )

    pd.testing.assert_frame_equal(
        test_df.drop(drop_cols, axis=1), test_df_no_chunking.drop(drop_cols, axis=1)
    )
    test_df = test_df.join(objects_df)
    test_labels = test_df.index.values
    test_centroid0 = test_df["AreaShape_Center_Y"].values
    test_centroid1 = test_df["AreaShape_Center_X"].values
    test_bbox0 = test_df["AreaShape_BoundingBoxMinimum_Y"].values
    test_bbox1 = test_df["AreaShape_BoundingBoxMinimum_X"].values
    test_bbox2 = test_df["AreaShape_BoundingBoxMaximum_Y"].values
    test_bbox3 = test_df["AreaShape_BoundingBoxMaximum_X"].values
    regions = regionprops(label_image=label_image, intensity_image=intensity_image)
    tolerance = ["axis_major_length", "axis_minor_length", "eccentricity"]
    region_props_features = [
        "area",
        "axis_major_length",
        "axis_minor_length",
        "eccentricity",
        "euler_number",
        "perimeter",
        "solidity",
    ]

    for i in range(len(regions)):
        r = regions[i]
        assert r.label == test_labels[i], f"{r.label} != {test_labels[i]}"
        assert r.centroid == (test_centroid0[i], test_centroid1[i])
        assert r.bbox == (
            test_bbox0[i],
            test_bbox1[i],
            test_bbox2[i],
            test_bbox3[i],
        )

        for j in range(len(region_props_features)):
            cp_feature = (
                region_props_features[j].replace("_", " ").title().replace(" ", "")
            )
            if cp_feature == "AxisMajorLength":
                cp_feature = "MajorAxisLength"
            elif cp_feature == "AxisMinorLength":
                cp_feature = "MinorAxisLength"
            if region_props_features[j] in ("perimeter", "solidity"):
                # cp_measure's numba backend: equal up to rounding
                np.testing.assert_allclose(
                    r[region_props_features[j]],
                    test_df[f"AreaShape_{cp_feature}"].values[i],
                    rtol=1e-12,
                    err_msg=f"{region_props_features[j]}",
                )
            elif region_props_features[j] in tolerance:
                np.testing.assert_allclose(
                    r[region_props_features[j]],
                    test_df[f"AreaShape_{cp_feature}"].values[i],
                    err_msg=f"{region_props_features[j]}",
                )
            else:
                np.testing.assert_equal(
                    r[region_props_features[j]],
                    test_df[f"AreaShape_{cp_feature}"].values[i],
                    err_msg=f"{region_props_features[j]}",
                )


@pytest.mark.features
def test_rewrite_channels():
    funcs, all_required_channels = _create_funcs(["colocalization_1_5"], 10)
    assert funcs[0].keywords["c"] == [(1, 5)]
    channel_names = _rewrite_channels(
        funcs,
        all_required_channels=all_required_channels,
        channel_names=np.arange(10).astype(str),
    )
    assert channel_names == ["1", "5"]
    assert funcs[0].keywords["c"] == [(0, 1)]

    funcs, all_required_channels = _create_funcs(["intensity_5,6"], 10)
    assert funcs[0].keywords["c"] == (5, 6)
    channel_names = _rewrite_channels(
        funcs,
        all_required_channels=all_required_channels,
        channel_names=np.arange(10).astype(str),
    )
    assert channel_names == ["5", "6"]
    assert funcs[0].keywords["c"] == (0, 1)

    funcs, all_required_channels = _create_funcs(["correlationpearsonbox_5_6,8"], 10)
    assert len(funcs) == 2
    assert funcs[0].keywords["c1"] == 5
    assert funcs[0].keywords["c2"] == 6
    assert funcs[1].keywords["c1"] == 5
    assert funcs[1].keywords["c2"] == 8
    channel_names = _rewrite_channels(
        funcs,
        all_required_channels=all_required_channels,
        channel_names=np.arange(10).astype(str),
    )

    assert channel_names == ["5", "6", "8"]
    assert funcs[0].keywords["c1"] == 0
    assert funcs[0].keywords["c2"] == 1
    assert funcs[1].keywords["c1"] == 0
    assert funcs[1].keywords["c2"] == 2


@pytest.mark.features
def test_create_funcs():
    funcs, all_required_channels = _create_funcs(["colocalization_*_*"], 3)
    assert len(all_required_channels) > 0
    assert len(funcs) == 1
    assert funcs[0].keywords["c"] == [(0, 1), (0, 2), (1, 2)]
    funcs, all_required_channels = _create_funcs(["haralick_*_3", "haralick_*_5"], 3)
    assert len(all_required_channels) > 0
    assert len(funcs) == 2

    funcs, all_required_channels = _create_funcs(["intensitydistribution_*_4"], 3)
    assert funcs[0].keywords == {
        "c": (0, 1, 2),
        "bin_count": 4,
        "scaled": True,
        "maximum_radius": 100,
    }
    assert len(all_required_channels) > 0
    assert len(funcs) == 1

    funcs, _ = _create_funcs(["colocalization_0_0"], 3)
    assert len(funcs) == 0
    funcs, _ = _create_funcs(["correlationpearsonbox_1_1"], 3)
    assert len(funcs) == 0
    funcs, _ = _create_funcs(["correlationpearsonbox_0_0:9:2"], 10)
    funcs = sorted(funcs, key=lambda x: x.keywords["c2"])

    for i in range(4):
        assert funcs[i].keywords == {"c1": 0, "c2": i * 2 + 2}


@pytest.mark.features
def test_intensity_matches_whole_image():
    # per-object crops must match cp_measure on the whole image, which requires
    # padding (edge features) and offsetting crop-local locations
    from cp_measure.core.measureobjectintensity import get_intensity

    label_image = np.zeros((40, 40), dtype=np.int32)
    label_image[5:13, 5:13] = 1
    label_image[20:30, 20:32] = 2
    intensity_image = np.random.default_rng(0).random((40, 40, 1)).astype(np.float32)
    label_image_da = da.from_array(label_image, chunks=20)
    df = label_features(
        find_objects(label_image_da).compute(),
        label_image_da,
        da.from_array(intensity_image, chunks=(20, 20, 1)),
        ["intensity_0"],
    ).compute()
    # cp_measure's NumPy backend computes float32 pixels in float32 (relative
    # differences up to ~1e-6); the numba backend label_features uses computes in
    # float64, so compare with the same pixels as float64
    expected = get_intensity(label_image, intensity_image[..., 0].astype(np.float64))
    assert df[[c for c in df.columns if "Edge" in c]].to_numpy().all()
    for key, value in expected.items():
        np.testing.assert_allclose(
            df.loc[[1, 2], f"{key}_Channel0"].values,
            value,
            rtol=1e-13,
            atol=0,
            err_msg=key,
        )


@pytest.mark.features
def test_features_cli_multi_images(
    tmp_path, experiment_c_A1_102_cells, experiment_c_A1_102_pheno_aligned
):
    # test that multiple images are stacked
    image = experiment_c_A1_102_pheno_aligned.isel(t=0, z=0)

    labels = experiment_c_A1_102_cells.squeeze().copy()
    labels.values[labels.values != 17] = 0
    zarr_path1 = tmp_path.joinpath("test1.zarr")
    zarr_path2 = tmp_path.joinpath("test2.zarr")
    output_path = str(tmp_path.joinpath("features-out"))
    objects_path = str(tmp_path.joinpath("objects-out"))
    exp = Experiment()
    exp.images["test"] = image
    exp.labels["test-cell"] = labels
    exp.save(str(zarr_path1))

    exp = Experiment()
    exp.images["test"] = image
    exp.save(str(zarr_path2))

    cmd = [
        "scallops",
        "find-objects",
        "--labels",
        str(zarr_path1),
        "--label-pattern",
        "{well}",
        "--output",
        objects_path,
    ]

    check_call(cmd)

    cmd = [
        "scallops",
        "features",
        "--images",
        str(zarr_path1),
        "--image-pattern",
        "{well}",
        "--labels",
        str(zarr_path1),
        "--stack-images",
        str(zarr_path2),
        "--stack-image-pattern",
        "{well}",
        "--output",
        output_path,
        "--features-cell",
        "colocalization_0_2",
        "--objects",
        objects_path,
        "--channel-rename",
        '{"0":"A", "2":"B"}',
    ]

    check_call(cmd)
    outputs = glob.glob(os.path.join(output_path, "cell", "*.parquet"))
    dfs = []
    for output in outputs:
        dfs.append(pd.read_parquet(output))
    df = pd.concat(dfs, axis=1)
    assert len(df) == len(np.unique(labels)) - 1

    assert df["Cells_Correlation_Pearson_A_B"].min() > 0.9999


@pytest.mark.features
def test_features_cli(tmp_path, experiment_c_A1_102_cells):
    labels = experiment_c_A1_102_cells.squeeze().copy()
    labels.values[labels.values != 17] = 0
    rng = np.random.default_rng(1)
    image = xr.DataArray(
        rng.integers(low=10, high=50, size=(4,) + labels.shape, dtype=np.int16),
        dims=["c", "y", "x"],
    )
    zarr_path = str(tmp_path / "test.zarr")
    features_output_path = str(tmp_path / "features-out")
    features2_output_path = str(tmp_path / "features2-out")
    objects_output_path = str(tmp_path / "objects-out")
    exp = Experiment()
    exp.images["test"] = image
    exp.labels["test-cell"] = labels
    exp.save(zarr_path)

    cmd = [
        "scallops",
        "find-objects",
        "--labels",
        zarr_path,
        "--label-pattern",
        "{well}",
        "--output",
        objects_output_path,
    ]
    check_call(cmd)

    cmd = [
        "scallops",
        "features",
        "--images",
        zarr_path,
        "--labels",
        zarr_path,
        "--output",
        features_output_path,
        "--features-cell",
        "intensity_*",
        "sizeshape",
        "colocalization_*_*",
        "--objects",
        objects_output_path,
    ]

    check_call(cmd)
    result_df = pd.read_parquet(features_output_path)
    cmd = [
        "scallops",
        "features",
        "--images",
        zarr_path,
        "--labels",
        zarr_path,
        "--output",
        features2_output_path,
        "--features-cell",
        "intensity_2,0",
        "--objects",
        objects_output_path,
    ]
    result2_df = pd.read_parquet(features_output_path)
    check_call(cmd)
    pd.testing.assert_frame_equal(result_df[result2_df.columns], result2_df)


@pytest.mark.features
def test_phenotype_ops(
    experiment_c_A1_102_cells,
    experiment_c_A1_102_pheno_aligned,
    experiment_c_A1_102_nuclei,
):
    cells = experiment_c_A1_102_cells.squeeze().data
    nuclei = experiment_c_A1_102_nuclei.squeeze().data
    pheno_aligned = experiment_c_A1_102_pheno_aligned.isel(t=0, z=0)
    labels = dict(cell=cells, nuclei=nuclei)
    features = dict(
        cell=["sizeshape"],
        nuclei=[
            "intensity_0",
            "intensity_1",
            "colocalization_0_1",
        ],
    )
    dfs = []
    for key in features:
        df = _label_features(
            intensity_image=pheno_aligned.transpose(*("y", "x", "c")).data,
            label_image=labels[key],
            features=features[key],
            normalize=False,
        )
        df.columns = _label_name_to_prefix[key] + "_" + df.columns
        dfs.append(df)

    df = pd.concat(dfs, join="inner", axis=1)
    df.index.name = "cell"
    diff_pheno(df)


def diff_pheno(df_test):
    df_test = df_test.rename(
        {
            "Cells_AreaShape_Center_Y": "cell_y",
            "Cells_AreaShape_Center_X": "cell_x",
            "Cells_AreaShape_Area": "cell_area",
            "Nuclei_AreaShape_Center_Y": "nuclei_y",
            "Nuclei_AreaShape_Center_X": "nuclei_x",
            "Nuclei_Intensity_MaxIntensity_Channel0": "nuclei_max_0",
            "Nuclei_Intensity_MeanIntensity_Channel0": "nuclei_mean_0",
            "Nuclei_Intensity_MedianIntensity_Channel0": "nuclei_median_0",
            "Nuclei_Intensity_MaxIntensity_Channel1": "nuclei_max_1",
            "Nuclei_Intensity_MeanIntensity_Channel1": "nuclei_mean_1",
            "Nuclei_Intensity_MedianIntensity_Channel1": "nuclei_median_1",
            "Nuclei_Correlation_Pearson_Channel0_Channel1": "nuclei_corr_0_1",
            "Nuclei_AreaShape_Area": "nuclei_area",
        },
        axis=1,
    )

    if "label" in df_test.columns:
        df_test = df_test.rename({"label": "cell"}, axis=1)
    df_known_good = pd.read_csv(
        str(__data__.joinpath("process_fig4", "10X_A1_Tile-102.phenotype.csv"))
    )
    df_known_good = df_known_good.drop(
        ["dapi_gfp_corr_nucleus", "tile", "well"], axis=1
    )  # corr implementation changed
    df_known_good = df_known_good.rename(
        {
            "area_cell": "cell_area",
            "i_cell": "cell_y",
            "j_cell": "cell_x",
            "i_nucleus": "nuclei_y",
            "j_nucleus": "nuclei_x",
            "area_nucleus": "nuclei_area",
            "dapi_gfp_corr_nucleus": "nuclei_corr_0_1",
            "dapi_max_nucleus": "nuclei_max_0",
            "dapi_mean_nucleus": "nuclei_mean_0",
            "dapi_median_nucleus": "nuclei_median_0",
            "gfp_max_nucleus": "nuclei_max_1",
            "gfp_mean_nucleus": "nuclei_mean_1",
            "gfp_median_nucleus": "nuclei_median_1",
        },
        axis=1,
    )  # ['cell', 'cell_area', 'cell_y', 'cell_x', 'nuclei_corr_0_1', 'tile', 'well']
    df_test = df_test.reset_index()[df_known_good.columns]
    df_known_good = df_known_good.reset_index(drop=True)
    pd.testing.assert_frame_equal(
        df_test,
        df_known_good,
        check_dtype=False,
    )


@pytest.mark.features
def test_pftas_features(experiment_c_A1_102_cells, experiment_c_A1_102_pheno):
    label_image = experiment_c_A1_102_cells.squeeze().data
    intensity_image = (
        experiment_c_A1_102_pheno.isel(t=0, z=0).transpose(*("y", "x", "c")).data
    )
    unique_labels = np.unique(label_image)
    unique_labels = unique_labels[unique_labels > 0]
    channel_names = ["c0", "c1"]

    features_scallops = pftas(
        c=[0, 1],
        channel_names=channel_names,
        unique_labels=unique_labels,
        label_image=label_image,
        intensity_image=intensity_image,
    )
    assert len(features_scallops) == 54 * 2


@pytest.mark.features
def test_distance_from_bounding_box_to_edge():
    # no crosses boundary
    query = shapely.box(5, 5, 11, 10).bounds
    template = shapely.box(0, 0, 15, 14).bounds

    labels_df = pd.DataFrame(
        data={
            "bbox-0": [query[1]],
            "bbox-2": [query[3]],
            "bbox-1": [query[0]],
            "bbox-3": [query[2]],
        }
    )

    boundaries_df = pd.DataFrame(
        data={
            "bbox-0": [template[1]],
            "bbox-2": [template[3]],
            "bbox-1": [template[0]],
            "bbox-3": [template[2]],
        }
    )
    distance_df = bounding_box_to_edge_distance(
        objects_boxes_df=labels_df, objects_edges_df=boundaries_df
    )
    assert not distance_df.loc[0, "crosses_boundary"]
    assert distance_df.loc[0, "distance"] == 4

    # crosses boundary
    query1 = shapely.box(5, 5, 16, 10).bounds
    template1 = shapely.box(0, 0, 15, 14).bounds
    labels_df = pd.DataFrame(
        data={
            "bbox-0": [query1[1]],
            "bbox-2": [query1[3]],
            "bbox-1": [query1[0]],
            "bbox-3": [query1[2]],
        }
    )
    boundaries_df = pd.DataFrame(
        data={
            "bbox-0": [template1[1]],
            "bbox-2": [template1[3]],
            "bbox-1": [template1[0]],
            "bbox-3": [template1[2]],
        }
    )
    distance_df = bounding_box_to_edge_distance(
        objects_boxes_df=labels_df, objects_edges_df=boundaries_df
    )
    assert distance_df.loc[0, "crosses_boundary"]
    assert distance_df.loc[0, "distance"] == 0

    # does not cross boundary, just touches edge
    query2 = shapely.box(5, 5, 15, 10).bounds
    template2 = shapely.box(0, 0, 15, 14).bounds
    labels_df = pd.DataFrame(
        data={
            "bbox-0": [query2[1]],
            "bbox-2": [query2[3]],
            "bbox-1": [query2[0]],
            "bbox-3": [query2[2]],
        }
    )
    boundaries_df = pd.DataFrame(
        data={
            "bbox-0": [template2[1]],
            "bbox-2": [template2[3]],
            "bbox-1": [template2[0]],
            "bbox-3": [template2[2]],
        }
    )
    distance_df = bounding_box_to_edge_distance(
        objects_boxes_df=labels_df, objects_edges_df=boundaries_df
    )
    assert not distance_df.loc[0, "crosses_boundary"]
    assert distance_df.loc[0, "distance"] == 0


@pytest.mark.features
def test_fish_spots(experiment_c_A1_102_cells):
    pytest.importorskip("ufish")
    image = read_image(
        f"{DATA_DIR}/experimentC/input/10X_c1-SBS-1/10X_c1-SBS-1_A1_Tile-102.sbs.tif"
    )
    image = image.squeeze().transpose(*("y", "x", "c")).data
    cells = experiment_c_A1_102_cells.squeeze().data
    cells = cells[500:550, 500:550]
    image = image[500:550, 500:550]
    unique_labels = np.unique(cells)
    unique_labels = unique_labels[unique_labels != 0]
    results = spot_count(
        c=[1],
        intensity_threshold=0.06,
        channel_names=["DAPI", "FISH"],
        unique_labels=unique_labels,
        label_image=cells,
        intensity_image=image,
        min_peak_distance=3,
        radius=3,
    )

    np.testing.assert_almost_equal(
        results["Spots_Count_FISH"], np.array([0, 0, 0, 0, 10, 1, 0, 0, 0, 0, 1])
    )


def _regionprops_objects(label_image: np.ndarray) -> pd.DataFrame:
    """Expected find_objects output computed with skimage regionprops."""
    rows = {}
    for r in regionprops(label_image):
        rows[r.label] = {
            "AreaShape_BoundingBoxMinimum_Y": r.bbox[0],
            "AreaShape_BoundingBoxMaximum_Y": r.bbox[2],
            "AreaShape_BoundingBoxMinimum_X": r.bbox[1],
            "AreaShape_BoundingBoxMaximum_X": r.bbox[3],
            "AreaShape_Center_Y": r.centroid[0],
            "AreaShape_Center_X": r.centroid[1],
            "AreaShape_Area": r.area,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def _synthetic_labels(dtype) -> np.ndarray:
    from skimage.segmentation import expand_labels

    rng = np.random.default_rng(0)
    label_image = np.zeros((300, 340), dtype=dtype)
    pts = rng.integers(0, 200, (60, 2))
    seeds = np.zeros_like(label_image)
    # label ids much larger than the number of objects, in random order
    seeds[pts[:, 0], pts[:, 1]] = rng.permutation(60) * 1000 + 40_000
    label_image[:200, :200] = expand_labels(seeds, 8)[:200, :200]
    label_image[210:290, 20:300] = 7  # spans several chunks in x
    label_image[64:128, 256:320] = 9  # exactly fills a 64 x 64 chunk
    # disconnected label: pieces in different chunks, one touching a chunk edge
    label_image[250:260, 310:320] = 11
    label_image[230:240, 330:340] = 11
    # disconnected label: pieces on either side of x=256 (a 64 px chunk edge), neither
    # touching it
    label_image[10:20, 250:255] = 13
    label_image[10:20, 262:270] = 13
    label_image[295:300, 335:340] = 12  # image corner
    # rows 200-209 and the area right of x=200 above row 64 are background, so
    # several chunks contain no objects
    return label_image


@pytest.mark.features
@pytest.mark.parametrize("dtype", [np.uint16, np.uint32, np.int64])
@pytest.mark.parametrize("chunks", [(-1, -1), (64, 64), (50, 70), (7, 9)])
@pytest.mark.parametrize("split_out", [1, 2])
@pytest.mark.parametrize("max_strip_pixels", [None, 1000])
def test_find_objects_matches_regionprops(
    dtype, chunks, split_out, max_strip_pixels, monkeypatch
):
    if max_strip_pixels is not None:
        # measure blocks in strips of a few rows
        monkeypatch.setattr(
            "scallops.features.find_objects._MAX_STRIP_PIXELS", max_strip_pixels
        )
    label_image = _synthetic_labels(dtype)
    expected = _regionprops_objects(label_image)
    result = find_objects(
        da.from_array(label_image, chunks=chunks), split_out=split_out
    )
    assert result.npartitions == split_out
    result = result.compute()
    assert result.index.is_unique
    assert result.index.dtype == label_image.dtype
    assert list(result.columns) == list(expected.columns)
    result = result.sort_index()
    np.testing.assert_array_equal(result.index.values, expected.index.values)
    for column in expected.columns:
        np.testing.assert_allclose(
            result[column].to_numpy(),
            expected[column].to_numpy(),
            rtol=1e-12,
            err_msg=column,
        )
    for column in result.columns[result.columns.str.contains("BoundingBox")]:
        assert result[column].dtype == np.int64, column
    assert result["AreaShape_Area"].dtype == expected["AreaShape_Area"].dtype


@pytest.mark.features
def test_find_objects_numpy_and_zarr():
    from scallops.features.find_objects import _agg_objects, _find_objects

    label_image = _synthetic_labels(np.uint32)
    expected = find_objects(da.from_array(label_image, chunks=64)).compute()
    expected = expected.sort_index()

    numpy_result = find_objects(label_image)
    assert isinstance(numpy_result, pd.DataFrame)
    pd.testing.assert_frame_equal(numpy_result.sort_index(), expected)

    z = zarr.create_array(
        zarr.storage.MemoryStore(),
        shape=label_image.shape,
        chunks=(64, 64),
        dtype=label_image.dtype,
    )
    z[:] = label_image
    zarr_result = _agg_objects(_find_objects(z)).compute()
    pd.testing.assert_frame_equal(zarr_result.sort_index(), expected)


@pytest.mark.features
@pytest.mark.parametrize(
    "shape,chunks",
    [((128, 128), (-1, -1)), ((128, 128), (64, 64)), ((0, 10), (5, 5)), ((0, 0), 1)],
)
def test_find_objects_empty(shape, chunks):
    label_image = np.zeros(shape, dtype=np.uint32)
    result = find_objects(da.from_array(label_image, chunks=chunks)).compute()
    assert len(result) == 0
    assert result.index.dtype == np.uint32
    assert list(result.columns) == list(
        _regionprops_objects(_synthetic_labels(np.uint32)).columns
    )
    assert (result.dtypes[result.columns.str.contains("BoundingBox")] == np.int64).all()
    assert (
        result.dtypes[~result.columns.str.contains("BoundingBox")] == np.float64
    ).all()
