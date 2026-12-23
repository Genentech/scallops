"""
pooled_if_sbs: Pooled In-Situ Sequencing (pooled SBS) Module

This module defines a Python script or module for running a pooled in-situ sequencing (SBS) pipeline
in the context of single-cell analysis. The pipeline involves various stages such as spot detection,
reads calling, and merging of single-cell sequencing (SCS) and phenotype data.

"""

import argparse
import inspect
import itertools
import json
import logging
import os
import re
from collections.abc import Callable, Sequence
from typing import Any, Literal, cast

import anndata
import dask
import dask.array as da
import dask.dataframe as dd
import fsspec
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import xarray as xr
import zarr
from dask.delayed import Delayed, delayed
from numpy.typing import NDArray
from skimage.segmentation import expand_labels

from scallops.cli.util import (
    ImageTuple,
    _create_dask_client,
    _create_default_dask_config,
    _dask_workers_threads,
    cli_metadata,
    find_label_group,
    load_json,
)
from scallops.envir import SCALLOPS_BASE_ORDER
from scallops.features.constants import _metadata_columns_whitelist_str
from scallops.io import (
    _add_suffix,
    _create_subset_function,
    _dd_to_parquet,
    _get_fs_protocol,
    _images2fov,
    _pd_to_parquet,
    _set_up_experiment,
    is_anndata,
    is_parquet_file,
    write_anndata_zarr,
)
from scallops.reads import (
    MIXTURE_BARCODE_DEFAULTS,
    _encode_barcodes,
    _label_lookup,
    apply_channel_crosstalk_matrix,
    assign_barcodes_to_labels,
    barcode_n_unique_bases,
    barcode_to_prefix,
    channel_crosstalk_matrix,
    correct_mismatches,
    decode_max,
    decode_mixture,
    decode_polar,
    decode_se,
    filter_low_complexity_reads,
    merge_sbs_phenotype,
    peaks_to_bases,
)
from scallops.spots import (
    _default_decoys,
    _find_peaks_deep,
    _spaced_decoys,
    find_peaks,
    max_filter,
    normalize_base_intensities,
    peak_thresholds_from_bases,
    peak_thresholds_from_reads,
    select_threshold_from_decoys,
    std,
    thresholds_from_decoys,
    transform_log,
)
from scallops.utils import _fix_json
from scallops.xr import _z_projection
from scallops.zarr_io import (
    _get_fs,
    _get_sep,
    _get_store_path,
    _write_zarr_image,
    open_ome_zarr,
    read_ome_zarr_array,
)

logger = logging.getLogger("scallops")


def _peaks_to_bases(
    maxed: xr.DataArray,
    peaks: dd.DataFrame,
    labels: NDArray | da.Array,
    labels_only: bool,
    bases: list[str],
    read_chunk_size: int | Literal["auto"] | None,
) -> xr.DataArray:
    bases_array = peaks_to_bases(
        maxed=maxed,
        peaks=peaks,
        labels=labels,
        labels_only=labels_only,
        bases=bases,
        read_chunk_size=read_chunk_size,
    )

    reorder_bases = os.environ.get(SCALLOPS_BASE_ORDER)
    if reorder_bases is not None:
        bases = reorder_bases.split(",")
        bases_array = bases_array.sel(c=bases)  # match order for median correction ties
        bases_array = bases_array.assign_coords(
            t=np.arange(1, 1 + len(bases_array.t))
        )  # match do not preserve t values
    return bases_array


def spot_detection_pipeline(
    image_tuple: ImageTuple,
    iss_channels: list[int],
    output: str,
    max_filter_width: int,
    sigma_log: float | list[float],
    z_index: int | Literal["max"],
    save_keys: Sequence[str] = ("max", "log", "std", "peaks"),
    cycles: None | list[int] = None,
    percentile_min: float | None = None,
    percentile_max: float | None = None,
    eps: float = 1e-20,
    force: bool = False,
    peak_neighborhood_size: int = 5,
    chunks: tuple[int, int] | None = None,
    no_version: bool = False,
    spot_detection_method: Literal["log", "spotiflow", "u-fish", "piscis"] = "log",
    spot_detection_n_cycles: int | None = None,
    expected_cycles: int | None = None,
) -> list[Delayed]:
    """Run the spot detection pipeline.

    This function processes a set of images, performs spot detection, and saves the
    results to disk.

    :param image_tuple: A tuple containing information about the images.
    :param iss_channels: List of channel indices used for ISS sequencing.
    :param max_filter_width: Maximum filter width used in spot detection.
    :param z_index: Either 'max' or z-index
    :param sigma_log: Sigma (or sigmas) of the Laplacian-of-Gaussian filter. With
        several values, peaks at different sigmas within 1 pixel are merged (see
        :func:`~scallops.spots.find_peaks`); deep-learning methods take one value.
    :param save_keys: List of keys specifying which results to save.
    :param cycles: Optional list of cycle indices to process.
    :param percentile_min: Minimum percentile for normalization
    :param percentile_max: Maximum percentile for normalization
    :param eps: Small value added to the denominator for normalization
    :param force: Whether to overwrite existing output
    :param chunks: Tuple specifying chunking size for ISS image.
    :param peak_neighborhood_size: Peak neighborhood size (LoG method only)
    :param no_version: Whether to skip version/CLI information in output.
    :param spot_detection_method: Spot detection method to use.
    :param spot_detection_n_cycles: Number of cycles to use for spot detection.
    :param expected_cycles: Expected number of cycles present.
    """
    _, file_list, metadata = image_tuple
    image_key = metadata["id"]
    output_fs = fsspec.url_to_fs(output)[0]
    output_sep = output_fs.sep
    output = output.rstrip(output_sep)
    points_path = f"{output}{output_sep}points"
    points_protocol = _get_fs_protocol(output_fs)
    if points_protocol != "file":
        points_path = f"{points_protocol}://{points_path}"
    peaks_path = f"{points_path}{output_sep}{image_key}-peaks.parquet"

    if not force:
        if is_parquet_file(peaks_path):
            logger.info(f"Skipping spot detection for {image_key}")
            return []
    root = open_ome_zarr(output, mode="a")
    image = _images2fov(file_list, metadata, dask=True)
    image = _z_projection(image, z_index)
    if expected_cycles is not None:
        assert expected_cycles == image.sizes["t"], (
            f"Expected {expected_cycles} cycles, got {image.sizes['t']}"
        )
    if cycles is not None:
        image = image.isel(t=cycles)
    image_metadata = metadata["group_metadata"]["group"]
    match_ops_image_scale = os.environ.get("SCALLOPS_IMAGE_SCALE") == "1"
    if not match_ops_image_scale:
        image = image.isel(c=iss_channels)
    image = (
        image.chunk({"y": chunks[0], "x": chunks[1], "t": "auto", "c": "auto"})
        if chunks is not None
        else image.chunk({"t": "auto", "c": "auto"})
    )
    logger.info(f"Running spot detection for {image_key}.")
    if percentile_min is not None or percentile_max is not None:
        image.data = normalize_base_intensities(
            image.data, pmin=percentile_min, pmax=percentile_max, eps=eps
        )

    cycles_spot_detection = (
        None if spot_detection_n_cycles is None else np.arange(spot_detection_n_cycles)
    )
    sigma_log_array = np.array(sigma_log)
    if sigma_log_array.ndim == 0:
        sigma_log_array = np.expand_dims(sigma_log_array, 0)
    # repeated sigmas would give a non-unique sigma coordinate
    sigma_log_array = pd.unique(sigma_log_array)
    deep_image = None
    if spot_detection_method != "log":
        if len(sigma_log_array) > 1:
            raise ValueError(
                f"Spot detection method {spot_detection_method} takes one --sigma-log "
                "value (for the `max` image the reads are measured on)"
            )
        deep_image = image.isel(c=iss_channels) if match_ops_image_scale else image
        if cycles_spot_detection is not None:
            deep_image = deep_image.isel(t=cycles_spot_detection)
    # transform_log works in float; convert once rather than once per sigma
    image = image.copy(data=image.data.astype(float))
    loged_list = []
    maxed_list = []
    std_arr_list = []
    for sigma in sigma_log_array:
        if match_ops_image_scale:
            # include DAPI channel to match ops rescaling
            loged = transform_log(image, sigma=sigma)
            loged = loged.isel(c=iss_channels)
        else:
            loged = transform_log(image, sigma=sigma)

        maxed = max_filter(loged, max_filter_width)
        std_arr = std(
            loged.isel(t=cycles_spot_detection)
            if cycles_spot_detection is not None
            else loged
        )
        loged_list.append(loged)
        maxed_list.append(maxed)
        std_arr_list.append(std_arr)
    loged = xr.concat(loged_list, dim="sigma") if len(loged_list) > 1 else loged_list[0]
    maxed = xr.concat(maxed_list, dim="sigma") if len(maxed_list) > 1 else maxed_list[0]
    std_arr = (
        xr.concat(std_arr_list, dim="sigma")
        if len(std_arr_list) > 1
        else std_arr_list[0]
    )
    if spot_detection_method != "log":
        assert deep_image is not None
        # the reads are measured on `max`, as with the LoG method
        peaks = _find_peaks_deep(deep_image, method=spot_detection_method)
    else:
        # with several sigmas, find_peaks merges a spot found at several sigmas into one
        # peak, at the sigma with the highest value
        peaks = find_peaks(std_arr, peak_neighborhood_size)
    dask_delayed: list = []
    compute = False
    metadata = cli_metadata() if not no_version else dict()
    metadata["image_metadata"] = image_metadata
    if "log" in save_keys and loged is not None:
        loged.attrs.update(metadata)

        dask_delayed.append(
            _write_zarr_image(
                name=f"{image_key}-log",
                root=root,
                image=loged,
                compute=compute,
                zarr_format="zarr",
            )
        )
    else:
        del loged
    if "std" in save_keys and std_arr is not None:
        std_arr.attrs.update(metadata)
        dask_delayed.append(
            _write_zarr_image(
                name=f"{image_key}-std",
                root=root,
                image=std_arr,
                compute=compute,
            )
        )
    else:
        del std_arr
    if "max" in save_keys and maxed is not None:
        maxed.attrs.update(metadata)
        dask_delayed.append(
            _write_zarr_image(
                name=f"{image_key}-max",
                root=root,
                image=maxed,
                compute=compute,
                zarr_format="zarr",
            )
        )
    else:
        del maxed
    if "peaks" in save_keys:
        output_fs.makedirs(points_path, exist_ok=True)

        if output_fs.exists(peaks_path):
            output_fs.rm(peaks_path, recursive=True)

        dask_delayed.append(
            _dd_to_parquet(
                peaks,
                peaks_path,
                compute=compute,
                custom_metadata=dict(scallops=json.dumps(metadata)),
            )
        )
    if not compute and len(dask_delayed) > 0:
        dask.compute(*dask_delayed)
    return []


def _fix_cycles(sbs_cycles):
    """Fix or adjust SBS cycle numbering to ensure proper indexing.

    :param sbs_cycles: List of SBS cycles.
    :return: Adjusted list of SBS cycles.
    """
    if isinstance(sbs_cycles[0], str):
        sbs_cycles = np.arange(1, len(sbs_cycles) + 1)
    else:
        # copy so callers' arrays (possibly read-only, e.g. xarray index values)
        # are never mutated
        sbs_cycles = np.asarray(sbs_cycles)
        if sbs_cycles[0] == 0:
            # assume cycle numbering starts at 0 instead of 1
            sbs_cycles = sbs_cycles + 1
    logger.info(
        f"Timepoint indices (0-based): {', '.join([str(t - 1) for t in sbs_cycles])}"
    )
    return sbs_cycles


def _merged_to_matrix(
    merged_df: pd.DataFrame | dd.DataFrame,
    phenotype_paths: list[str],
    feature_names: list[str],
    feature_columns: list[list[str]],
    name: str,
    format: Literal["anndata", "xarray"] = "anndata",
) -> xr.DataArray | anndata.AnnData:
    assert format in {"anndata", "xarray"}
    if isinstance(merged_df, dd.DataFrame):
        merged_df = merged_df.compute()
    logger.info(f"Merging {len(merged_df):,} labels.")

    @delayed
    def read_values(url, index, columns):
        df = pd.read_parquet(url, columns=columns)
        values = df.values
        if index is not None:
            indices = index.get_indexer_for(df.index)
            keep = indices != -1
            values = values[keep]
            indices = indices[keep]
            aligned_values = np.full((len(index), values.shape[1]), np.nan)
            aligned_values[indices] = values
            return aligned_values
        return values.astype(np.float64, copy=False)

    arrays = []
    index_delayed = delayed(merged_df.index)
    for i in range(len(phenotype_paths)):
        url = phenotype_paths[i]
        columns = feature_columns[i]
        if len(columns) > 0:
            array = read_values(url, index_delayed, columns)
            arrays.append(
                da.from_delayed(
                    array,
                    shape=(len(merged_df.index), len(columns)),
                    dtype=np.float64,
                )
            )
    data = da.concatenate(arrays, axis=1).rechunk(("auto", "auto"))
    rename = dict()
    _replace_chars = " |-"
    for c in merged_df.columns:
        new_name = re.sub(_replace_chars, "_", c)
        if c != new_name:
            rename[c] = new_name
    if len(rename) > 0:
        merged_df = merged_df.rename(columns=rename)
    if format == "xarray":
        coords = dict(label=merged_df.index, feature=feature_names)
        for c in merged_df.columns:
            if c not in (
                "barcode_Q_0",
                "barcode_Q_1",
            ):  # FIXME need to specify encoding for zarr
                coords[c] = ("label", merged_df[c].values)
        return xr.DataArray(
            name=name, data=data, dims=["label", "feature"], coords=coords
        )
    else:
        obs = merged_df.reset_index(names="label")
        obs.index = obs.index.astype(str)
        for c in obs.columns:
            if pd.api.types.is_object_dtype(obs[c]):
                # to save with anndata. Missing values stay missing with pandas >= 3;
                # with pandas < 3, astype(str) turns them into the strings "nan" (NaN)
                # or "None" (None)
                if pd.api.types.infer_dtype(obs[c], skipna=True) == "boolean":
                    obs[c] = obs[c].astype("boolean")  # e.g. bools with NaN
                else:
                    obs[c] = obs[c].astype(str)
        return anndata.AnnData(obs=obs, var=pd.DataFrame(index=feature_names), X=data)


def _rename_unique(columns, unique_values, prefix):
    rename = dict()
    replace_chars = " |-"
    for value in columns:
        new_value = value
        new_value = re.sub(replace_chars, "_", new_value)
        if value in unique_values:
            new_value = f"{value}_{prefix}"
            if new_value in unique_values:
                counter = 0
                new_value = f"{value}_{prefix}_{counter}"
                while new_value in unique_values:
                    counter += 1
                    new_value = f"{value}_{prefix}_{counter}"

        if value != new_value:
            rename[value] = new_value

    return rename


def merge_sbs_phenotype_pipeline(
    image_key: str,
    sbs_path: str | None,
    phenotype_paths: list[str],
    phenotype_suffix: list[str] | None,
    df_barcode: pd.DataFrame | None,
    output_dir: str,
    sbs_prefix: str | None = None,
    barcode_prefix: str | None = None,
    join_sbs: Literal["left", "right", "inner", "outer", "cross"] = "inner",
    join_phenotype: Literal["left", "right", "inner", "outer", "cross"] = "inner",
    force: bool = False,
    no_version: bool = False,
    output_format: Literal["parquet", "zarr"] = "parquet",
):
    """Merge pooled SBS (labels output from reads) and phenotype data.

    :param image_key: Image identifier.
    :param sbs_path: SBS label assignments path in Parquet format.
    :param phenotype_paths: List of parquet paths containing phenotype data.
    :param phenotype_suffix: List of suffixes for phenotype columns.
    :param df_barcode: DataFrame containing barcode information.
    :param output_dir: Directory to save the merged results.
    :param sbs_prefix: Optional prefix for SBS columns.
    :param barcode_prefix: Optional prefix for barcode columns.
    :param join_sbs: Type of join to perform for SBS data.
    :param join_phenotype: Type of join to perform for phenotype data.
    :param force: Force overwriting of existing results.
    :param no_version: Whether to skip version/CLI information in output.
    :param output_format: Output file format.
    """

    output_file = f"{output_dir}{image_key}.{output_format}"
    if not force and (
        (output_format == "parquet" and is_parquet_file(output_file))
        or (output_format == "zarr" and is_anndata(output_file))
    ):
        logger.info(f"Skipping merge for {image_key}")
        return []
    paths_and_suffixes = []
    for i in range(len(phenotype_paths)):
        path = phenotype_paths[i]
        if phenotype_suffix is not None:
            path += f" ({phenotype_suffix[i]})"
        paths_and_suffixes.append(path)
    logger.info(f"Running merge for {image_key} with {', '.join(paths_and_suffixes)}.")
    image_metadata = None
    sbs_cycles = None
    unique_columns = set()
    sbs_columns = []
    df_labels = None
    if df_barcode is not None:
        unique_columns.update(df_barcode.columns.tolist())
    if sbs_path is not None:
        fs, sbs_path_ = fsspec.core.url_to_fs(sbs_path)
        iss_dataset = pq.ParquetDataset(sbs_path_, filesystem=fs)

        if b"scallops" in iss_dataset.schema.metadata:
            iss_meta = json.loads(iss_dataset.schema.metadata[b"scallops"])
            sbs_cycles = iss_meta.get("sbs_cycles")
            if sbs_cycles is not None:
                sbs_cycles = _fix_cycles(sbs_cycles)
            image_metadata = iss_meta.get("image_metadata")
        df_labels = dd.read_parquet(sbs_path)
        if "label" in df_labels.columns:
            df_labels = df_labels.set_index("label")
        if sbs_cycles is None and df_barcode is not None:
            sbs_cycles = df_labels[["barcode_0"]].head()["barcode_0"].str.len().max()
            logger.info(f"ISS cycle metadata not found. Assuming {sbs_cycles} cycles.")
            sbs_cycles = np.arange(1, sbs_cycles + 1)
        sbs_columns = df_labels.columns.tolist()
        unique_columns.update(sbs_columns)
    df_phenotypes = []
    # can have duplicate columns if features is called in multiple batches

    feature_names = []
    metadata_columns = []
    feature_columns = []  # used to read in subset of columns when merging to zarr
    # df_labels has 'mismatch', 'barcode_Q_mean', 'barcode_Q_min', 'barcode_peak', 'barcode_count', 'barcode_0', ...

    prefixes = []

    for i in range(len(phenotype_paths)):
        df = dd.read_parquet(phenotype_paths[i])
        _metadata_cols = df.columns[
            df.columns.str.contains(_metadata_columns_whitelist_str)
        ].tolist()
        _feature_cols = df.columns[
            ~df.columns.str.contains(_metadata_columns_whitelist_str)
        ].tolist()
        metadata_columns.append(_metadata_cols)
        feature_columns.append(_feature_cols)
        if phenotype_suffix is not None:
            df.columns = df.columns + phenotype_suffix[i]

        prefix = phenotype_paths[i].split("/")[-3]
        prefixes.append(prefix)

        if output_format == "zarr":  # read index and metadata
            if len(_metadata_cols) > 0:
                df = df.drop(_metadata_cols, axis=1)
            feature_names_i = df.columns.tolist()
            rename_features = _rename_unique(
                feature_names_i, unique_columns, prefixes[i]
            )
            for key in rename_features:
                feature_names_i[feature_names_i.index(key)] = rename_features[key]
            df = dd.read_parquet(phenotype_paths[i], columns=_metadata_cols)
            feature_names += feature_names_i
            unique_columns.update(feature_names_i)

        rename_cols = _rename_unique(df.columns, unique_columns, prefixes[i])
        if len(rename_cols) > 0:
            df = df.rename(columns=rename_cols)
        df_phenotypes.append(df)
        unique_columns.update(df.columns.tolist())

    df_labels, df_phenotypes = dask.compute(df_labels, df_phenotypes)
    df_phenotype = None
    if len(df_phenotypes) > 1:
        if isinstance(df_phenotypes[0], dd.DataFrame):
            df_phenotype = dd.concat(df_phenotypes, axis=1, join=join_phenotype)
        else:
            df_phenotype = pd.concat(df_phenotypes, axis=1, join=join_phenotype)
    elif len(df_phenotypes) == 1:
        df_phenotype = df_phenotypes[0]
    if df_phenotype is not None:
        assert not df_phenotype.columns.has_duplicates, (
            f"Duplicate columns: {', '.join(df_phenotype.columns[df_phenotype.columns.duplicated()].to_list())}"
        )
    if df_labels is not None and df_phenotype is not None and df_barcode is not None:
        # set from metadata or inferred from barcodes whenever df_barcode is given
        assert sbs_cycles is not None
        merged_df = merge_sbs_phenotype(
            df_labels=df_labels,
            df_phenotype=df_phenotype,
            df_barcode=df_barcode,
            sbs_cycles=sbs_cycles,
            how=join_sbs,
            barcode_prefix=barcode_prefix,
        )
    elif df_labels is not None and df_phenotype is not None:
        merged_df = df_labels.join(df_phenotype, how=join_sbs)
    elif df_phenotype is not None:
        merged_df = df_phenotype
    else:
        raise ValueError("Nothing to merge")
    if sbs_prefix:
        rename_sbs = {
            col: sbs_prefix + col for col in sbs_columns if col in merged_df.columns
        }
        if len(rename_sbs) > 0:
            merged_df = merged_df.rename(columns=rename_sbs)
    assert not merged_df.columns.has_duplicates, (
        f"Duplicate columns: {', '.join(merged_df.columns[merged_df.columns.duplicated()].to_list())}"
    )
    unique_columns.update(merged_df.columns.tolist())
    if image_metadata is not None:
        for col in image_metadata.keys():
            value = image_metadata[col]
            if col in unique_columns:
                counter = 0
                renamed_col = col + "_" + str(counter)
                while renamed_col in unique_columns:
                    counter += 1
                    renamed_col = col + "_" + str(counter)
                col = renamed_col
            unique_columns.add(col)
            merged_df[col] = value

    metadata = {}
    if not no_version:
        metadata.update(cli_metadata())
    if output_format == "zarr":
        data = _merged_to_matrix(
            merged_df=merged_df,
            phenotype_paths=phenotype_paths,
            feature_names=feature_names,
            feature_columns=feature_columns,
            name=image_key,
        )
        data.uns["scallops"] = _fix_json(metadata)
        write_anndata_zarr(data, output_file)

    elif isinstance(merged_df, pd.DataFrame):
        _pd_to_parquet(merged_df, output_file, metadata)


def _find_phenotype_paths(
    phenotype_paths, phenotype_filesystems, phenotype_suffix, image_key
):
    _phenotype_paths = []
    _phenotype_suffix = []

    for i in range(len(phenotype_paths)):
        # match */A1-*.parquet and */A1.parquet
        sep = phenotype_filesystems[i].sep
        matches = phenotype_filesystems[i].glob(
            f"{phenotype_paths[i]}{sep}*{sep}{image_key}-*.parquet"
        ) + phenotype_filesystems[i].glob(
            f"{phenotype_paths[i]}{sep}*{sep}{image_key}.parquet"
        )

        if len(matches) == 0:
            # match A1-*.parquet and A1.parquet
            matches = phenotype_filesystems[i].glob(
                f"{phenotype_paths[i]}{sep}{image_key}-*.parquet"
            ) + phenotype_filesystems[i].glob(
                f"{phenotype_paths[i]}{sep}{image_key}.parquet"
            )

        for x in matches:
            _phenotype_paths.append(phenotype_filesystems[i].unstrip_protocol(x))
            if phenotype_suffix is not None:
                _phenotype_suffix.append(phenotype_suffix[i])
    return _phenotype_paths, _phenotype_suffix


def merge_main(arguments: argparse.Namespace):
    """Merge single-cell sequencing (SCS) and phenotype data.

    This function reads SCS and phenotype data, performs a merge, and saves the results.

    :param arguments: argparse namespace containing command-line arguments.
    """
    sbs = arguments.sbs
    dask_server_url = arguments.client

    dask_cluster_parameters = (
        load_json(arguments.dask_cluster) if arguments.dask_cluster is not None else {}
    )
    if dask_server_url is None and arguments.dask_cluster is None:
        dask_cluster_parameters = _dask_workers_threads()
    phenotype_paths = arguments.phenotype
    output_dir = arguments.output
    output_format = arguments.format
    join_phenotype = arguments.join_phenotype
    phenotype_suffix = arguments.phenotype_suffix
    sbs_prefix = arguments.sbs_prefix
    barcode_prefix = arguments.barcode_prefix
    if phenotype_suffix is not None:
        assert len(phenotype_paths) == len(phenotype_suffix), (
            "Length of phenotype and suffix must match"
        )
    join_sbs = arguments.join_sbs
    subset = arguments.subset
    force = arguments.force
    no_version = arguments.no_version

    df_barcode = (
        pd.read_csv(arguments.barcodes) if arguments.barcodes is not None else None
    )
    barcode_column = arguments.barcode_col
    if df_barcode is not None and barcode_column != "barcode":
        rename = dict()
        rename[barcode_column] = "barcode"
        df_barcode = df_barcode.rename(rename, axis=1)
    if df_barcode is not None:
        assert "barcode" in df_barcode.columns, (
            f"`barcode` column not found in {arguments.barcodes}"
        )
    phenotype_filesystems = []
    if len(set(phenotype_paths)) != len(phenotype_paths):
        raise ValueError("Duplicate phenotype paths")
    for i in range(len(phenotype_paths)):
        phenotype_fs, _ = fsspec.core.url_to_fs(phenotype_paths[i])
        phenotype_paths[i] = phenotype_paths[i].rstrip(phenotype_fs.sep)
        phenotype_filesystems.append(phenotype_fs)
    paths = []

    if subset is not None:
        subset = _create_subset_function(subset)
    if sbs is not None:
        sbs_fs, _ = fsspec.core.url_to_fs(sbs)
        sbs = sbs.rstrip(sbs_fs.sep)
        sbs_matches = sbs_fs.glob(sbs + sbs_fs.sep + "*.parquet")
        sbs_matches = [sbs_fs.unstrip_protocol(m) for m in sbs_matches]
        for sbs_path in sbs_matches:
            name = os.path.splitext(os.path.basename(sbs_path))[0]
            if not name.startswith("."):  # ignore hidden files
                image_key, _ = os.path.splitext(name)
                if subset is None or subset(image_key):
                    _phenotype_paths, _phenotype_suffix = _find_phenotype_paths(
                        phenotype_paths,
                        phenotype_filesystems,
                        phenotype_suffix,
                        image_key,
                    )
                    if len(_phenotype_paths) > 0:
                        paths.append(
                            (
                                image_key,
                                sbs_path,
                                _phenotype_paths,
                                _phenotype_suffix
                                if phenotype_suffix is not None
                                else None,
                            )
                        )

    output_fs, _ = fsspec.core.url_to_fs(output_dir)
    output_dir = output_dir.rstrip(output_fs.sep)
    output_fs.makedirs(output_dir, exist_ok=True)
    if len(paths) == 0:
        logger.warning("No files found to merge")
    else:
        with (
            _create_default_dask_config(),
            _create_dask_client(dask_server_url, **dask_cluster_parameters),
        ):
            for path in paths:
                image_key, sbs_path, phenotype_paths, phenotype_suffix = path
                merge_sbs_phenotype_pipeline(
                    image_key=image_key,
                    sbs_path=sbs_path,
                    phenotype_paths=phenotype_paths,
                    phenotype_suffix=phenotype_suffix,
                    df_barcode=df_barcode,
                    output_dir=output_dir + output_fs.sep,
                    sbs_prefix=sbs_prefix,
                    barcode_prefix=barcode_prefix,
                    join_sbs=join_sbs,
                    join_phenotype=join_phenotype,
                    force=force,
                    output_format=output_format,
                    no_version=no_version,
                )


def spot_detect_main(arguments: argparse.Namespace):
    """Run spot detection pipeline.

    This function reads images, performs spot detection, and saves the results to disk.

    :param arguments: argparse namespace containing command-line arguments.
    """

    images = arguments.images
    z_index = arguments.z_index
    image_pattern = arguments.image_pattern
    max_filter_width = arguments.max_filter_width
    sigma_log = arguments.sigma_log
    group_by = arguments.groupby
    channels = arguments.channels
    peak_neighborhood_size = arguments.peak_neighborhood_size
    output = arguments.output
    cycles = arguments.cycles
    spot_detection_method = arguments.spot_detection_method
    spot_detection_n_cycles = arguments.spot_detection_n_cycles
    eps = 1e-20
    percentile_min = arguments.percentile_min
    percentile_max = arguments.percentile_max
    optional_save = arguments.save
    force = arguments.force
    subset = arguments.subset
    expected_cycles = arguments.expected_cycles
    dask_server_url = arguments.client
    dask_cluster_parameters = (
        load_json(arguments.dask_cluster) if arguments.dask_cluster is not None else {}
    )
    if dask_server_url is None and arguments.dask_cluster is None:
        dask_cluster_parameters = _dask_workers_threads()
    save_keys = ["peaks", "max"]
    if optional_save is not None:
        save_keys += list(optional_save)
    chunks = arguments.chunks
    no_version = arguments.no_version

    if chunks is not None:
        chunks = (chunks, chunks)

    output = _add_suffix(output, ".zarr")
    exp_gen = _set_up_experiment(images, image_pattern, group_by, subset=subset)
    with (
        _create_default_dask_config(),
        _create_dask_client(dask_server_url, **dask_cluster_parameters),
    ):
        delayed_results = []
        for img in exp_gen:
            delayed_results += spot_detection_pipeline(
                img,
                iss_channels=channels,
                output=output,
                z_index=z_index,
                max_filter_width=max_filter_width,
                sigma_log=sigma_log,
                save_keys=save_keys,
                cycles=cycles,
                eps=eps,
                percentile_min=percentile_min,
                percentile_max=percentile_max,
                chunks=chunks,
                peak_neighborhood_size=peak_neighborhood_size,
                force=force,
                no_version=no_version,
                spot_detection_method=spot_detection_method,
                spot_detection_n_cycles=spot_detection_n_cycles,
                expected_cycles=expected_cycles,
            )
        if len(delayed_results) > 0:
            dask.compute(*delayed_results)


def _validate_encoding(
    encoding: list[tuple[str, tuple[int, ...]]], n_channels: int, decoder: str
) -> None:
    """Check an encoding from ``--encoding`` before processing any image.

    :param encoding: ``(base, bits)`` pairs, one bit per channel.
    :param n_channels: Number of channels (length of ``--bases``).
    :param decoder: Decoder name; "max" needs every base to fire at most one channel,
        and "polar" does too unless there are 2 channels.
    """
    base_labels = [base for base, _ in encoding]
    if any(len(base) != 1 for base in base_labels):
        raise ValueError(f"Bases must be single characters, got {base_labels}")
    if len(set(base_labels)) != len(base_labels):
        raise ValueError(f"Duplicate bases in encoding: {base_labels}")
    for base, bits in encoding:
        if len(bits) != n_channels:
            raise ValueError(
                f"Encoding for {base} has {len(bits)} bits, but there are "
                f"{n_channels} channels in --bases"
            )
    if sum(sum(bits) == 0 for _, bits in encoding) > 1:
        raise ValueError(
            "At most one base may fire no channel: bases with no signal cannot be told "
            "apart"
        )
    if len(set(bits for _, bits in encoding)) != len(encoding):
        raise ValueError("Bases in the encoding must fire different channels")
    if decoder == "max":
        if any(sum(bits) > 1 for _, bits in encoding):
            raise ValueError(
                "The max decoder needs every base to fire at most one channel; use "
                "--decoder mixture, se, or polar"
            )
        if any(sum(column) == 0 for column in zip(*(bits for _, bits in encoding))):
            raise ValueError("The max decoder needs a base for every channel")
    if decoder == "polar" and n_channels != 2:
        if any(sum(bits) > 1 for _, bits in encoding):
            raise ValueError(
                "The polar decoder supports bases that fire several channels only with "
                "2 channels; use --decoder mixture or se"
            )


def _decode_reads(
    spots: xr.DataArray,
    barcodes: pd.DataFrame,
    decoder: Literal["max", "mixture", "polar", "se"],
    encoding: list[tuple[str, tuple[int, ...]]] | None = None,
    dark_base_threshold: float = 0.2,
    mixture_kwargs: dict | None = None,
) -> pd.DataFrame | dd.DataFrame:
    """Call reads with the given decoder.

    :param spots: Intensities (read, t, c).
    :param barcodes: Barcodes with column ``barcode``.
    :param decoder: "max", "mixture", "polar", or "se".
    :param encoding: ``(base, bits)`` pairs giving the channels each base fires.
        None means each channel is the base named by ``spots.c``.
    :param dark_base_threshold: For "max", call the base that fires no channel when
        every channel is below this fraction of the spot's maximum intensity.
    :param mixture_kwargs: For "mixture", keywords passed to
        :func:`~scallops.reads.decode_mixture` (fit settings).
    :return: The reads data frame.
    """
    if decoder == "max":
        thresholded_bases = None
        if encoding is not None:
            _validate_encoding(encoding, n_channels=spots.sizes["c"], decoder=decoder)
            # name each channel after the base that fires it
            channel_bases = [""] * spots.sizes["c"]
            for base, bits in encoding:
                if sum(bits) == 1:
                    channel_bases[bits.index(1)] = base
                else:
                    thresholded_bases = [
                        dict(
                            base=base,
                            channels=list(range(spots.sizes["c"])),
                            direction="<",
                            threshold=dark_base_threshold,
                        )
                    ]
            spots = spots.assign_coords(c=channel_bases)
        return decode_max(spots, barcodes=barcodes, thresholded_bases=thresholded_bases)
    decode_funcs: dict[str, Callable[..., pd.DataFrame | dd.DataFrame]] = dict(
        mixture=decode_mixture, polar=decode_polar, se=decode_se
    )
    if decoder not in decode_funcs:
        raise ValueError(f"Unknown decoder: {decoder}")
    kwargs = dict(mixture_kwargs or {}) if decoder == "mixture" else {}
    if encoding is not None:
        kwargs["encoding"] = np.array([bits for _, bits in encoding], dtype=float)
        kwargs["base_labels"] = [base for base, _ in encoding]
    return decode_funcs[decoder](spots, barcodes=barcodes, **kwargs)


def reads_pipeline(
    image_key: str,
    spots_root: zarr.Group,
    label_groups: list[zarr.Group],
    barcodes_file: str,
    file_separator: str,
    threshold_peaks: float | str | None,
    threshold_peaks_crosstalk_correction: float | str | None,
    output_dir: str,
    save_keys: list[str],
    crosstalk_correction_method: Literal["median", "li_and_speed", "none"],
    crosstalk_correction_by_t: bool,
    crosstalk_correction_method_args: dict,
    bases: list[str],
    label_name: str,
    n_mismatches: int | None = None,
    labels_only: bool = False,
    force: bool = False,
    expand_labels_distance: int | None = None,
    no_version: bool = False,
    barcode_column: str = "barcode",
    read_filter: float | None = None,
    crosstalk_n_reads: int = 500000,
    read_chunk_size: int | Literal["auto"] | None = "auto",
    crosstalk_min_unique_bases: int = 1,
    decoder: Literal["max", "mixture", "polar", "se"] = "max",
    encoding: list[tuple[str, tuple[int, ...]]] | None = None,
    dark_base_threshold: float = 0.2,
    mixture_kwargs: dict | None = None,
    threshold_peaks_method: Literal["quality", "decoy"] | None = None,
    max_false_match_rate: float | None = None,
    false_match_rate_criterion: Literal["local", "overall"] = "local",
    decoy_threshold_reads: Literal["corrected", "exact"] = "corrected",
    mismatch_method: Literal["hamming", "likelihood"] = "hamming",
    likelihood_decoys: str | Sequence[str] = "far",
    hotspot_factor: float | None = 10.0,
    likelihood_estimation_decoys: str | Sequence[str] | None = None,
    min_decoy_margin: float | Literal["auto"] | None = None,
    min_q_mean: Literal["auto"] | None = None,
    max_false_match_rate_corrected: float = 0.05,
    likelihood_correction: bool = True,
):
    """Run the reads pipeline.

    This function processes spot detection results and generates reads data.

    :param image_key: Unique identifier for the image.
    :param spots_root: Root group containing spot detection results.
    :param label_groups: Root groups containing labels data.
    :param barcodes_file: Path to the barcodes file.
    :param file_separator: Separator used in file paths.
    :param threshold_peaks: Single threshold or list of thresholds for spot detection. Alternatively
        a valid query ("peak >= peak.quantile(0.1)")
    :param threshold_peaks_crosstalk_correction: Threshold for crosstalk correction. Alternatively a
        valid query ("peak >= peak.quantile(0.1)")
    :param crosstalk_correction_method_args: Additional arguments for crosstalk correction
    :param crosstalk_correction_by_t: Do crosstalk correction on every cycle instead of together
    :param output_dir: Directory where the output will be saved.
    :param save_keys: List of keys specifying which data to save.
    :param crosstalk_correction_method: Method for crosstalk correction.
    :param bases: List of bases.
    :param label_name: Name of the label.
    :param n_mismatches: Correct reads with less than or equal to number of mismatches in whitelist
    :param labels_only: Call reads in labels only
    :param force: Whether to overwrite existing output
    :param expand_labels_distance: Expand labels in label image by distance pixels
        without overlapping
    :param no_version: Whether to skip version/CLI information in output.
    :param barcode_column: Column name of barcode
    :param read_filter: Filter reads by quality score before assigning reads to labels.
    :param crosstalk_n_reads: Number of reads to sample for `auto` crosstalk correction. Use -1
        to include all reads.
    :param read_chunk_size: Number of reads per chunk for parallel processing, or
        "auto" to choose from the number of reads and dask worker threads. Use None or
        <= 0 for a single chunk.
    :param crosstalk_min_unique_bases: Exclude reads from crosstalk estimation whose
        called bases take fewer than this many distinct values across cycles.
    :param decoder: Base calling method: "max" (:func:`~scallops.reads.decode_max`),
        "mixture" (:func:`~scallops.reads.decode_mixture`), "polar"
        (:func:`~scallops.reads.decode_polar`), or "se"
        (:func:`~scallops.reads.decode_se`).
    :param encoding: ``(base, bits)`` pairs giving the channels each base fires, one
        bit per channel (e.g. ``[("A", (1, 1)), ("G", (0, 0)), ...]``). None means each
        channel is its base in `bases`.
    :param dark_base_threshold: For the "max" decoder, call the base that fires no
        channel in a cycle when every channel is below this fraction of the spot's
        maximum intensity across all cycles.
    :param mixture_kwargs: For the "mixture" decoder, fit settings passed to
        :func:`~scallops.reads.decode_mixture`; recorded in the output metadata as
        ``mixture_fit``.
    :param threshold_peaks_method: How `threshold_peaks="auto"` is chosen: "quality"
        (:func:`~scallops.spots.peak_thresholds_from_reads`, from quality scores) or
        "decoy" (:func:`~scallops.spots.thresholds_from_decoys`, from the
        estimated rate of chance matches to the barcode library). Default: "quality"
        for the "max" decoder, "decoy" for the others, whose quality scores are capped
        at the Q cutoff the "quality" method uses.
    :param max_false_match_rate: For the "decoy" method, the largest acceptable
        estimated share of barcode matches that are false (see
        :func:`~scallops.spots.select_threshold_from_decoys`).
    :param false_match_rate_criterion: For the "decoy" method, "local" or "overall"
        (see :func:`~scallops.spots.select_threshold_from_decoys`).
    :param decoy_threshold_reads: For the "decoy" method with `n_mismatches`:
        "corrected" (default) chooses the threshold from the reads after mismatch
        correction, "exact" from exact library matches only (as without correction);
        reads corrected to the library are kept above the threshold either way.  The
        estimated false match rates recorded are then those of the exact matches.
    :param mismatch_method: With `n_mismatches`, "hamming" (default) corrects calls
        with :func:`~scallops.reads.correct_mismatches`; "likelihood" (mixture
        decoder only, `n_mismatches` 1 or 2) decodes them against the library and decoys by the posteriors
        of their bases (``library_mismatches`` in
        :func:`~scallops.reads.decode_mixture`), and chooses the decoy threshold from
        exact matches.  ``false_match_rate`` in the metadata is then that of the
        exact matches kept; ``false_match_rate_corrected`` estimates the reads
        decoded to the library from those decoded to its decoys, and
        ``false_match_rate_kept`` all library matches kept.
    :param hotspot_factor: With "likelihood", drop decoded reads of barcodes
        (library or decoys) that collect more than this many times the decoded reads
        their exact matches predict (see :func:`_hotspot_barcodes`); ``None`` or 0
        keeps them.  Such barcodes sit near a recurring junk read.  The reads table keeps
        all reads, with a ``hotspot`` column.
    :param likelihood_decoys: With "likelihood", the decoys added to decoding:
        "far" (default; :func:`~scallops.spots._default_decoys`), further than
        `n_mismatches` from every library barcode; "spaced"
        (:func:`~scallops.spots._spaced_decoys`), with as many library barcodes near
        them as library barcodes have, which estimate the false share of decoded
        reads more closely but take more reads from the library; or precomputed
        decoys, as a file (see :func:`_read_decoys`) or a sequence of barcodes.
    :param likelihood_estimation_decoys: With "likelihood", decoys added to decoding
        to estimate the false share of decoded reads, in place of
        `likelihood_decoys` (which then only compete in decoding): "spaced", a fixed
        random quarter of :func:`~scallops.spots._spaced_decoys` (see
        :func:`_estimation_decoys`), a file or a sequence of barcodes.  ``None``
        (default): `likelihood_decoys` estimate it.  They are scored like library
        barcodes in ``library_decoy_margin`` (``library_estimation_decoys`` in
        :func:`~scallops.reads.decode_mixture`), whose margin is then over
        `likelihood_decoys` only.
    :param min_decoy_margin: With "likelihood", assign only reads whose
        ``library_decoy_margin`` is at least this; "auto" chooses it with the peak
        threshold (jointly with `threshold_peaks` "auto", else at its fixed value)
        by :func:`_decoy_margin_thresholds` and :func:`_select_decoy_margin` on the
        exact matches, estimating false matches from `likelihood_estimation_decoys`
        ("spaced" if None), at `max_false_match_rate` (default 0.01).  ``None``: no
        margin cutoff.
    :param min_q_mean: "auto" (needs `min_decoy_margin` "auto") also chooses
        ``Q_mean`` cutoffs from the held-out decoys: one for exact matches, jointly
        with the peak and margin cutoffs, and one for reads decoding changed
        (:func:`_corrected_q_mean_cuts`), whose estimated false match rate must be at
        most `max_false_match_rate_corrected`.  ``None``: no ``Q_mean`` cutoffs
        (beyond `read_filter`).
    :param max_false_match_rate_corrected: With `min_q_mean` "auto", the largest
        estimated false match rate (95% upper bound) of the decoded reads kept.
    :param likelihood_correction: With "likelihood", assign reads whose call decoding
        changed (corrected reads) to labels.  ``False`` still decodes within
        `n_mismatches` (giving each read its margins) but assigns only exact calls;
        the reads table keeps the decoded calls.
    """
    # checked before the spots are gathered and the model fit
    if mismatch_method == "likelihood":
        _check_likelihood_options(decoder, n_mismatches)
    if min_decoy_margin is not None:
        if mismatch_method != "likelihood":
            raise ValueError("min_decoy_margin needs mismatch_method='likelihood'")
        if min_decoy_margin == "auto":
            if not _margin_peaks_supported(threshold_peaks):
                raise ValueError(
                    "min_decoy_margin='auto' needs threshold_peaks 'auto', 'none', "
                    f"None or a number, got {threshold_peaks!r}"
                )
            if likelihood_estimation_decoys is None:
                likelihood_estimation_decoys = "spaced"
                logger.info(
                    "--min-decoy-margin auto: estimating false matches from held-out "
                    "spaced decoys (--likelihood-estimation-decoys spaced)."
                )
    if min_q_mean is not None:
        if min_q_mean != "auto":
            raise ValueError(f"min_q_mean must be 'auto' or None, got {min_q_mean!r}")
        if min_decoy_margin != "auto" and (
            threshold_peaks != "auto"
            or mismatch_method == "likelihood"
            or _resolve_threshold_peaks_method(threshold_peaks_method, decoder)
            != "decoy"
        ):
            raise ValueError(
                "min_q_mean='auto' needs min_decoy_margin='auto', or threshold_peaks "
                "'auto' with the decoy method (without likelihood decoding)"
            )
        if not 0 < max_false_match_rate_corrected <= 1:
            raise ValueError(
                "max_false_match_rate_corrected must be in (0, 1], got "
                f"{max_false_match_rate_corrected}"
            )
    if not likelihood_correction and mismatch_method != "likelihood":
        raise ValueError(
            "likelihood_correction=False needs mismatch_method='likelihood'"
        )
    _check_hotspot_factor(hotspot_factor, "hotspot_factor")

    if not force:
        # outputs are written together, so skip only if all of them are complete
        output_files = [
            f"{output_dir}{file_separator}{key}{file_separator}{image_key}.parquet"
            for key in ("reads", "labels", "bases")
            if key in save_keys
        ]
        if all(is_parquet_file(f) for f in output_files):
            logger.info(f"Skipping reads for {image_key}")
            return

    df_barcode = pd.read_csv(barcodes_file)

    if barcode_column != "barcode":
        rename = dict()
        rename[barcode_column] = "barcode"
        df_barcode = df_barcode.rename(rename, axis=1)
    assert "barcode" in df_barcode.columns, (
        f"`barcode` column not found in {barcodes_file}"
    )

    logger.info(f"Running reads for {image_key}")
    spots_sep = _get_sep(spots_root)
    points_path = f"{_get_store_path(spots_root).rstrip(spots_sep)}{spots_sep}points"
    spots_protocol = _get_fs_protocol(_get_fs(spots_root))
    if spots_protocol != "file":
        points_path = f"{spots_protocol}://{points_path}"
    points_path = f"{points_path}/{image_key}-peaks.parquet"
    peaks = dd.read_parquet(points_path)
    maxed = read_ome_zarr_array(spots_root["images"][image_key + "-max"], dask=True)
    labels = read_ome_zarr_array(
        find_label_group(label_groups, f"{image_key}-{label_name}"), dask=True
    ).data
    if expand_labels_distance is not None and expand_labels_distance > 0:
        labels = labels.compute()
        labels = expand_labels(labels, distance=expand_labels_distance)
    iss_cycles = maxed.coords["t"].values
    iss_cycles = _fix_cycles(iss_cycles)
    df_barcode["barcode"] = df_barcode["barcode"].apply(
        barcode_to_prefix, args=(iss_cycles,)
    )
    output_dir = output_dir + file_separator
    crosstalk_method = cast(
        Literal["median", "li_and_speed", "none"], crosstalk_correction_method.lower()
    )
    if encoding is not None:
        if any(len(bits) != maxed.sizes["c"] for _, bits in encoding):
            raise ValueError(
                f"Each encoding entry needs one bit per channel ({maxed.sizes['c']})"
            )
        if crosstalk_method != "none" and any(sum(bits) > 1 for _, bits in encoding):
            logger.warning(
                "Crosstalk correction is not supported for encodings with bases that "
                "fire several channels; skipping it."
            )
            crosstalk_method = "none"
    max_unique_bases = min(len(iss_cycles), maxed.sizes["c"])
    if (
        crosstalk_method != "none"
        and threshold_peaks_crosstalk_correction is not None
        and crosstalk_min_unique_bases > max_unique_bases
    ):
        raise ValueError(
            f"`crosstalk_min_unique_bases` ({crosstalk_min_unique_bases}) is greater "
            f"than the maximum possible number of unique bases ({max_unique_bases}) for "
            f"{len(iss_cycles)} cycles and {maxed.sizes['c']} channels."
        )

    bases_array_reads = _peaks_to_bases(
        maxed=maxed,
        peaks=peaks,
        labels=labels,
        labels_only=labels_only,
        bases=bases,
        read_chunk_size=read_chunk_size,
    )

    # gathering spot intensities reads the whole `max` image; persist so the threshold,
    # crosstalk, and output steps below don't each read it again
    bases_array_reads = bases_array_reads.persist()
    logger.info(
        f"{bases_array_reads.sizes['read']:,} spots{' in labels' if labels_only else ''}."
    )
    bases_dataset = xr.Dataset()
    bases_dataset["intensity"] = bases_array_reads
    crosstalk_bases_array = bases_array_reads

    iss_cycles = maxed.coords["t"].values
    custom_metadata: dict[str, Any] = dict(
        scallops=dict(sbs_cycles=iss_cycles.tolist())
    )
    w = None
    if not labels_only:
        crosstalk_bases_array = crosstalk_bases_array.query(dict(read="label>0"))
    correct_crosstalk = (
        crosstalk_method != "none" and threshold_peaks_crosstalk_correction is not None
    )
    if correct_crosstalk and crosstalk_min_unique_bases > 1:
        whitelist_low_complexity = (
            barcode_n_unique_bases(df_barcode["barcode"]) < crosstalk_min_unique_bases
        ).mean()
        if whitelist_low_complexity > 0:
            logger.warning(
                f"{whitelist_low_complexity:.1%} of barcodes have fewer than "
                f"{crosstalk_min_unique_bases} unique bases in the "
                f"{len(iss_cycles)} sequenced cycles; their reads are also excluded "
                f"from crosstalk correction."
            )
        n_reads_before = crosstalk_bases_array.sizes["read"]
        crosstalk_bases_array = filter_low_complexity_reads(
            crosstalk_bases_array, min_unique_bases=crosstalk_min_unique_bases
        )
        logger.info(
            f"Removed {n_reads_before - crosstalk_bases_array.sizes['read']:,} of "
            f"{n_reads_before:,} spots with fewer than {crosstalk_min_unique_bases} "
            f"unique bases from crosstalk correction."
        )
        if crosstalk_bases_array.sizes["read"] == 0:
            logger.warning(
                f"No spots with at least {crosstalk_min_unique_bases} unique bases; "
                f"skipping crosstalk correction."
            )
            correct_crosstalk = False
        else:
            custom_metadata["scallops"]["crosstalk_min_unique_bases"] = (
                crosstalk_min_unique_bases
            )
    if correct_crosstalk:
        assert crosstalk_method != "none"
        assert threshold_peaks_crosstalk_correction is not None
        if isinstance(threshold_peaks_crosstalk_correction, float):
            crosstalk_bases_array = crosstalk_bases_array.query(
                dict(read=f"peak>{threshold_peaks_crosstalk_correction}")
            )
        elif isinstance(threshold_peaks_crosstalk_correction, str):
            if threshold_peaks_crosstalk_correction == "auto":
                threshold_peaks_crosstalk_correction_df = peak_thresholds_from_bases(
                    bases_array=crosstalk_bases_array,
                    n_reads=crosstalk_n_reads,
                    # always remove zero entropy reads when choosing the threshold;
                    # skip if crosstalk_bases_array was already filtered above
                    min_unique_bases=(None if crosstalk_min_unique_bases >= 2 else 2),
                )
                threshold_peaks_crosstalk_correction = (
                    threshold_peaks_crosstalk_correction_df.iloc[0]["threshold"]
                )
                if np.isnan(threshold_peaks_crosstalk_correction):
                    logger.warning(
                        "No spots to compute threshold peaks for crosstalk correction."
                    )
                    crosstalk_bases_array = crosstalk_bases_array.isel(read=slice(0, 0))
                else:
                    logger.info(
                        f"Threshold peaks crosstalk correction: {threshold_peaks_crosstalk_correction:.2f}."
                    )
                    crosstalk_bases_array = crosstalk_bases_array.query(
                        dict(read=f"peak>{threshold_peaks_crosstalk_correction}")
                    )

                threshold_peaks_crosstalk_correction_df.to_parquet(
                    f"{output_dir}spots{file_separator}{image_key}-peak-crosstalk.parquet",
                    index=False,
                )
            elif threshold_peaks_crosstalk_correction != "none":
                crosstalk_bases_array = crosstalk_bases_array.query(
                    dict(read=threshold_peaks_crosstalk_correction)
                )

        logger.info(
            f"{crosstalk_bases_array.sizes['read']:,} spots in labels for crosstalk"
            f" correction."
        )
        if crosstalk_bases_array.sizes["read"] == 0:
            logger.warning("No spots for crosstalk correction; skipping.")
            custom_metadata["scallops"].pop("crosstalk_min_unique_bases", None)
        else:
            custom_metadata["scallops"]["threshold_peaks_crosstalk_correction"] = (
                threshold_peaks_crosstalk_correction
            )
            w = channel_crosstalk_matrix(
                crosstalk_bases_array,
                method=crosstalk_method,
                by_t=crosstalk_correction_by_t,
                **crosstalk_correction_method_args,
            )
            if isinstance(w, da.Array):
                w = w.compute()
                logger.info("Computed crosstalk matrix.")

            bases_array_reads = apply_channel_crosstalk_matrix(bases_array_reads, w)

            if "bases" in save_keys:
                bases_dataset["corrected_intensity"] = bases_array_reads
    if os.environ.get("SCALLOPS_IMAGE_SCALE") == "1":
        bases_array_reads = bases_array_reads.astype(int)

    custom_metadata["scallops"]["decoder"] = decoder
    if encoding is not None:
        custom_metadata["scallops"]["encoding"] = {
            base: "".join(str(b) for b in bits) for base, bits in encoding
        }
        if decoder == "max" and any(sum(bits) == 0 for _, bits in encoding):
            custom_metadata["scallops"]["dark_base_threshold"] = dark_base_threshold
    if decoder == "mixture" and mixture_kwargs:
        custom_metadata["scallops"]["mixture_fit"] = {
            k: list(v) if isinstance(v, tuple) else v for k, v in mixture_kwargs.items()
        }
    likelihood = mismatch_method == "likelihood"
    estimation_decoys: NDArray | None = None
    # the fit settings used, after "auto" and "search" are resolved
    fit_info: dict[str, Any] = {}
    decode_kwargs = (
        dict(mixture_kwargs or {}, fit_info=fit_info) if decoder == "mixture" else None
    )
    if likelihood:
        assert n_mismatches is not None  # likelihood needs n_mismatches
        # only the barcodes reads can be decoded to (decode_mixture drops the
        # others); decoys built from others would be the wrong length or bases, and
        # both would skew the false match rates estimated from the decoys
        library = _decodable_library(
            df_barcode["barcode"],
            (
                [base for base, _ in encoding]
                if encoding is not None
                else list(bases_array_reads.coords["c"].values)
            ),
            len(iss_cycles),
        )
        likelihood_library = library
        # as many decoys as library barcodes, spaced like the library, so that they
        # collect decoded reads as library barcodes do; reads decoded to them are
        # false matches.  The far more numerous decoys used to choose the threshold
        # from exact matches would each collect fewer reads, and crowd out library
        # candidates.
        likelihood_decoys_array, decoys_name = _likelihood_decoys(
            likelihood_decoys, library, n_mismatches, barcode_column
        )
        custom_metadata["scallops"]["n_library_decoys"] = len(likelihood_decoys_array)
        custom_metadata["scallops"]["library_decoys"] = decoys_name
        # the decoys whose decoded reads estimate the false share of decoded reads
        rate_decoys = decode_decoys = likelihood_decoys_array
        estimation_decoys = None  # decoded, but scored like the library in the margin
        if likelihood_estimation_decoys is not None:
            estimation = _estimation_decoys(
                likelihood_estimation_decoys, library, barcode_column
            )
            if estimation is not None:
                rate_decoys, estimation_name = estimation
                # the decoding decoys only compete; none doubles as an estimation decoy
                likelihood_decoys_array = likelihood_decoys_array[
                    ~np.isin(likelihood_decoys_array, rate_decoys)
                ]
                decode_decoys = likelihood_decoys_array
                estimation_decoys = rate_decoys
                custom_metadata["scallops"].update(
                    n_library_decoys=len(likelihood_decoys_array),
                    library_estimation_decoys=estimation_name,
                    n_library_estimation_decoys=len(rate_decoys),
                )
                logger.info(
                    f"Estimating the false share of decoded reads from "
                    f"{len(rate_decoys):,} decoys ({estimation_name}), decoded with "
                    f"{len(likelihood_decoys_array):,} more ({decoys_name})."
                )
        decode_kwargs = dict(
            decode_kwargs or {},
            library_mismatches=n_mismatches,
            library_decoys=decode_decoys,
            library_estimation_decoys=estimation_decoys,
        )
        if min_decoy_margin == "auto" and estimation_decoys is None:
            raise ValueError(
                "--min-decoy-margin auto needs held-out decoys, but the library "
                "leaves no room for spaced ones; pass --likelihood-estimation-decoys "
                "a file of decoys"
            )
        custom_metadata["scallops"]["mismatch_method"] = "likelihood"
        decoy_threshold_reads = "exact"
    df_reads = _decode_reads(
        bases_array_reads,
        barcodes=df_barcode,
        decoder=decoder,
        encoding=encoding,
        dark_base_threshold=dark_base_threshold,
        mixture_kwargs=decode_kwargs,
    )
    if fit_info:
        custom_metadata["scallops"]["mixture_fit_used"] = fit_info

    df_reads_uncorrected = df_reads
    if likelihood and "barcode_uncorrected" in df_reads.columns:
        df_reads_uncorrected = df_reads.assign(
            barcode=df_reads["barcode"].where(
                df_reads["barcode_uncorrected"].isna(), df_reads["barcode_uncorrected"]
            )
        )
    # passed to both correct_mismatches and thresholds_from_decoys, so the decoy
    # estimate sees the same library matches as the reads the threshold filters
    delta_mismatches = 1
    false_match_rate = np.nan  # of the exact matches kept, with the decoy threshold
    if n_mismatches is not None and n_mismatches > 0 and not likelihood:
        df_reads = correct_mismatches(
            reads=df_reads,
            barcodes=df_barcode,
            n_mismatches=n_mismatches,
            delta_mismatches=delta_mismatches,
        )
    reads_to_labels_query = ["(label > 0)"]
    if read_filter is not None:
        reads_to_labels_query.append(f"(Q_mean >= {read_filter})")
    barcode_matches_reads_to_labels_filter = (
        os.environ.get("SCALLOPS_BARCODES_TO_LABELS_NO_FILTER", "") != "1"
    )
    if barcode_matches_reads_to_labels_filter:
        if "barcode_match" in df_reads.columns:
            reads_to_labels_query.append("barcode_match")
        else:
            logger.warning(
                "`barcode_match` column not found in reads - including both matches "
                "and mismatches"
            )
    threshold_peaks_method = _resolve_threshold_peaks_method(
        threshold_peaks_method, decoder
    )
    # reads assigned to labels need library_decoy_margin >= margin_cut
    margin_cut: float | None = (
        float(min_decoy_margin)
        if min_decoy_margin is not None and min_decoy_margin != "auto"
        else None
    )
    # Q_mean cutoffs for exact matches and for reads decoding changed (min_q_mean)
    q_mean_exact: float | None = None
    q_mean_corrected: float | None = None
    if min_decoy_margin == "auto":
        assert estimation_decoys is not None  # checked before decoding
        if max_false_match_rate is None:
            max_false_match_rate = 0.01
        exact_query = [q for q in reads_to_labels_query if q != "barcode_match"]
        exact_reads = df_reads.query(" & ".join(exact_query))
        exact_reads = exact_reads[exact_reads["barcode_uncorrected"].isna()][
            ["barcode", "peak", "library_decoy_margin"]
            + (["Q_mean"] if min_q_mean == "auto" else [])
        ]
        if isinstance(exact_reads, dd.DataFrame):
            exact_reads = exact_reads.compute()
        if threshold_peaks == "auto":
            peak_cuts = None  # chosen with the margin
        elif threshold_peaks is None or threshold_peaks == "none":
            peak_cuts = [-np.inf]
        else:
            peak_cuts = [float(threshold_peaks)]
        margin_grid = _decoy_margin_thresholds(
            exact_reads,
            likelihood_library,
            estimation_decoys,
            peaks=peak_cuts,
            q_means=_Q_MEAN_CUTS if min_q_mean == "auto" else (-np.inf,),
        )
        selected = _select_decoy_margin(margin_grid, max_false_match_rate)
        margin_grid["selected"] = False
        if selected is not None:
            margin_grid.loc[selected.name, "selected"] = True
        if "spots" in save_keys:
            margin_grid.to_parquet(
                f"{output_dir}spots{file_separator}{image_key}-peak-margin-labels.parquet",
                index=False,
            )
        custom_metadata["scallops"].update(
            threshold_peaks_method="decoy_margin",
            max_false_match_rate=max_false_match_rate,
        )
        if selected is None:
            # keep a peak cutoff the user fixed; only a chosen one falls back to none
            threshold_peaks = (
                None if peak_cuts is None or np.isneginf(peak_cuts[0]) else peak_cuts[0]
            )
        else:
            false_match_rate = float(selected["false_match_rate"])
            custom_metadata["scallops"]["false_match_rate"] = false_match_rate
            peak_cut = float(selected["threshold"])
            threshold_peaks = None if np.isneginf(peak_cut) else peak_cut
            if threshold_peaks is not None:
                custom_metadata["scallops"]["threshold_peaks"] = threshold_peaks
            margin_value = float(selected["min_decoy_margin"])
            margin_cut = None if np.isneginf(margin_value) else margin_value
            q_text = ""
            if min_q_mean == "auto":
                q_value = float(selected["min_q_mean"])
                q_mean_exact = None if np.isneginf(q_value) else q_value
                q_text = f", Q_mean >= {q_value:g} (exact matches)"
            logger.info(
                "Peak and decoy margin cutoffs for assigning reads to labels: peak > "
                f"{peak_cut:.4g}, library_decoy_margin >= {margin_value:g}{q_text}; "
                "estimated false match rate of the exact library matches kept "
                f"(held-out decoys): {false_match_rate:.2%} "
                f"({int(selected['library_matches']):,} reads)."
            )
    elif threshold_peaks == "auto" and threshold_peaks_method == "decoy":
        if max_false_match_rate is None:
            max_false_match_rate = (
                0.05 if false_match_rate_criterion == "local" else 0.01
            )
        # decoy matches are needed, so don't filter by barcode_match
        decoy_query = [q for q in reads_to_labels_query if q != "barcode_match"]
        # "exact": the threshold is chosen as without correction, and reads
        # corrected to the library are kept above it as well
        decoy_mismatches = (
            0 if decoy_threshold_reads == "exact" else (n_mismatches or 0)
        )
        q_grid = min_q_mean == "auto"
        peak_thresholds_lower_df = thresholds_from_decoys(
            df_reads_uncorrected.query(" & ".join(decoy_query))[
                ["barcode", "peak"] + (["Q_mean"] if min_q_mean == "auto" else [])
            ],
            barcodes=df_barcode["barcode"],
            n_mismatches=decoy_mismatches,
            delta_mismatches=delta_mismatches,
            filter_column="Q_mean" if q_grid else None,
            filter_thresholds=_Q_MEAN_CUTS[1:] if q_grid else None,
        )
        selected = select_threshold_from_decoys(
            peak_thresholds_lower_df,
            max_false_match_rate=max_false_match_rate,
            criterion=false_match_rate_criterion,
        )
        peak_thresholds_lower_df["selected"] = False
        if selected is not None:
            peak_thresholds_lower_df.loc[selected.name, "selected"] = True
        custom_metadata["scallops"]["threshold_peaks_method"] = "decoy"
        custom_metadata["scallops"]["false_match_rate_criterion"] = (
            false_match_rate_criterion
        )
        custom_metadata["scallops"]["max_false_match_rate"] = max_false_match_rate
        if n_mismatches:
            custom_metadata["scallops"]["decoy_threshold_reads"] = decoy_threshold_reads
            if decoy_threshold_reads == "exact":
                logger.info(
                    "Choosing the peak threshold from exact library matches; the false "
                    "match rates below are theirs, not those of corrected reads."
                )
        peak_thresholds_lower_df.to_parquet(
            f"{output_dir}spots{file_separator}{image_key}-peak-labels.parquet",
            index=False,
        )
        # estimate for the reads kept: at the selected threshold, or with no threshold
        # (the first row, threshold -inf, keeps all reads)
        kept = selected if selected is not None else peak_thresholds_lower_df.iloc[0]
        false_match_rate = kept["false_match_rate"]
        if not np.isnan(false_match_rate):
            custom_metadata["scallops"]["false_match_rate"] = false_match_rate
            which = " of the exact library matches kept" if likelihood else ""
            logger.info(f"Estimated false match rate{which}: {false_match_rate:.2%}.")
        rate_below = kept["false_match_rate_below"]
        if not np.isnan(rate_below):
            custom_metadata["scallops"]["false_match_rate_below"] = rate_below
            logger.info(
                "Estimated false match rate of the library matches discarded by the "
                f"peak threshold: {rate_below:.2%}."
            )
        if min_q_mean == "auto":
            q_cut = None if selected is None else float(selected["filter_threshold"])
            if q_cut is not None and np.isfinite(q_cut):
                # with the decoy path the cut applies to all reads (strict, as in the grid)
                reads_to_labels_query.append(f"(Q_mean > {q_cut})")
                logger.info(
                    f"Q_mean cutoff for assigning reads to labels: > {q_cut:g}."
                )
            custom_metadata["scallops"]["min_q_mean"] = (
                q_cut if q_cut is not None and np.isfinite(q_cut) else "none"
            )
        if selected is None:
            threshold_peaks = None  # select_threshold_from_decoys logged why
        elif np.isneginf(selected["threshold"]):
            logger.info("All reads reach the false match rate; not filtering by peak.")
            threshold_peaks = None
        else:
            threshold_peaks = float(selected["threshold"])
            logger.info(
                f"Threshold peaks for assigning reads to labels: {threshold_peaks:.2f}."
            )
            custom_metadata["scallops"]["threshold_peaks"] = threshold_peaks
    elif threshold_peaks == "auto":
        peak_thresholds_lower_df = peak_thresholds_from_reads(
            df_reads.query(" & ".join(reads_to_labels_query)).compute()
        )
        peak_thresholds_lower_df.to_parquet(
            f"{output_dir}spots{file_separator}{image_key}-peak-labels.parquet",
            index=False,
        )
        threshold_peaks = peak_thresholds_lower_df.iloc[0]["threshold"]
        if np.isnan(threshold_peaks):
            logger.warning(
                "No reads to compute threshold peaks for assigning reads to labels."
            )
            threshold_peaks = None
        else:
            logger.info(
                f"Threshold peaks for assigning reads to labels: {threshold_peaks:.2f}."
            )
            custom_metadata["scallops"]["threshold_peaks"] = threshold_peaks
    if isinstance(threshold_peaks, float):
        reads_to_labels_query.append(f"peak>{threshold_peaks}")
    elif isinstance(threshold_peaks, str) and threshold_peaks != "none":
        reads_to_labels_query.append(threshold_peaks)
    if min_decoy_margin is not None:
        custom_metadata["scallops"]["min_decoy_margin"] = (
            margin_cut if margin_cut is not None else "none"
        )
    if margin_cut is not None:
        # NaN margins (no candidate) pass; reads matching the library always have one
        reads_to_labels_query.append(f"~(library_decoy_margin < {margin_cut})")
    if min_q_mean == "auto":
        custom_metadata["scallops"]["min_q_mean_exact"] = (
            q_mean_exact if q_mean_exact is not None else "none"
        )
    if q_mean_exact is not None:
        # exact matches only: `mismatches` is NaN for calls decoding left unchanged
        reads_to_labels_query.append(f"((mismatches > 0) | (Q_mean >= {q_mean_exact}))")
    if likelihood:
        # reads decoded to the library are estimated from those decoded to its
        # decoys, under any peak threshold; false_match_rate (decoy threshold only)
        # covers the exact matches
        kept_query = [q for q in reads_to_labels_query if q != "barcode_match"]
        kept_reads = df_reads.query(" & ".join(kept_query))[
            ["barcode", "barcode_uncorrected"]
            + (["Q_mean"] if min_q_mean == "auto" else [])
        ]
        if isinstance(kept_reads, dd.DataFrame):
            kept_reads = kept_reads.compute()
        custom_metadata["scallops"]["likelihood_correction"] = likelihood_correction
        if not likelihood_correction:
            # decoding still searched within n_mismatches (margins), but only exact
            # calls are assigned; no corrected reads, so no hotspots or their cutoff
            n_dropped = int(
                (
                    kept_reads["barcode_uncorrected"].notna()
                    & kept_reads["barcode"].astype(str).isin(set(likelihood_library))
                ).sum()
            )
            reads_to_labels_query.append("~(mismatches > 0)")
            kept_reads = kept_reads[kept_reads["barcode_uncorrected"].isna()]
            logger.info(
                f"--no-likelihood-correction: not assigning {n_dropped:,} reads decoded "
                "to the library; only exact calls are assigned."
            )
        if hotspot_factor and likelihood_correction:
            hot, counts = _hotspots(kept_reads, likelihood_library, hotspot_factor)
            n_decoded = counts.pop("n_decoded")
            custom_metadata["scallops"].update(hotspot_factor=hotspot_factor, **counts)
            logger.info(
                f"Hotspots: {counts['n_hotspot_library']:,} library barcodes and "
                f"{counts['n_hotspot_decoys']:,} decoys collect more than "
                f"{hotspot_factor:g}x the decoded reads their exact matches predict; "
                f"dropping their {counts['n_hotspot_reads']:,} decoded library reads "
                f"({counts['n_hotspot_reads'] / max(n_decoded, 1):.1%} of decoded "
                f"library reads) and {counts['n_hotspot_decoy_reads']:,} decoded decoy "
                "reads."
            )
            assert n_mismatches is not None  # likelihood needs n_mismatches
            near = _hot_decoys_near_abundant(
                kept_reads, likelihood_library, hot, n_mismatches
            )
            custom_metadata["scallops"]["n_hotspot_decoys_near_abundant"] = len(near)
            if near:
                examples = ", ".join(
                    f"{decoy} ({guide}, {n:,} exact reads)"
                    for decoy, guide, n in near[:5]
                )
                logger.warning(
                    f"{len(near):,} hotspot decoys are within {n_mismatches} mismatches "
                    "of a library barcode abundant enough to explain their decoded "
                    "reads, so they may hold its misreads rather than junk; dropping "
                    "them lowers the estimated false match rate of decoded reads. "
                    f"E.g. {examples}. Consider --hotspot-factor 0 or "
                    "--likelihood-decoys far."
                )
            is_hot = kept_reads["barcode_uncorrected"].notna() & kept_reads[
                "barcode"
            ].astype(str).isin(hot)
            df_reads = _mark_hotspots(df_reads, hot)
            reads_to_labels_query.append("~hotspot")
            kept_reads = kept_reads[~is_hot]
        # the Q_mean cutoff for decoded reads comes after the hotspots: junk that
        # recurs on a few candidates sits at middling Q_mean, so removing it first
        # lets a lower cutoff meet the rate and keeps more real decoded reads
        if min_q_mean == "auto" and likelihood_correction:
            q_grid = _corrected_q_mean_cuts(
                kept_reads,
                likelihood_library,
                rate_decoys,
                q_means=_Q_MEAN_CUTS_CORRECTED,
            )
            q_mean_corrected = _select_corrected_q_mean(
                q_grid, max_false_match_rate_corrected
            )
            q_grid["selected"] = q_grid["min_q_mean"] == q_mean_corrected
            if "spots" in save_keys:
                q_grid.to_parquet(
                    f"{output_dir}spots{file_separator}{image_key}"
                    "-q-mean-corrected.parquet",
                    index=False,
                )
            custom_metadata["scallops"].update(
                max_false_match_rate_corrected=max_false_match_rate_corrected,
                min_q_mean_corrected=(
                    "none"
                    if np.isneginf(q_mean_corrected)
                    else "all"
                    if np.isposinf(q_mean_corrected)
                    else q_mean_corrected
                ),
            )
            if np.isposinf(q_mean_corrected):
                reads_to_labels_query.append("~(mismatches > 0)")
            elif np.isfinite(q_mean_corrected):
                reads_to_labels_query.append(
                    f"~((mismatches > 0) & (Q_mean < {q_mean_corrected}))"
                )
                logger.info(
                    f"Q_mean cutoff for reads decoded to the library: "
                    f"Q_mean >= {q_mean_corrected:g} (estimated false match rate at "
                    f"most {max_false_match_rate_corrected:.0%}, 95% upper bound)."
                )
            changed = kept_reads["barcode_uncorrected"].notna()
            kept_reads = kept_reads[
                ~changed | (kept_reads["Q_mean"] >= q_mean_corrected)
            ]
        rates = _likelihood_false_match_rates(
            kept_reads, likelihood_library, rate_decoys, false_match_rate
        )
        for key, value in rates.items():
            if not (isinstance(value, float) and np.isnan(value)):  # not JSON
                custom_metadata["scallops"][key] = value

        def _rate(value: float) -> str:
            return "n/a" if np.isnan(value) else f"{value:.2%}"

        n_exact, n_corrected = rates["n_exact"], rates["n_corrected"]
        logger.info(
            "Estimated false match rates of the kept reads: exact library matches "
            f"{_rate(false_match_rate)} ({n_exact:,} reads); decoded to the library "
            f"{_rate(rates['false_match_rate_corrected'])} ({n_corrected:,} reads); "
            f"all library matches {_rate(rates['false_match_rate_kept'])} "
            f"({n_exact + n_corrected:,} reads)."
        )

    df_labels = assign_barcodes_to_labels(
        df_reads.query(" & ".join(reads_to_labels_query))
    )

    delayed_results: list[Any] = []

    points_fs, points_path = fsspec.core.url_to_fs(points_path)
    points_ds = pq.ParquetDataset(points_path, filesystem=points_fs)
    image_metadata = None
    if b"scallops" in points_ds.schema.metadata:
        points_metadata = json.loads(points_ds.schema.metadata[b"scallops"])
        image_metadata = points_metadata.get("image_metadata")
    if image_metadata is not None:
        custom_metadata["scallops"]["image_metadata"] = image_metadata

    if not no_version:
        custom_metadata["scallops"].update(cli_metadata())
    custom_metadata["scallops"] = json.dumps(custom_metadata["scallops"])
    if w is not None and "crosstalk" in save_keys:
        dest = f"{output_dir}crosstalk{file_separator}{image_key}-w.zarr"
        delayed_results.append(
            _write_zarr_image(
                name=None,
                group=None,
                root=open_ome_zarr(dest, mode="w"),
                zarr_format="zarr",
                image=w,
                compute=False,
            )
        )

    if "bases" in save_keys:
        bases_dataset = bases_dataset.unify_chunks()
        df_bases = bases_dataset.to_dask_dataframe()

        delayed_results.append(
            _dd_to_parquet(
                df_bases,
                f"{output_dir}bases{file_separator}{image_key}.parquet",
                compute=False,
                write_index=False,
                custom_metadata=custom_metadata,
            )
        )
        # delayed_results.append(
        #     bases_dataset.to_zarr(
        #         f"{output_dir}bases{file_separator}{image_key}.xzarr", compute=False
        #     )
        # )

    if "reads" in save_keys:
        delayed_results.append(
            _dd_to_parquet(
                df_reads,
                f"{output_dir}reads{file_separator}{image_key}.parquet",
                compute=False,
                write_index=False,
                schema={"Q": pa.list_(pa.float64(), len(iss_cycles))},
                custom_metadata=custom_metadata,
            )
        )

    if "labels" in save_keys:
        delayed_results.append(
            _dd_to_parquet(
                df_labels,
                f"{output_dir}labels{file_separator}{image_key}.parquet",
                compute=False,
                write_index=False,
                schema={
                    "barcode_Q_0": pa.list_(pa.float64(), len(iss_cycles)),
                    "barcode_Q_1": pa.list_(pa.float64(), -1),
                },
                custom_metadata=custom_metadata,
            )
        )

    dask.compute(*delayed_results)
    return delayed_results


def _resolve_threshold_peaks_method(
    method: Literal["quality", "decoy"] | None, decoder: str
) -> Literal["quality", "decoy"]:
    """Return the peak threshold method, defaulting by decoder.

    The "quality" method counts reads with Q_mean >= 60 as good, which is the Q cap of
    the "mixture", "se", and "polar" decoders, so their default is "decoy".

    :param method: Method given by the user, or None for the default.
    :param decoder: Decoder name.
    :return: "quality" or "decoy".
    """
    if method is not None:
        return method
    return "quality" if decoder == "max" else "decoy"


_LIKELIHOOD_DECOY_METHODS = ("far", "spaced")


def _check_hotspot_factor(value: float | None, name: str = "--hotspot-factor") -> None:
    """:raises ValueError: Unless `value` is None, 0 (keep hotspot reads) or a finite
    number of at least 1 (below 1, barcodes with as many decoded reads as their exact
    matches predict would be hotspots)."""
    if value is not None and not (value == 0 or (np.isfinite(value) and value >= 1)):
        raise ValueError(
            f"{name} must be 0 (keep hotspot reads) or a number of at least 1, "
            f"got {value}"
        )


def _read_decoys(path: str, barcode_column: str = "barcode") -> NDArray:
    """Precomputed decoys from a file (a local path or any fsspec URL, such as
    ``s3://``): a CSV with a `barcode_column` (or ``barcode``)
    column, or a single column of barcodes without a header (one per line).

    :raises ValueError: If the file is missing, has several columns and no barcode
        column, or holds no barcodes.
    """
    fs, fs_path = fsspec.core.url_to_fs(path)
    if not fs.exists(fs_path):
        raise ValueError(
            "likelihood decoys must be 'far', 'spaced' or a file of decoys; "
            f"{path!r} is not a file"
        )
    df = pd.read_csv(path, dtype=str)
    for column in dict.fromkeys((barcode_column, "barcode")):
        if column in df.columns:
            values = df[column]
            break
    else:
        if df.shape[1] != 1:
            raise ValueError(
                f"{path}: no {barcode_column!r} column among {list(df.columns)}"
            )
        values = pd.read_csv(path, dtype=str, header=None).iloc[:, 0]
    decoys = np.unique(values.dropna().astype(str).str.strip().to_numpy(dtype=object))
    if len(decoys) == 0:
        raise ValueError(f"{path}: no decoys")
    return decoys


def _check_decoys(decoys: NDArray, library: NDArray, source: str) -> NDArray:
    """Precomputed decoys, checked against the decodable library: the same length,
    made of the library's letters, and none a library barcode.

    :raises ValueError: Otherwise, or if there are none.
    """
    decoys = np.unique(np.asarray(decoys, dtype=object).astype(str)).astype(object)
    if len(decoys) == 0:
        raise ValueError(f"{source}: no decoys")
    length = len(library[0])
    letters = set("".join(library))
    bad = [d for d in decoys if len(d) != length or not set(d) <= letters]
    if bad:
        raise ValueError(
            f"{source}: {len(bad):,} decoys are not {length} long or use letters "
            f"outside the library's ({''.join(sorted(letters))}), e.g. {bad[0]!r}"
        )
    overlap = set(decoys) & set(library)
    if overlap:
        raise ValueError(
            f"{source}: {len(overlap):,} decoys are library barcodes, "
            f"e.g. {sorted(overlap)[0]!r}"
        )
    return decoys


def _likelihood_decoys(
    spec: str | Sequence[str],
    library: NDArray,
    n_mismatches: int,
    barcode_column: str = "barcode",
) -> tuple[NDArray, str]:
    """The decoys for likelihood decoding, and how they were made (for the metadata).

    :param spec: "far" (:func:`~scallops.spots._default_decoys`), "spaced"
        (:func:`~scallops.spots._spaced_decoys`; far decoys, with a warning, if the
        library leaves no room), a file of decoys (:func:`_read_decoys`) or a
        sequence of decoys.  Precomputed decoys are checked with
        :func:`_check_decoys`.
    :param library: The decodable library barcodes.
    :param n_mismatches: Mismatches decoded (for far decoys).
    :param barcode_column: Barcode column of a CSV of decoys.
    """
    if isinstance(spec, str) and spec not in _LIKELIHOOD_DECOY_METHODS:
        decoys = _check_decoys(_read_decoys(spec, barcode_column), library, spec)
        logger.info(f"Likelihood decoding with {len(decoys):,} decoys from {spec}.")
        return decoys, spec
    if not isinstance(spec, str):
        decoys = _check_decoys(spec, library, "likelihood_decoys")
        return decoys, f"{len(decoys)} decoys given"
    if spec == "spaced":
        decoys = _spaced_decoys(library, 0)
        if len(decoys):
            return decoys, "_spaced_decoys(library, 0)"
        logger.warning(
            "No room for decoys spaced like the library; using decoys further than "
            f"{n_mismatches} mismatches from every library barcode."
        )
    return (
        _default_decoys(library, n_mismatches, 0),
        f"_default_decoys(library, {n_mismatches}, 0)",
    )


_ESTIMATION_SPACED_FRACTION = 0.25


def _estimation_decoys(
    spec: str | Sequence[str], library: NDArray, barcode_column: str = "barcode"
) -> tuple[NDArray, str] | None:
    """Decoys that estimate the false share of decoded reads while other decoys
    compete in decoding, and how they were made (for the metadata).

    :param spec: "spaced": a fixed random quarter (seed 0) of
        :func:`~scallops.spots._spaced_decoys`, which collect false calls as library
        barcodes do but, being near library barcodes, also take some of their reads
        (fewer of them take fewer); a file (:func:`_read_decoys`) or a sequence of
        decoys, used as given.
    :return: ``None``, with a warning, if the library leaves no room for spaced
        decoys.
    """
    if isinstance(spec, str) and spec == "spaced":
        decoys = _spaced_decoys(library, 0)
        if len(decoys) == 0:
            logger.warning(
                "No room for decoys spaced like the library; the decoding decoys "
                "estimate the false share of decoded reads."
            )
            return None
        n = max(1, round(_ESTIMATION_SPACED_FRACTION * len(decoys)))
        keep = np.sort(np.random.default_rng(0).permutation(len(decoys))[:n])
        return (
            decoys[keep],
            f"_spaced_decoys(library, 0), {_ESTIMATION_SPACED_FRACTION:.0%} (seed 0)",
        )
    if isinstance(spec, str):
        return _check_decoys(_read_decoys(spec, barcode_column), library, spec), spec
    decoys = _check_decoys(spec, library, "likelihood_estimation_decoys")
    return decoys, f"{len(decoys)} decoys given"


def _value_or(value, default):
    """`value` unless it is None (0 stays 0)."""
    return default if value is None else value


def _mark_hotspots(
    reads: pd.DataFrame | dd.DataFrame, hot: set[str]
) -> pd.DataFrame | dd.DataFrame:
    """``reads`` with a ``hotspot`` column: decoded (``barcode_uncorrected`` set) to a
    barcode in ``hot``.  Works on pandas and dask data frames."""
    hot_list = sorted(hot)
    return reads.assign(
        hotspot=reads["barcode_uncorrected"].notnull()
        & reads["barcode"].astype(str).isin(hot_list)
    )


def _hotspots(
    reads: pd.DataFrame, library: Sequence[str], factor: float
) -> tuple[set[str], dict[str, int]]:
    """Hotspot barcodes (see :func:`_hotspot_barcodes`), and counts.

    :return: The hotspots, library and decoy, and ``n_hotspot_library``,
        ``n_hotspot_reads`` (decoded reads of library hotspots),
        ``n_hotspot_decoys``, ``n_hotspot_decoy_reads`` (decoded reads of decoy
        hotspots) and ``n_decoded`` (decoded library reads).
    """
    hot = _hotspot_barcodes(reads, library, factor)
    library_set = set(library)
    hot_library = {b for b in hot if b in library_set}
    corrected = reads["barcode_uncorrected"].notna()
    barcode = reads["barcode"].astype(str)
    counts = dict(
        n_hotspot_library=len(hot_library),
        n_hotspot_reads=int((corrected & barcode.isin(hot_library)).sum()),
        n_hotspot_decoys=len(hot) - len(hot_library),
        n_hotspot_decoy_reads=int((corrected & barcode.isin(hot - hot_library)).sum()),
        n_decoded=int((corrected & barcode.isin(library_set)).sum()),
    )
    return hot, counts


def _hot_decoys_near_abundant(
    reads: pd.DataFrame,
    library: Sequence[str],
    hot: set[str],
    n_mismatches: int,
) -> list[tuple[str, str, int]]:
    """Hotspot decoys next to a library barcode abundant enough to explain them.

    :func:`_hotspot_barcodes` assumes hotspots come from junk reads; a decoy next to
    an abundant guide may instead collect that guide's misreads, and dropping it
    biases the decoy estimate low.  A decoy is flagged if a library barcode within
    ``n_mismatches`` is expected to have at least as many decoded reads (its exact
    matches times the well's ratio of decoded to exact library reads) as the decoy
    has.

    :param reads: The kept reads, with ``barcode`` and ``barcode_uncorrected``.
    :param library: Library barcodes.
    :param hot: Hotspot barcodes, library and decoy.
    :param n_mismatches: Decoding distance.
    :return: ``(decoy, most abundant such guide, its exact reads)``, most abundant
        guide first.
    """
    library = np.unique(np.asarray(library, dtype=str))
    library_set = set(library)
    decoys = sorted(b for b in hot if b not in library_set)
    if not decoys:
        return []
    barcode = reads["barcode"].astype(str)
    corrected = reads["barcode_uncorrected"].notna()
    exact = barcode[~corrected].value_counts().reindex(library, fill_value=0).to_numpy()
    n_exact = int(exact.sum())
    if n_exact == 0:
        return []
    ratio = int((corrected & barcode.isin(library_set)).sum()) / n_exact
    decoded = barcode[corrected].value_counts()
    length = len(library[0])
    decoys = [d for d in decoys if len(d) == length]
    if not decoys:
        return []
    n_decoded = np.array([decoded.get(d, 0) for d in decoys])
    # only guides that could explain the least-decoded hot decoy are candidates
    candidates = ratio * exact >= max(int(n_decoded.min()), 1)
    if not candidates.any():
        return []
    guides, counts = library[candidates], exact[candidates]
    encoded_guides = _encode_barcodes(guides)
    near = []
    # one decoy at a time: memory stays at one row of guides
    for decoy, encoded, n in zip(decoys, _encode_barcodes(decoys), n_decoded):
        distance = (encoded_guides != encoded).sum(-1)
        within = np.nonzero((distance <= n_mismatches) & (ratio * counts >= n))[0]
        if len(within):
            j = within[np.argmax(counts[within])]
            near.append((decoy, str(guides[j]), int(counts[j])))
    return sorted(near, key=lambda t: -t[2])


def _hotspot_barcodes(
    reads: pd.DataFrame,
    library: Sequence[str],
    factor: float,
    min_reads: int = 20,
) -> set[str]:
    """Barcodes that collect far more decoded reads than their exact matches predict.

    A recurring junk read (e.g. from debris or a systematic artefact) is decoded to
    whichever candidate is nearest, library barcode or decoy, which then collects
    many decoded reads but few exact matches.  A barcode's expected decoded reads are
    its exact matches times the well's ratio of decoded to exact library reads; it is
    a hotspot if it has more than ``max(min_reads, factor * (expected + 1))``
    decoded reads.  Decoys have no true reads, so their exact matches would give them
    a far lower limit than library barcodes, whose true reads hide the same junk:
    dropping decoy reads more readily than library reads would bias the decoy
    estimate of the remaining decoded reads low.  A decoy's exact matches are
    therefore taken to be at least the median library barcode's, so a decoy is a
    hotspot only where a typical library barcode with as many decoded reads would
    be, and the estimate stays fair as long as hotspots come from junk reads.
    Misreads of an abundant guide may still put a neighbouring decoy over the limit;
    :func:`_hot_decoys_near_abundant` finds such decoys, and the CLI warns of them.

    :param reads: The kept reads, with ``barcode`` and ``barcode_uncorrected`` (set
        where decoding changed the call).
    :param library: Library barcodes.
    :param factor: How many times the expected decoded reads make a hotspot.
    :param min_reads: Fewest decoded reads for a hotspot.
    :return: The hotspot barcodes.
    """
    barcode = reads["barcode"].astype(str)
    corrected = reads["barcode_uncorrected"].notna()
    library_set = set(library)
    in_library = barcode.isin(library_set)
    n_exact = int((~corrected & in_library).sum())
    if n_exact == 0:
        return set()
    ratio = int((corrected & in_library).sum()) / n_exact
    exact_counts = barcode[~corrected].value_counts()
    library_median = float(
        exact_counts.reindex(sorted(library_set), fill_value=0).median()
    )
    decoded = barcode[corrected].value_counts()
    exact = exact_counts.reindex(decoded.index, fill_value=0).astype(float)
    is_decoy = ~decoded.index.isin(library_set)
    exact[is_decoy] = np.maximum(exact[is_decoy], library_median)
    limit = np.maximum(min_reads, factor * (ratio * exact + 1))
    return set(decoded.index[decoded.to_numpy() > limit.to_numpy()])


def _likelihood_false_match_rates(
    reads: pd.DataFrame,
    library: Sequence[str],
    decoys: Sequence[str],
    false_match_rate: float,
) -> dict[str, Any]:
    """False match rates of the reads kept after likelihood decoding.

    The decoys added to decoding are as many as and spaced like the library, so a
    read decoded to a library barcode is about as likely to be false as one decoded
    to a decoy is: the false share of the reads decoded to the library is estimated
    as the reads decoded to decoys (scaled by library over decoy barcodes) over
    those decoded to the library.  Combined with ``false_match_rate``, the
    estimate for exact library matches, it gives the rate of all library matches
    kept.

    :param reads: The kept reads (above the peak threshold), with ``barcode`` and
        ``barcode_uncorrected`` (set where decoding changed the call).
    :param library: Library barcodes decoded to.
    :param decoys: Decoys decoded to.
    :param false_match_rate: Estimated false match rate of the exact library
        matches among ``reads``.
    :return: ``n_exact`` (exact library matches), ``n_corrected`` (reads decoded
        to the library), ``n_corrected_decoy``
        (reads decoded to decoys), ``false_match_rate_corrected`` and
        ``false_match_rate_kept`` (NaN without reads to estimate them).
    """
    library_set, decoy_set = set(library), set(decoys)
    barcode = reads["barcode"].astype(str)
    changed = reads["barcode_uncorrected"].notna()
    n_exact = int((~changed & barcode.isin(library_set)).sum())
    n_lib = int((changed & barcode.isin(library_set)).sum())
    n_decoy = int((changed & barcode.isin(decoy_set)).sum())
    # without decoys there is no estimate for reads decoded to the library
    if decoy_set:
        false_corrected = len(library_set) / len(decoy_set) * n_decoy
    else:
        false_corrected = np.nan if n_lib else 0.0
    rate_corrected = (
        min(false_corrected / n_lib, 1.0) if n_lib and decoy_set else np.nan
    )
    false_exact = (
        false_match_rate * n_exact if n_exact and not np.isnan(false_match_rate) else 0
    )
    n_kept = n_exact + n_lib
    rate_kept = (
        min((false_exact + false_corrected) / n_kept, 1.0)
        if n_kept
        and not (n_exact and np.isnan(false_match_rate))
        and not (n_lib and not decoy_set)
        else np.nan
    )
    return dict(
        n_exact=n_exact,
        n_corrected=n_lib,
        n_corrected_decoy=n_decoy,
        false_match_rate_corrected=float(rate_corrected),
        false_match_rate_kept=float(rate_kept),
    )


_DECOY_MARGIN_CUTS = (-np.inf, 0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20)
# Q_mean cutoffs searched by --min-q-mean auto (reads with Q_mean >= cutoff are kept)
_Q_MEAN_CUTS = (-np.inf, 5, 10, 15, 20, 25, 30, 35, 40)
# finer cutoffs for decoded reads: one cutoff over a steep false-rate curve, where a
# coarse step can miss the target rate by a fraction of a percent and drop many reads
_Q_MEAN_CUTS_CORRECTED = (-np.inf, *np.arange(1.0, 41.0))


def _margin_peaks_supported(threshold_peaks: float | str | None) -> bool:
    """Whether ``--min-decoy-margin auto`` can work with ``threshold_peaks``: auto
    (chosen jointly), none, or a number (fixed); not a query."""
    if threshold_peaks is None or isinstance(threshold_peaks, (int, float)):
        return True
    if threshold_peaks in ("auto", "none"):
        return True
    try:
        float(threshold_peaks)
    except ValueError:
        return False
    return True


def _decoy_margin_thresholds(
    reads: pd.DataFrame,
    library: Sequence[str],
    decoys: Sequence[str],
    peaks: Sequence[float] | None = None,
    margins: Sequence[float] = _DECOY_MARGIN_CUTS,
    confidence: float = 0.95,
    q_means: Sequence[float] = (-np.inf,),
) -> pd.DataFrame:
    """Estimated false match rates of exact library matches for a grid of peak,
    target-decoy margin and (optionally) ``Q_mean`` cutoffs, from held-out decoys.

    ``decoys`` are decoded like library barcodes, and their margin is over the same
    competing decoys (``library_estimation_decoys`` in
    :func:`~scallops.reads.decode_mixture`), so at any pair of cutoffs a junk read is
    about as likely to be kept as a decoy match as a library match: the false
    library matches kept are estimated as the decoy matches kept, scaled by library
    over decoy barcodes.  The decoys are not those the margin is measured against,
    which would make the estimate optimistic.

    :param reads: Exact calls (``barcode`` unchanged by decoding), with ``barcode``,
        ``peak`` and ``library_decoy_margin``.  Other reads are ignored.
    :param library: Library barcodes.
    :param decoys: The held-out decoys.
    :param peaks: Peak cutoffs (reads with ``peak > cutoff`` are kept); default
        ``-inf`` and the quantiles 0 to 0.99, in steps of 0.005, of the peaks of the
        library and decoy matches.
    :param margins: Margin cutoffs (reads with ``library_decoy_margin >= cutoff``
        are kept).
    :param confidence: Level of ``false_match_rate_upper``, from a Poisson upper
        bound on the decoy matches.
    :param q_means: ``Q_mean`` cutoffs (reads with ``Q_mean >= cutoff`` are kept;
        ``reads`` then needs ``Q_mean``).  Junk spots called without real signal have
        a low ``Q_mean`` at any peak, so a cutoff on it can let the peak cutoff drop.
        Default: no cutoff.
    :return: One row per combination: ``threshold`` (peak), ``min_decoy_margin``,
        ``min_q_mean``, ``library_matches``, ``decoy_matches``, ``false_match_rate``
        and ``false_match_rate_upper``.
    """
    from scipy.stats import gamma

    library_set, decoy_set = set(map(str, library)), set(map(str, decoys))
    if not decoy_set:
        raise ValueError("No decoys to estimate the false match rate from")
    scale = len(library_set) / len(decoy_set)
    barcode = reads["barcode"].astype(str)
    is_lib = barcode.isin(library_set).to_numpy()
    is_decoy = barcode.isin(decoy_set).to_numpy()
    peak = reads["peak"].to_numpy(dtype=float)
    margin = reads["library_decoy_margin"].to_numpy(dtype=float)
    q_means = np.asarray(q_means, dtype=float)
    if np.isneginf(q_means).all():
        q_mean = np.zeros(len(reads))  # no Q_mean cutoff: the column is not needed
    else:
        q_mean = reads["Q_mean"].to_numpy(dtype=float)
    if peaks is None:
        matched = peak[(is_lib | is_decoy) & np.isfinite(peak)]
        q = (
            np.unique(np.quantile(matched, np.linspace(0, 0.99, 199)))
            if len(matched)
            else np.zeros(0)
        )
        peaks = np.r_[-np.inf, q]
    peaks = np.asarray(peaks, dtype=float)
    rows = []
    for qc, m in itertools.product(q_means, margins):
        # a NaN margin (no candidate) never passes a finite cutoff
        keep = np.ones(len(margin), bool) if np.isneginf(m) else margin >= m
        if not np.isneginf(qc):
            keep &= q_mean >= qc
        lib_peaks = np.sort(peak[is_lib & keep])
        decoy_peaks = np.sort(peak[is_decoy & keep])
        n_lib = len(lib_peaks) - np.searchsorted(lib_peaks, peaks, side="right")
        n_decoy = len(decoy_peaks) - np.searchsorted(decoy_peaks, peaks, side="right")
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = np.where(n_lib > 0, np.minimum(n_decoy * scale / n_lib, 1.0), np.nan)
            upper = np.where(
                n_lib > 0,
                np.minimum(gamma.ppf(confidence, n_decoy + 1) * scale / n_lib, 1.0),
                np.nan,
            )
        rows.append(
            pd.DataFrame(
                dict(
                    threshold=peaks,
                    min_decoy_margin=float(m),
                    min_q_mean=float(qc),
                    library_matches=n_lib,
                    decoy_matches=n_decoy,
                    false_match_rate=rate,
                    false_match_rate_upper=upper,
                )
            )
        )
    return pd.concat(rows, ignore_index=True)


def _select_decoy_margin(
    grid: pd.DataFrame, max_false_match_rate: float
) -> pd.Series | None:
    """The row of :func:`_decoy_margin_thresholds` keeping the most estimated true
    library matches (``library_matches * (1 - false_match_rate)``) among those whose
    ``false_match_rate_upper`` is at most ``max_false_match_rate``; on ties, the
    lowest ``Q_mean`` (if searched), margin and then peak cutoff.  None, with a
    warning, if none qualifies."""
    ok = grid[grid["false_match_rate_upper"] <= max_false_match_rate]
    if len(ok) == 0:
        rate = grid["false_match_rate_upper"]
        if rate.isna().all():
            logger.warning("No exact library matches; reads are not filtered.")
        else:
            best = grid.loc[rate.idxmin()]
            logger.warning(
                "No pair of peak and decoy margin cutoffs has an estimated false match "
                f"rate (upper confidence bound) <= {max_false_match_rate:.2%}; the "
                f"lowest is {rate.min():.2%} at peak > {best['threshold']:.4g} and "
                f"margin >= {best['min_decoy_margin']:g}. Reads are not filtered."
            )
        return None
    true_matches = ok["library_matches"] * (1 - ok["false_match_rate"])
    best = true_matches[true_matches == true_matches.max()].index
    order = [c for c in ("min_q_mean", "min_decoy_margin", "threshold") if c in ok]
    return ok.loc[best].sort_values(order).iloc[0]


def _corrected_q_mean_cuts(
    reads: pd.DataFrame,
    library: Sequence[str],
    decoys: Sequence[str],
    q_means: Sequence[float] = _Q_MEAN_CUTS,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Estimated false match rates of the reads likelihood decoding changed, for
    ``Q_mean`` cutoffs, from held-out decoys.

    Reads decoded to the held-out decoys (scored like library barcodes) estimate the
    false reads among those decoded to the library, as in
    :func:`_likelihood_false_match_rates`.  Decoded reads have a higher false share
    than exact matches, mostly from junk spots called without real signal, whose
    ``Q_mean`` is low, so they get their own cutoff.

    :param reads: Kept reads with ``barcode``, ``barcode_uncorrected`` (set where
        decoding changed the call) and ``Q_mean``; exact calls are ignored.
    :param library: Library barcodes.
    :param decoys: The held-out decoys.
    :param q_means: ``Q_mean`` cutoffs (reads with ``Q_mean >= cutoff`` are kept).
    :param confidence: Level of ``false_match_rate_upper`` (Poisson upper bound).
    :return: One row per cutoff: ``min_q_mean``, ``library_matches``,
        ``decoy_matches``, ``false_match_rate`` and ``false_match_rate_upper``.
    """
    from scipy.stats import gamma

    library_set, decoy_set = set(map(str, library)), set(map(str, decoys))
    if not decoy_set:
        raise ValueError("No decoys to estimate the false match rate from")
    scale = len(library_set) / len(decoy_set)
    changed = reads["barcode_uncorrected"].notna().to_numpy()
    barcode = reads["barcode"].astype(str)
    q = reads["Q_mean"].to_numpy(dtype=float)
    lib_q = np.sort(q[changed & barcode.isin(library_set).to_numpy()])
    decoy_q = np.sort(q[changed & barcode.isin(decoy_set).to_numpy()])
    cuts = np.asarray(q_means, dtype=float)
    n_lib = len(lib_q) - np.searchsorted(lib_q, cuts, side="left")
    n_decoy = len(decoy_q) - np.searchsorted(decoy_q, cuts, side="left")
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(n_lib > 0, np.minimum(n_decoy * scale / n_lib, 1.0), np.nan)
        upper = np.where(
            n_lib > 0,
            np.minimum(gamma.ppf(confidence, n_decoy + 1) * scale / n_lib, 1.0),
            np.nan,
        )
    return pd.DataFrame(
        dict(
            min_q_mean=cuts,
            library_matches=n_lib,
            decoy_matches=n_decoy,
            false_match_rate=rate,
            false_match_rate_upper=upper,
        )
    )


def _select_corrected_q_mean(grid: pd.DataFrame, max_false_match_rate: float) -> float:
    """The ``Q_mean`` cutoff of :func:`_corrected_q_mean_cuts` keeping the most
    estimated true decoded library reads among those whose
    ``false_match_rate_upper`` is at most ``max_false_match_rate`` (lowest cutoff on
    ties); ``inf`` (no decoded reads kept), with a warning, if none qualifies, and
    ``-inf`` if there are no decoded library reads."""
    if (grid["library_matches"] == 0).all():
        return -np.inf
    ok = grid[grid["false_match_rate_upper"] <= max_false_match_rate]
    if len(ok) == 0:
        logger.warning(
            "No Q_mean cutoff gives reads decoded to the library an estimated false "
            f"match rate (upper confidence bound) <= {max_false_match_rate:.2%}; the "
            f"lowest is {grid['false_match_rate_upper'].min():.2%}. Decoded reads are "
            "not assigned to labels."
        )
        return np.inf
    true_matches = ok["library_matches"] * (1 - ok["false_match_rate"])
    best = ok[true_matches == true_matches.max()]
    return float(best["min_q_mean"].min())


def _check_likelihood_options(decoder: str, n_mismatches: int | None) -> None:
    """Check the options ``--mismatch-method likelihood`` needs.

    :raises ValueError: Unless ``decoder`` is "mixture" and ``n_mismatches`` 1 or 2.
    """
    if decoder != "mixture":
        raise ValueError("--mismatch-method likelihood needs --decoder mixture")
    if n_mismatches not in (1, 2):
        raise ValueError("--mismatch-method likelihood needs --mismatches 1 or 2")


def _decodable_library(
    barcodes: Sequence[str], labels: Sequence[str], n_cycles: int
) -> NDArray:
    """The unique barcodes likelihood decoding can decode reads to: ``n_cycles``
    long and made of ``labels`` (ignoring case, as in
    :func:`scallops.reads.decode_mixture`)."""
    fold, to_label = _label_lookup(labels)
    library = np.unique(np.asarray(barcodes, dtype=object).astype(str))
    keep = [
        len(b) == n_cycles and set(b.upper() if fold else b) <= to_label.keys()
        for b in library
    ]
    return library[np.asarray(keep, dtype=bool)].astype(object)


def _resolve_mixture_defaults(arguments: argparse.Namespace) -> None:
    """Fill in the decoder-dependent defaults of ``--min-q-mean`` and
    ``--false-match-rate-criterion`` in place.

    With ``--decoder mixture``, ``--min-q-mean`` defaults to ``auto`` wherever a
    ``Q_mean`` search applies (``--min-decoy-margin auto``, or ``--threshold-peaks
    auto`` with the decoy method and without likelihood decoding). With a ``Q_mean``
    cutoff on the decoy path, the decoy criterion defaults to ``overall``. ``--min-q-mean none`` turns the search off.
    Other decoders keep no ``Q_mean`` cutoff and the ``local`` criterion.

    :param arguments: Parsed ``pooled-sbs reads`` arguments.
    """
    min_q_mean = getattr(arguments, "min_q_mean", None)
    if min_q_mean == "none":
        arguments.min_q_mean = None
    elif min_q_mean is None and arguments.decoder == "mixture":
        likelihood = getattr(arguments, "mismatch_method", None) == "likelihood" and (
            getattr(arguments, "n_mismatches", None)
        )
        decoy_auto = (
            arguments.threshold_peaks == "auto"
            and _resolve_threshold_peaks_method(
                arguments.threshold_peaks_method, arguments.decoder
            )
            == "decoy"
        )
        margin_auto = getattr(arguments, "min_decoy_margin", None) == "auto"
        if margin_auto or (decoy_auto and not likelihood):
            arguments.min_q_mean = "auto"
            logger.info("--decoder mixture: using --min-q-mean auto by default.")
    # `overall` relies on the Q_mean cutoff to remove the low-peak false matches
    # that `local` would cut, so it is the default only on the Q_mean decoy path
    if (
        arguments.false_match_rate_criterion is None
        and arguments.min_q_mean == "auto"
        and getattr(arguments, "min_decoy_margin", None) != "auto"
    ):
        arguments.false_match_rate_criterion = "overall"


def _check_decoy_options(arguments: argparse.Namespace) -> None:
    """Validate the decoy options when the decoy method is used, and warn when they are
    given but it is not.

    :param arguments: Parsed ``pooled-sbs reads`` arguments.
    :raises ValueError: If ``--max-false-match-rate`` is used and not in (0, 1].
    """
    method = _resolve_threshold_peaks_method(
        arguments.threshold_peaks_method, arguments.decoder
    )
    decoy_auto = arguments.threshold_peaks == "auto" and method == "decoy"
    if arguments.threshold_peaks_method == "decoy" and not decoy_auto:
        logger.warning(
            "--threshold-peaks-method decoy has no effect unless --threshold-peaks is "
            f"auto (got {arguments.threshold_peaks!r})."
        )
    ignored = [
        option
        for option, value in [
            ("--false-match-rate-criterion", arguments.false_match_rate_criterion),
            ("--max-false-match-rate", arguments.max_false_match_rate),
        ]
        if value is not None
    ]
    if ignored and not decoy_auto:
        logger.warning(
            f"{' and '.join(ignored)} only apply with --threshold-peaks auto "
            "--threshold-peaks-method decoy; ignored."
        )
    reads = getattr(arguments, "decoy_threshold_reads", None)
    if reads is not None and not (decoy_auto and getattr(arguments, "n_mismatches", 0)):
        logger.warning(
            "--decoy-threshold-reads only applies with --mismatches and "
            "--threshold-peaks auto --threshold-peaks-method decoy; ignored."
        )
    mismatch_method = getattr(arguments, "mismatch_method", None)
    if mismatch_method == "likelihood":
        _check_likelihood_options(
            arguments.decoder, getattr(arguments, "n_mismatches", None)
        )
        if reads == "corrected":
            logger.warning(
                "--mismatch-method likelihood chooses the decoy threshold from exact "
                "matches; --decoy-threshold-reads corrected is ignored."
            )
    if mismatch_method is not None and not getattr(arguments, "n_mismatches", None):
        logger.warning(
            f"--mismatch-method {mismatch_method} only applies with --mismatches; "
            "ignored."
        )
    likelihood = mismatch_method == "likelihood" and getattr(
        arguments, "n_mismatches", None
    )
    # invalid values are errors whether or not the option applies
    _check_hotspot_factor(getattr(arguments, "hotspot_factor", None))
    if getattr(arguments, "hotspot_factor", None) is not None and not likelihood:
        logger.warning(
            "--hotspot-factor only applies with --mismatches and "
            "--mismatch-method likelihood; ignored."
        )
    min_margin = getattr(arguments, "min_decoy_margin", None)
    if min_margin is not None:
        if not likelihood:
            raise ValueError(
                "--min-decoy-margin needs --decoder mixture --mismatches 1 or 2 "
                "--mismatch-method likelihood"
            )
        if min_margin == "auto" and not _margin_peaks_supported(
            arguments.threshold_peaks
        ):
            raise ValueError(
                "--min-decoy-margin auto needs --threshold-peaks auto, none or a "
                f"number, got {arguments.threshold_peaks!r}"
            )
        if min_margin == "auto" and arguments.false_match_rate_criterion == "local":
            logger.warning(
                "--min-decoy-margin auto uses the overall false match rate; "
                "--false-match-rate-criterion local is ignored."
            )
    if getattr(arguments, "min_q_mean", None) is not None and min_margin != "auto":
        decoy_auto = (
            arguments.threshold_peaks == "auto"
            and _resolve_threshold_peaks_method(
                arguments.threshold_peaks_method, arguments.decoder
            )
            == "decoy"
        )
        if likelihood or not decoy_auto:
            raise ValueError(
                "--min-q-mean auto needs --min-decoy-margin auto, or --threshold-peaks "
                "auto with the decoy method (without --mismatch-method likelihood)"
            )
    if getattr(arguments, "no_likelihood_correction", False) and not likelihood:
        raise ValueError(
            "--no-likelihood-correction needs --decoder mixture --mismatches 1 or 2 "
            "--mismatch-method likelihood"
        )
    rate_corrected = getattr(arguments, "max_false_match_rate_corrected", None)
    if rate_corrected is not None:
        if getattr(arguments, "min_q_mean", None) is None or not likelihood:
            logger.warning(
                "--max-false-match-rate-corrected only applies with --min-q-mean "
                "auto and --mismatch-method likelihood; ignored."
            )
        elif not 0 < rate_corrected <= 1:
            raise ValueError(
                f"--max-false-match-rate-corrected must be in (0, 1], got {rate_corrected}"
            )
    decoys = getattr(arguments, "likelihood_decoys", None)
    if decoys is not None and not likelihood:
        logger.warning(
            "--likelihood-decoys only applies with --mismatches and "
            "--mismatch-method likelihood; ignored."
        )
    elif decoys is not None and decoys not in _LIKELIHOOD_DECOY_METHODS:
        fs, fs_path = fsspec.core.url_to_fs(decoys)
        if not fs.exists(fs_path):
            raise ValueError(
                "--likelihood-decoys must be far, spaced or a file of decoys; "
                f"{decoys!r} is not a file"
            )
    estimation = getattr(arguments, "likelihood_estimation_decoys", None)
    if estimation is not None and not likelihood:
        logger.warning(
            "--likelihood-estimation-decoys only applies with --mismatches and "
            "--mismatch-method likelihood; ignored."
        )
    elif estimation is not None and estimation != "spaced":
        fs, fs_path = fsspec.core.url_to_fs(estimation)
        if not fs.exists(fs_path):
            raise ValueError(
                "--likelihood-estimation-decoys must be spaced or a file of decoys; "
                f"{estimation!r} is not a file"
            )
    rate = arguments.max_false_match_rate
    if decoy_auto and rate is not None and not 0 < rate <= 1:
        raise ValueError(f"--max-false-match-rate must be in (0, 1], got {rate}")


def _check_ignored_options(
    arguments: argparse.Namespace,
    crosstalk_method: Literal["median", "li_and_speed", "none"],
) -> None:
    """Warn about options given that the decoder and settings make no use of:
    ``--dark-base-threshold`` (``--decoder max`` with an encoding that has a base
    firing no channel), and the crosstalk tuning options when crosstalk correction
    is off (``--crosstalk-correction-method none``, the default with
    ``--decoder mixture``, or an encoding with bases that fire several channels).

    :param arguments: Parsed ``pooled-sbs reads`` arguments.
    :param crosstalk_method: The crosstalk correction method in effect.
    """
    encoding = getattr(arguments, "encoding", None)
    dark_base = encoding is not None and any(sum(bits) == 0 for _, bits in encoding)
    if getattr(arguments, "dark_base_threshold", None) is not None and not (
        arguments.decoder == "max" and dark_base
    ):
        logger.warning(
            "--dark-base-threshold only applies with --decoder max and an --encoding "
            "with a base that fires no channel; ignored."
        )
    several = encoding is not None and any(sum(bits) > 1 for _, bits in encoding)
    if crosstalk_method != "none" and not several:
        return
    given = [
        option
        for option, value in [
            (
                "--threshold-peaks-crosstalk",
                getattr(arguments, "threshold_peaks_crosstalk", None),
            ),
            (
                "--crosstalk-correction-by-t",
                getattr(arguments, "crosstalk_correction_by_t", False) or None,
            ),
            ("--crosstalk-nreads", getattr(arguments, "crosstalk_nreads", None)),
            (
                "--crosstalk-min-unique-bases",
                getattr(arguments, "crosstalk_min_unique_bases", None),
            ),
        ]
        if value is not None
    ]
    if not given:
        return
    if several:
        why = "the encoding has bases that fire several channels"
    elif getattr(arguments, "crosstalk_correction_method", None) is None:
        why = "the default with --decoder mixture"
    else:
        why = "--crosstalk-correction-method none"
    logger.warning(
        f"{', '.join(given)} only apply with crosstalk correction, which is off "
        f"({why}); ignored."
    )


# --mixture-* option -> decode_mixture keyword
_MIXTURE_OPTIONS = {
    "mixture_fit_reads": "n_reads",
    "mixture_fit_peak_quantile": "fit_peak_quantile",
    "mixture_phasing": "phasing",
    "mixture_base_prior": "base_prior",
    "mixture_use_whitelist": "use_whitelist",
    "mixture_cycle_states": "cycle_states",
    "mixture_restarts": "n_restarts",
    "mixture_seed": "seed",
}
# options given only as their off switch
_MIXTURE_FLAGS = {
    "mixture_use_whitelist": "--no-mixture-use-whitelist",
    "mixture_cycle_states": "--no-mixture-cycle-states",
}


def _crosstalk_method(
    arguments: argparse.Namespace,
) -> Literal["median", "li_and_speed", "none"]:
    """``--crosstalk-correction-method``, defaulting to "none" for the mixture decoder
    (whose model estimates and absorbs crosstalk itself) and "median" otherwise."""
    method = getattr(arguments, "crosstalk_correction_method", None)
    if method is not None:
        if arguments.decoder == "mixture" and method != "none":
            logger.info(
                f"--crosstalk-correction-method {method} with --decoder mixture: the "
                "model also estimates crosstalk on the corrected spots."
            )
        return cast(Literal["median", "li_and_speed", "none"], method)
    return "none" if arguments.decoder == "mixture" else "median"


def _mixture_kwargs(arguments: argparse.Namespace) -> dict[str, Any]:
    """Keywords for :func:`~scallops.reads.decode_mixture` from the ``--mixture-*``
    options that were given, with ``fit_peak_quantile="auto"``,
    ``phasing="search"`` and ``base_prior="uniform"`` unless
    ``--mixture-fit-peak-quantile``, ``--mixture-phasing`` or
    ``--mixture-base-prior`` is given; empty (with a warning if options were
    given) unless ``--decoder mixture``.

    :param arguments: Parsed ``pooled-sbs reads`` arguments.
    :raises ValueError: If a count option is not positive.
    """
    kwargs = {
        key: getattr(arguments, option)
        for option, key in _MIXTURE_OPTIONS.items()
        if getattr(arguments, option, None) is not None
    }
    if arguments.decoder != "mixture":
        if not kwargs:
            return {}
        given = ", ".join(
            _MIXTURE_FLAGS.get(o, "--" + o.replace("_", "-"))
            for o, k in _MIXTURE_OPTIONS.items()
            if k in kwargs
        )
        logger.warning(f"{given} only apply with --decoder mixture; ignored.")
        return {}
    for key in ("n_reads", "n_restarts"):
        if key in kwargs and kwargs[key] < 1:
            raise ValueError(f"{key} must be at least 1, got {kwargs[key]}")
    # decode_mixture's defaults with barcodes, which the CLI always has; set here
    # too so that they are recorded in the output metadata
    for key, value in MIXTURE_BARCODE_DEFAULTS.items():
        kwargs.setdefault(key, value)
    kwargs.setdefault(
        "use_whitelist",
        inspect.signature(decode_mixture).parameters["use_whitelist"].default,
    )
    # per-cycle states are on by default with the whitelist refit (decode_mixture)
    kwargs.setdefault("cycle_states", bool(kwargs["use_whitelist"]))
    # the CLI holds the base prior uniform unless --mixture-base-prior is given (a
    # learned prior can drift toward the most common base on low-complexity libraries)
    kwargs.setdefault("base_prior", "uniform")
    if kwargs["fit_peak_quantile"] == "none":
        kwargs["fit_peak_quantile"] = None
    if kwargs["phasing"] == "none":
        kwargs["phasing"] = None
    return kwargs


def reads_main(arguments: argparse.Namespace):
    """Main function for processing reads in the scallops CLI. This function orchestrates the
    processing of reads, handling various parameters and saving the results to the specified output
    directory.

    :param arguments: The parsed command-line arguments.
    :raises`ValueError`: If no input spots are found.


    Parameters extracted from `arguments`:
    - `threshold_peaks`: Threshold for peak detection.
    - `spots`: Path to the spots file.
    - `labels`: Path to the labels file.
    - `barcodes_file`: Path to the barcodes file.
    - `output_dir`: Output directory for saving results.
    - `subset`: Subset of images to process.
    - `save_keys`: List of keys specifying what results to save.
    - `label_name`: Name of the labels.

    Additional parameters derived from `arguments`:
    - `bases`: List of bases.
    - `output_image_format`: Output image format (default is "zarr").
    - `crosstalk_correction_method`: Method for crosstalk correction.
    - `threshold_peaks_crosstalk_correction`: Threshold for peaks in crosstalk correction.

    .. note::
    - This function iterates through the available spots, applies the `reads_pipeline` function to each spot, and computes the results.

    See Also:
    - `reads_pipeline`: The function applied to each spot during the processing.
    """
    no_version = arguments.no_version
    threshold_peaks = arguments.threshold_peaks
    threshold_peaks_crosstalk_correction = (
        arguments.threshold_peaks_crosstalk
        if arguments.threshold_peaks_crosstalk is not None
        else "auto"
    )
    if threshold_peaks is not None:
        try:
            threshold_peaks = float(threshold_peaks)
        except ValueError:
            pass
    if threshold_peaks_crosstalk_correction is not None:
        try:
            threshold_peaks_crosstalk_correction = float(
                threshold_peaks_crosstalk_correction
            )
        except ValueError:
            pass
    spots = arguments.spots
    dask_server_url = arguments.client
    dask_cluster_parameters = (
        load_json(arguments.dask_cluster) if arguments.dask_cluster is not None else {}
    )
    if dask_server_url is None and arguments.dask_cluster is None:
        dask_cluster_parameters = _dask_workers_threads()
    label_groups = arguments.labels
    read_filter = arguments.read_quality_filter
    barcode_column = arguments.barcode_col
    barcodes_file = arguments.barcodes
    output_dir = arguments.output
    subset = arguments.subset
    expand_labels_distance = arguments.expand_labels_distance
    crosstalk_correction_by_t = arguments.crosstalk_correction_by_t
    save_keys = ["reads", "labels", "crosstalk"]
    if arguments.save_bases:
        save_keys.append("bases")
    min_decoy_margin = getattr(arguments, "min_decoy_margin", None)
    if (
        threshold_peaks == "auto"
        or threshold_peaks_crosstalk_correction == "auto"
        or min_decoy_margin == "auto"
    ):
        save_keys.append("spots")
    label_name = arguments.label_name
    labels_only = not arguments.all_labels
    n_mismatches = arguments.n_mismatches
    crosstalk_n_reads = (
        arguments.crosstalk_nreads if arguments.crosstalk_nreads is not None else 500000
    )

    bases = list(arguments.bases)
    _resolve_mixture_defaults(arguments)
    _check_decoy_options(arguments)
    mixture_kwargs = _mixture_kwargs(arguments)
    encoding = arguments.encoding
    if encoding is not None:
        _validate_encoding(encoding, n_channels=len(bases), decoder=arguments.decoder)
    crosstalk_correction_method = _crosstalk_method(arguments)
    _check_ignored_options(arguments, crosstalk_correction_method)
    force = arguments.force
    crosstalk_correction_method_args: dict[str, Any] = dict()

    output_fs, _ = fsspec.core.url_to_fs(output_dir)
    output_dir = output_dir.rstrip(output_fs.sep)
    for key in save_keys:
        output_fs.makedirs(output_dir + output_fs.sep + key, exist_ok=True)

    spots_fs, _ = fsspec.core.url_to_fs(spots)
    spots = spots.rstrip(spots_fs.sep)
    image_keys = []
    if subset is not None:
        subset = _create_subset_function(subset)
    for key in spots_fs.glob(
        f"{spots}{spots_fs.sep}points{spots_fs.sep}*-peaks.parquet"
    ):
        name = os.path.splitext(os.path.basename(key))[0]
        if not name.startswith("."):  # ignore hidden files
            name = name[: -len("-peaks")]
            if subset is None or subset(name):
                image_keys.append(name)
    if len(image_keys) == 0:
        raise ValueError("No input spots found")
    with (
        _create_default_dask_config(
            {"distributed.admin.large-graph-warning-threshold": "250MB"}
        ),
        _create_dask_client(dask_server_url, **dask_cluster_parameters),
    ):
        for key in image_keys:
            reads_pipeline(
                key,
                spots_root=zarr.open(spots, mode="r"),
                label_groups=label_groups,
                barcodes_file=barcodes_file,
                file_separator=output_fs.sep,
                threshold_peaks=threshold_peaks,
                threshold_peaks_crosstalk_correction=threshold_peaks_crosstalk_correction,
                output_dir=output_dir,
                save_keys=save_keys,
                crosstalk_correction_method=crosstalk_correction_method,
                crosstalk_correction_by_t=crosstalk_correction_by_t,
                crosstalk_correction_method_args=crosstalk_correction_method_args,
                bases=bases,
                label_name=label_name,
                expand_labels_distance=expand_labels_distance,
                n_mismatches=n_mismatches,
                labels_only=labels_only,
                force=force,
                no_version=no_version,
                barcode_column=barcode_column,
                read_filter=read_filter,
                crosstalk_n_reads=crosstalk_n_reads,
                read_chunk_size=arguments.read_chunk_size,
                crosstalk_min_unique_bases=arguments.crosstalk_min_unique_bases
                if arguments.crosstalk_min_unique_bases is not None
                else 1,
                decoder=arguments.decoder,
                encoding=encoding,
                dark_base_threshold=arguments.dark_base_threshold
                if arguments.dark_base_threshold is not None
                else 0.2,
                mixture_kwargs=mixture_kwargs,
                threshold_peaks_method=arguments.threshold_peaks_method,
                max_false_match_rate=arguments.max_false_match_rate,
                false_match_rate_criterion=arguments.false_match_rate_criterion
                or "local",
                decoy_threshold_reads=getattr(arguments, "decoy_threshold_reads", None)
                or "corrected",
                mismatch_method=getattr(arguments, "mismatch_method", None)
                or "hamming",
                likelihood_decoys=getattr(arguments, "likelihood_decoys", None)
                or "far",
                hotspot_factor=_value_or(
                    getattr(arguments, "hotspot_factor", None), 10.0
                ),
                likelihood_estimation_decoys=getattr(
                    arguments, "likelihood_estimation_decoys", None
                ),
                min_decoy_margin=min_decoy_margin,
                min_q_mean=getattr(arguments, "min_q_mean", None),
                max_false_match_rate_corrected=_value_or(
                    getattr(arguments, "max_false_match_rate_corrected", None), 0.05
                ),
                likelihood_correction=not getattr(
                    arguments, "no_likelihood_correction", False
                ),
            )
