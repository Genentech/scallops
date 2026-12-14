"""Module for the Command-Line Interface (CLI) related to computing features.

This module provides functionality for computing features from labeled images through the CLI.

Authors:
    - The SCALLOPS development team
"""

import argparse
import json
import warnings
from collections.abc import Collection, Iterable, Sequence
from inspect import signature
from itertools import zip_longest

import dask.array
import dask.array as da
import fsspec
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from dask.delayed import Delayed
from natsort import natsorted
from zarr import Group

from scallops.cli.util import (
    ImageTuple,
    _create_dask_client,
    _create_default_dask_config,
    _dask_workers_threads,
    _get_cli_logger,
    cli_metadata,
    find_label_group,
    load_json,
)
from scallops.features._plot import _plot_features
from scallops.features.constants import (
    _features_multichannel,
    _features_single_channel,
    _label_name_to_prefix,
)
from scallops.features.find_objects import find_objects
from scallops.features.generate import label_features, normalize_features
from scallops.features.puncta import puncta
from scallops.features.util import _get_names_from_pd_query
from scallops.io import (
    _dd_to_parquet,
    _images2fov_array,
    _pd_to_parquet,
    _set_up_experiment,
    is_parquet_file,
    pluralize,
    read_anndata,
)
from scallops.utils import _cpu_count

logger = _get_cli_logger()


def _read_merged_or_objects(
    merge_dir: str,
    merge_dir_sep: str,
    label_name: str,
    image_key: str,
    label_filter: str | None,
):
    merge_dir = merge_dir.rstrip(merge_dir_sep)
    merge_paths = [
        f"{merge_dir}{merge_dir_sep}{label_name}{merge_dir_sep}{image_key}.parquet",
        f"{merge_dir}{merge_dir_sep}{image_key}.zarr",
        f"{merge_dir}{merge_dir_sep}{image_key}.parquet",
        f"{merge_dir}{merge_dir_sep}{label_name}{merge_dir_sep}{image_key}-objects.parquet",
    ]
    merge_path = None
    for path in merge_paths:
        if fsspec.core.url_to_fs(path)[0].exists(path):
            merge_path = path
            break
    if merge_path is None:
        return None

    area_column = f"{_label_name_to_prefix[label_name]}_AreaShape_Area"
    if merge_path.lower().endswith(".zarr"):
        data = read_anndata(merge_path, dask=True)
        merged_df = data.obs
        columns = {area_column}
        assert area_column in data.var.index
        if label_filter is not None:
            query_columns = _get_names_from_pd_query(label_filter)
            columns.update(
                c
                for c in query_columns
                if c not in merged_df.columns and c in data.var.index
            )
        column_list = list(columns)
        values = data[:, column_list].X.compute()
        for i in range(len(column_list)):
            merged_df[column_list[i]] = values[:, i]

    else:
        merged_df = pd.read_parquet(merge_path)

    return merged_df


def get_labels(label_groups: list[Group], name: str, suffix: str) -> zarr.Array:
    """Retrieve labels from a zarr group.

    :param label_groups: The zarr groups containing labels.
    :param name: The identifier associated with the labels.
    :param suffix: The suffix used to identify the specific set of labels (e.g., 'nuclei').
    :return: The retrieved labels as a DataArray
    :raises: ValueError if labels are not found
    """

    g = find_label_group(label_groups, f"{name}-{suffix}")
    return g[list(g.keys())[0]]


def _puncta_anchor(feature: str) -> str | None:
    """Anchor ("nc" or "rc") of a puncta feature string, or None for other features."""
    tokens = feature.lower().split("_")
    if tokens[0] != "puncta":
        return None
    position = list(signature(puncta).parameters).index("anchor") + 1
    return tokens[position] if len(tokens) > position else "nc"


def _read_image(file_list: Sequence[str | Group], metadata: dict) -> xr.DataArray:
    """Read image files and preprocess them into a standardized format.

    This function reads image files specified in the file_list and processes them into an
    xarray.DataArray with dimensions adjusted as needed. It handles missing dimensions and stacks
    time and channel dimensions for further processing.

    :param file_list: List of file paths to the image files.
    :param metadata: Dictionary containing metadata associated with the images.
    :return: DataArray containing the processed image data.
    """
    image = _images2fov_array(file_list, metadata, dask=True)
    dims = tuple([d for d in ["t", "c", "z"] if d in image.dims])

    if len(dims) > 0:
        image = image.stack(t_c_z=dims, create_index=False).transpose(
            *("y", "x", "t_c_z")
        )
        with warnings.catch_warnings():
            # ignore UserWarning: rename 't_c_z' to 'c' does not create an index anymore.
            # Try using swap_dims instead or use set_index after rename to create an indexed coordinate.
            warnings.filterwarnings("ignore", "rename .*", UserWarning)
            image = image.rename({"t_c_z": "c"})
    else:
        # add trailing c dimension
        image = image.expand_dims("c", -1)
    return image


def single_feature(
    stacked_image_tuple: ImageTuple | None,
    image_tuple: ImageTuple,
    label_groups: list[Group],
    output_dir: str,
    output_sep: str,
    objects_dir: str | None,
    objects_dir_sep: str | None,
    label_name_to_features: dict[str, set[str]],
    label_name_to_min_max_area: dict[str, tuple[float | None, float | None]],
    features_plot: set[str],
    label_filter: str | None = None,
    channel_names: dict[int | str, str] | None = None,
    force: bool = False,
    no_version: bool = False,
    normalize: bool = True,
) -> list[Delayed]:
    """Compute features for a single image.

    This function processes a single image (and optionally a stacked image) to compute various
    features based on provided labels. The computed features are saved to the specified output
    directory. It reads the image data, applies the specified labels to extract regions of interest,
    and computes the requested features for each label.

    :param stacked_image_tuple: Optional tuple containing metadata and file paths for additional
                                stacked images. It includes:
                                - A tuple of metadata strings.
                                - A list of file paths or Zarr groups containing stacked image data.
                                - A dictionary with additional metadata.
                                If provided, the function ensures that the metadata ID matches
                                the primary image's metadata ID.
    :param image_tuple: Tuple containing metadata and file paths for the primary image. It includes:
                        - A tuple of metadata strings.
                        - A list of file paths or Zarr groups containing the primary image data.
                        - A dictionary with additional metadata.
    :param label_groups: List of Zarr group containing labels used to identify regions of interest in the image
                         for feature computation.
    :param output_dir: Directory path where the computed feature files will be saved.
    :param output_sep: Separator string used to construct the output file names. This helps in organizing
                       the output files systematically.
    :param objects_dir: Directory path containing find objects output.
    :param objects_dir_sep: File separator for `objects_dir`
    :param label_name_to_features: Dictionary mapping label names (keys) to sets of
        feature names (values). Label names correspond to components in the labeled
        image (e.g. nuclei), and feature names specify the features to compute.
    :param label_name_to_min_max_area: Dictionary mapping label names (keys) to min/max
        area to keep
    :param features_plot: Features to plot.
    :param force: Boolean flag indicating whether to overwrite existing output files.
        If True, existing files with the same names will be overwritten. If False,
        skip computation for labels with existing output files.
    :param channel_names: Dict mapping channel index to channel name
    :param label_filter: Expression to filter labels (e.g. barcode_count_0/barcode_count > 0.5).
    :param no_version: Whether to skip version/CLI information in output.
    :param normalize: Normalize image.
    :returns: List of delayed results
    """
    _, file_list, metadata = image_tuple
    image_key = metadata["id"]

    if stacked_image_tuple is not None:
        _, stacked_file_list, stacked_metadata = stacked_image_tuple
        assert metadata["id"] == stacked_metadata["id"], (
            f"{metadata['id']} != {stacked_metadata['id']}"
        )

    output_fs, _ = fsspec.core.url_to_fs(output_dir)

    image = _read_image(file_list, metadata)
    n_channels1 = None
    if stacked_image_tuple is not None:
        stacked_image = _read_image(stacked_file_list, stacked_metadata)
        n_channels1 = image.sizes["c"]
        # clear coords to avoid issues with xr.concat
        for c in list(image.coords.keys()):
            del image.coords[c]
        for c in list(stacked_image.coords.keys()):
            del stacked_image.coords[c]
        image = xr.concat((image, stacked_image), dim="c")

    for label_name in label_name_to_features:
        features: Collection[str] = label_name_to_features[label_name]
        output_parquet_path = (
            f"{output_dir}{output_sep}{label_name}{output_sep}{image_key}.parquet"
        )

        if not force and is_parquet_file(output_parquet_path):
            logger.info(f"Skipping features for {image_key} {label_name}")
            continue
        zarr_labels = get_labels(
            label_groups=label_groups,
            name=image_key,
            suffix=label_name,  # e.g. nuclei
        )
        label_image = da.from_zarr(zarr_labels)
        label_prefix = _label_name_to_prefix[label_name]
        merged_df = None
        # boxes for neighbors' halos, taken before any filtering here. Boxes of only
        # some objects (an objects or merged file may already be filtered) still give
        # exact values; blocks far from every given box just get larger halos.
        all_bounding_boxes = None
        bounding_box_columns = [
            f"{label_prefix}_AreaShape_BoundingBoxMinimum_Y",
            f"{label_prefix}_AreaShape_BoundingBoxMinimum_X",
            f"{label_prefix}_AreaShape_BoundingBoxMaximum_Y",
            f"{label_prefix}_AreaShape_BoundingBoxMaximum_X",
        ]
        if objects_dir is not None:
            assert objects_dir_sep is not None
            merged_df = _read_merged_or_objects(
                merge_dir=objects_dir,
                merge_dir_sep=objects_dir_sep,
                label_name=label_name,
                image_key=image_key,
                label_filter=label_filter,
            )
            if merged_df is not None and all(
                c in merged_df.columns for c in bounding_box_columns
            ):
                # rows without a box (e.g. from an outer join) are left out
                boxes = merged_df[bounding_box_columns].dropna()
                if len(boxes) > 0:
                    all_bounding_boxes = boxes.to_numpy(np.int64)

        if image.data.chunksize[:-1] != label_image.chunksize:
            label_image = label_image.rechunk(image.data.chunksize[:-1])
        if merged_df is None:
            logger.info(f"Find {label_name} objects for {image_key}.")

            merged_df = find_objects(label_image)
            objects_path = f"{output_dir}{output_sep}{label_name}{output_sep}{image_key}-objects.parquet"
            merged_df.index.name = "label"
            merged_df.columns = f"{label_prefix}_" + merged_df.columns
            _dd_to_parquet(
                merged_df,
                objects_path,
                write_index=True,
                compute=True,
                custom_metadata=dict(scallops=json.dumps(cli_metadata()))
                if not no_version
                else None,
            )
            merged_df = pd.read_parquet(objects_path)
            all_bounding_boxes = merged_df[bounding_box_columns].to_numpy(np.int64)

        features = normalize_features(features)
        # strip nuclei_, etc. from features_plot
        features_plot_tokens = []
        for feature in features_plot:
            tokens = feature.lower().split("_")
            if tokens[0] == label_prefix:
                features_plot_tokens.append("_".join(tokens[1:]))

        features_plot_label = normalize_features(features_plot_tokens)
        if stacked_image_tuple is not None:
            assert n_channels1 is not None
            stacked_features = set()
            stacked_features_plot = set()
            for feature in features:  # add offset for image1
                tokens = feature.lower().split("_")

                if (
                    tokens[0] in _features_multichannel.keys()
                    or tokens[0] in _features_single_channel.keys()
                ):
                    for token_index in range(
                        1,
                        3 if tokens[0] in _features_multichannel.keys() else 2,
                    ):
                        c = tokens[token_index]
                        if c[0] == "s":
                            if channel_names is not None and c in channel_names:
                                channel_names[str(n_channels1 + int(c[1:]))] = (
                                    channel_names.pop(c)
                                )
                            tokens[token_index] = str(n_channels1 + int(c[1:]))

                new_feature = "_".join(tokens)
                if feature in features_plot_label:
                    stacked_features_plot.add(new_feature)
                stacked_features.add(new_feature)

            features = stacked_features
            features_plot_label = stacked_features_plot

        features = list(set(natsorted(features)))
        logger.info(
            f"{image_key} {label_name} {len(features):,} {pluralize('feature', len(features))}: "
            f"{', '.join(features)}"
        )
        if label_filter is not None:
            merged_df = merged_df.query(label_filter)
        min_max_area = label_name_to_min_max_area[label_name]
        area_column = f"{label_prefix}_AreaShape_Area"
        n_labels = len(merged_df)
        prefix = ""
        if min_max_area[0] is not None or min_max_area[1] is not None:
            area_query = []
            if min_max_area[0] is not None:
                area_query.append(f"{area_column}>={min_max_area[0]}")
            if min_max_area[1] is not None:
                area_query.append(f"{area_column}<={min_max_area[1]}")
            merged_df = merged_df.query("&".join(area_query))
            n_labels_filtered = n_labels - len(merged_df)
            prefix = f"Removed {n_labels_filtered:,} out of "
        logger.info(
            f"{prefix}{n_labels:,} {pluralize('label', n_labels)}. "
            f"Area: {merged_df[area_column].min():,.0f} to {merged_df[area_column].max():,.0f}."
        )
        for c in bounding_box_columns:
            merged_df[c] = merged_df[c].astype(int)
        nuclei_labels = None
        if any(_puncta_anchor(f) == "nc" for f in features):
            try:
                nuclei_labels = get_labels(
                    label_groups=label_groups, name=image_key, suffix="nuclei"
                )
            except ValueError as e:
                raise ValueError(
                    "puncta with anchor 'nc' (nucleus centroid) needs nuclei labels, "
                    f"but {image_key}-nuclei is not in any --labels store. Add the "
                    "store with the nuclei to --labels, or use anchor 'rc' (ROI "
                    "centroid)."
                ) from e
        df = label_features(
            objects_df=merged_df,
            label_image=label_image,
            intensity_image=image.data,
            features=features,
            normalize=normalize,
            bounding_box_columns=bounding_box_columns,
            channel_names=channel_names,
            nuclei_label_image=nuclei_labels,
            all_bounding_boxes=all_bounding_boxes,
        )
        # df will be None if only area and coordinates requested

        if df is not None:
            fs = fsspec.url_to_fs(output_parquet_path)[0]
            if fs.exists(output_parquet_path):
                fs.rm(output_parquet_path, recursive=True)
            df.index.name = "label"
            df.columns = f"{label_prefix}_" + df.columns

            if isinstance(df, pd.DataFrame):
                _pd_to_parquet(
                    df,
                    output_parquet_path,
                    cli_metadata() if not no_version else None,
                )

            else:
                _dd_to_parquet(
                    df,
                    output_parquet_path,
                    write_index=True,
                    compute=True,
                    custom_metadata=dict(scallops=json.dumps(cli_metadata()))
                    if not no_version
                    else None,
                )

        if len(features_plot_label) > 0:
            plot_columns = [
                label_prefix + "_" + feature for feature in features_plot_label
            ]
            df_features = pd.read_parquet(output_parquet_path, columns=plot_columns)
            centroid_columns = [
                label_prefix + "_centroid-1",
                label_name + "_centroid-0",
            ]
            df = merged_df[centroid_columns].join(df_features)
            pdf_path = (
                f"{output_dir}{output_sep}{label_name}{output_sep}{image_key}.pdf"
            )
            _plot_features(df, plot_columns, pdf_path, centroid_columns)
    return []


# Threads per worker each feature asks for in the default local cluster (see
# _default_threads_per_worker); features not listed ask for 1.
_FEATURE_THREADS = {
    # measured on the whole image, in rounds whose tasks share large grid blocks
    "granularity": 8,
    "sizeshape": 4,
    "intensity": 4,
    "intensitydistribution": 4,
    "intensitydistributionzernike": 4,
    "haralick": 4,
    "colocalization": 4,
    "correlationpearsonbox": 2,
}


def _default_threads_per_worker(features: Iterable[str]) -> int:
    """Threads per worker of the default local cluster: the largest divisor of
    the CPU count that is at most the most any requested feature asks for, so
    the workers use every CPU (e.g. 6 threads per worker, not 8, on 12 CPUs).
    ``granularity`` is measured on the
    whole image, in rounds whose tasks share large grid blocks, so it uses few
    workers with many threads (8): fewer, larger workers move fewer blocks
    between processes and each holds a larger share of memory. Features measured
    with cp_measure's numba kernels, which release the GIL (``sizeshape``,
    ``intensity``, ``intensitydistribution``, ``intensitydistributionzernike``,
    ``haralick`` and ``colocalization``), use 4, ``correlationpearsonbox`` 2, and
    other features, which hold the GIL for most of their work, 1.

    :param features: Requested feature names.
    :return: Threads per worker.
    """
    threads = max(
        (
            _FEATURE_THREADS.get(f.split("_")[0], 1)
            for f in normalize_features(features)
        ),
        default=1,
    )
    cpus = max(1, _cpu_count())
    return max(d for d in range(1, min(threads, cpus) + 1) if cpus % d == 0)


def run_pipeline_compute_features(arguments: argparse.Namespace) -> None:
    """Run the pipeline to compute features for images.

    This function sets up the experiment, processes images, computes features based on the labels,
    and handles the execution of the pipeline.

    :param arguments: Parsed command-line arguments.
    """
    images_paths = arguments.images
    dask_server_url = arguments.client
    dask_cluster_parameters = (
        load_json(arguments.dask_cluster) if arguments.dask_cluster is not None else {}
    )

    image_patterns = arguments.image_pattern
    output_dir = arguments.output
    objects_dir = arguments.objects
    subset = arguments.subset
    force = arguments.force
    groupby = arguments.groupby
    channel_names = arguments.channel_rename
    stack_images = arguments.stack_images
    label_filter = arguments.label_filter
    normalize = not arguments.no_normalize
    stack_image_pattern = arguments.stack_image_pattern
    cell_features = arguments.features_cell
    nuclei_features = arguments.features_nuclei
    cytosol_features = arguments.features_cytosol
    label_name_to_features = dict()
    if cell_features is not None:
        label_name_to_features["cell"] = set(cell_features)
    if nuclei_features is not None:
        label_name_to_features["nuclei"] = set(nuclei_features)
    if cytosol_features is not None:
        label_name_to_features["cytosol"] = set(cytosol_features)
    if len(label_name_to_features) == 0:
        raise ValueError("No features to compute")
    unique_features = set()
    for key in label_name_to_features:
        unique_features.update(label_name_to_features[key])

    features_plot = arguments.features_plot
    if features_plot is None:
        features_plot = []
    if dask_server_url is None and arguments.dask_cluster is None:
        dask_cluster_parameters = _dask_workers_threads(
            threads_per_worker=_default_threads_per_worker(unique_features)
        )

    objects_dir_sep = None
    if objects_dir is not None:
        objects_dir_sep = fsspec.core.url_to_fs(objects_dir)[0].sep
        objects_dir = objects_dir.rstrip(objects_dir_sep)
    label_name_to_min_max_area = dict(
        nuclei=(arguments.nuclei_min_area, arguments.nuclei_max_area),
        cytosol=(arguments.cytosol_min_area, arguments.cytosol_max_area),
        cell=(arguments.cell_min_area, arguments.cell_max_area),
    )

    assert len(label_name_to_features) > 0, "No features provided"
    output_fs, _ = fsspec.core.url_to_fs(output_dir)
    output_dir = output_dir.rstrip(output_fs.sep)
    for label in label_name_to_features:
        output_fs.makedirs(output_dir + output_fs.sep + label, exist_ok=True)
    label_groups = arguments.labels
    no_version = arguments.no_version

    if channel_names is not None:
        # keys are strings in json
        try:
            channel_names = json.loads(channel_names)
            for key in channel_names.keys():
                channel_names[key] = channel_names[key].replace("_", "")
        except json.decoder.JSONDecodeError:
            raise ValueError("Unable to parse channel names")
    image_gen = _set_up_experiment(
        images_paths,
        files_pattern=image_patterns,
        subset=subset,
        group_by=groupby,
    )

    image_pairs: Iterable[tuple[ImageTuple | None, ImageTuple]]
    if stack_images is not None:
        stack_image_gen = _set_up_experiment(
            stack_images,
            files_pattern=stack_image_pattern,
            subset=subset,
            group_by=groupby,
        )
        image_pairs = zip(stack_image_gen, image_gen)

    else:
        image_pairs = zip_longest([None], image_gen)

    with (
        _create_default_dask_config(),
        _create_dask_client(dask_server_url, **dask_cluster_parameters),
    ):
        delayed_objects = [
            single_feature(
                img_tuple[0],
                img_tuple[1],
                output_dir=output_dir,
                output_sep=output_fs.sep,
                objects_dir=objects_dir,
                objects_dir_sep=objects_dir_sep,
                label_groups=label_groups,
                label_filter=label_filter,
                label_name_to_min_max_area=label_name_to_min_max_area,
                label_name_to_features=label_name_to_features,
                channel_names=channel_names,
                force=force,
                no_version=no_version,
                features_plot=features_plot,
                normalize=normalize,
            )
            for img_tuple in image_pairs
        ]
        if len(delayed_objects) > 0:
            dask.compute(*delayed_objects)
