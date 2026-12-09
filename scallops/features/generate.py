"""Provides functions for generating features from image data and labeled regions.

Authors:
    - The SCALLOPS development team
"""

import logging
from collections import defaultdict
from collections.abc import Callable, Sequence
from functools import partial
from inspect import Parameter, signature
from typing import Any, Iterable, Literal, Union, cast, get_args, get_origin

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import skimage.util
import zarr
from dask import delayed
from numpy.typing import ArrayLike, NDArray

from scallops.features.constants import _features, _features_rewrite
from scallops.features.puncta import puncta
from scallops.features.spots import _download_ufish_model
from scallops.segmentation.util import relabel_sequential

logger = logging.getLogger("scallops")


def _img_from_zarrs(
    intensity_image: Sequence[zarr.Array | NDArray], sl: tuple[slice, ...]
) -> NDArray:
    images = []
    for image in intensity_image:
        image = image[..., sl[0], sl[1]]
        if image.ndim == 2:  # add leading c dim
            image = np.expand_dims(image, 0)
        elif image.ndim > 3:
            # unroll leading dimensions
            image = image.reshape((-1,) + image.shape[-2:])
        # change c,y,x to y,x,c
        image = np.transpose(image, (1, 2, 0))
        images.append(image)
    intensity_image = images[0] if len(images) == 1 else np.concatenate(images, axis=2)
    return intensity_image


def _feature_block(
    label_image: NDArray | zarr.Array,
    intensity_image: NDArray | Sequence[zarr.Array | NDArray] | None,
    funcs: list[Callable],
    labels: NDArray | None,
    channel_names: Sequence[str],
    sl: tuple[slice, ...],
    normalize: bool = True,
    label_filter: NDArray | None = None,
):
    """Compute features for a block of labeled regions.

    :param label_image: Labeled image.
    :param intensity_image: Intensity image(s).
    :param funcs: List of feature extraction functions.
    :param labels: List of labels to extract features from.
    :param channel_names: Channel names.
    :param sl: Block slices.
    :param normalize: Whether to normalize image.
    :param label_filter: If given, only these labels are measured.
    :return: DataFrame containing extracted features.
    """

    if isinstance(label_image, zarr.Array):
        label_image = label_image[sl[0], sl[1]]
    # combine a sequence of zarrs into a single array
    image: NDArray | None = (
        _img_from_zarrs(intensity_image, sl)
        if isinstance(intensity_image, Sequence)
        else intensity_image
    )
    if labels is None:
        labels = np.unique(label_image)
        labels = labels[labels > 0]
        labels = labels[np.isin(labels, label_filter)]

    label_image_original = label_image.copy()
    labels = np.sort(labels)
    # clear labels that this block is not responsible for
    label_image[~np.isin(label_image, labels)] = 0
    label_image = relabel_sequential(label_image)
    unique_labels = np.unique(label_image)
    unique_labels = unique_labels[unique_labels > 0]
    intensity_image_original_dtype = None
    if image is not None:
        intensity_image_original_dtype = image.dtype
        if normalize:
            image = skimage.util.img_as_float(image)
        assert label_image.shape == image.shape[:2]
    offset = (0, 0) if sl is None else tuple([s.start for s in sl])
    results = {}
    for f in funcs:
        results.update(
            f(
                unique_labels=unique_labels,
                unique_labels_original=labels,
                channel_names=channel_names,
                label_image=label_image,
                label_image_original=label_image_original,
                intensity_image=image,
                intensity_image_original_dtype=intensity_image_original_dtype,
                offset=offset,
            )
        )

    return pd.DataFrame(results, index=labels)


def _create_dd_metadata(
    intensity_image_dtype, nchannels, normalize, channel_names_, funcs
):
    intensity_image = np.ones((50, 50, nchannels), dtype=intensity_image_dtype)
    label_image = np.zeros((50, 50), dtype=int)
    label_image[0:20, 0:20] = 1
    label_image[30:50, 30:50] = 2
    return _feature_block(
        label_image=label_image,
        intensity_image=intensity_image if nchannels > 0 else None,
        labels=np.array([1, 2]),
        sl=None,
        normalize=normalize,
        channel_names=channel_names_,
        funcs=funcs,
    ).fillna(0)


def _rewrite_channels(
    funcs, all_required_channels: NDArray, channel_names: list[str]
) -> list[str]:
    channel_names_subset = []
    channel_map = dict()
    for i in range(len(all_required_channels)):
        original_channel_index = all_required_channels[i]
        channel_map[original_channel_index] = i
        channel_names_subset.append(channel_names[original_channel_index])
    for f in funcs:
        for key in f.keywords:
            if key in ["c", "c1", "c2"]:
                val = f.keywords[key]
                if isinstance(val, int):
                    f.keywords[key] = channel_map[val]
                elif isinstance(val, (list, tuple)):
                    new_val: list[int | tuple[int, int]] = []

                    for v in val:
                        if isinstance(v, int):
                            new_val.append(channel_map[v])
                        elif isinstance(v, tuple):
                            new_val.append((channel_map[v[0]], channel_map[v[1]]))
                        else:
                            raise ValueError()
                    f.keywords[key] = (
                        tuple(new_val) if isinstance(val, tuple) else new_val
                    )
                else:
                    raise ValueError(f"{val} is not a valid type.")
    return channel_names_subset


def _bind_nuclei_labels(
    funcs: list[partial],
    label_image: da.Array | zarr.Array,
    nuclei_label_image: da.Array | zarr.Array | NDArray,
) -> list[partial]:
    """Bind the nuclei labels to the puncta feature functions with anchor "nc" only.

    The ROI labels are assumed to share IDs with their nuclei, as scallops produces
    them (propagation and watershed cells, cytoplasm, and cells renumbered by
    `scallops segment overlap`).
    """
    assert nuclei_label_image.shape[:2] == label_image.shape[:2], (
        f"{nuclei_label_image.shape} != {label_image.shape}"
    )
    return [
        partial(f, nuclei_label_image=nuclei_label_image)
        if f.func is puncta and f.keywords.get("anchor", "nc") == "nc"
        else f
        for f in funcs
    ]


def label_features(
    objects_df: pd.DataFrame,
    label_image: da.Array | zarr.Array | NDArray,
    intensity_image: da.Array | zarr.Array | Sequence[zarr.Array] | None,
    features: Iterable[str],
    channel_names: dict[int | str, str] | None = None,
    normalize: bool = True,
    bounding_box_columns: Sequence[str] | None = None,
    nuclei_label_image: da.Array | zarr.Array | NDArray | None = None,
    all_bounding_boxes: ArrayLike | None = None,
) -> dd.DataFrame | pd.DataFrame:
    """Extract features from labeled regions in the image.

    :param objects_df: Data frame containing labeled regions from
        :func:`~scallops.features.find_objects.find_objects`, indexed by label. May be
        filtered to exclude some labels in `label_image`: only its objects get rows.
    :param label_image: Labeled regions.
    :param intensity_image: Either a single dask/numpy array with dimensions (y, x, c), where
        ``shape[:-1]`` must equal `label_image`'s shape; or a zarr array, or sequence of zarr
        arrays, each with trailing dimensions (y, x) matching `label_image`'s shape and any number
        of leading dimensions, which are flattened and summed across all arrays in the sequence to
        give the total channel count.
    :param features: Features to extract.
    :param channel_names: Dictionary mapping channel index to channel names.
    :param normalize: Whether to normalize image.
    :param bounding_box_columns: Columns in `objects_df` to use for
        BoundingBoxMinimum_Y, BoundingBoxMinimum_X, BoundingBoxMaximum_Y, and
        BoundingBoxMaximum_X. By default, the columns containing
        ``AreaShape_BoundingBoxMinimum_`` and ``AreaShape_BoundingBoxMaximum_``.
    :param nuclei_label_image: Optional nuclei labels with the same shape as
        `label_image`. Used only by `puncta`, to anchor its spatial features on
        each ROI's nucleus. A zarr or numpy array is recommended: a dask array
        works, but its chunks are recomputed by every block that reads them.
    :param all_bounding_boxes: Optional ``(n, 4)`` minimum y, minimum x, maximum y and
        maximum x (exclusive) of every object in `label_image`, for example the
        bounding box columns of :func:`~scallops.features.find_objects.find_objects`
        before any filtering. Used only by `neighbors` with ``expand``, to size the
        halos it reads; computed from `label_image` (one more pass over it) if not
        given. `objects_df`'s boxes are not used because it may be filtered.
    :return: A dask DataFrame, unless `label_image` is a plain numpy array, in which case the
        result is computed and returned as a pandas DataFrame. Granularity is measured on the
        whole image (not per object), with
        :func:`~scallops.features.dask_granularity.dask_get_granularity`, which computes it
        before this function returns: its partitions are already in memory (on the workers,
        with a ``distributed`` client), so create the client before calling this.
        Neighbors are also measured on the whole image, with
        :func:`~scallops.features.dask_neighbors.dask_neighbors`, so they equal
        cp-measure's on the whole image whatever the chunks (see there for the one
        exception, exact ties in the angle). Every object in `label_image` counts as a
        neighbor, including objects not in `objects_df`. They are also computed before
        this function returns.
    """
    is_numpy = False
    if isinstance(label_image, np.ndarray):
        is_numpy = True
        label_image = da.from_array(label_image)
    label_shape = label_image.shape
    if intensity_image is not None:
        if isinstance(intensity_image, np.ndarray):
            intensity_image = da.from_array(intensity_image)
        if isinstance(intensity_image, da.Array):
            # y,x,c
            assert intensity_image.shape[:-1] == label_shape, (
                f"{intensity_image.shape} != {label_shape}"
            )
            if intensity_image.chunksize[:-1] != label_image.chunksize:
                label_image = label_image.rechunk(intensity_image.chunksize[:-1])

        else:
            if isinstance(intensity_image, zarr.Array):
                intensity_image = [intensity_image]
            for img in intensity_image:
                assert img.shape[-2:] == label_shape, (
                    f"{img.shape[-2:]} != {label_shape}"
                )
    features = normalize_features(features)
    if len(features) == 0:
        raise ValueError("No features to extract.")
    nchannels = 0
    intensity_image_dtype = np.uint16
    is_dask_array = isinstance(label_image, da.Array)

    if intensity_image is not None:
        if is_dask_array:
            nchannels = cast(da.Array, intensity_image).shape[-1]
        else:
            nchannels = 0
            for img in intensity_image:
                nchannels += np.prod(img.shape[:-2])
            nchannels = int(nchannels)
        intensity_image_dtype = (
            cast(da.Array, intensity_image).dtype
            if is_dask_array
            else intensity_image[0].dtype
        )
        logger.info(f"Number of channels: {nchannels}")
    channel_names_ = [f"Channel{i}" for i in range(nchannels)]
    if channel_names is not None:  # rename
        for channel_index in channel_names:
            channel_name = channel_names[channel_index]
            if isinstance(channel_index, str):
                try:
                    channel_index = int(channel_index)
                except ValueError:
                    logger.info(f"Unable to convert channel {channel_index} to int.")
                    continue
            if channel_index < 0 or channel_index >= nchannels:
                raise ValueError("Channel index out of range")
            channel_names_[channel_index] = channel_name
    funcs, all_required_channels = _create_funcs(
        features=features, n_channels=len(channel_names_)
    )
    if is_dask_array and len(all_required_channels) != len(channel_names_):
        channel_names_ = _rewrite_channels(
            funcs,
            all_required_channels=all_required_channels,
            channel_names=channel_names_,
        )
        intensity_image = cast(da.Array, intensity_image)[..., all_required_channels]
    if len(all_required_channels) == 0:  # Don't pass intensity image if not needed
        intensity_image = None
    intensity_image_delayed = (
        delayed(intensity_image) if not isinstance(intensity_image, da.Array) else None
    )
    label_image_delayed = (
        delayed(label_image) if not isinstance(label_image, da.Array) else None
    )
    if bounding_box_columns is None:
        min_cols = objects_df.columns[
            objects_df.columns.str.contains("AreaShape_BoundingBoxMinimum_")
        ]

        max_cols = objects_df.columns[
            objects_df.columns.str.contains("AreaShape_BoundingBoxMaximum_")
        ]

        min_cols = sorted(min_cols, reverse=True)
        max_cols = sorted(max_cols, reverse=True)
    else:
        min_cols = bounding_box_columns[:2]
        max_cols = bounding_box_columns[2:]
    assert len(min_cols) == 2 and len(max_cols) == 2, (
        "Could not find bounding box columns"
    )
    if len(funcs) == 0:
        raise ValueError("No features to compute.")

    unique_func_names = {func.func.__name__ for func in funcs}
    DEFAULT_PADDING = {
        "cp_intensity": 1,
        "puncta": 1,
        "cp_intensity_distribution_radial": 1,
    }
    # cp_intensity edge features use find_boundaries, which treats an object's
    # outermost pixels as non-edge if the crop ends right at its bounding box.
    padding = 0
    for key in DEFAULT_PADDING.keys():
        if key in unique_func_names:
            padding = max(padding, DEFAULT_PADDING[key])
    if "spot_count" in unique_func_names:
        _download_ufish_model()
    uniform_chunk_df = None
    channel_names_delayed = delayed(channel_names_)
    UNIFORM_CHUNK_FUNC_NAMES = {"spot_count"}
    # Measured on the whole image, not per batch of objects: granularity's
    # subsampling, background and reconstruction depend on the full image, and an
    # object's neighbors can be anywhere in it. Each must accept ``labels``
    # (objects_df's labels, the objects to measure) and return a dask DataFrame
    # indexed by label (see the call below).
    CUSTOM_FUNC_NAMES = {"get_granularity", "neighbors"}
    uniform_chunk_funcs = []
    custom_dask_funcs = []
    funcs_ = []
    for func in funcs:
        if func.func.__name__ in UNIFORM_CHUNK_FUNC_NAMES:
            uniform_chunk_funcs.append(func)
        elif func.func.__name__ in CUSTOM_FUNC_NAMES:
            custom_dask_funcs.append(func)
        else:
            funcs_.append(func)
    funcs = funcs_
    chunk_slices = da.core.slices_from_chunks(
        label_image.chunks if is_dask_array else da.from_zarr(label_image).chunks
    )
    # The output metadata (_create_dd_metadata) is computed on a synthetic 50 x 50
    # block, so it uses the functions before the real nuclei labels are bound.
    meta_funcs = funcs
    if nuclei_label_image is not None and "puncta" in unique_func_names:
        funcs = _bind_nuclei_labels(funcs, label_image, nuclei_label_image)
    _feature_block_delayed = delayed(_feature_block)
    if len(uniform_chunk_funcs) > 0:
        results = []
        uniform_chunk_funcs_delayed = delayed(uniform_chunk_funcs)
        label_filter_delayed = delayed(objects_df.index.values)
        for sl in chunk_slices:
            if is_dask_array:
                label_block = label_image[sl]
                image_block = (
                    intensity_image[sl] if intensity_image is not None else None
                )
            results.append(
                _feature_block_delayed(
                    label_image=label_block if is_dask_array else label_image_delayed,
                    intensity_image=image_block
                    if is_dask_array
                    else intensity_image_delayed,
                    sl=sl,
                    normalize=normalize,
                    labels=None,
                    label_filter=label_filter_delayed,
                    channel_names=channel_names_delayed,
                    funcs=uniform_chunk_funcs_delayed,
                )
            )
        logger.info(f"Number of batches: {len(results):,}")
        uniform_chunk_df = dd.from_delayed(
            results,
            meta=_create_dd_metadata(
                intensity_image_dtype,
                nchannels,
                normalize,
                channel_names_,
                uniform_chunk_funcs,
            ),
            verify_meta=False,
        )
        if is_numpy:
            uniform_chunk_df = uniform_chunk_df.compute()

        uniform_chunk_df = uniform_chunk_df.groupby(
            uniform_chunk_df.index, group_keys=False, sort=False, dropna=False
        ).agg("sum")
    dask_block_df = None
    if len(funcs) > 0:
        results = []

        funcs_delayed = delayed(funcs)
        for sl in chunk_slices:
            array_start = [s.start for s in sl]
            array_end = [s.stop for s in sl]
            objects_df_slice = objects_df.query(
                f"{array_start[0]}<=`{min_cols[0]}`<{array_end[0]} & "
                f"{array_start[1]}<=`{min_cols[1]}`<{array_end[1]}"
            )
            if len(objects_df_slice) > 0:
                unique_labels = objects_df_slice.index.values

                sl = (
                    slice(
                        max(0, objects_df_slice[min_cols[0]].min() - padding),
                        min(
                            label_shape[0],
                            objects_df_slice[max_cols[0]].max() + padding,
                        ),
                    ),
                    slice(
                        max(0, objects_df_slice[min_cols[1]].min() - padding),
                        min(
                            label_shape[1],
                            objects_df_slice[max_cols[1]].max() + padding,
                        ),
                    ),
                )
                if is_dask_array:
                    label_block = label_image[sl]
                    image_block = (
                        cast(da.Array, intensity_image)[sl]
                        if intensity_image is not None
                        else None
                    )

                results.append(
                    _feature_block_delayed(
                        label_image=label_block
                        if is_dask_array
                        else label_image_delayed,
                        intensity_image=image_block
                        if is_dask_array
                        else intensity_image_delayed,
                        sl=sl,
                        normalize=normalize,
                        labels=unique_labels,
                        channel_names=channel_names_delayed,
                        funcs=funcs_delayed,
                    )
                )
        logger.info(f"Number of batches: {len(results):,}")

        dask_block_df = dd.from_delayed(
            results,
            meta=_create_dd_metadata(
                intensity_image_dtype, nchannels, normalize, channel_names_, meta_funcs
            ),
            verify_meta=False,
        )
        if is_numpy:
            dask_block_df = dask_block_df.compute()
    results = []
    if dask_block_df is not None:
        results.append(dask_block_df)
    if uniform_chunk_df is not None:
        results.append(uniform_chunk_df)
    if len(custom_dask_funcs) > 0:
        label_image_dask, intensity_image_dask = _whole_image_arrays(
            label_image, intensity_image, normalize
        )
        for f in custom_dask_funcs:
            kwargs: dict[str, Any] = {}
            pixels = intensity_image_dask
            if f.func.__name__ == "neighbors":
                # halos are sized from boxes of every object in label_image
                kwargs["bounding_boxes"] = all_bounding_boxes
            elif f.func.__name__ == "get_granularity" and normalize:
                pixels = _granularity_pixels(label_image, intensity_image, pixels)
            df = f(
                channel_names=channel_names_,
                label_image=label_image_dask,
                intensity_image=pixels,
                # Only objects_df's objects are measured (on the whole image).
                labels=objects_df.index.values,
                **kwargs,
            )
            df.index.name = "label"
            results.append(df.compute() if is_numpy else df)
    if len(results) == 0:
        raise ValueError("No features to compute.")
    df = results[0]
    if len(results) > 1:
        df = df.join(results[1:])
    return df


def _granularity_pixels(
    label_image: da.Array | zarr.Array | NDArray,
    intensity_image: da.Array | Sequence[zarr.Array | NDArray],
    normalized: da.Array,
) -> da.Array:
    """The pixels granularity measures when ``normalize`` is set: unsigned
    integer (or boolean) pixels as they are, since ``img_as_float`` only divides
    them by their dtype's maximum and granularity's values are ratios that do
    not change with the image's scale. Granularity then converts to float64 on
    its downsampled grid, not at full resolution (a quarter of the bytes for
    uint16). Other dtypes get ``normalized``: ``img_as_float`` also shifts signed
    integers."""
    _, raw = _whole_image_arrays(label_image, intensity_image, normalize=False)
    if raw is not None and (
        raw.dtype == bool or np.issubdtype(raw.dtype, np.unsignedinteger)
    ):
        return raw
    return normalized


def _as_dask(x: da.Array | zarr.Array | NDArray) -> da.Array:
    if isinstance(x, da.Array):
        return x
    if isinstance(x, zarr.Array):
        return da.from_zarr(x)
    return da.from_array(x)


def _whole_image_arrays(
    label_image: da.Array | zarr.Array,
    intensity_image: da.Array | Sequence[zarr.Array | NDArray] | None,
    normalize: bool,
) -> tuple[da.Array, da.Array | None]:
    """The label image and the ``(y, x, c)`` intensity image as dask arrays, for
    features measured on the whole image. A sequence of zarr or numpy arrays is
    stacked with its leading dimensions flattened into channels, as
    ``nchannels`` counts them (and as :func:`_img_from_zarrs` stacks them)."""
    label_image = _as_dask(label_image)
    if intensity_image is None:
        return label_image, None
    if isinstance(intensity_image, da.Array):
        pixels = intensity_image
    else:
        stacks = [
            _as_dask(img).reshape((-1,) + tuple(img.shape[-2:]))
            for img in intensity_image
        ]
        pixels = da.moveaxis(da.concatenate(stacks, axis=0), 0, -1)
    if normalize:
        pixels = pixels.map_blocks(
            skimage.util.img_as_float,
            dtype=np.float64
            if not np.issubdtype(pixels.dtype, np.floating)
            else pixels.dtype,
        )

    return label_image, pixels


def normalize_features(features: Iterable[str]) -> set[str]:
    """Normalize feature names: lowercase, with hyphens removed from the feature type
    (the first token).

    :param features: Feature names.
    :return: Set of normalized feature names.
    """
    normalized_features = set()
    for feature in features:
        tokens = feature.lower().split("_")
        tokens[0] = tokens[0].replace("-", "")
        norm_feature = "_".join(tokens)
        normalized_features.add(norm_feature)
    return normalized_features


def _create_funcs(
    features: Iterable[str],
    n_channels: int,
) -> tuple[list[partial], NDArray[int]]:
    """Create feature functions.

    :param features: Iterable of feature names to be processed.
    :param n_channels: Number of channels in image.
    :return: A tuple containing:
             - list of partial functions corresponding to the provided features.
             - sorted array of required intensity image channel indices.
    """

    funcs = []

    features_dict = _features.copy()
    func_tuple_to_params = defaultdict(lambda: [])
    # (func_name, non-channel parameter values)
    for feature in features:
        func_name, params = _get_params(
            features_dict=features_dict,
            name=feature,
            n_channels=n_channels,
        )
        if func_name == "neighbors" and params.get("method") != "within":
            # expand and adjacent ignore the distance (and their columns don't
            # include it), so requests that differ only in distance are the same
            params.pop("distance", None)
        key = [func_name]
        for param_name in params:
            if param_name not in ("c", "c1", "c2"):
                key.append(params[param_name])
        func_tuple_to_params[tuple(key)].append(params)
    all_required_channels = set()
    for func_tuple, params_list in func_tuple_to_params.items():
        func_name = func_tuple[0]
        if "c" in params_list[0]:
            channels = set()
            for params in params_list:
                for val in params["c"]:
                    channels.add(val)
            all_required_channels.update(channels)
            new_params: dict[str, Any] = dict(c=tuple(sorted(channels)))
            for p in params_list[0]:
                if p != "c":
                    new_params[p] = params_list[0][p]
            f = partial(features_dict[func_name], **new_params)
            funcs.append(f)
        elif "c1" in params_list[0]:
            seen_symmetric = set()  # c1 always < c2

            for params in params_list:
                c1 = params["c1"]
                c2 = params["c2"]
                for c1_ in c1:
                    for c2_ in c2:
                        if c1_ != c2_:
                            if c1_ < c2_:
                                seen_symmetric.add((c1_, c2_))
                            else:
                                seen_symmetric.add((c2_, c1_))
            additional_params = {}
            for p in params_list[0]:
                if p not in ("c1", "c2"):
                    additional_params[p] = params_list[0][p]
            rewrite_func = _features_rewrite.get(func_name)
            if len(seen_symmetric) > 0:
                for c1, c2 in seen_symmetric:
                    all_required_channels.add(c1)
                    all_required_channels.add(c2)
                if rewrite_func is not None:
                    new_params = dict(c=list(seen_symmetric))
                    new_params.update(additional_params)
                    f = partial(rewrite_func, **new_params)
                    funcs.append(f)
                else:
                    for c1, c2 in seen_symmetric:
                        new_params = dict(c1=c1, c2=c2)
                        new_params.update(additional_params)
                        f = partial(features_dict[func_name], **new_params)
                        funcs.append(f)
        else:
            seen_params: list[dict] = []
            for params in params_list:
                if params in seen_params:  # requested more than once
                    continue
                seen_params.append(params)
                f = partial(features_dict[func_name], **params)
                funcs.append(f)
    all_required_channels = np.array(list(all_required_channels))
    all_required_channels.sort()
    return funcs, all_required_channels


def _get_params(
    features_dict: dict[str, Callable],
    name: str,
    n_channels: int,
    extra_features: dict[str, Callable] | None = None,
) -> tuple[str, dict]:
    """Parse a feature name into its function name and parameters.

    :param features_dict: Dictionary that maps feature name to function.
    :param name: Feature name. For example, intensity_0.
    :param n_channels: Number of channels in image.
    :param extra_features: Additional features (name to function) to add to
        `features_dict`. Names must not contain underscores.
    :return: Tuple of the function name and its parameters.
    """

    if extra_features is not None:
        for key, item in extra_features.items():
            assert "_" not in key, (
                f"Method {key} has an underscore in the name, please remove"
            )
            assert "_" not in item.__name__, (
                f"Function {item.__name__} has an underscore in the name, please remove"
            )
        features_dict.update(extra_features)
    tokens = name.split("_")
    method_name = tokens[0]
    f = features_dict.get(method_name)

    if f is None:
        raise ValueError(f"Method {method_name} (feature {name}) not found.")

    sig = signature(f)
    params = {}
    parameter_names = list(sig.parameters.keys())
    for key in sig.parameters:
        value = sig.parameters[key].default
        if value != Parameter.empty and value is not None:
            params[key] = value  # default value
    for i in range(1, len(tokens)):
        value = tokens[i]
        parameter_name = parameter_names[i - 1]
        annotation = sig.parameters[parameter_name].annotation
        if parameter_name in ("c", "c1", "c2"):
            values = []
            if value == "*":
                values = [i for i in range(n_channels)]
            else:
                for entry in value.split(","):
                    entry = entry.strip()
                    if entry.find(":") != -1:
                        range_spec = entry.split(":")
                        if len(range_spec) != 3:
                            raise ValueError("Incorrect format for range.")
                        val: range | list[int] = range(
                            int(range_spec[0]), int(range_spec[1]), int(range_spec[2])
                        )
                    else:
                        val = [int(entry)]
                    for c in val:
                        if c < 0 or c >= n_channels:
                            raise ValueError(
                                "Channel must be between 0 and {}".format(
                                    n_channels - 1
                                )
                            )
                        values.append(c)
            params[parameter_name] = values
        elif annotation is bool:
            if value.lower() in ("true", "t", "1", "yes"):
                params[parameter_name] = True
            elif value.lower() in ("false", "f", "0", "no"):
                params[parameter_name] = False
            else:
                raise ValueError(f"Invalid boolean value {value} for {name}")
        elif annotation in (int, float, str):
            value = annotation(value)
            params[parameter_name] = value
        elif get_origin(annotation) is Literal and all(
            isinstance(arg, str) for arg in get_args(annotation)
        ):
            # feature names may be lower-cased, so match case-insensitively
            choices = {arg.lower(): arg for arg in get_args(annotation)}
            if value.lower() not in choices:
                raise ValueError(
                    f"Invalid value {value} for {parameter_name} in {name}. "
                    f"Must be one of {get_args(annotation)}"
                )
            params[parameter_name] = choices[value.lower()]
        else:
            if annotation not in (
                np.ndarray,
                NDArray,
                Union[np.ndarray, None],
                Union[NDArray, None],
                Sequence[str],
                Union[Sequence[str], None],
            ):
                raise ValueError(
                    f"{parameter_name} not supported for {name} for type {annotation}"
                )

    return method_name, params
