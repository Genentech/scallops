"""This module provides functions for finding and aggregating objects and their associated
properties (bounding boxes, centroids, and areas) from labeled images using Dask.

Authors:
    - The SCALLOPS development team
"""

import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import zarr
from dask import delayed
from numpy.typing import NDArray
from scipy import ndimage as ndi


def _bounding_box_columns(ndim: int) -> list[str]:
    dim_names = ["Y", "X"]
    columns = []
    for i in range(ndim):
        dim_name = dim_names[i]
        columns.append(f"AreaShape_BoundingBoxMinimum_{dim_name}")
        columns.append(f"AreaShape_BoundingBoxMaximum_{dim_name}")
        columns.append(f"AreaShape_Center_{dim_name}-sum")
    columns.append("count")
    return columns


# Blocks with more pixels are measured in strips of rows. Measuring needs about 40
# bytes per labeled pixel, so a strip needs at most about 170 MB.
_MAX_STRIP_PIXELS = 2**22

# How per-block (or per-strip) rows of the same object are combined.
_AGGREGATIONS = {
    "AreaShape_BoundingBoxMinimum_Y": "min",
    "AreaShape_BoundingBoxMaximum_Y": "max",
    "AreaShape_BoundingBoxMinimum_X": "min",
    "AreaShape_BoundingBoxMaximum_X": "max",
    "AreaShape_Center_Y-sum": "sum",
    "AreaShape_Center_X-sum": "sum",
    "count": "sum",
}


def _find_bounding_boxes(
    label_image: NDArray | zarr.Array, sl: tuple[slice, ...]
) -> pd.DataFrame:
    """Find bounding boxes, coordinate sums, and pixel counts of objects in a block.

    Blocks larger than ``_MAX_STRIP_PIXELS`` are measured in strips of rows, which
    are then combined, to bound memory use.

    :param label_image: Labeled block, or the full Zarr array to read ``sl`` from.
    :param sl: Slices giving the location of the block in the full image.
    :return: DataFrame indexed by label with global bounding box coordinates, the sum
        of each coordinate, and the pixel count.
    """
    if isinstance(label_image, zarr.Array):
        label_image = label_image[sl]
    label_image = np.asarray(label_image)
    array_location = np.array([s.start for s in sl], dtype=np.int64)
    row_pixels = int(np.prod(label_image.shape[1:]))
    rows_per_strip = max(1, _MAX_STRIP_PIXELS // max(1, row_pixels))
    if label_image.shape[0] <= rows_per_strip:
        return _measure_block(label_image, array_location)
    strips = []
    for start in range(0, label_image.shape[0], rows_per_strip):
        location = array_location.copy()
        location[0] += start
        strips.append(
            _measure_block(label_image[start : start + rows_per_strip], location)
        )
    df = pd.concat(strips)
    aggregations = {c: _AGGREGATIONS[c] for c in df.columns}
    return df.groupby(level=0, sort=True).agg(aggregations)


def _measure_block(label_image: NDArray, array_location: NDArray) -> pd.DataFrame:
    """Measure all objects in a block in a few vectorized passes.

    Labels are relabeled to ``1..n`` within the block, bounding boxes come from
    :func:`scipy.ndimage.find_objects`, and coordinate sums and pixel counts from
    :func:`numpy.bincount`.

    :param label_image: Labeled block.
    :param array_location: Location of the block's first pixel in the full image.
    :return: See :func:`_find_bounding_boxes`.
    """
    columns = _bounding_box_columns(label_image.ndim)

    flat = label_image.ravel()
    idx = np.flatnonzero(flat)
    # sort=True keeps labels in ascending order
    codes, labels = pd.factorize(flat[idx], sort=True)
    n = len(labels)
    compact = np.zeros(label_image.shape, dtype=np.min_scalar_type(n))
    compact.ravel()[idx] = codes + 1
    # ndi.find_objects fails on zero-size arrays
    bboxes = ndi.find_objects(compact) if compact.size > 0 else []
    bbox_array = np.array(
        [[(s.start, s.stop) for s in bbox] for bbox in bboxes], dtype=np.int64
    ).reshape(n, label_image.ndim, 2)
    bbox_array += array_location[np.newaxis, :, np.newaxis]
    count = np.bincount(codes, minlength=n)
    positions = np.unravel_index(idx, label_image.shape)

    data: dict[str, NDArray] = {}
    for i, pos in enumerate(positions):
        min_col, max_col, sum_col = columns[3 * i : 3 * i + 3]
        data[min_col] = bbox_array[:, i, 0]
        data[max_col] = bbox_array[:, i, 1]
        # bincount sums local coordinates as floats; they are integers far below 2**53,
        # so the sum is exact
        data[sum_col] = (
            np.bincount(codes, weights=pos, minlength=n).astype(np.int64)
            + array_location[i] * count
        )
    data["count"] = count
    return pd.DataFrame(data, index=labels, columns=columns)


def _find_objects(label_image: da.Array | zarr.Array):
    """Identify objects in the labeled image and compute their properties.

    :param label_image: Dask or Zarr array of labeled regions.
    :return: Grouped DataFrame of object properties.
    """

    assert (
        label_image.ndim == 2
    )  # TODO only tested for 2 dimensions but should work with n dims

    meta_data = {c: [1] for c in _bounding_box_columns(label_image.ndim)}
    meta = dd.utils.make_meta(
        pd.DataFrame(meta_data, index=np.zeros(1, dtype=label_image.dtype))
    )
    is_dask_array = isinstance(label_image, da.Array)
    if not is_dask_array:
        assert isinstance(label_image, zarr.Array), (
            "Expected label image to be a Dask or Zarr array."
        )
    slices = da.core.slices_from_chunks(
        label_image.chunks if is_dask_array else da.from_zarr(label_image).chunks
    )
    _find_bounding_boxes_delayed = delayed(_find_bounding_boxes)
    if is_dask_array:
        # to_delayed avoids a getitem layer per block; blocks and slices are both in
        # C order
        results = [
            _find_bounding_boxes_delayed(label_block, sl)
            for label_block, sl in zip(
                label_image.to_delayed().ravel(), slices, strict=True
            )
        ]
    else:
        results = [_find_bounding_boxes_delayed(label_image, sl) for sl in slices]
    df = dd.from_delayed(results, meta=meta, verify_meta=False)
    grouped = df.groupby(df.index, group_keys=False, sort=False, dropna=False)
    return grouped


def _agg_objects(grouped, split_out: int = 1) -> dd.DataFrame:
    """Aggregate object properties into a summary DataFrame.

    :param grouped: Grouped DataFrame of object properties.
    :param split_out: Number of output partitions of the aggregation.
    :return: Aggregated DataFrame with bounding boxes, centroids, and areas.
    """
    objects_df = grouped.agg(_AGGREGATIONS, split_out=split_out)

    objects_df["AreaShape_Center_Y"] = (
        objects_df["AreaShape_Center_Y-sum"] / objects_df["count"]
    )
    objects_df["AreaShape_Center_X"] = (
        objects_df["AreaShape_Center_X-sum"] / objects_df["count"]
    )
    # float64, as skimage.measure.regionprops area
    objects_df["AreaShape_Area"] = objects_df["count"].astype(np.float64)
    for f in [
        "AreaShape_BoundingBoxMinimum_Y",
        "AreaShape_BoundingBoxMinimum_X",
        "AreaShape_BoundingBoxMaximum_Y",
        "AreaShape_BoundingBoxMaximum_X",
    ]:
        objects_df[f] = objects_df[f].astype(int)
    objects_df = objects_df.drop(
        columns=["AreaShape_Center_Y-sum", "AreaShape_Center_X-sum", "count"],
        axis=1,
    )
    objects_df.index.name = "label"
    return objects_df


def find_objects(
    label_image: da.Array | NDArray, split_out: int = 1
) -> dd.DataFrame | pd.DataFrame:
    """Find objects in a labeled array.

    :param label_image: Image labels noted by integers.
    :param split_out: Number of partitions of the returned Dask data frame. The
        default of 1 collects all objects in one partition; increase it for label counts
        too large for one worker.
    :return: Objects data frame containing bounding box, centroid, and area for
        each label. A pandas data frame if `label_image` is a NumPy array, otherwise a
        Dask data frame.
    """
    is_numpy = False
    if isinstance(label_image, np.ndarray):
        label_image = da.from_array(label_image)
        is_numpy = True
    grouped = _find_objects(label_image)
    result = _agg_objects(grouped, split_out=split_out)
    return result if not is_numpy else result.compute()
