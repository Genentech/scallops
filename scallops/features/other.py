import logging
from collections.abc import Sequence
from typing import Literal

import dask.array as da
import dask.dataframe as dd
import numpy as np
from cp_measure.multimask.measureobjectneighbors import (
    D_ADJACENT,
    D_EXPAND,
    D_WITHIN,
    M_ALL,
    get_measurement_name,
)
from numpy.typing import ArrayLike, NDArray
from skimage.measure import regionprops

from scallops.features.dask_granularity import dask_get_granularity
from scallops.features.dask_neighbors import dask_neighbors

logger = logging.getLogger("scallops")


def get_granularity(
    c: Sequence[int],
    channel_names: Sequence[str],
    label_image: da.Array,
    intensity_image: da.Array,
    **kwargs,
) -> dd.DataFrame:
    return dask_get_granularity(
        mask=label_image,
        pixels=intensity_image[..., list(c)],
        channel_names=[channel_names[i] for i in c],
        **kwargs,
    )


_NEIGHBOR_METHODS = {"expand": D_EXPAND, "adjacent": D_ADJACENT, "within": D_WITHIN}
_NEIGHBOR_METHOD_NAMES = {
    "expand": "Expanded",
    "adjacent": "Adjacent",
    "within": "Within",
}


def neighbors(
    method: Literal["expand", "adjacent", "within"] = "expand",
    distance: int = 5,
    label_image: da.Array | None = None,
    labels: ArrayLike | None = None,
    bounding_boxes: ArrayLike | None = None,
    **kwargs,
) -> dd.DataFrame:
    """CellProfiler's object neighbors, measured on the whole label image with
    :func:`~scallops.features.dask_neighbors.dask_neighbors`.

    :param method: How objects are neighbors: ``expand`` (expanded until they touch),
        ``adjacent`` (touching) or ``within`` (within `distance` pixels).
    :param distance: Neighbor distance in pixels, used with ``within``.
    :param label_image: Label image.
    :param labels: Objects to return rows for. Every object in `label_image` still
        counts as a neighbor.
    :param bounding_boxes: Bounding boxes of every object in `label_image`, to size
        each block's halo with ``expand`` (computed from `label_image` if not given).
    :return: Dask DataFrame indexed by label, with columns
        ``Neighbors_{measurement}_{method}``, where method is ``Expanded``,
        ``Adjacent`` or ``Within_{distance}`` (for example
        ``Neighbors_NumberOfNeighbors_Within_4``). ``expand`` and ``adjacent`` ignore
        the distance, so it is not in their names.
    """
    assert label_image is not None
    distance_method = _NEIGHBOR_METHODS[method]
    df = dask_neighbors(
        label_image,
        distance_method=distance_method,
        distance=distance,
        labels=labels,
        bounding_boxes=bounding_boxes,
    )
    method_name = _NEIGHBOR_METHOD_NAMES[method]
    if method == "within":
        method_name = f"{method_name}_{distance}"
    return df.rename(
        columns={
            get_measurement_name(m, distance_method, distance): (
                f"Neighbors_{m}_{method_name}"
            )
            for m in M_ALL
        }
    )


def intersects_boundary(
    c: Sequence[int],
    channel_names: Sequence[str],
    label_image: NDArray,
    intensity_image: NDArray,
    **kwargs,
) -> dict[str, NDArray]:
    """Determine whether a label intersects a stitch boundary.

    :param c: Channels
    :param channel_names: Channel names
    :param label_image: Label image (output from segmentation)
    :param intensity_image: Masked labels typically from stitch.zarr/labels with image
        pattern {plate}-{well}-mask) where zeros indicate locations where tiles overlap
    """
    result = {}
    props = regionprops(label_image, intensity_image=intensity_image)

    for channel in c:
        values = np.zeros(len(props), dtype=bool)
        for index in range(len(props)):
            r = props[index]
            image = r.image.astype(np.uint8)
            mask = r.image_intensity[..., channel] * image
            values[index] = np.any(mask != image)
        channel_name = channel_names[channel]
        result[f"Location_IntersectsBoundary_{channel_name}"] = values
    return result


def corr_region(
    c1: int,
    c2: int,
    unique_labels: NDArray,
    channel_names: Sequence[str],
    label_image: NDArray,
    intensity_image: NDArray,
    **kwargs,
) -> dict:
    """Calculate the Pearson correlation coefficient between two channels using all
    values in region bounding box.
    """

    props = regionprops(label_image, intensity_image=intensity_image)
    assert len(props) == len(unique_labels)
    values = np.zeros(len(props))
    for index in range(len(props)):
        r = props[index]
        img_slice = r.image_intensity
        x1 = img_slice[..., c1].flatten()
        x2 = img_slice[..., c2].flatten()
        corr = np.corrcoef((x1, x2))[1, 0]
        values[index] = corr

    results = {}
    results[f"Correlation_PearsonBox_{channel_names[c1]}_{channel_names[c2]}"] = values
    return results
