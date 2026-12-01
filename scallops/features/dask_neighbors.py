"""Exact, distributed object neighbors (CellProfiler's MeasureObjectNeighbors) with dask.

Reproduces ``cp_measure.multimask.measureobjectneighbors`` for a 2D label image
measured against itself (``masks1 = masks2``), as computed on the whole image, without
loading the image into memory. The entry point is :func:`dask_neighbors`.

Each measurement is split into pieces that depend either on a small neighbourhood of
each pixel or on per-object sums only:

1. ``Expand until adjacent`` gives every background pixel the label of its nearest
   foreground pixel (a Euclidean distance transform). Each block computes it on a
   window (the block plus a halo) and checks it: a pixel's label is exact when its
   distance to the nearest foreground pixel in the window is smaller than its distance
   to every window edge that is not an image edge, because no pixel outside the window
   can then be as near. Each block's halo is sized from the objects' bounding boxes
   so that it passes; blocks that fail anyway (boxes that are not tight) are
   recomputed with twice the halo. Blocks far from every object (halo above
   ``max_halo``) instead find each pixel's nearest foreground pixel with a k-d tree on
   the objects' boundary pixels within the halo, filling tiles that are certain to be
   nearest to one object at once, so their memory does not grow with the halo. Among
   equally near pixels, both choose as ``distance_transform_edt`` does (the smallest
   column, then the smallest row).
2. Object centers (sums of pixel coordinates, which are exact integers) and perimeters
   (``outline`` pixels) are per-object sums of per-block sums.
3. ``NumberOfNeighbors``: object ``k`` has neighbor ``j`` if a pixel of ``k`` (expanded
   for ``Expand``) is within the disk of radius ``distance`` of a pixel of ``j``
   (original labels). Each block emits the ``(k, j)`` pairs of its own pixels, and the
   pairs are deduplicated. ``PercentTouching`` counts the outline pixels of ``k`` that
   are within ``distance + 0.5`` of a pixel of another object. cp-measure crops each
   object to its bounding box +/- ``distance``, which never cuts these disks, so the
   per-pixel tests give the same values.
4. The closest objects and the angle between them depend only on the centers, so they
   are found with a k-d tree on the client, keeping cp-measure's choices (its
   ``FirstClosestObjectNumber`` is the nearest center including the object's own, and
   its distances use the second and third nearest).
"""

import logging
from collections.abc import Sequence
from typing import Any

import dask
import dask.array as da
import dask.dataframe as dd
import numpy as np
import pandas as pd
import scipy.ndimage as ndi
from centrosome.cpmorphology import strel_disk
from centrosome.outline import outline
from cp_measure.multimask.measureobjectneighbors import (
    D_ADJACENT,
    D_EXPAND,
    D_WITHIN,
    M_ANGLE_BETWEEN_NEIGHBORS,
    M_FIRST_CLOSEST_DISTANCE,
    M_FIRST_CLOSEST_OBJECT_NUMBER,
    M_NUMBER_OF_NEIGHBORS,
    M_PERCENT_TOUCHING,
    M_SECOND_CLOSEST_DISTANCE,
    M_SECOND_CLOSEST_OBJECT_NUMBER,
    get_measurement_name,
)
from numpy.typing import ArrayLike, NDArray
from scipy.spatial import cKDTree

logger = logging.getLogger("scallops")

# Candidates taken from the k-d tree before ordering them exactly as cp-measure does.
_N_CANDIDATES = 8
_ROWS_PER_PARTITION = 100_000


def _offsets(radius: float) -> NDArray:
    """``(n, 2)`` offsets of the pixels of ``strel_disk(radius)``."""
    strel = strel_disk(radius)
    return np.argwhere(strel > 0) - int(radius)


def _cut_distance(
    shape: tuple[int, int], origin: tuple[int, int], image_shape: tuple[int, int]
) -> NDArray:
    """Lower bound on the distance from each window pixel to any pixel outside the
    window (``inf`` where the window reaches the image edge on every side)."""
    dists = []
    for axis in range(2):
        n = shape[axis]
        idx = np.arange(n, dtype=np.float64)
        d = np.full(n, np.inf)
        if origin[axis] > 0:  # window cut before row/column 0
            d = np.minimum(d, idx + 1)
        if origin[axis] + n < image_shape[axis]:  # cut after the last
            d = np.minimum(d, n - idx)
        dists.append(d)
    return np.minimum.outer(dists[0], dists[1])


def _label_sums(lab: NDArray, rows: NDArray, cols: NDArray) -> pd.DataFrame:
    """Pixel count and coordinate sums per nonzero label of ``lab`` (core pixels)."""
    fg = lab != 0
    ids, inverse = np.unique(lab[fg], return_inverse=True)
    rr, cc = np.nonzero(fg)
    return pd.DataFrame(
        {
            "count": np.bincount(inverse, minlength=ids.size),
            "y": np.bincount(inverse, weights=rows[rr], minlength=ids.size).astype(
                np.int64
            ),
            "x": np.bincount(inverse, weights=cols[cc], minlength=ids.size).astype(
                np.int64
            ),
        },
        index=ids,
    )


def _nonzero_range(lab: NDArray, size: int) -> tuple[NDArray, NDArray]:
    """Max and min of the nonzero labels within a ``size`` x ``size`` square of each
    pixel (0 and the dtype's max when there are none)."""
    big = np.iinfo(lab.dtype).max
    hi = ndi.maximum_filter(lab, size=size, mode="constant", cval=0)
    lo = ndi.minimum_filter(
        np.where(lab == 0, big, lab), size=size, mode="constant", cval=big
    )
    return hi, lo


def _check_labels(window: NDArray) -> NDArray:
    window = np.asarray(window)
    if not np.issubdtype(window.dtype, np.integer):
        raise ValueError(f"Labels must be integers, got dtype {window.dtype}")
    return window


def _neighbor_block(
    window: NDArray,
    origin: tuple[int, int],
    core: tuple[slice, slice],
    image_shape: tuple[int, int],
    distance_method: str,
    distance: int,
) -> dict[str, Any] | None:
    """Per-object sums and neighbor pairs of the pixels in ``core``.

    :param window: Labels of the block plus a halo (``core`` in window coordinates).
    :param origin: Global coordinates of the window's first pixel.
    :return: ``None`` if the expanded labels in ``core`` +/- 1 are not certain to match
        the whole image's (the halo is too small).
    """
    window = _check_labels(window)
    if distance_method == D_EXPAND:
        fg = window != 0
        whole = window.shape == tuple(image_shape)
        if not fg.any():
            if not whole:
                return None
            labels = window
        else:
            dist, (ii, jj) = ndi.distance_transform_edt(
                ~fg, return_distances=True, return_indices=True
            )
            labels = window[ii, jj]
            if not whole:
                ring = tuple(
                    slice(max(s.start - 1, 0), min(s.stop + 1, n))
                    for s, n in zip(core, window.shape)
                )
                cut = _cut_distance(window.shape, origin, image_shape)
                if not np.all(dist[ring] < cut[ring]):
                    return None
        return _block_stats(labels, window, origin, core, 1)
    d = 1 if distance_method == D_ADJACENT else distance
    return _block_stats(window, window, origin, core, d)


def _block_stats(
    labels: NDArray,
    nl: NDArray,
    origin: tuple[int, int],
    core: tuple[slice, slice],
    d: int,
) -> dict[str, Any]:
    """Per-object sums and neighbor pairs of the pixels in ``core``.

    :param labels: Labels the objects are measured on (expanded for ``Expand``),
        exact over ``core`` +/- ``d``.
    :param nl: Original labels (the neighbors), same window as ``labels``.
    :param origin: Global coordinates of the window's first pixel.
    :param d: Neighbor distance in pixels.
    """
    rows = np.arange(core[0].start, core[0].stop) + origin[0]
    cols = np.arange(core[1].start, core[1].stop) + origin[1]
    lab_core = labels[core]
    result: dict[str, Any] = {"ocenters": _label_sums(lab_core, rows, cols)}
    result["ncenters"] = (
        result["ocenters"] if labels is nl else _label_sums(nl[core], rows, cols)
    )
    outl_core = outline(labels)[core] != 0
    ids, counts = np.unique(lab_core[outl_core], return_counts=True)
    result["perimeter"] = pd.Series(counts, index=ids)

    pad_labels = np.pad(labels, d)
    pad_nl = pad_labels if labels is nl else np.pad(nl, d)

    def _gather(pad, ys, xs, offset):
        return pad[ys + d + offset[0], xs + d + offset[1]]

    # Touching: outline pixels with another object within d + 0.5 (on `labels`)
    hi, lo = _nonzero_range(labels, 2 * d + 1)
    hi, lo = hi[core], lo[core]
    candidates = outl_core & ((hi != lab_core) | (lo != lab_core))
    ys, xs = np.nonzero(candidates)
    k = lab_core[ys, xs]
    ys = ys + core[0].start
    xs = xs + core[1].start
    touching = np.zeros(k.size, dtype=bool)
    for offset in _offsets(d + 0.5):
        v = _gather(pad_labels, ys, xs, offset)
        touching |= (v != 0) & (v != k)
    ids, counts = np.unique(k[touching], return_counts=True)
    result["touching"] = pd.Series(counts, index=ids)

    # Neighbor pairs: pixels of k with a pixel of another original label j within d
    if labels is not nl:
        hi, lo = _nonzero_range(nl, 2 * d + 1)
        hi, lo = hi[core], lo[core]
    candidates = (lab_core != 0) & (hi != 0) & ((hi != lab_core) | (lo != lab_core))
    ys, xs = np.nonzero(candidates)
    k = lab_core[ys, xs]
    ys = ys + core[0].start
    xs = xs + core[1].start
    first, second = [], []
    for offset in _offsets(d):
        v = _gather(pad_nl, ys, xs, offset)
        keep = (v != 0) & (v != k)
        first.append(k[keep])
        second.append(v[keep])
    pairs = pd.DataFrame(
        {
            "k": np.concatenate(first) if first else np.zeros(0, nl.dtype),
            "j": np.concatenate(second) if second else np.zeros(0, nl.dtype),
        }
    ).drop_duplicates()
    result["pairs"] = pairs
    return result


def _rect_distance2(ys: NDArray, xs: NDArray, rect: tuple[slice, slice]) -> NDArray:
    """Squared distance from pixels ``(ys, xs)`` to the pixels of ``rect``."""
    dy = np.maximum(np.maximum(rect[0].start - ys, ys - (rect[0].stop - 1)), 0)
    dx = np.maximum(np.maximum(rect[1].start - xs, xs - (rect[1].stop - 1)), 0)
    return dy.astype(np.int64) ** 2 + dx.astype(np.int64) ** 2


def _boundary_points(
    block: NDArray,
    origin: tuple[int, int],
    own: tuple[slice, slice],
    region: tuple[slice, slice],
    halo: int,
) -> tuple[NDArray, NDArray]:
    """The foreground pixels of ``own`` (block coordinates) with a background
    4-neighbor, within ``halo`` of ``region`` (global coordinates).

    The nearest foreground pixel to a background pixel always has one: stepping from
    it towards the background pixel reaches a nearer pixel, which is background.
    Pixels outside the image are not background.

    :param block: Labels of the chunk ``own`` plus a 1-pixel ring (where it exists).
    :return: Global ``(n, 2)`` coordinates and labels.
    """
    block = _check_labels(block)
    fg = np.pad(block != 0, 1, constant_values=True)
    bg_neighbor = ~fg[:-2, 1:-1] | ~fg[2:, 1:-1] | ~fg[1:-1, :-2] | ~fg[1:-1, 2:]
    boundary = (block != 0) & bg_neighbor
    ys, xs = np.nonzero(boundary[own])
    values = block[own][ys, xs]
    ys = ys + own[0].start + origin[0]
    xs = xs + own[1].start + origin[1]
    keep = _rect_distance2(ys, xs, region) <= halo * halo
    return np.stack([ys[keep], xs[keep]], axis=1), values[keep]


def _nearest_labels(
    queries: NDArray, points: NDArray, values: NDArray, batch: int = 1 << 20
) -> tuple[NDArray, NDArray]:
    """Label of the nearest point to each query, choosing as
    ``scipy.ndimage.distance_transform_edt`` does among equally near points: the
    smallest column, then the smallest row.

    :return: The labels and the squared distances to the nearest points.
    """
    tree = cKDTree(points)
    k = min(4, len(points))
    labels = np.empty(len(queries), dtype=values.dtype)
    d2_min = np.empty(len(queries), dtype=np.int64)
    for a in range(0, len(queries), batch):
        q = queries[a : a + batch]
        idx = tree.query(q, k=k)[1].reshape(len(q), k)
        diff = points[idx] - q[:, None, :]
        d2 = (diff.astype(np.int64) ** 2).sum(-1)
        # cKDTree orders by exact squared distances (integers), so column 0 is nearest
        best = d2[:, 0]
        tied = d2 == best[:, None]
        key = np.where(
            tied, points[idx, 1].astype(np.int64) * (1 << 32) + points[idx, 0], np.inf
        )
        choice = idx[np.arange(len(q)), np.argmin(key, axis=1)]
        if k < len(points):
            # all k tied: there may be more equally near points
            for i in np.nonzero(tied.all(axis=1))[0]:
                near = np.asarray(tree.query_ball_point(q[i], np.sqrt(best[i]) + 1e-6))
                nd2 = ((points[near] - q[i]).astype(np.int64) ** 2).sum(-1)
                near = near[nd2 == best[i]]
                choice[i] = near[np.lexsort((points[near, 0], points[near, 1]))[0]]
        labels[a : a + batch] = values[choice]
        d2_min[a : a + batch] = best
    return labels, d2_min


def _other_label_distance(
    tree: cKDTree, values: NDArray, queries: NDArray, max_k: int = 4096
) -> tuple[NDArray, NDArray, NDArray]:
    """Distance to and label of each query's nearest point, and a lower bound on the
    distance to the nearest point with another label (exact if one is among the
    nearest ``max_k`` points). An object has many boundary points, so the nearest few
    are often all its own: ``k`` grows until another label is found."""
    n_points = tree.n
    nearest_d = np.empty(len(queries))
    nearest_label = np.empty(len(queries), dtype=values.dtype)
    other_d = np.empty(len(queries))
    pending = np.arange(len(queries))
    k = min(16, n_points)
    first = True
    while len(pending) > 0:
        dist, idx = tree.query(queries[pending], k=k)
        dist, idx = dist.reshape(len(pending), k), idx.reshape(len(pending), k)
        lab = values[idx]
        if first:
            nearest_d[pending] = dist[:, 0]
            nearest_label[pending] = lab[:, 0]
            first = False
        other = lab != nearest_label[pending, None]
        found = other.any(axis=1)
        other_d[pending[found]] = dist[found, np.argmax(other[found], axis=1)]
        rest = ~found
        if k == n_points:  # a single label
            other_d[pending[rest]] = np.inf
            break
        if k >= max_k:  # every other label is at least this far
            other_d[pending[rest]] = dist[rest, -1]
            break
        pending = pending[rest]
        k = min(4 * k, n_points, max_k)
    return nearest_d, nearest_label, other_d


def _expand_far(
    ring: NDArray,
    origin: tuple[int, int],
    points: NDArray,
    values: NDArray,
    halo: int,
    whole: bool,
    leaf: int = 8,
) -> NDArray | None:
    """The expanded labels of ``ring``: each background pixel gets the label of its
    nearest point, as ``distance_transform_edt`` chooses.

    Far from the objects, each label's region is large, so most of it is filled tile
    by tile: if the nearest point to a tile's center is at distance ``D`` with label
    ``A``, every other label is at least ``D2`` away and the tile's half-diagonal is
    ``r``, then every pixel of the tile is strictly nearer to ``A`` (``D + r < D2 -
    r``) and is given ``A``. Other tiles are split in four, down to ``leaf`` pixels,
    whose pixels are looked up one by one with :func:`_nearest_labels`.

    :return: ``None`` if a pixel's nearest point may be farther than ``halo`` (only
        points within ``halo`` of the block were given).
    """
    labels = ring.copy()
    bg = ring == 0
    if not bg.any():
        return labels
    if len(points) == 0:
        return labels if whole else None
    values = values.astype(ring.dtype)
    tree = cKDTree(points)
    limit = np.inf if whole else float(halo)
    tiles = np.array([[0, 0, ring.shape[0], ring.shape[1]]])
    leaves = []
    while len(tiles) > 0:
        size = np.maximum(tiles[:, 2] - tiles[:, 0], tiles[:, 3] - tiles[:, 1])
        leaves.append(tiles[size <= leaf])
        tiles = tiles[size > leaf]
        if len(tiles) == 0:
            break
        center = (tiles[:, :2] + tiles[:, 2:] - 1) / 2 + np.asarray(origin)
        r = np.hypot(tiles[:, 2] - tiles[:, 0] - 1, tiles[:, 3] - tiles[:, 1] - 1) / 2
        nearest_d, nearest_label, other_d = _other_label_distance(tree, values, center)
        reach = nearest_d + r
        decided = (reach + 1e-6 < other_d - r) & (reach <= limit)
        for (y0, x0, y1, x1), value in zip(tiles[decided], nearest_label[decided]):
            tile_bg = bg[y0:y1, x0:x1]
            labels[y0:y1, x0:x1][tile_bg] = value
        rest = tiles[~decided]
        ym = (rest[:, 0] + rest[:, 2]) // 2
        xm = (rest[:, 1] + rest[:, 3]) // 2
        children = np.concatenate(
            [
                np.stack([rest[:, 0], rest[:, 1], ym, xm], 1),
                np.stack([rest[:, 0], xm, ym, rest[:, 3]], 1),
                np.stack([ym, rest[:, 1], rest[:, 2], xm], 1),
                np.stack([ym, xm, rest[:, 2], rest[:, 3]], 1),
            ]
        )
        tiles = children[
            (children[:, 2] > children[:, 0]) & (children[:, 3] > children[:, 1])
        ]
    leaf_tiles = np.concatenate(leaves)
    queries = []
    for y0, x0, y1, x1 in leaf_tiles:
        ys, xs = np.nonzero(bg[y0:y1, x0:x1])
        queries.append(np.stack([ys + y0, xs + x0], axis=1))
    local = np.concatenate(queries) if queries else np.zeros((0, 2), dtype=np.int64)
    if len(local) > 0:
        nearest, d2_min = _nearest_labels(local + np.asarray(origin), points, values)
        if not whole and d2_min.max() > halo * halo:
            return None
        labels[local[:, 0], local[:, 1]] = nearest
    return labels


def _far_block(
    ring: NDArray,
    origin: tuple[int, int],
    core: tuple[slice, slice],
    halo: int,
    whole: bool,
    *parts: tuple[NDArray, NDArray],
) -> dict[str, Any] | None:
    """:func:`_neighbor_block` for ``Expand``, finding each background pixel's nearest
    foreground pixel among the boundary pixels within ``halo`` (:func:`_expand_far`)
    instead of with a distance transform of the whole window, so memory grows with the
    block and the nearby boundary pixels, not with the halo.

    :param ring: Original labels of the block and its 1-pixel ring.
    :param origin: Global coordinates of ``ring``'s first pixel.
    :param core: The block in ``ring`` coordinates.
    :param whole: Whether ``halo`` covers the whole image.
    :param parts: :func:`_boundary_points` of the chunks within ``halo``.
    :return: ``None`` if a pixel's nearest boundary pixel may be farther than ``halo``
        (a nearer one could have been left out).
    """
    ring = _check_labels(ring)
    points = (
        np.concatenate([p for p, _ in parts])
        if parts
        else np.zeros((0, 2), dtype=np.int64)
    )
    values = np.concatenate([v for _, v in parts]) if parts else np.zeros(0, ring.dtype)
    labels = _expand_far(ring, origin, points, values, halo, whole)
    if labels is None:
        return None
    return _block_stats(labels, ring, origin, core, 1)


def _window(core: tuple[slice, slice], halo: int, shape: tuple[int, int]):
    window = tuple(
        slice(max(s.start - halo, 0), min(s.stop + halo, n))
        for s, n in zip(core, shape)
    )
    origin = (window[0].start, window[1].start)
    local = tuple(
        slice(s.start - w.start, s.stop - w.start) for s, w in zip(core, window)
    )
    return window, origin, local


def _halos_from_boxes(
    cores: Sequence[tuple[slice, slice]],
    shape: tuple[int, int],
    bounding_boxes: NDArray,
    spacing: int | None = None,
) -> list[int]:
    """A halo for each block that is enough to expand its labels, from the objects'
    bounding boxes.

    An object touches every side of its bounding box, so a pixel's distance to the
    nearest pixel of the object is at most its distance to the farther end of any side
    (the smaller of these over the four sides). The smallest such bound over the
    objects with the nearest centers (a k-d tree query; any subset of the objects gives
    a valid bound) is evaluated on a grid over each block and its 1-pixel ring. The
    distance to the nearest foreground pixel changes by at most 1 per pixel, so its
    maximum over the block exceeds the grid's bound by at most half a grid cell's
    diagonal. A pixel ``h - 1`` pixels from the window's edge is at least ``h`` from any
    pixel outside, so a halo above that passes :func:`_neighbor_block`'s check (which
    still guards against boxes that are not tight).

    :param bounding_boxes: ``(n, 4)`` minimum y, minimum x, maximum y, maximum x
        (exclusive) of the objects.
    :param spacing: Grid spacing in pixels. By default about 1/64 of a block's side
        (8 to 64), so the grid adds about 1% of the block to its halo.
    """
    boxes = np.asarray(bounding_boxes, dtype=np.float64).reshape(-1, 4)
    y0, x0 = boxes[:, 0], boxes[:, 1]
    y1, x1 = boxes[:, 2] - 1, boxes[:, 3] - 1  # last pixel of each box
    k = min(len(boxes), _N_CANDIDATES)
    tree = cKDTree(np.stack([(y0 + y1) / 2, (x0 + x1) / 2], axis=1))
    halos = []
    for core in cores:
        step = spacing
        if step is None:
            side = min(s.stop - s.start for s in core)
            step = int(np.clip(side // 64, 8, 64))
        axes = []
        cell = []
        for s, n in zip(core, shape):
            lo, hi = max(s.start - 1, 0), min(s.stop, n - 1)  # block and its ring
            num = int(np.ceil((hi - lo) / step)) + 1
            axes.append(np.linspace(lo, hi, num))
            cell.append((hi - lo) / max(num - 1, 1))
        points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 2)
        idx = tree.query(points, k=k)[1].reshape(len(points), k)
        py, px = points[:, [0]], points[:, [1]]
        dy0, dy1 = (py - y0[idx]) ** 2, (py - y1[idx]) ** 2
        dx0, dx1 = (px - x0[idx]) ** 2, (px - x1[idx]) ** 2
        top = np.maximum(dy0 + dx0, dy0 + dx1)
        bottom = np.maximum(dy1 + dx0, dy1 + dx1)
        left = np.maximum(dy0 + dx0, dy1 + dx0)
        right = np.maximum(dy0 + dx1, dy1 + dx1)
        side = np.minimum(np.minimum(top, bottom), np.minimum(left, right))
        bound = np.sqrt(side.min(axis=1))
        halos.append(int(bound.max() + np.hypot(*cell) / 2) + 2)
    return halos


def _block_boxes(block: NDArray, origin: tuple[int, int]) -> pd.DataFrame:
    """Bounding boxes (global; maximum exclusive) of the labels in a block."""
    block = _check_labels(block)
    fg = block != 0
    ids, inverse = np.unique(block[fg], return_inverse=True)
    seq = np.zeros(block.shape, dtype=np.int64)
    seq[fg] = inverse + 1
    slices = ndi.find_objects(seq)
    boxes = np.array(
        [[sy.start, sx.start, sy.stop, sx.stop] for sy, sx in slices], dtype=np.int64
    ).reshape(-1, 4) + np.array([origin[0], origin[1], origin[0], origin[1]])
    return pd.DataFrame(boxes, index=ids, columns=["y0", "x0", "y1", "x1"])


def _bounding_boxes(label_image: da.Array) -> NDArray:
    """``(n, 4)`` bounding boxes of the objects (minimum y, minimum x, maximum y,
    maximum x, exclusive), from per-block boxes."""
    cores = list(da.core.slices_from_chunks(label_image.chunks))
    fn = dask.delayed(_block_boxes, pure=True)
    parts = dask.compute(*[fn(label_image[c], (c[0].start, c[1].start)) for c in cores])
    boxes = pd.concat(parts)
    if len(boxes) == 0:
        return np.zeros((0, 4), dtype=np.int64)
    boxes = boxes.groupby(level=0).agg(
        {"y0": "min", "x0": "min", "y1": "max", "x1": "max"}
    )
    return boxes.to_numpy()


def _far_task(
    label_image: da.Array,
    cores: Sequence[tuple[slice, slice]],
    core: tuple[slice, slice],
    halo: int,
):
    """Delayed :func:`_far_block` for ``core``, reading the boundary pixels of only
    the chunks within ``halo`` of the block and its ring."""
    shape = label_image.shape
    region, origin, local = _window(core, 1, shape)
    window, _, _ = _window(region, halo, shape)
    whole = all(w.start == 0 and w.stop == n for w, n in zip(window, shape))
    points_fn = dask.delayed(_boundary_points, pure=True)
    parts = []
    for chunk in cores:
        if any(c.stop <= w.start or c.start >= w.stop for c, w in zip(chunk, window)):
            continue
        # skip chunks whose nearest pixel is farther than halo from the region
        near = [
            np.clip(r.start, c.start, c.stop - 1)
            if c.stop - 1 < r.start
            else np.clip(r.stop - 1, c.start, c.stop - 1)
            for c, r in zip(chunk, region)
        ]
        if (
            _rect_distance2(np.array([near[0]]), np.array([near[1]]), region)[0]
            > halo * halo
        ):
            continue
        read, read_origin, own = _window(chunk, 1, shape)
        parts.append(points_fn(label_image[read], read_origin, own, region, halo))
    return dask.delayed(_far_block, pure=True)(
        label_image[region], origin, local, halo, whole, *parts
    )


def _block_results(
    label_image: da.Array,
    distance_method: str,
    distance: int,
    bounding_boxes: NDArray,
    max_halo: int,
) -> list[dict[str, Any]]:
    """Run :func:`_neighbor_block` on every block (:func:`_far_block` for blocks
    whose halo exceeds ``max_halo``), doubling the halo of blocks whose expanded
    labels could not be verified (only if `bounding_boxes` are not tight)."""
    shape = label_image.shape
    cores = list(da.core.slices_from_chunks(label_image.chunks))
    if distance_method != D_EXPAND:
        halos = [(1 if distance_method == D_ADJACENT else distance) + 1] * len(cores)
    else:
        halos = _halos_from_boxes(cores, shape, bounding_boxes)
    block_fn = dask.delayed(_neighbor_block, pure=True)
    done: list[dict[str, Any]] = []
    pending = list(zip(cores, halos))
    while len(pending) > 0:
        tasks = []
        n_far = 0
        for core, halo in pending:
            if distance_method == D_EXPAND and halo > max_halo:
                n_far += 1
                tasks.append(_far_task(label_image, cores, core, halo))
            else:
                window, origin, local = _window(core, halo, shape)
                tasks.append(
                    block_fn(
                        label_image[window],
                        origin,
                        local,
                        shape,
                        distance_method,
                        distance,
                    )
                )
        if n_far > 0:
            logger.info(
                f"Neighbors: {n_far:,} blocks are far from objects (halo > "
                f"{max_halo:,} px); their nearest objects are found with a k-d tree."
            )
        results = dask.compute(*tasks)
        failed = []
        for (core, halo), res in zip(pending, results):
            if res is None:
                failed.append((core, 2 * halo))
            else:
                done.append(res)
        if len(failed) > 0:
            logger.info(
                f"Neighbors: {len(failed):,} blocks need a larger halo "
                f"(up to {max(h for _, h in failed):,} px)."
            )
        pending = failed
    return done


def _centers(parts: Sequence[pd.DataFrame], labels: NDArray) -> NDArray:
    """``(n, 2)`` centers (y, x) of ``labels`` from per-block sums, computed as
    ``scipy.ndimage.center_of_mass`` does (exact integer sums divided by the count)."""
    sums = pd.concat(parts).groupby(level=0).sum().reindex(labels)
    count = sums["count"].to_numpy(np.float64)
    return np.stack(
        [
            sums["y"].to_numpy(np.float64) / count,
            sums["x"].to_numpy(np.float64) / count,
        ],
        axis=1,
    )


def _closest(ocenters: NDArray, ncenters: NDArray) -> dict[str, NDArray]:
    """Closest-object measurements, ordered as cp-measure orders them.

    cp-measure sorts each object's distances to every center (its own included) with a
    stable sort for the object numbers, so ties go to the lower label, and uses an
    unordered partition for the distances and the angle. Both are reproduced from the
    nearest ``_N_CANDIDATES`` centers by recomputing their distances with cp-measure's
    formula and sorting them stably by index.
    """
    n = len(ncenters)
    k = min(n, _N_CANDIDATES)
    _, idx = cKDTree(ncenters).query(ocenters, k=k)
    idx = idx.reshape(len(ocenters), k)
    # sort candidates by index, then stably by distance: ties go to the lower index
    idx = np.sort(idx, axis=1)
    dy = ocenters[:, [0]] - ncenters[idx, 0]
    dx = ocenters[:, [1]] - ncenters[idx, 1]
    dr = np.sqrt(dy * dy + dx * dx)
    order = np.take_along_axis(idx, np.argsort(dr, axis=1, kind="stable"), axis=1)

    out: dict[str, NDArray] = {
        M_FIRST_CLOSEST_OBJECT_NUMBER: order[:, 0],
        M_SECOND_CLOSEST_OBJECT_NUMBER: order[:, 1],
    }
    first = order[:, 1]
    first_x = ncenters[first, 1] - ocenters[:, 1]
    first_y = ncenters[first, 0] - ocenters[:, 0]
    second_x = np.zeros(len(ocenters))
    second_y = np.zeros(len(ocenters))
    angle = np.zeros(len(ocenters))
    if n > 2:
        second = order[:, 2]
        second_x = ncenters[second, 1] - ocenters[:, 1]
        second_y = ncenters[second, 0] - ocenters[:, 0]
        v1 = np.array((first_x, first_y))
        v2 = np.array((second_x, second_y))
        dot = np.sum(v1 * v2, 0) / np.sqrt(np.sum(v1**2, 0) * np.sum(v2**2, 0))
        angle = np.arccos(dot) * 180.0 / np.pi
    out[M_FIRST_CLOSEST_DISTANCE] = np.sqrt(first_x**2 + first_y**2)
    out[M_SECOND_CLOSEST_DISTANCE] = np.sqrt(second_x**2 + second_y**2)
    out[M_ANGLE_BETWEEN_NEIGHBORS] = angle
    return out


def dask_neighbors(
    label_image: da.Array | NDArray,
    distance_method: str = D_EXPAND,
    distance: int = 5,
    labels: ArrayLike | None = None,
    bounding_boxes: ArrayLike | None = None,
    max_halo: int = 1024,
) -> dd.DataFrame:
    """Measure object neighbors on the whole label image, as cp-measure's
    ``measureobjectneighbors(label_image, label_image, ...)`` does, block by block.

    The values equal those computed on the whole image in memory, with the object
    numbers given as the original labels, except where two candidates are exactly
    equally near (the distance transform's choice of nearest foreground pixel, or the
    order of equally distant centers in the distances and the angle).

    :param label_image: 2D label image, chunked into the blocks to compute.
    :param distance_method: cp-measure's ``D_EXPAND``, ``D_WITHIN`` or ``D_ADJACENT``.
    :param distance: Neighbor distance, used with ``D_WITHIN``.
    :param labels: Objects to return rows for (all objects in the image by default).
        The other objects are still neighbors.
    :param bounding_boxes: ``(n, 4)`` minimum y, minimum x, maximum y and maximum x
        (exclusive) of the objects (all of them or a subset), for example from
        :func:`~scallops.features.find_objects.find_objects`. Used with ``D_EXPAND`` to
        size the halo each block reads around itself to expand the labels. Computed
        from `label_image` (one more pass over it) if not given.
    :param max_halo: With ``D_EXPAND``, blocks whose halo would be larger (blocks far
        from every object, such as the empty corners of a well) find each pixel's
        nearest object with a k-d tree on the boundary pixels of the objects within
        the halo, instead of a distance transform of the block plus its halo, so their
        memory does not grow with the halo.
    :return: Dask DataFrame indexed by label, with known divisions. The values are
        computed before it returns.

    :example:

        .. code-block:: python

            import dask.array as da
            from scallops.features.dask_neighbors import dask_neighbors

            df = dask_neighbors(da.from_zarr("labels.zarr", chunks=4096)).compute()
    """
    if distance_method not in (D_EXPAND, D_WITHIN, D_ADJACENT):
        raise ValueError(f"Unknown distance method: {distance_method}")
    if not isinstance(label_image, da.Array):
        label_image = da.from_array(label_image)
    if label_image.ndim != 2:
        raise ValueError(f"Expected a 2D label image, got shape {label_image.shape}")
    if distance_method == D_WITHIN and distance < 1:
        raise ValueError(f"distance must be >= 1, got {distance}")

    boxes: NDArray = np.zeros((0, 4), dtype=np.int64)
    if distance_method == D_EXPAND:
        if bounding_boxes is not None:
            boxes = np.asarray(bounding_boxes)
        if len(boxes) == 0:
            boxes = _bounding_boxes(label_image)
    blocks: list[dict[str, Any]] = []
    if distance_method != D_EXPAND or len(boxes) > 0:  # else there are no objects
        blocks = _block_results(label_image, distance_method, distance, boxes, max_halo)
    all_labels = np.unique(
        np.concatenate(
            [b["ncenters"].index.to_numpy() for b in blocks]
            + [np.zeros(0, label_image.dtype)]
        )
    )
    all_labels = all_labels[all_labels > 0]
    n = all_labels.size
    names = [
        M_NUMBER_OF_NEIGHBORS,
        M_FIRST_CLOSEST_OBJECT_NUMBER,
        M_FIRST_CLOSEST_DISTANCE,
        M_SECOND_CLOSEST_OBJECT_NUMBER,
        M_SECOND_CLOSEST_DISTANCE,
        M_ANGLE_BETWEEN_NEIGHBORS,
        M_PERCENT_TOUCHING,
    ]
    values: dict[str, NDArray] = {
        M_NUMBER_OF_NEIGHBORS: np.zeros(n),
        M_FIRST_CLOSEST_OBJECT_NUMBER: np.zeros(n, int),
        M_FIRST_CLOSEST_DISTANCE: np.zeros(n),
        M_SECOND_CLOSEST_OBJECT_NUMBER: np.zeros(n, int),
        M_SECOND_CLOSEST_DISTANCE: np.zeros(n),
        M_ANGLE_BETWEEN_NEIGHBORS: np.zeros(n),
        M_PERCENT_TOUCHING: np.zeros(n),
    }
    if n > 1:  # cp-measure measures nothing for a single object
        ncenters = _centers([b["ncenters"] for b in blocks], all_labels)
        ocenters = (
            ncenters
            if distance_method != D_EXPAND
            else _centers([b["ocenters"] for b in blocks], all_labels)
        )
        closest = _closest(ocenters, ncenters)
        for key in (M_FIRST_CLOSEST_OBJECT_NUMBER, M_SECOND_CLOSEST_OBJECT_NUMBER):
            closest[key] = all_labels[closest[key]].astype(np.int64)
        values.update(closest)

        pairs = pd.concat([b["pairs"] for b in blocks]).drop_duplicates()
        values[M_NUMBER_OF_NEIGHBORS] = (
            pairs.groupby("k").size().reindex(all_labels, fill_value=0)
        ).to_numpy(np.float64)
        perimeter = (
            pd.concat([b["perimeter"] for b in blocks])
            .groupby(level=0)
            .sum()
            .reindex(all_labels, fill_value=0)
            .to_numpy()
        )
        touching = (
            pd.concat([b["touching"] for b in blocks])
            .groupby(level=0)
            .sum()
            .reindex(all_labels, fill_value=0)
            .to_numpy()
        )
        values[M_PERCENT_TOUCHING] = touching * 100 / perimeter

    df = pd.DataFrame(
        {get_measurement_name(m, distance_method, distance): values[m] for m in names},
        index=pd.Index(all_labels, name="label"),
    )
    if labels is not None:
        selected = np.asarray(labels).ravel()
        df = df[df.index.isin(selected)]
    return dd.from_pandas(
        df, npartitions=max(1, -(-len(df) // _ROWS_PER_PARTITION)), sort=True
    )
