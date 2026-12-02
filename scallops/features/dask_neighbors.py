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
   nearest to one object at once, so their memory grows with the block and those
   boundary pixels, not with the halo's area. Among equally near pixels, both choose
   as ``distance_transform_edt`` does in the tests (the smallest column, then the
   smallest row).
2. Object centers (sums of pixel coordinates, which are exact integers) and perimeters
   (``outline`` pixels) are per-object sums of per-block sums.
3. ``NumberOfNeighbors``: object ``k`` has neighbor ``j`` if a pixel of ``k`` (expanded
   for ``Expand``) is within the disk of radius ``d`` of a pixel of ``j`` (original
   labels), where ``d`` is ``distance`` for ``Within`` and 1 for ``Expand`` and
   ``Adjacent``. Each block emits the ``(k, j)`` pairs of its own pixels, and the pairs
   are deduplicated on the workers (a hash shuffle). ``PercentTouching`` counts the
   outline pixels of ``k`` that are within ``d + 0.5`` of a pixel of another object. cp-measure crops each
   object to its bounding box +/- ``distance``, which never cuts these disks, so the
   per-pixel tests give the same values.
4. The closest objects and the angle between them depend only on the centers, so they
   are found with a k-d tree on the client, keeping cp-measure's choices (its
   ``FirstClosestObjectNumber`` is the nearest center including the object's own, and
   its distances use the second and third nearest). Only the per-object sums come
   back to the client. cp-measure's choice between exactly equally far centers for
   the angle is not reproduced (see :func:`dask_neighbors`).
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
            if not whole:
                ring = tuple(
                    slice(max(s.start - 1, 0), min(s.stop + 1, n))
                    for s, n in zip(core, window.shape)
                )
                cut = _cut_distance(window.shape, origin, image_shape)
                if not np.all(dist[ring] < cut[ring]):
                    return None
            # _block_stats needs only core +/- (d + 1) (d = 1), not the halo: crop
            # before expanding the labels and measuring
            crop, crop_origin, crop_core = _window(core, 2, window.shape)
            labels = window[ii[crop], jj[crop]]
            window = window[crop]
            origin = (origin[0] + crop_origin[0], origin[1] + crop_origin[1])
            core = crop_core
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
) -> tuple[NDArray, NDArray]:
    """The foreground pixels of ``own`` (block coordinates) with a background
    4-neighbor. Computed once per chunk and shared by every far block that needs it;
    each block keeps those within its halo (:func:`_far_block`).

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
    return np.stack([ys, xs], axis=1).astype(np.int64), values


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
        # exact in int64 (a float key loses the row once the column is >= 2**21)
        key = np.where(
            tied,
            points[idx, 1].astype(np.int64) * (1 << 32) + points[idx, 0],
            np.iinfo(np.int64).max,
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
    tree: cKDTree,
    values: NDArray,
    queries: NDArray,
    max_k: int = 4096,
    max_elements: int = 1 << 22,
) -> tuple[NDArray, NDArray, NDArray]:
    """Distance to and label of each query's nearest point, and a lower bound on the
    distance to the nearest point with another label (exact if one is among the
    nearest ``max_k`` points). An object has many boundary points, so the nearest few
    are often all its own: ``k`` grows until another label is found. Queries are made
    in batches of at most ``max_elements`` neighbors, so memory does not grow with the
    number of queries."""
    n_points = tree.n
    nearest_d = np.empty(len(queries))
    nearest_label = np.empty(len(queries), dtype=values.dtype)
    other_d = np.empty(len(queries))
    pending = np.arange(len(queries))
    k = min(16, n_points)
    first = True
    while len(pending) > 0:
        batch = max(1, max_elements // k)
        still = []
        for a in range(0, len(pending), batch):
            sub = pending[a : a + batch]
            dist, idx = tree.query(queries[sub], k=k)
            dist, idx = dist.reshape(len(sub), k), idx.reshape(len(sub), k)
            lab = values[idx]
            if first:
                nearest_d[sub] = dist[:, 0]
                nearest_label[sub] = lab[:, 0]
            other = lab != nearest_label[sub, None]
            found = other.any(axis=1)
            other_d[sub[found]] = dist[found, np.argmax(other[found], axis=1)]
            rest = ~found
            if k == n_points:  # a single label
                other_d[sub[rest]] = np.inf
            elif k >= max_k:  # every other label is at least this far
                other_d[sub[rest]] = dist[rest, -1]
            else:
                still.append(sub[rest])
        first = False
        pending = np.concatenate(still) if still else pending[:0]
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
    :param whole: Whether every pixel of the image is within ``halo`` of the block
        and its ring, so no boundary pixel was left out.
    :param parts: :func:`_boundary_points` of the chunks within ``halo`` (only the
        points within ``halo`` of ``ring`` are used).
    :return: ``None`` if a pixel's nearest boundary pixel may be farther than ``halo``
        (a nearer one could have been left out).
    """
    ring = _check_labels(ring)
    shape = ring.shape
    region = (
        slice(origin[0], origin[0] + shape[0]),
        slice(origin[1], origin[1] + shape[1]),
    )
    kept_points = []
    kept_values = []
    for p, v in parts:
        keep = _rect_distance2(p[:, 0], p[:, 1], region) <= halo * halo
        kept_points.append(p[keep])
        kept_values.append(v[keep])
    points = np.concatenate(kept_points) if parts else np.zeros((0, 2), dtype=np.int64)
    values = np.concatenate(kept_values) if parts else np.zeros(0, ring.dtype)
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
    bounds: Sequence[NDArray],
    core: tuple[slice, slice],
    halo: int,
    points_cache: dict[tuple[int, int], Any],
):
    """Delayed :func:`_far_block` for ``core``, reading the boundary pixels of only
    the chunks within ``halo`` of the block and its ring.

    :param bounds: For each axis, the chunk boundaries (``0`` then the cumulative
        chunk sizes).
    :param points_cache: Delayed :func:`_boundary_points` by chunk index, shared by
        the far blocks so that each chunk is read once.
    """
    shape = label_image.shape
    region, origin, local = _window(core, 1, shape)
    # every pixel of the image is within halo of the region, so no boundary pixel is
    # left out (covering each axis is not enough: corners can be farther)
    corners = np.array(
        [[0, 0], [0, shape[1] - 1], [shape[0] - 1, 0], [shape[0] - 1, shape[1] - 1]]
    )
    whole = bool(
        _rect_distance2(corners[:, 0], corners[:, 1], region).max() <= halo * halo
    )
    # chunks overlapping the window, and their distance to the region along each axis
    gaps = []
    ranges = []
    for b, r, n in zip(bounds, region, shape):
        w0, w1 = max(r.start - halo, 0), min(r.stop + halo, n)
        i0 = int(np.searchsorted(b, w0, side="right")) - 1
        i1 = int(np.searchsorted(b, w1, side="left"))
        idx = np.arange(i0, i1)
        lo, hi = b[idx], b[idx + 1] - 1
        gaps.append(np.maximum(np.maximum(r.start - hi, lo - (r.stop - 1)), 0))
        ranges.append(idx)
    d2 = gaps[0][:, None].astype(np.int64) ** 2 + gaps[1][None, :].astype(np.int64) ** 2
    points_fn = dask.delayed(_boundary_points, pure=True)
    parts = []
    # skip chunks whose nearest pixel is farther than halo from the region
    for iy, ix in zip(*np.nonzero(d2 <= halo * halo)):
        key = (int(ranges[0][iy]), int(ranges[1][ix]))
        if key not in points_cache:
            cy, cx = key
            chunk = (
                slice(int(bounds[0][cy]), int(bounds[0][cy + 1])),
                slice(int(bounds[1][cx]), int(bounds[1][cx + 1])),
            )
            read, read_origin, own = _window(chunk, 1, shape)
            points_cache[key] = points_fn(label_image[read], read_origin, own)
        parts.append(points_cache[key])
    return dask.delayed(_far_block, pure=True)(
        label_image[region], origin, local, halo, whole, *parts
    )


def _block_results(
    label_image: da.Array,
    distance_method: str,
    distance: int,
    bounding_boxes: NDArray,
    max_halo: int,
) -> list[Any]:
    """Run :func:`_neighbor_block` on every block (:func:`_far_block` for blocks
    whose halo exceeds ``max_halo``), doubling the halo of blocks whose expanded
    labels could not be verified (only if `bounding_boxes` are not tight).

    :return: Persisted delayed results of the blocks.
    """
    shape = label_image.shape
    cores = list(da.core.slices_from_chunks(label_image.chunks))
    if distance_method != D_EXPAND:
        halos = [(1 if distance_method == D_ADJACENT else distance) + 1] * len(cores)
    else:
        halos = _halos_from_boxes(cores, shape, bounding_boxes)
    block_fn = dask.delayed(_neighbor_block, pure=True)
    bounds = [np.cumsum((0,) + tuple(c)) for c in label_image.chunks]
    points_cache: dict[tuple[int, int], Any] = {}
    failed_fn = dask.delayed(_is_none, pure=True)
    done: list[Any] = []
    pending = list(zip(cores, halos))
    while len(pending) > 0:
        tasks = []
        n_far = 0
        for core, halo in pending:
            if distance_method == D_EXPAND and halo > max_halo:
                n_far += 1
                tasks.append(_far_task(label_image, bounds, core, halo, points_cache))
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
            logger.debug(
                f"Neighbors: {n_far:,} blocks are far from objects (halo > "
                f"{max_halo:,} px); their nearest objects are found with a k-d tree."
            )
        # results stay where they were computed (on the workers with a distributed
        # client); only whether each block failed comes back
        results = dask.persist(*tasks)
        is_failed = dask.compute(*[failed_fn(r) for r in results])
        failed = []
        for (core, halo), res, bad in zip(pending, results, is_failed):
            if bad:
                failed.append((core, 2 * halo))
            else:
                done.append(res)
        if len(failed) > 0:
            logger.debug(
                f"Neighbors: {len(failed):,} blocks need a larger halo "
                f"(up to {max(h for _, h in failed):,} px)."
            )
        pending = failed
    return done


def _is_none(x: Any) -> bool:
    return x is None


_SUM_COLUMNS = ["ncount", "ny", "nx", "ocount", "oy", "ox", "perimeter", "touching"]


def _block_sums(res: dict[str, Any], dtype: np.dtype) -> pd.DataFrame:
    """A block's per-object sums as one data frame with a ``label`` column."""
    n = res["ncenters"].add_prefix("n")
    o = res["ocenters"].add_prefix("o")
    df = pd.concat(
        [
            n,
            o,
            res["perimeter"].rename("perimeter"),
            res["touching"].rename("touching"),
        ],
        axis=1,
    )
    df = df.reindex(columns=_SUM_COLUMNS).fillna(0).astype(np.int64)
    df.index = df.index.astype(dtype)
    return df.rename_axis("label").reset_index()


def _block_pairs(res: dict[str, Any], dtype: np.dtype) -> pd.DataFrame:
    return res["pairs"].astype(dtype)


def _reduce_blocks(
    results: Sequence[Any], dtype: np.dtype
) -> tuple[pd.DataFrame, pd.Series]:
    """Per-object sums and number of distinct neighbors, reduced on the workers so
    that only per-object rows come back.

    :return: Sums indexed by label (``_SUM_COLUMNS``) and neighbor counts by label.
    """
    sum_meta = pd.DataFrame(
        {"label": pd.Series(dtype=dtype)}
        | {c: pd.Series(dtype=np.int64) for c in _SUM_COLUMNS}
    )
    pair_meta = pd.DataFrame({"k": pd.Series(dtype=dtype), "j": pd.Series(dtype=dtype)})
    if len(results) == 0:
        return sum_meta.set_index("label"), pd.Series(dtype=np.int64)
    sums_fn = dask.delayed(_block_sums, pure=True)
    pairs_fn = dask.delayed(_block_pairs, pure=True)
    sums = dd.from_delayed(
        [sums_fn(r, dtype) for r in results], meta=sum_meta, verify_meta=False
    )
    pairs = dd.from_delayed(
        [pairs_fn(r, dtype) for r in results], meta=pair_meta, verify_meta=False
    )
    split_out = max(1, len(results) // 16)
    # pairs found by several blocks are dropped by a hash shuffle, so no task holds
    # all of them. The task-based shuffle runs on any scheduler (p2p, the default
    # when a distributed client exists, fails on the others).
    with dask.config.set({"dataframe.shuffle.method": "tasks"}):
        counts = pairs.drop_duplicates(split_out=split_out).groupby("k").size()
        total, n_neighbors = dask.compute(sums.groupby("label").sum(), counts)
    # the groupby can widen the label dtype (for example with empty blocks)
    total.index = total.index.astype(dtype)
    n_neighbors.index = n_neighbors.index.astype(dtype)
    return total, n_neighbors


def _centers(sums: pd.DataFrame, prefix: str) -> NDArray:
    """``(n, 2)`` centers (y, x) from summed coordinates, computed as
    ``scipy.ndimage.center_of_mass`` does (exact integer sums divided by the count)."""
    count = sums[f"{prefix}count"].to_numpy(np.float64)
    return np.stack(
        [
            sums[f"{prefix}y"].to_numpy(np.float64) / count,
            sums[f"{prefix}x"].to_numpy(np.float64) / count,
        ],
        axis=1,
    )


def _closest(ocenters: NDArray, ncenters: NDArray) -> dict[str, NDArray]:
    """Closest-object measurements, ordered as cp-measure orders them.

    cp-measure sorts each object's distances to every center (its own included) with a
    stable sort for the object numbers, so ties go to the lower label, and uses an
    unordered partition for the distances and the angle. Both are reproduced from the
    nearest ``_N_CANDIDATES`` centers by recomputing their distances with cp-measure's
    formula and sorting them stably by index. Where the farthest candidate is as far
    as the third closest (so centers left out may tie with it), every center within
    that distance is sorted instead.
    """
    n = len(ncenters)
    k = min(n, _N_CANDIDATES)
    tree = cKDTree(ncenters)
    _, idx = tree.query(ocenters, k=k)
    idx = idx.reshape(len(ocenters), k)
    # sort candidates by index, then stably by distance: ties go to the lower index
    idx = np.sort(idx, axis=1)
    dy = ocenters[:, [0]] - ncenters[idx, 0]
    dx = ocenters[:, [1]] - ncenters[idx, 1]
    dr = np.sqrt(dy * dy + dx * dx)
    sort = np.argsort(dr, axis=1, kind="stable")
    order = np.take_along_axis(idx, sort, axis=1)
    if k < n:
        dr_sorted = np.take_along_axis(dr, sort, axis=1)
        m = min(3, k)  # only the three closest are used
        # tolerance: the tree's distances may differ from cp-measure's in the last bits
        radius = dr_sorted[:, m - 1] * (1 + 1e-9) + 1e-9
        for i in np.nonzero(dr_sorted[:, -1] <= radius)[0]:
            near = np.sort(tree.query_ball_point(ocenters[i], radius[i]))
            ndy = ocenters[i, 0] - ncenters[near, 0]
            ndx = ocenters[i, 1] - ncenters[near, 1]
            ndr = np.sqrt(ndy * ndy + ndx * ndx)
            order[i, :m] = near[np.argsort(ndr, kind="stable")[:m]]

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
    ``measureobjectneighbors(label_image, label_image, ...)`` does, one block at a
    time, without loading the image into memory.

    The values equal cp-measure's on the whole image in memory, whatever the chunks,
    with object numbers (``FirstClosestObjectNumber``, ``SecondClosestObjectNumber``)
    given as the original labels. The one known exception is
    ``AngleBetweenNeighbors`` for an object whose second and third nearest other
    centers are exactly equally far: cp-measure picks one of them with
    ``np.argpartition``, whose choice among ties is not specified, so the angle can
    differ (often 0 against 180 degrees). Among equally near foreground pixels, the
    expanded labels choose as ``scipy.ndimage.distance_transform_edt`` does (the
    smallest column, then the smallest row); this matches SciPy in the tests, but SciPy
    does not document it.

    The blocks are computed (with the current scheduler or ``distributed`` client)
    before this function returns. Their results stay on the workers; only one row per
    object comes back to the client.

    :param label_image: 2D integer label image (0 is background). Each chunk is a
        block; a NumPy array is wrapped with dask's default chunks.
    :param distance_method: cp-measure's ``D_EXPAND`` (objects expanded until they
        touch), ``D_WITHIN`` (within `distance` pixels) or ``D_ADJACENT`` (touching).
    :param distance: Neighbor distance in pixels, used with ``D_WITHIN``.
    :param labels: Objects to return rows for (all objects in the image by default).
        Labels not in the image are ignored. The other objects still count as
        neighbors.
    :param bounding_boxes: ``(n, 4)`` minimum y, minimum x, maximum y and maximum x
        (exclusive) of every object in `label_image`, for example from
        :func:`~scallops.features.find_objects.find_objects` before any filtering. Used
        with ``D_EXPAND`` to size the halo each block reads around itself to expand
        the labels. Computed from `label_image` (one more pass over it) if not given.
        Boxes of only some objects, or that are not tight, still give the right
        values, but blocks far from the given boxes get large halos and are slower.
    :param max_halo: Largest halo, in pixels, for a distance transform with
        ``D_EXPAND``. Blocks that need a larger one (blocks far from every object,
        such as the empty corners of a well) instead find each pixel's nearest object
        with a k-d tree on the objects' boundary pixels within the halo, so their
        memory grows with the block and those boundary pixels, not with the halo's
        area.
    :return: Dask DataFrame indexed by label (sorted, with known divisions), with
        cp-measure's column names, ``Neighbors_{measurement}_{suffix}`` where the
        suffix is ``Expanded``, ``Adjacent`` or the distance (for example
        ``Neighbors_NumberOfNeighbors_5`` with ``D_WITHIN``). Its partitions are
        already in memory.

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
    if 0 in label_image.shape:
        label_image = da.zeros((1, 1), dtype=label_image.dtype)  # no objects
    # zero-size chunks (from slicing or rechunking) have no blocks to measure
    chunks = tuple(tuple(c for c in axis if c > 0) for axis in label_image.chunks)
    if chunks != label_image.chunks:
        label_image = label_image.rechunk(chunks)

    boxes: NDArray = np.zeros((0, 4), dtype=np.int64)
    if distance_method == D_EXPAND:
        if bounding_boxes is not None:
            boxes = np.asarray(bounding_boxes).reshape(-1, 4)
        if len(boxes) == 0:
            boxes = _bounding_boxes(label_image)
    blocks: list[Any] = []
    if distance_method != D_EXPAND or len(boxes) > 0:  # else there are no objects
        blocks = _block_results(label_image, distance_method, distance, boxes, max_halo)
    sums, n_neighbors = _reduce_blocks(blocks, label_image.dtype)
    sums = sums.sort_index()
    sums = sums[(sums["ncount"] > 0) & (sums.index > 0)]
    all_labels = sums.index.to_numpy()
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
        ncenters = _centers(sums, "n")
        ocenters = ncenters if distance_method != D_EXPAND else _centers(sums, "o")
        closest = _closest(ocenters, ncenters)
        for key in (M_FIRST_CLOSEST_OBJECT_NUMBER, M_SECOND_CLOSEST_OBJECT_NUMBER):
            closest[key] = all_labels[closest[key]].astype(np.int64)
        values.update(closest)

        values[M_NUMBER_OF_NEIGHBORS] = n_neighbors.reindex(
            all_labels, fill_value=0
        ).to_numpy(np.float64)
        perimeter = sums["perimeter"].to_numpy()
        touching = sums["touching"].to_numpy()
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
