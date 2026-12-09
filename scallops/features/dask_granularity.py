"""Exact, distributed granularity (CellProfiler's reconstruction) with dask.

Reproduces ``cp_measure.core.measuregranularity.get_granularity`` (NumPy backend)
for 2D images that do not fit in memory, without approximating anything. The entry
point is :func:`dask_get_granularity`. How each stage stays exact:

1. Resampling: each output block computes its own slice of the whole image's
   sample coordinates and reads only the source rows/columns they touch.
   Subtracting the integer block offset from a coordinate is exact in floating
   point, so each sample is bit-identical to the whole-image
   ``map_coordinates`` call.
2. The background opening and the per-step erosion are min/max filters with a
   fixed radius, so ``map_overlap`` with ``boundary="nearest"`` gives identical
   values. cp_measure's opening uses ``mode="nearest"``; its erosion uses
   skimage's default ``mode="reflect"``, which is the same for its radius-1
   footprint.
3. Reconstruction is a flood fill, so it is computed by **iterated block-local
   reconstruction**: each round reconstructs a block with a 1-pixel halo of its
   neighbours' current edge values. Every round's result is >= the seed, >= the
   previous round's, and <= the true reconstruction (it only propagates along
   real paths under the mask). Once no block's edge can raise a neighbour,
   ``r = max(seed, min(dilate(r), mask))`` holds everywhere, including across
   block edges. The reconstruction is the smallest such ``r``, and ``r`` never
   exceeds it, so they are equal: the result is exact. After the first round,
   a block is recomputed only if a neighbour's new edge can raise it (some new
   edge value, capped by the block's mask, exceeds the block's value next to
   it); the others are already stable. Recomputed blocks are settled in groups
   (3 x 3 blocks of up to 1024 pixels, 2 x 2 up to 1536, larger ones alone), so
   a flood crosses a group's inner block edges in one round (see
   :func:`reconstruction`). Step ``k`` reconstructs under step ``k - 1``'s
   result instead of the image (a tighter mask), which gives the same result:
   reconstructing ``ero_k`` under any mask ``m`` with ``rec_k <= m <= image``
   gives ``rec_k``, and ``rec_{k-1}`` is such a mask, being the reconstruction
   of the larger seed ``ero_{k-1} >= ero_k``.
4. The readback (bilinear upsample + per-object mean) is linear, with geometry
   fixed across steps, so each original-resolution ``mask`` block's part of it
   is a sparse (labels in the block x grid samples it reads) matrix, like the
   NumPy backend's whole-image operator. These are built once, in the same pass
   that reads the mask, and kept with the scheduler; each step applies them to
   the grid pieces they read and adds the per-label partial sums across blocks.
   Objects spanning blocks need no special handling, and the mask is read once.

Values match the NumPy backend up to the order of the per-object summation
(about 1e-12 in practice; the tests require 1e-9). Blocks are reconstructed
with cp_measure's numba ``reconstruction_by_dilation_2d`` (bit-identical to
skimage's, and it releases the GIL), and groups are settled with a max-heap
flood started at their block edges (:func:`_rec_group`).

Limitations: 2D only; float64 arithmetic (matching cp_measure's
``precision="float64"``; its default keeps float32 input in float32); only
``zero_signal_policy="nan"``; and no batch input. As in the NumPy backend, an
image whose subsampled grid has an axis below 2 samples gives NaN for every
object.

Labels can be any positive integers (gaps and large IDs are fine); values <= 0
are background. ``labels`` restricts the objects measured: the others are
dropped in the pass that reads the mask (treated as background there), so no
per-object operator, statistic or output row is built for them, while the
subsampling, background and reconstruction still use the whole image (they
never read the mask), so selected objects keep their values. The result is a
dask DataFrame indexed by the original labels
(ascending, the order cp_measure's entry points give after relabelling to
``1..N``), with known divisions. Each partition is a contiguous range of labels.
Per-object values are computed in partitions of objects in the order they first
appear in the mask's blocks, so each block sends its sums to one or two of them
however the labels are numbered (labels scattered across the image would
otherwise make every block send a piece to every partition at every step), and
are reordered into label ranges once at the end. They stay with the scheduler
(on the workers, on distributed) throughout, and the client holds only the
labels. The values are computed before it returns (the reconstruction needs
results between rounds), so its partitions are already in memory.
"""

from __future__ import annotations

import logging
import math
import operator
from typing import Any, NamedTuple

import dask
import dask.array as da
import dask.dataframe as dd
import numba
import numpy as np
import pandas as pd
import scipy.ndimage
import scipy.sparse
import skimage.morphology
from cp_measure.core.numba._granularity import reconstruction_by_dilation_2d
from numpy.typing import ArrayLike

from scallops.utils import (
    _AVAILABLE,
    _active_client,
    _cpu_count,
    _dask_total_threads,
    _memory_budget,
    _persist_all,
)


def _blocks(n: int, size: int) -> list[tuple[int, int]]:
    return [(a, min(a + size, n)) for a in range(0, n, size)]


class Grid(NamedTuple):
    """Sample coordinates ``arange(n) / factor`` (``divide``) or ``arange(n) *
    factor`` along one axis, as the NumPy backend builds them with ``mgrid``.
    Tasks receive this spec and compute their slice of it, which gives the same
    floats as slicing the full array, instead of carrying coordinate arrays."""

    n: int
    factor: float
    divide: bool

    def values(self, a: int, b: int) -> np.ndarray:
        x = np.arange(a, b, dtype=float)
        return x / self.factor if self.divide else x * self.factor

    def span(self, a: int, b: int, size: int) -> tuple[int, int]:
        """Source index range ``[lo, hi)`` that samples ``a..b-1`` read (clipped
        to ``size``); the coordinates increase, so the ends bound them."""
        lo = max(0, math.floor(self.values(a, a + 1)[0]))
        hi = min(size, math.floor(self.values(b - 1, b)[0]) + 2)
        return lo, hi


def _interp(piece, rows: Grid, cols: Grid, a, b, c, d, r_lo, c_lo):
    # exact: subtracting the integer offset from a coordinate < 2**53
    i, j = np.meshgrid(
        rows.values(a, b) - r_lo, cols.values(c, d) - c_lo, indexing="ij"
    )
    # float64 output: the interpolation computes in float64 whatever the input
    # dtype, so an integer piece gives the values of its float64 copy.
    return scipy.ndimage.map_coordinates(piece, (i, j), order=1, output=np.float64)


def _piece(src: da.Array, r_lo, r_hi, c_lo, c_hi):
    """``src[r_lo:r_hi, c_lo:c_hi]`` as one delayed array that keeps ``src``'s
    task keys (no per-piece graph optimization). Blocks reading overlapping
    pieces then share the upstream chunks, so a lazy ``src`` is computed once
    per chunk rather than once per block that reads it."""
    piece = src[r_lo:r_hi, c_lo:c_hi]
    return piece.rechunk(piece.shape).to_delayed(optimize_graph=False).item()


def resample(src: da.Array, rows: Grid, cols: Grid, chunk: int) -> da.Array:
    """Bilinear ``map_coordinates(src, meshgrid(rows, cols), order=1)`` on a
    separable grid of global source coordinates, computed per output block.

    Each block reads the source rows ``floor(min)..floor(max) + 1`` (clipped to
    the image), so blocks at the image edge see the true edge and behave exactly
    as the whole-image call, including its ``mode="constant"`` handling. ``src``
    may be lazy: blocks share its chunks (see :func:`_piece`).

    :param src: 2D source image.
    :param rows: Sample coordinates along the rows.
    :param cols: Sample coordinates along the columns.
    :param chunk: Output block size.
    :return: ``(rows.n, cols.n)`` float64 array in ``chunk`` x ``chunk`` blocks.
    """
    out_rows = []
    for a, b in _blocks(rows.n, chunk):
        r_lo, r_hi = rows.span(a, b, src.shape[0])
        out_row = []
        for c, d in _blocks(cols.n, chunk):
            c_lo, c_hi = cols.span(c, d, src.shape[1])
            blk = dask.delayed(_interp)(
                _piece(src, r_lo, r_hi, c_lo, c_hi), rows, cols, a, b, c, d, r_lo, c_lo
            )
            out_row.append(da.from_delayed(blk, (b - a, d - c), dtype=np.float64))
        out_rows.append(out_row)
    return da.block(out_rows)


def _axis_chunks(chunks: tuple[int, ...], depth: int) -> tuple[int, ...]:
    """``chunks`` with every chunk >= ``depth`` (``map_overlap`` needs each chunk
    at least as deep as the halo): consecutive chunks are joined until they reach
    ``depth``, and a short remainder joins the last chunk."""
    out: list[int] = []
    acc = 0
    for c in chunks:
        acc += c
        if acc >= depth:
            out.append(acc)
            acc = 0
    if acc:
        if out:
            out[-1] += acc
        else:
            out.append(acc)
    return tuple(out)


def _min_max_filter(x: da.Array, footprint, kind: str) -> da.Array:
    """skimage erosion/dilation with ``mode="nearest"``, blockwise and exact for
    any array size. Chunks smaller than the footprint radius are merged; an axis
    left as a single chunk (e.g. shorter than twice the radius) gets no halo: the block
    spans the whole axis and ``mode="nearest"`` pads its true edges, as the
    whole-array call does. Other axes get a ``nearest`` halo of the radius."""
    op = skimage.morphology.erosion if kind == "min" else skimage.morphology.dilation
    radius = footprint.shape[0] // 2
    chunks: list[tuple[int, ...]] = []
    depth: dict[int, int] = {}
    for axis, (n, axis_chunks) in enumerate(zip(x.shape, x.chunks, strict=True)):
        merged = _axis_chunks(axis_chunks, radius)
        if len(merged) == 1:
            chunks.append((n,))
            depth[axis] = 0
        else:
            chunks.append(merged)
            depth[axis] = radius
    x = x.rechunk(tuple(chunks))
    return da.map_overlap(
        lambda b: op(b, footprint=footprint, mode="nearest"),
        x,
        depth=depth,
        boundary="nearest",
        dtype=x.dtype,
    )


logger = logging.getLogger("scallops")

_CROSS = skimage.morphology.disk(1, dtype=bool)


def _local_reconstruction(seed, mask):
    return reconstruction_by_dilation_2d(seed, mask)


def _rec_block(seed, mask, up, down, left, right):
    """Reconstruct one block under ``mask`` with a 1-pixel halo of its
    neighbours' current values (``(seed, mask)`` edge strips, or ``None`` at the
    image edge). Returns the block and, per edge (top, bottom, left, right),
    whether the neighbour across it must be recomputed: whether some new edge
    value, capped by the neighbour's mask, exceeds the neighbour's current value
    there (:func:`_raises`).

    Missing halo pixels are 0: the image edges, and the four corners, which the
    4-connected footprint never reads (a corner is diagonal to every block pixel,
    and its two halo neighbours are diagonal to each other). Zeros cannot raise
    anything since seed and mask are >= 0 (the background-subtracted image is
    clipped at 0)."""
    H, W = seed.shape
    S = np.zeros((H + 2, W + 2))
    M = np.zeros((H + 2, W + 2))
    S[1:-1, 1:-1], M[1:-1, 1:-1] = seed, mask
    if up is not None:
        S[0, 1:-1], M[0, 1:-1] = up
    if down is not None:
        S[-1, 1:-1], M[-1, 1:-1] = down
    if left is not None:
        S[1:-1, 0], M[1:-1, 0] = left
    if right is not None:
        S[1:-1, -1], M[1:-1, -1] = right
    out = np.ascontiguousarray(_local_reconstruction(S, M)[1:-1, 1:-1])
    changed = (
        _raises(out[0], up),
        _raises(out[-1], down),
        _raises(out[:, 0], left),
        _raises(out[:, -1], right),
    )
    return out, changed


def _raises(edge, halo) -> bool:
    """Whether a block's new ``edge`` can raise the neighbour whose ``(values,
    mask)`` edge strip is ``halo`` (``None`` at the image edge).

    If ``min(edge, mask) <= values`` everywhere, the neighbour is unchanged by
    the new edge, so it need not be recomputed. Its only new input is this halo,
    reaching pixel ``k`` either directly, as ``min(edge[k], mask[k]) <=
    values[k]``, or along the halo from ``edge[k - 1]``. That second path is
    capped by the halo's own mask, and this block is a fixed point, so
    ``edge[k] >= min(edge[k - 1], mask_here[k])`` already covers it. A
    neighbour recomputed this same round from the old edge only grows, so the
    test against its old values stays valid (it is conservative)."""
    if halo is None:
        return False
    values, mask = halo
    return bool((np.minimum(edge, mask) > values).any())


# Blocks per side of the groups settled in one task after the first round, and
# the largest group side in pixels. A group task holds about 40 bytes per pixel
# while it settles (input values and masks, their padded copies, and the output
# blocks), plus its heap: 16 bytes per entry, and a pixel waits there until every
# higher value is popped (once per raise), so it can reach about one entry per
# pixel, and growing it by doubling briefly holds both arrays (up to 48 bytes per
# pixel). That is ~380 MB at 3072 x 3072 when few pixels change, up to ~830 MB
# when a flood covers the group.
_GROUP = 3
_GROUP_MAX_SIDE = 3072


@numba.njit(cache=True, nogil=True)
def _heap_push(hv, hi, n, v, q):  # pragma: no cover - compiled
    """Push ``(v, q)`` on the max-heap of the first ``n`` entries of
    ``(hv, hi)``, growing them when full. Returns the arrays and new size."""
    if n == hv.size:
        hv2 = np.empty(2 * hv.size, np.float64)
        hi2 = np.empty(2 * hv.size, np.int64)
        hv2[:n] = hv[:n]
        hi2[:n] = hi[:n]
        hv, hi = hv2, hi2
    p = n
    while p > 0:
        parent = (p - 1) >> 1
        if hv[parent] >= v:
            break
        hv[p] = hv[parent]
        hi[p] = hi[parent]
        p = parent
    hv[p] = v
    hi[p] = q
    return hv, hi, n + 1


@numba.njit(cache=True, nogil=True)
def _flood_from(S, M, starts):  # pragma: no cover - compiled
    """Reconstruction by dilation (4-connected), in place in ``S`` (values
    >= 0), when only the flat pixel indices ``starts`` can be out of balance
    with a neighbour: a max-heap started there, popping the highest value
    first. Every pixel that could raise one popped later is already popped,
    so a pixel's value is final when it is popped: each spreads once, and
    the cost follows the pixels that change (times the log of the heap),
    however winding the floods are. A FIFO queue instead raises a pixel
    again each time a higher value arrives along another path, which on
    large floods costs many times the pixels that change."""
    H, W = S.shape
    hv = np.empty(max(16, starts.size), np.float64)
    hi = np.empty(max(16, starts.size), np.int64)
    n = 0
    for k in range(starts.size):
        q = starts[k]
        v = S.flat[q]
        if v > 0:  # 0 cannot raise anything: the values are >= 0
            hv, hi, n = _heap_push(hv, hi, n, v, q)
    while n > 0:
        v = hv[0]
        q = hi[0]
        n -= 1
        if n > 0:  # move the last entry to the root and sift it down
            lv = hv[n]
            li = hi[n]
            p = 0
            while True:
                c = 2 * p + 1
                if c >= n:
                    break
                if c + 1 < n and hv[c + 1] > hv[c]:
                    c += 1
                if hv[c] <= lv:
                    break
                hv[p] = hv[c]
                hi[p] = hi[c]
                p = c
            hv[p] = lv
            hi[p] = li
        r = q // W
        c0 = q - r * W
        if v < S[r, c0]:
            continue  # stale: raised again since this entry was pushed
        for k in range(4):
            rr, cc = r, c0
            if k == 0:
                rr = r - 1
            elif k == 1:
                rr = r + 1
            elif k == 2:
                cc = c0 - 1
            else:
                cc = c0 + 1
            if rr < 0 or rr >= H or cc < 0 or cc >= W:
                continue
            nv = min(v, M[rr, cc])
            if nv > S[rr, cc]:
                S[rr, cc] = nv
                hv, hi, n = _heap_push(hv, hi, n, nv, rr * W + cc)


def _gather_persisted(objs) -> tuple:
    """The values of persisted delayed objects. On a ``distributed`` client each
    one's graph is a single future, gathered directly: ``dask.compute`` would
    submit a new graph over them for the scheduler to build first, serially,
    while the workers wait. Otherwise (local schedulers, where ``persist``
    already computed them) this is ``dask.compute``."""
    client = _active_client()
    if client is not None:
        from distributed import Future

        futures = []
        for obj in objs:
            graph = obj.__dask_graph__()
            value = graph[obj.key] if len(graph) == 1 else None
            if not isinstance(value, Future):
                break
            futures.append(value)
        else:
            return tuple(client.gather(futures))
    return dask.compute(*objs)


def _join_halo(pieces):
    """One side's halo strip of a group, from its blocks' neighbour strips
    (``None`` at the image edge, where the whole side is)."""
    if pieces is None:
        return None
    return (
        np.concatenate([values for values, _ in pieces]),
        np.concatenate([mask for _, mask in pieces]),
    )


def _rec_group(heights, widths, halos, *blocks):
    """Settle a group of blocks that are each already reconstructed (a fixed
    point under their last halo) together, with a 1-pixel halo around the
    group: floods then cross the group's inner block edges in this one task.

    ``blocks`` are the group's values then its masks, row-major; ``halos`` the
    (top, bottom, left, right) per-block neighbour strips (``None`` at the
    image edge). Only pixels on a block's edge, or in the halo, can be out of
    balance (each block's inner pixels are a fixed point already), so the flood
    starts there. Returns the new blocks and, per side, per block along it,
    whether the neighbour across must be recomputed (:func:`_raises`)."""
    n = len(heights) * len(widths)
    values, masks = blocks[:n], blocks[n:]
    r_off = np.cumsum((0,) + tuple(heights))
    c_off = np.cumsum((0,) + tuple(widths))
    H, W = int(r_off[-1]), int(c_off[-1])
    S = np.zeros((H + 2, W + 2))
    M = np.zeros((H + 2, W + 2))
    for k, (v, m) in enumerate(zip(values, masks, strict=True)):
        i, j = divmod(k, len(widths))
        rows = slice(1 + r_off[i], 1 + r_off[i + 1])
        cols = slice(1 + c_off[j], 1 + c_off[j + 1])
        S[rows, cols], M[rows, cols] = v, m
    up, down, left, right = (_join_halo(h) for h in halos)
    if up is not None:
        S[0, 1:-1], M[0, 1:-1] = up
    if down is not None:
        S[-1, 1:-1], M[-1, 1:-1] = down
    if left is not None:
        S[1:-1, 0], M[1:-1, 0] = left
    if right is not None:
        S[1:-1, -1], M[1:-1, -1] = right
    # Pixels on the halo and on every block's first and last row and column
    # (flat indices; a few times the group's perimeter, not its area).
    edge_rows = np.unique(np.r_[0, H + 1, 1 + r_off[:-1], r_off[1:]])
    edge_cols = np.unique(np.r_[0, W + 1, 1 + c_off[:-1], c_off[1:]])
    starts = np.unique(
        np.r_[
            (edge_rows[:, None] * (W + 2) + np.arange(W + 2)).ravel(),
            (np.arange(H + 2)[:, None] * (W + 2) + edge_cols).ravel(),
        ]
    )
    _flood_from(S, M, starts)
    inner = S[1:-1, 1:-1]
    out = [
        np.ascontiguousarray(inner[r_off[i] : r_off[i + 1], c_off[j] : c_off[j + 1]])
        for i in range(len(heights))
        for j in range(len(widths))
    ]
    h_up, h_down, h_left, h_right = halos
    flags = (
        [
            _raises(inner[0, c_off[j] : c_off[j + 1]], h_up and h_up[j])
            for j in range(len(widths))
        ],
        [
            _raises(inner[-1, c_off[j] : c_off[j + 1]], h_down and h_down[j])
            for j in range(len(widths))
        ],
        [
            _raises(inner[r_off[i] : r_off[i + 1], 0], h_left and h_left[i])
            for i in range(len(heights))
        ],
        [
            _raises(inner[r_off[i] : r_off[i + 1], -1], h_right and h_right[i])
            for i in range(len(heights))
        ],
    )
    return (*out, flags)


def _flat_halos(halos) -> tuple[tuple[int, ...], list]:
    """``halos`` (per side, a list of ``(values, mask)`` strips or ``None``) as
    the strip count per side (-1 for ``None``) and the strips, flat. Tasks get
    them as positional arguments: dask finalizes a nested argument holding
    delayed objects on its own, at a cost that dominated building a round."""
    sides = tuple(-1 if h is None else len(h) for h in halos)
    flat = [x for h in halos if h is not None for pair in h for x in pair]
    return sides, flat


def _unflat_halos(sides, flat) -> tuple:
    out: list[list | None] = []
    k = 0
    for n in sides:
        if n < 0:
            out.append(None)
        else:
            out.append([(flat[k + 2 * a], flat[k + 2 * a + 1]) for a in range(n)])
            k += 2 * n
    return tuple(out)


def _rec_block_task(sides, seed, mask, *flat):
    """:func:`_rec_block` with its halo strips flat (:func:`_flat_halos`)."""
    halos = _unflat_halos(sides, flat)
    return _rec_block(seed, mask, *(h and h[0] for h in halos))


def _rec_group_task(heights, widths, sides, *args):
    """:func:`_rec_group` with the group's values and masks, then its halo
    strips flat (:func:`_flat_halos`)."""
    n = 2 * len(heights) * len(widths)
    return _rec_group(heights, widths, _unflat_halos(sides, args[n:]), *args[:n])


def reconstruction(
    seeds: list[da.Array],
    masks: list[da.Array],
    max_rounds: int = 10_000,
    extra: list | None = None,
) -> tuple[list[da.Array], int, int, list]:
    """Exact grayscale reconstruction by dilation (4-connectivity) of each
    ``seeds[c]`` under ``masks[c]``, by iterated block-local reconstruction that
    recomputes only blocks a neighbour's new edge can raise. The arrays (e.g.
    channels) are independent but share each round, so one round keeps every
    worker busy.

    Round 1 reconstructs every block from its seed. Later rounds tile the
    blocks into groups of up to ``_GROUP`` x ``_GROUP`` (fewer when blocks are
    larger than ``_GROUP_MAX_SIDE / _GROUP``) and settle, in one task each, the
    groups holding a block to recompute, so a flood crosses the group's inner
    block edges in one round; the tiling shifts by one block each round, so
    edges between groups in one round are inside a group in the next. Each block
    is a fixed point by then, so only pixels on block edges can be out of
    balance: the group is settled by a max-heap flood started there, whose cost
    follows the pixels that change (:func:`_rec_group`).

    :param seeds: 2D seed images, all with the same chunks, values >= 0.
    :param masks: 2D mask images, one per seed, with the seeds' chunks.
    :param max_rounds: Rounds after which to give up.
    :param extra: Other collections to compute alongside: they are submitted
        with round 1 (the round with the most tasks), so they fill threads that
        later rounds leave idle, and they are computed by the time this returns.
    :return: ``(results, rounds, work, extra)``: the reconstructions (backed by
        persisted blocks), the number of rounds, the number of blocks processed
        (a group counts each of its blocks), and ``extra`` persisted.
    :raises RuntimeError: If it has not converged after ``max_rounds`` rounds.
    """
    chunks = seeds[0].chunks
    largest = max(max(chunks[0]), max(chunks[1]))
    group = max(1, min(_GROUP, _GROUP_MAX_SIDE // largest))
    # Keep the persisted arrays referenced until the end: on a distributed
    # scheduler, dropping them releases the futures their blocks point to.
    seeds_p, masks_p = dask.persist(*seeds), dask.persist(*masks)
    sbs = [s.to_delayed() for s in seeds_p]
    mbs = [m.to_delayed() for m in masks_p]
    nI, nJ = sbs[0].shape
    r = {
        (c, i, j): sb[i, j]
        for c, sb in enumerate(sbs)
        for i in range(nI)
        for j in range(nJ)
    }
    # The masks do not change between rounds, so each block's mask edges are
    # sliced once (and persisted, so they are not recomputed every round):
    # (top row, bottom row, left column, right column).
    flat = dask.persist(
        *[
            strip
            for c, i, j in r
            for strip in (
                mbs[c][i, j][0, :],
                mbs[c][i, j][-1, :],
                mbs[c][i, j][:, 0],
                mbs[c][i, j][:, -1],
            )
        ],
        optimize_graph=False,
    )
    edges = {key: flat[4 * n : 4 * n + 4] for n, key in enumerate(r)}
    del flat
    active = set(r)
    rounds = work = 0
    while active:
        rounds += 1
        if rounds > max_rounds:
            raise RuntimeError("reconstruction did not converge")
        if rounds == 1 or group == 1:  # one block per task
            groups = [((c, i, i + 1, j, j + 1)) for c, i, j in sorted(active)]
        else:
            # Groups of up to group x group blocks holding an active block. The
            # grouping shifts by one block each round, so every block edge is
            # inside a group in most rounds.
            o = (rounds - 2) % group
            starts = {
                (c, ((i + o) // group) * group - o, ((j + o) // group) * group - o)
                for c, i, j in active
            }
            groups = [
                (c, max(i, 0), min(i + group, nI), max(j, 0), min(j + group, nJ))
                for c, i, j in sorted(starts)
            ]
        tasks = []
        for c, i0, i1, j0, j1 in groups:
            work += (i1 - i0) * (j1 - j0)
            halos = (
                [
                    (r[c, i0 - 1, j][-1, :], edges[c, i0 - 1, j][1])
                    for j in range(j0, j1)
                ]
                if i0 > 0
                else None,
                [(r[c, i1, j][0, :], edges[c, i1, j][0]) for j in range(j0, j1)]
                if i1 < nI
                else None,
                [
                    (r[c, i, j0 - 1][:, -1], edges[c, i, j0 - 1][3])
                    for i in range(i0, i1)
                ]
                if j0 > 0
                else None,
                [(r[c, i, j1][:, 0], edges[c, i, j1][2]) for i in range(i0, i1)]
                if j1 < nJ
                else None,
            )
            keys = [(c, i, j) for i in range(i0, i1) for j in range(j0, j1)]
            sides, flat_halos = _flat_halos(halos)
            if rounds == 1:
                ((_, i, j),) = keys
                tasks.append(
                    (
                        keys,
                        dask.delayed(_rec_block_task, nout=2)(
                            sides, r[c, i, j], mbs[c][i, j], *flat_halos
                        ),
                    )
                )
            else:
                tasks.append(
                    (
                        keys,
                        dask.delayed(_rec_group_task, nout=len(keys) + 1)(
                            tuple(chunks[0][i] for i in range(i0, i1)),
                            tuple(chunks[1][j] for j in range(j0, j1)),
                            sides,
                            *[r[k] for k in keys],
                            *[mbs[k[0]][k[1], k[2]] for k in keys],
                            *flat_halos,
                        ),
                    )
                )
        # One persist for blocks and flags, so each task runs once; only the
        # flags come back to the client.
        n_out = sum(len(keys) for keys, _ in tasks)
        n_flags = len(tasks)
        # No graph optimization: every task is needed, and culling the many
        # small delayed layers (one per task and halo slice) costs the
        # scheduler more than the round itself on large images.
        done = dask.persist(
            *[t[k] for keys, t in tasks for k in range(len(keys))],
            *[t[len(keys)] for keys, t in tasks],
            *(extra if rounds == 1 and extra else []),
            optimize_graph=False,
        )
        if rounds == 1 and extra:
            extra = list(done[n_out + n_flags :])
        outs_p = done[:n_out]
        flags = _gather_persisted(done[n_out : n_out + n_flags])
        del done
        active = set()
        n = 0
        for (keys, _), flag, (c, i0, i1, j0, j1) in zip(
            tasks, flags, groups, strict=True
        ):
            for key in keys:
                r[key] = outs_p[n]
                n += 1
            if rounds == 1:
                flag = tuple([f] for f in flag)
            top, bottom, lft, rgt = flag
            for j, f in zip(range(j0, j1), top, strict=True):
                if f:
                    active.add((c, i0 - 1, j))
            for j, f in zip(range(j0, j1), bottom, strict=True):
                if f:
                    active.add((c, i1, j))
            for i, f in zip(range(i0, i1), lft, strict=True):
                if f:
                    active.add((c, i, j0 - 1))
            for i, f in zip(range(i0, i1), rgt, strict=True):
                if f:
                    active.add((c, i, j1))
        del tasks, outs_p
    outs = [
        da.block(
            [
                [
                    da.from_delayed(
                        r[c, i, j], (chunks[0][i], chunks[1][j]), np.float64
                    )
                    for j in range(nJ)
                ]
                for i in range(nI)
            ]
        )
        for c in range(len(seeds))
    ]
    # Persisted, so later graphs (the readback, the next step's reconstruction)
    # refer to these keys as stored data. Unpersisted, each graph re-sent them
    # in a different form, and distributed warned "Detected different
    # `run_spec`" (same values; the blocks are aliased, not copied).
    outs = _persist_all(outs)
    # ``extra`` may read the seeds or masks by key, so it must be computed
    # before they are released.
    extra = _persist_all(extra) if extra else []
    del seeds_p, masks_p, edges  # every block of ``outs`` was recomputed in round 1
    return outs, rounds, work, extra


class Span(NamedTuple):
    """One ``mask`` block (rows ``a:b``, columns ``c:d``) and the piece of the
    subsampled grid its readback reads (rows ``r_lo:r_hi``, columns
    ``c_lo:c_hi``)."""

    a: int
    b: int
    c: int
    d: int
    r_lo: int
    r_hi: int
    c_lo: int
    c_hi: int


def _readback_geometry(mask: da.Array, new_shape) -> tuple[tuple[Grid, Grid], list]:
    """The original pixels' source coordinates on the subsampled grid (as
    ``_make_fused_upsample_mean`` builds them), and each ``mask`` block's
    :class:`Span`, in row-major block order."""
    H, W = mask.shape
    grids = (
        Grid(H, float(new_shape[0] - 1) / float(H - 1), divide=False),
        Grid(W, float(new_shape[1] - 1) / float(W - 1), divide=False),
    )
    r_off = np.cumsum((0,) + mask.chunks[0]).tolist()
    c_off = np.cumsum((0,) + mask.chunks[1]).tolist()
    spans = []
    for a, b in zip(r_off[:-1], r_off[1:], strict=True):
        r_lo, r_hi = grids[0].span(a, b, int(new_shape[0]))
        for c, d in zip(c_off[:-1], c_off[1:], strict=True):
            c_lo, c_hi = grids[1].span(c, d, int(new_shape[1]))
            spans.append(Span(a, b, c, d, r_lo, r_hi, c_lo, c_hi))
    return grids, spans


@numba.njit(cache=True, nogil=True)
def _box_operator_nb(mask_blk, ids, rows, cols, r_lo, c_lo, hmax, wmax, pw):
    """:func:`_readback_operator`'s CSR arrays ``(data, indices, indptr,
    large)``, without sorting and without the GIL: each object's weights are
    added into a dense box over the grid samples it touches (local
    coordinates), and each box is then read out row-major, which gives
    sorted indices with duplicates summed. A sample a pixel touches with
    weight 0 is kept, as in the scipy build.

    An object whose box would hold more than the 4 entries per pixel the
    scipy build stores (e.g. a long oblique object) is flagged in ``large``
    and left out (its row is empty), so the boxes never take more memory
    than the scipy build would."""
    n = ids.size
    h, w = mask_blk.shape
    rmin = np.full(n, np.iinfo(np.int64).max, np.int64)
    rmax = np.full(n, -1, np.int64)
    cmin = np.full(n, np.iinfo(np.int64).max, np.int64)
    cmax = np.full(n, -1, np.int64)
    n_pixels = np.zeros(n, np.int64)
    prev, k = mask_blk.dtype.type(0), 0
    for i in range(h):
        r = rows[i]
        if r < 0 or r > hmax:
            continue
        r0 = int(np.floor(r))
        r1 = min(r0 + 1, hmax)
        for j in range(w):
            lab = mask_blk[i, j]
            if lab <= 0:
                continue
            c = cols[j]
            if c < 0 or c > wmax:
                continue
            if lab != prev:
                k = np.searchsorted(ids, lab)
                prev = lab
            c0 = int(np.floor(c))
            c1 = min(c0 + 1, wmax)
            n_pixels[k] += 1
            rmin[k] = min(rmin[k], r0 - r_lo)
            rmax[k] = max(rmax[k], r1 - r_lo)
            cmin[k] = min(cmin[k], c0 - c_lo)
            cmax[k] = max(cmax[k], c1 - c_lo)
    large = np.zeros(n, np.bool_)
    off = np.zeros(n + 1, np.int64)
    for k in range(n):
        area = 0
        if n_pixels[k]:
            area = (rmax[k] - rmin[k] + 1) * (cmax[k] - cmin[k] + 1)
            if area > 4 * n_pixels[k]:
                large[k] = True
                area = 0
        off[k + 1] = off[k] + area
    acc = np.zeros(off[n])
    touched = np.zeros(off[n], np.uint8)
    prev, k = mask_blk.dtype.type(0), 0
    for i in range(h):
        r = rows[i]
        if r < 0 or r > hmax:
            continue
        r0 = int(np.floor(r))
        fr = r - r0
        r1 = min(r0 + 1, hmax)
        for j in range(w):
            lab = mask_blk[i, j]
            if lab <= 0:
                continue
            c = cols[j]
            if c < 0 or c > wmax:
                continue
            if lab != prev:
                k = np.searchsorted(ids, lab)
                prev = lab
            if large[k]:
                continue
            c0 = int(np.floor(c))
            fc = c - c0
            c1 = min(c0 + 1, wmax)
            bw = cmax[k] - cmin[k] + 1
            a = off[k] + (r0 - r_lo - rmin[k]) * bw - cmin[k]
            b = off[k] + (r1 - r_lo - rmin[k]) * bw - cmin[k]
            e, f = c0 - c_lo, c1 - c_lo
            acc[a + e] += (1 - fr) * (1 - fc)
            acc[a + f] += (1 - fr) * fc
            acc[b + e] += fr * (1 - fc)
            acc[b + f] += fr * fc
            touched[a + e] = touched[a + f] = touched[b + e] = touched[b + f] = 1
    indptr = np.zeros(n + 1, np.int64)
    for k in range(n):
        indptr[k + 1] = indptr[k] + touched[off[k] : off[k + 1]].sum()
    data = np.empty(indptr[n])
    indices = np.empty(indptr[n], np.int64)
    q = 0
    for k in range(n):
        if off[k + 1] == off[k]:
            continue
        bw = cmax[k] - cmin[k] + 1
        for p in range(off[k], off[k + 1]):
            if touched[p]:
                dr, dc = divmod(p - off[k], bw)
                indices[q] = (rmin[k] + dr) * pw + cmin[k] + dc
                data[q] = acc[p]
                q += 1
    return data, indices, indptr, large


def _merge_rows(a, b):
    """``a`` and ``b`` (CSR, same shape, canonical, no row stored in both) as
    one CSR matrix. Unlike ``a + b``, entries that are exactly zero are kept."""
    na, nb = np.diff(a.indptr), np.diff(b.indptr)
    n = a.shape[0]
    rows = np.concatenate([np.repeat(np.arange(n), na), np.repeat(np.arange(n), nb)])
    order = np.argsort(rows, kind="stable")  # keeps each row's sorted indices
    indptr = np.concatenate([[0], np.cumsum(na + nb)])
    data = np.concatenate([a.data, b.data])[order]
    indices = np.concatenate([a.indices, b.indices])[order]
    op = scipy.sparse.csr_matrix((data, indices, indptr), shape=a.shape)
    op.has_sorted_indices = True
    return op


def _readback_operator(mask_blk, ids, grids, span: Span, new_shape):
    """One block's readback as a sparse ``(len(ids), piece pixels)`` CSR matrix:
    row ``k`` holds the bilinear weights that object ``ids[k]``'s pixels in the
    block put on each sample of the grid piece (row-major), so ``op @
    piece.ravel()`` is the block's per-object sum of the upsampled piece.

    Built as ``_make_fused_upsample_mean`` builds the whole-image operator:
    pixels whose source coordinate falls outside the grid get no weights (they
    contribute 0 but still count), and duplicate (object, sample) entries are
    summed. Zero weights are kept, as there.

    The build runs without the GIL (:func:`_box_operator_nb`), so blocks build
    in parallel on threads. Objects too large for its box (long oblique ones)
    are built with scipy, whose COO-to-CSR conversion holds the GIL."""
    rows, cols = grids[0].values(span.a, span.b), grids[1].values(span.c, span.d)
    hmax, wmax = new_shape[0] - 1, new_shape[1] - 1
    pw = span.c_hi - span.c_lo
    shape = (ids.size, (span.r_hi - span.r_lo) * pw)
    data, indices, indptr, large = _box_operator_nb(
        mask_blk, ids, rows, cols, span.r_lo, span.c_lo, hmax, wmax, pw
    )
    if shape[1] < 2**31 and indptr[-1] < 2**31:
        indices, indptr = indices.astype(np.int32), indptr.astype(np.int32)
    op = scipy.sparse.csr_matrix((data, indices, indptr), shape=shape)
    op.has_sorted_indices = True
    if large.any():
        rest = _readback_operator_scipy(
            mask_blk, ids, rows, cols, span, hmax, wmax, only=large
        )
        rest.sort_indices()
        op = _merge_rows(op, rest)
    return op


def _readback_operator_scipy(mask_blk, ids, rows, cols, span, hmax, wmax, only=None):
    """:func:`_readback_operator` with NumPy and scipy (holds the GIL), for every
    object, or only the objects ``k`` with ``only[k]`` (other rows empty)."""
    ri, ci = np.nonzero(mask_blk > 0)
    lab = mask_blk[ri, ci]
    obj = np.searchsorted(ids, lab)
    if only is not None:
        keep = only[obj]
        ri, ci, obj = ri[keep], ci[keep], obj[keep]
    r, c = rows[ri], cols[ci]
    inb = (r >= 0) & (r <= hmax) & (c >= 0) & (c <= wmax)
    r, c, obj = r[inb], c[inb], obj[inb]
    r0, c0 = np.floor(r).astype(np.intp), np.floor(c).astype(np.intp)
    fr, fc = r - r0, c - c0
    r1, c1 = np.minimum(r0 + 1, hmax), np.minimum(c0 + 1, wmax)
    r0, r1, c0, c1 = r0 - span.r_lo, r1 - span.r_lo, c0 - span.c_lo, c1 - span.c_lo
    pw = span.c_hi - span.c_lo
    samples = np.concatenate([r0 * pw + c0, r0 * pw + c1, r1 * pw + c0, r1 * pw + c1])
    weights = np.concatenate(
        [(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc]
    )
    return scipy.sparse.csr_matrix(
        (weights, (np.tile(obj, 4), samples)),
        shape=(ids.size, (span.r_hi - span.r_lo) * pw),
    )


def _csr_nbytes(op) -> int:
    return op.data.nbytes + op.indices.nbytes + op.indptr.nbytes


def _sorted_unique(arr: np.ndarray) -> np.ndarray:
    """``np.unique(arr)`` for a 1D array, without its cost on large inputs
    (about 20x a sort for 5M labels on numpy 2.5): returned as is when already
    strictly increasing (e.g. a sorted index), else sorted and deduplicated."""
    if arr.size < 2 or bool((arr[1:] > arr[:-1]).all()):
        return arr
    arr = np.sort(arr)
    return arr[np.r_[True, arr[1:] != arr[:-1]]]


def _selection(labels: ArrayLike, dtype: np.dtype) -> np.ndarray:
    """``labels`` as the sorted, unique labels a mask of ``dtype`` can hold
    (values <= 0 or outside ``dtype``'s range cannot be objects), in
    ``dtype``, so blocks compare them without casting. Integers stored as
    objects (e.g. an object-dtype pandas index) are accepted.

    :raises ValueError: If ``labels`` are not integers."""
    arr = np.asarray(labels).ravel()
    if arr.size == 0:
        return np.empty(0, dtype)
    info = np.iinfo(dtype)
    lo, hi = max(1, info.min), info.max
    if arr.dtype == object:
        # Element by element: numpy would infer float64 for a mix such as
        # np.uint64 and np.int64, or negatives with values above int64.
        values = []
        for x in arr:
            if isinstance(x, (bool, np.bool_)):
                raise ValueError("labels must be integers, got bool")
            try:
                v = operator.index(x)
            except TypeError:
                raise ValueError(
                    f"labels must be integers, got {type(x).__name__}"
                ) from None
            if lo <= v <= hi:
                values.append(v)
        return _sorted_unique(np.array(values, dtype))
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"labels must be integers, got dtype {arr.dtype!r}")
    arr = arr[(arr >= lo) & (arr <= hi)]
    return _sorted_unique(arr.astype(dtype))


def _label_pass(mask_blk, geometry, selected, *px_blks):
    """One pass over a ``mask`` block and every channel's pixels in it.
    ``px_blks`` are the ``(c, h, w)`` chunks of ``pixels`` over the block, in
    channel order, so each input chunk is read once for all its channels.
    Labels not in ``selected`` (sorted, unique, non-empty, in the mask's dtype;
    or ``None`` for every label) are treated as background: they get no
    counts, sums or readback rows.

    Returns ``(summary, readback, stats)``:

    - ``summary`` (for the client): the labels present (sorted; values <= 0
      are background) and the readback's size in bytes.
    - ``readback`` (kept on the workers): ``(labels, operator)``, the block's
      :func:`_readback_operator`, or ``None`` when ``geometry`` (``(grids,
      span, new_shape)``) is ``None``.
    - ``stats`` (kept on the workers): ``(labels, values)``, with ``values[0]``
      the per-label pixel counts and ``values[1 + c]`` channel ``c``'s
      per-label pixel sums."""
    fg = mask_blk > 0
    ids, inv = np.unique(mask_blk[fg], return_inverse=True)
    if selected is not None:
        # Binary search in the sorted selection: O(len(ids) log len(selected))
        # per block, cheap even when the selection is every object of a well.
        pos = np.searchsorted(selected, ids)
        keep = selected[np.minimum(pos, selected.size - 1)] == ids
        if not keep.all():
            # Unselected objects become background here, so the readback
            # operator below has no rows (or work) for them. The kept pixels'
            # positions in the new ``ids`` follow from ``keep`` (no new sort).
            kept = keep[inv]
            fg[fg] = kept
            inv = (np.cumsum(keep) - 1)[inv[kept]]
            ids = ids[keep]
            if geometry is not None:
                mask_blk = np.where(fg, mask_blk, 0)
    stack = px_blks[0] if len(px_blks) == 1 else np.concatenate(px_blks)
    values = np.empty((1 + stack.shape[0], ids.size))
    values[0] = np.bincount(inv, minlength=ids.size)
    for c, p in enumerate(stack):
        values[1 + c] = np.bincount(
            inv, weights=p[fg].astype(np.float64), minlength=ids.size
        )
    readback = None
    if geometry is not None:
        readback = (ids, _readback_operator(mask_blk, ids, *geometry))
    nbytes = 0 if readback is None else _csr_nbytes(readback[1]) + ids.nbytes
    return (ids, nbytes), readback, (ids, values)


class _PieceLayout(NamedTuple):
    """Where a block's readback piece lies on the grid's blocks: grid block
    rows ``i0:i1`` and columns ``j0:j1``, and the piece's rows ``r0:r1`` and
    columns ``c0:c1`` within those blocks joined."""

    i0: int
    i1: int
    j0: int
    j1: int
    r0: int
    r1: int
    c0: int
    c1: int


def _piece_layouts(spans: list, grid_chunks) -> list[_PieceLayout]:
    """Each :class:`Span`'s :class:`_PieceLayout` on blocks of ``grid_chunks``."""
    r_off = np.cumsum((0,) + tuple(grid_chunks[0]))
    c_off = np.cumsum((0,) + tuple(grid_chunks[1]))
    out = []
    for s in spans:
        i0 = int(np.searchsorted(r_off, s.r_lo, side="right")) - 1
        i1 = int(np.searchsorted(r_off, s.r_hi, side="left"))
        j0 = int(np.searchsorted(c_off, s.c_lo, side="right")) - 1
        j1 = int(np.searchsorted(c_off, s.c_hi, side="left"))
        r0, c0 = s.r_lo - int(r_off[i0]), s.c_lo - int(c_off[j0])
        out.append(
            _PieceLayout(
                i0, i1, j0, j1, r0, r0 + s.r_hi - s.r_lo, c0, c0 + s.c_hi - s.c_lo
            )
        )
    return out


def _grid_blocks(rec_blocks, layout: _PieceLayout) -> list:
    """The grid blocks a piece lies on, per channel then row-major, from each
    channel's ``to_delayed()`` block array."""
    return [
        b[i, j]
        for b in rec_blocks
        for i in range(layout.i0, layout.i1)
        for j in range(layout.j0, layout.j1)
    ]


def _join_piece(layout: _PieceLayout, blocks) -> np.ndarray:
    """One channel's piece of the grid, from the blocks it lies on (row-major)."""
    nj = layout.j1 - layout.j0
    grid = [blocks[a : a + nj] for a in range(0, len(blocks), nj)]
    if len(blocks) == 1:
        return grid[0][0][layout.r0 : layout.r1, layout.c0 : layout.c1]
    # Each block's part of the piece, then joined: joining whole blocks first
    # would copy them (each much larger than the piece).
    r_off = np.cumsum([0] + [row[0].shape[0] for row in grid])
    c_off = np.cumsum([0] + [b.shape[1] for b in grid[0]])
    rows = []
    for i, row in enumerate(grid):
        r0 = max(layout.r0 - r_off[i], 0)
        r1 = min(layout.r1 - r_off[i], row[0].shape[0])
        cells = []
        for j, b in enumerate(row):
            c0 = max(layout.c0 - c_off[j], 0)
            c1 = min(layout.c1 - c_off[j], b.shape[1])
            cells.append(b[r0:r1, c0:c1])
        rows.append(cells)
    return np.block(rows)


def _split(part, which, n: int):
    """A block's ``(labels, (rows, len(labels)) values)``, split into one such
    pair per partition it holds labels of: ``which[i]`` is the position (in
    ``0..n-1``) of label ``i``'s partition, so each partition is sent only its
    own objects. With ``n == 1``, ``part`` itself."""
    if n == 1:
        return part
    ids, values = part
    out = []
    for p in range(n):
        m = which == p
        out.append((ids[m], values[:, m]))
    return tuple(out)


def _apply_readback(readback, which, n: int, layout: _PieceLayout, *blocks):
    """For one block, its operator applied to each channel's piece of the grid
    (joined from ``blocks``, the grid blocks it lies on, per channel), as
    ``(labels, (C, len(labels)) sums)``, split by :func:`_split` when the
    block holds labels of ``n > 1`` partitions."""
    ids, op = readback
    per = (layout.i1 - layout.i0) * (layout.j1 - layout.j0)
    pieces = [
        _join_piece(layout, blocks[a : a + per]) for a in range(0, len(blocks), per)
    ]
    if len(pieces) == 1:
        sums = np.asarray(op @ pieces[0].ravel())[None]
    else:
        x = np.stack([p.ravel() for p in pieces], axis=1)  # (piece pixels, C)
        sums = np.asarray(op @ x).T
    return _split((ids, sums), which, n)


# ---------------------------------------------------------------------------
# Result partitions: contiguous label ranges whose per-object values stay with
# the scheduler (on the workers, on distributed) and never gather on the client.
# ---------------------------------------------------------------------------

# Rows per partition of the returned DataFrame (at the default 16 steps, 16
# float64 features per channel: about 13 MB per channel per partition).
_ROWS_PER_PARTITION = 100_000


class _Partitions(NamedTuple):
    """Where per-object values are computed: partitions of objects in the order
    they first appear in the mask's blocks (row-major), so a block holds labels
    of one or two partitions however the labels are numbered (a block holding
    labels of every partition would send each step one piece per partition,
    and the graph grows with blocks x partitions). The result is then reordered
    once into ``out_bounds``, contiguous label ranges (:func:`_reorder`)."""

    labels: list  # each partition's labels (sorted), persisted
    local: list[np.ndarray]  # the same labels, on the client
    blocks: list[list[int]]  # mask blocks holding labels of each partition
    of_block: list[list[int]]  # partitions holding labels of each block
    which: dict  # per block with labels of several partitions: see _split
    out_labels: list[np.ndarray]  # each output partition's labels (sorted)
    reorder: bool  # whether the partitions differ from the output partitions
    divisions: tuple
    n_objects: int

    def call(self, k: int, func, *args):
        """Delayed ``func(*args[:1], which, n, *args[1:])`` for block ``k``,
        with one output per partition in ``of_block[k]`` (a single output when
        it holds labels of one partition: ``which`` is then ``None``)."""
        n = len(self.of_block[k])
        which = self.which.get(k)
        return dask.delayed(func, nout=n if n > 1 else None)(
            args[0], which, n, *args[1:]
        )

    def inputs(self, split: dict) -> list[list]:
        """Per partition, its pieces of the blocks' outputs (``split[k]``, from
        :meth:`split`), in block order."""
        return [
            [
                split[k]
                if len(self.of_block[k]) == 1
                else split[k][self.of_block[k].index(p)]
                for k in ks
            ]
            for p, ks in enumerate(self.blocks)
        ]


def _collect_step(done: list, values: list[list]) -> list:
    """Unpack a step's persisted ``_partition_step`` outputs (every partition's
    means, then every partition's Granularity values): append the values to
    ``values`` and return the means."""
    n = len(values)
    for p, gran in enumerate(done[n:]):
        values[p].append(gran)
    return done[:n]


def _plan_partitions(labels: np.ndarray, block_ids: list) -> _Partitions:
    """Split ``labels`` (sorted, non-empty) into partitions of at most
    ``_ROWS_PER_PARTITION`` labels, in the order they first appear in
    ``block_ids`` (each block's labels, sorted, in block order), and find the
    blocks that hold each one's labels, in block order (so per-object sums add
    up in the same order, whatever the partitions)."""
    size = _ROWS_PER_PARTITION
    part = np.full(labels.size, -1, np.int64)  # partition of each label
    positions = []
    n_seen = 0
    for ids in block_ids:
        pos = np.searchsorted(labels, ids)
        positions.append(pos)
        new = pos[part[pos] < 0]
        part[new] = (n_seen + np.arange(new.size)) // size
        n_seen += new.size
    n_parts = -(-labels.size // size)
    order = np.argsort(part, kind="stable")  # by partition, then label
    parts = np.split(labels[order], np.arange(size, labels.size, size))
    blocks: list[list[int]] = [[] for _ in range(n_parts)]
    of_block = []
    which = {}
    for k, pos in enumerate(positions):
        ps = np.unique(part[pos]) if pos.size else np.empty(0, np.int64)
        of_block.append(ps.tolist())
        for p in of_block[-1]:
            blocks[p].append(k)
        if ps.size > 1:
            which[k] = np.searchsorted(ps, part[pos])
    persisted = list(dask.persist(*[dask.delayed(x) for x in parts]))
    keys = list(which)
    which = dict(
        zip(keys, dask.persist(*[dask.delayed(which[k]) for k in keys]), strict=True)
    )
    out_labels = [labels[a : a + size] for a in range(0, labels.size, size)]
    reorder = n_parts > 1 and not all(
        np.array_equal(a, b) for a, b in zip(parts, out_labels, strict=True)
    )
    divisions = tuple(x[0].item() for x in out_labels) + (labels[-1].item(),)
    return _Partitions(
        persisted,
        parts,
        blocks,
        of_block,
        which,
        out_labels,
        reorder,
        divisions,
        labels.size,
    )


def _slice_frame(frame: pd.DataFrame, bounds) -> tuple:
    """``frame`` (sorted by label) split into its rows within each ``(first,
    last)`` label range of ``bounds``."""
    index = frame.index.to_numpy()
    out = []
    for lo, hi in bounds:
        a, b = np.searchsorted(index, lo), np.searchsorted(index, hi, side="right")
        out.append(frame.iloc[a:b])
    return tuple(out)


def _concat_frames(*frames) -> pd.DataFrame:
    return pd.concat(frames).sort_index()


def _reorder(frames: list, parts: _Partitions) -> list:
    """The partitions' frames (persisted, in partition order) as frames of the
    output partitions (contiguous label ranges), persisted. One pass, once:
    a partition sends each output partition its rows in that range."""
    if not parts.reorder:
        return frames
    first = np.array([x[0] for x in parts.out_labels])
    bounds = [(x[0], x[-1]) for x in parts.out_labels]
    to_out: list[list] = [[] for _ in parts.out_labels]
    for frame, labels_p in zip(frames, parts.local, strict=True):
        # The output partitions this partition's labels fall in.
        qs = np.unique(np.searchsorted(first, labels_p, side="right") - 1).tolist()
        pieces = dask.delayed(_slice_frame, nout=len(qs))(
            frame, [bounds[q] for q in qs]
        )
        for i, q in enumerate(qs):
            to_out[q].append(pieces[i])
    return _persist_all([dask.delayed(_concat_frames)(*fs) for fs in to_out])


def _gather(labels_p, n_rows, *block_parts):
    """``(n_rows, len(labels_p))`` sums of the blocks' ``(labels, (n_rows,
    len(labels)) values)`` (each holding only this partition's labels), added
    in block order."""
    total = np.zeros((n_rows, labels_p.size))
    for ids, values in block_parts:
        total[:, np.searchsorted(labels_p, ids)] += values
    return total


def _partition_start(labels_p, n_channels, *stats):
    """``(counts, (C, n) raw means)`` of one partition's objects."""
    total = _gather(labels_p, 1 + n_channels, *stats)
    # Every count is >= 1: a partition's labels are those present in the mask.
    return total[0], total[1:] / total[0]


def _partition_step(labels_p, start, previous, group, *readbacks):
    """One spectrum step for one partition and the channels in ``group``:
    ``(new means, Granularity values)``, each ``(len(group), n)``. ``previous``
    is the previous step's means, or ``None`` for the first step (the raw
    means). Objects whose raw mean is at or below float64 eps get NaN."""
    counts, raw = start  # counts >= 1 (see _partition_start)
    new = _gather(labels_p, len(group), *readbacks) / counts
    begin = raw[group]
    current = begin if previous is None else previous
    eps = np.finfo(float).eps
    return new, (current - new) * 100 / np.where(begin > eps, begin, np.nan)


def _partition_frame(labels_p, columns, names, *values):
    """One partition's DataFrame: ``values[i]`` is a ``(rows, n)`` array whose
    rows are the columns ``names[i]``."""
    data = {}
    for cols, v in zip(names, values, strict=True):
        data.update(zip(cols, v, strict=True))
    index = pd.Index(labels_p, name="label")
    return pd.DataFrame(data, index=index, columns=columns)


def _nan_frame(labels_p, columns):
    return pd.DataFrame(np.nan, index=pd.Index(labels_p, name="label"), columns=columns)


def _empty_frame(columns, dtype) -> pd.DataFrame:
    return pd.DataFrame(
        index=pd.Index(np.empty(0, dtype), name="label"),
        columns=columns,
        dtype=np.float64,
    )


def _to_dataframe(frames: list, parts: _Partitions, columns, dtype) -> dd.DataFrame:
    """A dask DataFrame from persisted partition frames (in partition order),
    reordered into contiguous label ranges, with known divisions."""
    return dd.from_delayed(
        _reorder(frames, parts),
        meta=_empty_frame(columns, dtype),
        divisions=parts.divisions,
        verify_meta=False,
    )


def _background_subtracted(
    channels: list[da.Array],
    new_shape,
    subsample_size,
    image_sample_size,
    element_size,
    chunk,
) -> list[da.Array]:
    """Each channel's downsampled, background-subtracted image, persisted.

    Each stage is persisted and computed before the next slices it per block:
    slicing a lazy upstream per block would copy its graph into every block (the
    graph grows much faster than the image). Each stage keeps its own name until
    the result is computed, because later graphs refer to it only by key (see
    :func:`_persist_all`). A stage runs for every channel at once, so the
    channels share each stage's tasks instead of waiting on each other."""
    if subsample_size < 1:
        rows = Grid(int(new_shape[0]), subsample_size, divide=True)
        cols = Grid(int(new_shape[1]), subsample_size, divide=True)
        subs = [resample(px, rows, cols, chunk) for px in channels]
    else:
        subs = [px.astype(np.float64) for px in channels]
    imgs = _persist_all([sub.rechunk(chunk) for sub in subs])
    del subs
    disk = skimage.morphology.disk(element_size, dtype=bool)
    if image_sample_size < 1:
        back_shape = new_shape * image_sample_size  # float, as the NumPy backend
        n_back = np.ceil(back_shape).astype(int)  # mgrid[0:float] length
        rows = Grid(int(n_back[0]), image_sample_size, divide=True)
        cols = Grid(int(n_back[1]), image_sample_size, divide=True)
        back_small = _persist_all([resample(img, rows, cols, chunk) for img in imgs])
    else:
        back_small = imgs
    opened = _persist_all(
        [
            _min_max_filter(_min_max_filter(b, disk, "min"), disk, "max")
            for b in back_small
        ]
    )
    if image_sample_size < 1:
        rows = Grid(int(new_shape[0]), (back_shape[0] - 1) / (new_shape[0] - 1), False)
        cols = Grid(int(new_shape[1]), (back_shape[1] - 1) / (new_shape[1] - 1), False)
        backs = [resample(o, rows, cols, chunk) for o in opened]
    else:
        backs = opened
    out = _persist_all(
        [
            da.maximum(img - back.rechunk(img.chunks), 0)
            for img, back in zip(imgs, backs, strict=True)
        ]
    )
    del imgs, back_small, opened, backs  # released only now that ``out`` is computed
    return out


# Memory of the spectrum, in float64 copies: per channel, of its subsampled
# grid (the current erosion, the previous reconstruction (the mask), the
# reconstruction being built, the previous step's readback running alongside
# round 1, and allocator slack); and per thread, of a ``chunk`` x ``chunk``
# block, for the task it is running (padded seed and mask, the result, inputs).
# Conservative: a 16384 x 16384, two-channel run on 10 threads (4096 x 4096
# grid) peaked at about 5.5 grid copies per channel plus 5 block copies per
# thread, fitted from chunks 512 and 1024. A single-channel whole-well run
# peaked at 3.8 grid copies in total, so large grids need less than this.
_GRID_COPIES_PER_CHANNEL = 6
_BLOCK_COPIES_PER_THREAD = 8


def _scheduler_threads() -> int:
    """Threads the active scheduler runs tasks on: every worker's, on a
    ``distributed`` client, else this machine's CPUs (the local schedulers)."""
    return _dask_total_threads() if _active_client() is not None else _cpu_count()


def auto_channels_per_pass(
    grid_shape: tuple[int, int] | np.ndarray,
    n_channels: int,
    reserved: int = 0,
    upcoming: int = 0,
    chunk: int | None = None,
) -> tuple[int, int, str]:
    """How many channels' spectra fit in memory at once. Each channel needs about
    ``_GRID_COPIES_PER_CHANNEL`` float64 copies of its subsampled grid, from the
    budget left after the run's other memory and, with ``chunk``, after
    ``_BLOCK_COPIES_PER_THREAD`` float64 copies of a block per scheduler thread.

    :param grid_shape: Shape of the subsampled grid.
    :param n_channels: Number of channels to measure.
    :param reserved: Bytes already held (the readback operators). A budget from
        the machine's available memory with no distributed client already
        excludes them (they are in this process), so it is not reduced again; any
        other budget (workers' memory limits, the client machine's available
        memory when workers have no limit, or total memory) is.
    :param upcoming: Bytes not yet allocated but held by the end (the result
        table and per-object state), which every budget is reduced by.
    :param chunk: Block size on the grid, for the memory of the tasks running
        at once (blocks are at most the grid's size); ``None`` reserves none.
    :return: ``(channels, budget bytes, budget source)``, with ``channels`` at
        least 1 and at most ``n_channels``.
    """
    per_channel = _GRID_COPIES_PER_CHANNEL * 8 * int(np.prod(grid_shape))
    budget, source = _memory_budget()
    held = 0 if source == _AVAILABLE else reserved
    tasks = 0
    if chunk is not None:
        h, w = (min(chunk, int(n)) for n in grid_shape)
        tasks = _scheduler_threads() * _BLOCK_COPIES_PER_THREAD * 8 * h * w
    left = max(0, budget - held - upcoming - tasks)
    return max(1, min(n_channels, left // per_channel)), budget, source


def dask_get_granularity(
    mask: da.Array,
    pixels: da.Array,
    subsample_size: float = 0.25,
    image_sample_size: float = 0.25,
    element_size: int = 10,
    granular_spectrum_length: int = 16,
    *,
    chunk: int = 1536,
    channels_per_pass: int | None = None,
    channel_names: list[str] | None = None,
    labels: ArrayLike | None = None,
) -> dd.DataFrame:
    """Granularity spectrum per object for 2D images that do not fit in memory.

    An exact, distributed version of cp_measure's ``get_granularity``
    (CellProfiler's MeasureGranularity): values match it up to the order of the
    per-object summation. See the module docstring for how each stage stays
    exact.

    ``pixels`` is ``(H, W)``, giving columns ``Granularity_1..n`` (or
    ``Granularity_k_<name>`` with ``channel_names=[name]``), or ``(H, W, C)``
    for several channels measured against the same ``mask``, giving columns
    ``Granularity_k_<channel>`` in channel-major order, as scallops' other
    per-channel features name them. The label work (counts, start means, readback
    operators) is shared by all channels. Pixels are used as given (integers as
    float64), not rescaled.

    An object whose raw mean intensity is at or below float64 eps gets NaN
    (cp_measure's default ``zero_signal_policy="nan"``), as does every object
    when the subsampled image has an axis below 2 samples.

    **Selected objects.** With ``labels``, only those objects are measured:
    the others get no rows, and no per-object work (counts, start means,
    readback operators, per-step sums) is done or held for them. The image is
    still processed whole, as without ``labels``: the subsampling, background
    and reconstruction see every pixel, including the unselected objects'. A
    selected object therefore gets exactly (bit for bit) the values it gets
    without ``labels``: its sums are added over its own blocks in block
    order, whichever other objects share its partition. This is cheaper than
    measuring every object and dropping rows when the selection is a small
    part of the mask.

    **Memory.** The spectrum runs ``channels_per_pass`` channels at a time. By
    default it is the most that fit in memory (:func:`auto_channels_per_pass`),
    where each channel needs about six float64 copies of its subsampled grid.
    The budget is 60% of the summed ``memory_limit`` of the active
    ``distributed`` client's workers, or of the machine's available memory
    without one, less:

    - eight float64 ``chunk`` x ``chunk`` blocks per scheduler thread (the
      tasks running at once);
    - the result table and per-object state, about ``8 * (channels *
      (granular_spectrum_length + 3) + 1)`` bytes per object, on the workers;
    - the readback operators, where the budget does not already exclude them.
      They are held for the whole run, at 12 bytes per (object, grid sample)
      pair a block's pixels touch: about ``12 * subsample_size**2`` bytes per
      object pixel, plus object perimeters.

    **Reads.** ``mask`` is read once. ``pixels`` is read once by the label pass
    (each chunk once for all the channels it holds) and once per pass of
    ``channels_per_pass`` channels by the downsampling, so each chunk is read
    ``1 + passes`` times. It should be cheap to re-read (e.g. zarr on local
    disk) or persisted when it fits in memory; within one read, blocks share
    input chunks. ``mask`` is rechunked to ``pixels``' spatial chunks.

    :param mask: ``(H, W)`` labels: any positive integers (gaps and large IDs
        are fine); values <= 0 are background. A boolean mask is one object.
    :param pixels: ``(H, W)`` image, or ``(H, W, C)`` stack of channels.
    :param subsample_size: Scale of the measurement grid relative to the image
        (0.25 keeps a quarter of each axis), as in cp_measure. Values >= 1 do not
        upsample: the image is measured at its own size.
    :param image_sample_size: Scale of the background estimate's grid relative
        to the measurement grid, as in cp_measure. Values >= 1 estimate the
        background on the measurement grid itself.
    :param element_size: Radius of the opening that removes the background, on
        the background grid, as in cp_measure.
    :param granular_spectrum_length: Number of erosion steps, one column each.
    :param chunk: Block size on the subsampled grid: larger blocks mean fewer
        block edges for floods to cross and fewer reconstruction rounds,
        smaller ones more parallelism (later rounds settle groups of 3 x 3
        blocks in one task for blocks up to 1024, 2 x 2 up to 1536, and single
        blocks above that, so there should be several groups per thread). On a 32768 x 32768, two-channel image
        (8192 x 8192 grid) on 10 threads, the default (1536) was 8% faster than
        1024 and 3% faster than 2048; blocks of 512 or less cost more than they
        parallelize.
    :param channels_per_pass: Channels whose spectra are computed together, or
        ``None`` for the most that fit in memory.
    :param channel_names: Column suffixes, one per channel, unique. Defaults to
        ``ch0, ch1, ...`` (zero-padded to the width of the largest index, as
        cp_measure's featurizer does) for a stack, and no suffix for a 2D image.
    :param labels: Objects to measure (integers, in any order, duplicates
        ignored), or ``None`` for every object in ``mask``. Values <= 0
        (background) or outside ``mask``'s dtype are ignored, and labels absent
        from ``mask`` get no row.
    :return: A dask DataFrame with one row per object, indexed by its original
        label (index name ``"label"``, ascending, known divisions unless empty,
        at most ``_ROWS_PER_PARTITION`` rows per partition; only the selected
        ones with ``labels``), and one column per feature. Its partitions are
        computed before it returns and stay with the scheduler (on the workers,
        on distributed), so e.g. ``to_parquet`` writes them from there; the
        client never holds the whole table. A mask without objects (or without
        selected ones) gives an empty DataFrame with the same columns.
    :raises ValueError: For non-integer ``mask`` or ``labels``, mismatched shapes,
        ``channel_names`` that are not unique or not one per channel,
        ``chunk``, ``channels_per_pass`` or ``granular_spectrum_length`` below 1,
        ``subsample_size`` or ``image_sample_size`` not above 0, or a negative
        ``element_size``.

    :example:

        .. code-block:: python

            import dask.array as da
            from scallops.features.dask_granularity import dask_get_granularity

            mask = da.from_zarr("labels.zarr")  # (H, W) labels
            pixels = da.from_zarr("image.zarr")  # (H, W, C)
            df = dask_get_granularity(mask, pixels, channel_names=["DNA", "ER", "Mito"])
            df.to_parquet("granularity.parquet")
    """
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    for name, value in (
        ("subsample_size", subsample_size),
        ("image_sample_size", image_sample_size),
    ):
        if not value > 0:
            raise ValueError(f"{name} must be > 0, got {value}")
    if element_size < 0:
        raise ValueError(f"element_size must be >= 0, got {element_size}")
    if granular_spectrum_length < 1:
        raise ValueError(
            f"granular_spectrum_length must be >= 1, got {granular_spectrum_length}"
        )
    if channels_per_pass is not None and channels_per_pass < 1:
        raise ValueError(f"channels_per_pass must be >= 1, got {channels_per_pass}")
    if mask.dtype == bool:
        mask = mask.astype(np.uint8)
    elif not np.issubdtype(mask.dtype, np.integer):
        raise ValueError(f"mask must be an integer array, got dtype {mask.dtype!r}")
    selected = None if labels is None else _selection(labels, mask.dtype)
    single = pixels.ndim == 2
    if pixels.ndim not in (2, 3) or mask.shape != pixels.shape[:2]:
        raise ValueError("mask (H, W) and pixels (H, W) or (H, W, C) are required")
    # Channel-first from here on (a lazy transpose that keeps the chunks).
    pixels = pixels[None] if single else da.moveaxis(pixels, -1, 0)
    n_channels = pixels.shape[0]
    if single and channel_names is None:
        suffixes = [""]
    else:
        if channel_names is None:
            width = len(str(n_channels - 1)) if n_channels >= 10 else 1
            channel_names = [f"ch{i:0{width}d}" for i in range(n_channels)]
        if len(channel_names) != n_channels or len(set(channel_names)) != n_channels:
            raise ValueError("channel_names must be unique, one per channel")
        suffixes = [f"_{name}" for name in channel_names]
    columns = [
        f"Granularity_{g}{sfx}"
        for sfx in suffixes
        for g in range(1, granular_spectrum_length + 1)
    ]
    if selected is not None and selected.size == 0:
        return dd.from_pandas(_empty_frame(columns, mask.dtype), npartitions=1)
    # Kept in their own dtype (e.g. uint16) until the grid: the full-resolution
    # image is read and resampled block by block, and float64 there would hold
    # four times the bytes of uint16 in memory and between workers. Bilinear
    # resampling computes in float64 either way (:func:`_interp`).
    if pixels.dtype == bool:
        pixels = pixels.astype(np.uint8)
    channels = [pixels[c] for c in range(n_channels)]
    mask = mask.rechunk(channels[0].chunks)
    orig_shape = np.array(mask.shape)

    new_shape = (
        (orig_shape * subsample_size).astype(int)
        if subsample_size < 1
        else orig_shape.copy()
    )
    # Bilinear resampling needs 2 samples per axis; otherwise every object is
    # NaN (as the NumPy backend), and there is no readback to build.
    measurable = bool((new_shape >= 2).all())
    if measurable:
        grids, spans = _readback_geometry(mask, new_shape)
        shape_t = tuple(int(x) for x in new_shape)
        geometries: list[tuple | None] = [(grids, s, shape_t) for s in spans]
    else:
        geometries = [None] * mask.npartitions

    # The one read of the mask, together with every channel: labels per block,
    # counts, per-object start means from the raw pixels, and each block's
    # readback operator, which stays with the scheduler (on the workers, on
    # distributed) for every spectrum step. The objects are the labels present,
    # in ascending order; partitions map them to their rows (``_gather``).
    # Each task takes the whole (C, h, w) stack over its block, as the chunks
    # of ``pixels`` (which share the mask's spatial chunks), so a chunk holding
    # several channels is read once rather than once per channel.
    # Unselected objects are dropped in this pass (treated as background), so
    # nothing downstream of it sees them; the image itself is not masked.
    # The selection is one shared task (sent once, not embedded in every block).
    selected_d = None if selected is None else dask.persist(dask.delayed(selected))[0]
    px_blocks = pixels.to_delayed()  # (channel chunks, row blocks, column blocks)
    n_cols = px_blocks.shape[2]
    tasks = [
        dask.delayed(_label_pass, nout=3)(
            m, geo, selected_d, *px_blocks[:, k // n_cols, k % n_cols]
        )
        for k, (m, geo) in enumerate(
            zip(mask.to_delayed().ravel(), geometries, strict=True)
        )
    ]
    # One persist, so each block is read once for all outputs. Only the
    # summaries (the labels per block) come to the client.
    n = len(tasks)
    done = dask.persist(*[t[i] for i in range(3) for t in tasks])
    summaries = dask.compute(*done[:n])
    readbacks, stats = list(done[n : 2 * n]), list(done[2 * n :])
    del tasks, done
    block_ids = [ids for ids, *_ in summaries]
    ops_bytes = sum(nbytes for *_, nbytes in summaries)
    del summaries
    # The labels present (and selected): ``labels`` is the caller's selection.
    present = np.unique(np.concatenate(block_ids)) if block_ids else np.empty(0, int)
    if present.size == 0:
        return dd.from_pandas(_empty_frame(columns, mask.dtype), npartitions=1)
    parts = _plan_partitions(present, block_ids)
    del present
    if not measurable:
        frames = _persist_all(
            [dask.delayed(_nan_frame)(lp, columns) for lp in parts.labels]
        )
        return _to_dataframe(frames, parts, columns, mask.dtype)
    # Per partition: pixel counts and raw means, from its slices of the blocks'
    # stats.
    used = [k for k, ps in enumerate(parts.of_block) if ps]
    split = {
        k: stats[k] if len(parts.of_block[k]) == 1 else parts.call(k, _split, stats[k])
        for k in used
    }
    starts = _persist_all(
        [
            dask.delayed(_partition_start)(lp, n_channels, *inputs)
            for lp, inputs in zip(parts.labels, parts.inputs(split), strict=True)
        ]
    )
    del stats, split

    # Per object, held on the workers by the end: every channel's Granularity
    # values, its raw and latest means and the means being computed, and the
    # pixel count.
    table_bytes = (
        8 * parts.n_objects * (n_channels * (granular_spectrum_length + 3) + 1)
    )
    budget_note = ""
    if channels_per_pass is None:
        channels_per_pass, budget, source = auto_channels_per_pass(
            new_shape,
            n_channels,
            reserved=ops_bytes,
            upcoming=table_bytes,
            chunk=chunk,
        )
        budget_note = f"{budget / 1e9:.1f} GB budget ({source}), "
    logger.info(
        "Granularity: %d channels per pass, grid chunk %d: %.2f GB grid x "
        "%d copies per channel, %s%.2f GB readback operators, %.2f GB results",
        channels_per_pass,
        chunk,
        8 * int(np.prod(new_shape)) / 1e9,
        _GRID_COPIES_PER_CHANNEL,
        budget_note,
        ops_bytes / 1e9,
        table_bytes / 1e9,
    )
    # Per partition, the (len(group), n) Granularity values of every step and
    # channel group, and the column names of their rows.
    values: list[list[Any]] = [[] for _ in parts.labels]  # delayed arrays
    names = []
    for first in range(0, n_channels, channels_per_pass):
        group = list(range(first, min(first + channels_per_pass, n_channels)))
        imgs = _background_subtracted(
            [channels[c] for c in group],
            new_shape,
            subsample_size,
            image_sample_size,
            element_size,
            chunk,
        )
        grid_chunks = imgs[0].chunks
        layouts = _piece_layouts(spans, grid_chunks)
        means = [None] * len(parts.labels)  # the previous step's
        # Spectrum: erosion by disk(1), then exact distributed reconstruction,
        # each step under the previous step's result (same values, smaller floods).
        eros, recs = list(imgs), list(imgs)
        del imgs  # only the latest erosion and reconstruction stay in memory
        # The previous step's readback, not yet computed: it runs alongside
        # this step's first reconstruction round instead of on its own.
        pending: list = []
        for g in range(1, granular_spectrum_length + 1):
            eros = list(
                dask.persist(
                    *[
                        _min_max_filter(e, _CROSS, "min").rechunk(grid_chunks)
                        for e in eros
                    ]
                )
            )
            prev_recs = recs
            recs, rounds, work, done = reconstruction(eros, recs, extra=pending)
            if pending:
                means = _collect_step(done, values)
            del prev_recs, done
            # Readback: per block with objects, its operator on its grid
            # pieces; per partition, the blocks' sums over its labels.
            rec_blocks = [rec.to_delayed(optimize_graph=False) for rec in recs]
            pieces = {
                k: parts.call(
                    k,
                    _apply_readback,
                    readbacks[k],
                    layouts[k],
                    *_grid_blocks(rec_blocks, layouts[k]),
                )
                for k in used
            }
            steps = [
                dask.delayed(_partition_step, nout=2)(lp, st, mean, group, *inputs)
                for lp, st, mean, inputs in zip(
                    parts.labels, starts, means, parts.inputs(pieces), strict=True
                )
            ]
            pending = [t[i] for i in range(2) for t in steps]
            names.append([f"Granularity_{g}{suffixes[c]}" for c in group])
            del pieces, steps, rec_blocks
            n_blocks = len(grid_chunks[0]) * len(grid_chunks[1]) * len(group)
            logger.debug(
                "Granularity channels %s step %d: %d reconstruction rounds, "
                "%d block reconstructions (%.1f per block)",
                group,
                g,
                rounds,
                work,
                work / n_blocks,
            )
        # The last readback; not optimized, like the readbacks persisted with
        # each step's first round (see :func:`reconstruction`).
        means = _collect_step(_persist_all(pending, optimize_graph=False), values)
        # Release this group's grids before the next group's background
        # subtraction: the memory plan counts only one group's grids at a time.
        del eros, recs, means, pending
    # Building a frame briefly holds its values twice; release the per-object
    # start state first.
    del starts
    frames = _persist_all(
        [
            dask.delayed(_partition_frame)(lp, columns, names, *vals)
            for lp, vals in zip(parts.labels, values, strict=True)
        ]
    )
    del values  # the frames hold the values now
    return _to_dataframe(frames, parts, columns, mask.dtype)
