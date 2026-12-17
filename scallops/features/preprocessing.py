from collections.abc import Sequence

import anndata
import dask
import dask.array as da
import numpy as np
import xarray as xr
from array_api_compat import get_namespace
from sklearn.preprocessing import PowerTransformer

from scallops.features.util import _anndata_to_xr, _slice_anndata


def transform_features_yj(
    data: anndata.AnnData,
    by: str | Sequence | None = None,
    standardize: bool = False,
) -> anndata.AnnData:
    """Transform features using yeo-johnson transform

    :param data: AnnData object
    :param by: Column(s) in `data.obs` to stratify by.
    :param standardize: Set to True to apply zero-mean, unit-variance normalization to the
        transformed output
    :return: Transformed AnnData object
    """

    def _transform_block(x):
        return PowerTransformer(
            method="yeo-johnson", standardize=standardize
        ).fit_transform(x)

    def _transform_feature_group(x):
        d = x.data
        if isinstance(d, da.Array):
            chunks = list(d.chunksize)
            if chunks[0] != d.shape[0]:
                chunks[0] = -1
                d = d.rechunk(tuple(chunks))
            d = da.map_blocks(_transform_block, d, meta=np.array((), dtype=np.float64))
        else:
            d = _transform_block(d)
        return x.copy(data=d, deep=False)

    xdata = _anndata_to_xr(data, by)
    if by is not None:
        result = xdata.groupby(by).map(_transform_feature_group)
        return anndata.AnnData(
            X=result.data,
            obs=data.obs.loc[result.coords["obs"].values],
            var=data.var.copy(),
        )

    return anndata.AnnData(
        X=_transform_feature_group(xdata).data,
        obs=data.obs.copy(),
        var=data.var.copy(),
    )


def feature_variance(
    data: anndata.AnnData, by: str | Sequence, scale: bool = True
) -> xr.DataArray:
    """Compute feature variance stratified by column(s) in `data.obs`

    :param data: AnnData object
    :param by: Column(s) in `data.obs` to stratify by when computing variance.
    :param scale: Set to True to apply min-max scaling.
    :return: Feature variance
    """

    if not isinstance(by, str) and isinstance(by, Sequence):
        # xarray outputs all combinations, even ones that don't exist
        # https://github.com/pydata/xarray/issues/11264
        xdata = xr.DataArray(
            data.X,
            dims=("obs", "var"),
            name="",
            coords={"obs": data.obs[by].apply(tuple, axis=1)},
        )
        by = "obs"
    else:
        xdata = _anndata_to_xr(data, by)
    grouped = xdata.groupby(by)
    if scale:

        def single_group(x):
            min_value = x.min(skipna=False, dim="obs")
            max_value = x.max(skipna=False, dim="obs")
            x = (x - min_value) / (max_value - min_value)
            return x.var(skipna=False, dim="obs")

        variance = grouped.map(single_group)
    else:
        variance = grouped.var(skipna=False)  # dims (by, 'var')
    return variance


def filter_data(
    data: anndata.AnnData,
    max_fraction_not_finite: float | None = 0.25,
    min_variance: float | None = None,
    max_variance: float | None = None,
    n_features: int | None = None,
    by: str | Sequence | None = None,
    scale: bool = True,
) -> anndata.AnnData:
    """Filter cells using `max_fraction_not_finite` then filter features using variance

    :param data: AnnData object
    :param max_fraction_not_finite: Keep cells with <= `max_fraction_not_finite`
        missing or infinite values
    :param min_variance: Keep features with variance >= `min_variance`
    :param max_variance: Keep features with variance <= `max_variance`
    :param n_features: Keep `n_features` after applying any min/max filter
    :param by: Column(s) in `data.obs` to stratify by when computing variance. If
        provided, the median variance is used for filtering.
    :param scale: Set to True to apply min-max scaling per group.
    :return: Filtered AnnData object
    """
    xp = get_namespace(data.X)
    keep_cells = None
    variance = None
    variance_indices = None
    if max_fraction_not_finite is not None:
        invalid_counts_per_cell = (~xp.isfinite(data.X)).sum(axis=1)
        max_counts = int(data.shape[1] * max_fraction_not_finite)
        keep_cells = invalid_counts_per_cell <= max_counts
    if min_variance is not None or max_variance is not None or n_features is not None:
        if min_variance is None:
            min_variance = -np.inf
        if max_variance is None:
            max_variance = np.inf
        if isinstance(keep_cells, da.Array):
            keep_cells = keep_cells.compute()
        if keep_cells is not None:
            data = _slice_anndata(data, keep_cells)
            keep_cells = None
        if by is not None:
            variance = feature_variance(data, by, scale)
            variance = xp.median(variance.data, axis=0)
        else:
            X = data.X
            if scale:
                min_value = xp.min(X, axis=0)
                max_value = xp.max(X, axis=0)
                X = (X - min_value) / (max_value - min_value)
            variance = xp.var(X, axis=0)

    if isinstance(data.X, da.Array):
        keep_cells, variance = dask.compute(keep_cells, variance)
    if variance is not None:
        variance_indices = np.argsort(variance)  # nans are at end
        keep_variance_indices = (
            (variance[variance_indices] >= min_variance)
            & (variance[variance_indices] <= max_variance)
            & (xp.isfinite(variance[variance_indices]))
        )
        variance_indices = variance_indices[keep_variance_indices]
        if n_features is not None:
            variance_indices = variance_indices[-n_features:]
        # keep the original feature order
        variance_indices = np.sort(variance_indices)

    return _slice_anndata(data, keep_cells, variance_indices)
