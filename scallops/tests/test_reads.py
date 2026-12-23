import argparse
import logging
from types import SimpleNamespace

import dask.array as da
import dask.config
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from scallops.datasets._registry import cache_dir
from scallops.io import read_barcodes, read_image
from scallops.reads import (
    _phasing_unmix,
    annotated_spots,
    apply_channel_crosstalk_matrix,
    assign_barcodes_to_labels,
    channel_crosstalk_matrix,
    correct_mismatches,
    decode_max,
    decode_mixture,
    decode_polar,
    decode_se,
    estimate_phasing,
    fit_base_mixture,
    make_decoy_barcodes,
    peaks_to_bases,
    read_statistics,
)
from scallops.registration.crosscorrelation import align_image
from scallops.spots import (
    find_peaks,
    max_filter,
    peak_thresholds_from_bases,
    peak_thresholds_from_reads,
    std,
    transform_log,
)

DATA_DIR = cache_dir()


def diff_reads(test_df_bases, test_df_reads, test_df_cell):
    known_good_df_bases = (
        pd.read_csv(str(DATA_DIR.joinpath("process_fig4", "10X_A1_Tile-102.bases.csv")))
        .rename(
            {"i": "y", "j": "x", "channel": "c", "cycle": "t", "cell": "label"}, axis=1
        )
        .reset_index()
        .drop(["index", "read", "tile", "well"], axis=1)
    )

    if "channel" in test_df_bases.columns:
        test_df_bases = test_df_bases.rename({"channel": "c", "cycle": "t"}, axis=1)

    test_df_bases = test_df_bases.sort_values(["label", "t", "c", "y", "x"])
    known_good_df_bases = known_good_df_bases.sort_values(["label", "t", "c", "y", "x"])

    pd.testing.assert_frame_equal(
        test_df_bases[known_good_df_bases.columns].set_index(
            pd.RangeIndex(len(test_df_bases))
        ),
        known_good_df_bases.set_index(pd.RangeIndex(len(known_good_df_bases))),
        check_exact=True,
        check_dtype=False,
    )
    skip_cols = [f"Q_{i}" for i in range(9)] + ["Q_min"]  # we use a different method
    # reads
    known_good_df_reads = (
        pd.read_csv(str(DATA_DIR.joinpath("process_fig4", "10X_A1_Tile-102.reads.csv")))
        .rename({"i": "y", "j": "x", "cell": "label"}, axis=1)
        .reset_index()
        .drop(["index", "read", "peak", "tile", "well"] + skip_cols, axis=1)
    ).sort_values(["label", "y", "x"])

    test_df_reads = test_df_reads.sort_values(["label", "y", "x"]).drop(
        ["read"], axis=1
    )
    test_df_reads = test_df_reads[known_good_df_reads.columns]

    pd.testing.assert_frame_equal(
        test_df_reads.set_index(pd.RangeIndex(len(test_df_reads))),
        known_good_df_reads.set_index(pd.RangeIndex(len(known_good_df_reads))),
        check_dtype=False,
    )

    # assigned cell barcodes can differ due to ties
    test_df_cell = (
        test_df_cell.reset_index(drop=True)
        .query("barcode_count_0 != barcode_count_1")
        .drop(["barcode_1"], axis=1)
        .sort_values("label")
    )
    known_good_df_cell = (
        pd.read_csv(str(DATA_DIR.joinpath("process_fig4", "10X_A1_Tile-102.cells.csv")))
        .rename(
            {
                "cell": "label",
                "cell_barcode_count_0": "barcode_count_0",
                "cell_barcode_count_1": "barcode_count_1",
                "cell_barcode_0": "barcode_0",
                "cell_barcode_1": "barcode_1",
            },
            axis=1,
        )
        .drop(["peak", "tile", "well"], axis=1)
    )
    known_good_df_cell = (
        known_good_df_cell.reset_index(drop=True)
        .query("barcode_count_0 != barcode_count_1")
        .drop(["barcode_1"], axis=1)
        .sort_values("label")
    )
    pd.testing.assert_frame_equal(
        test_df_cell[known_good_df_cell.columns].set_index(
            pd.RangeIndex(len(test_df_cell))
        ),
        known_good_df_cell.set_index(pd.RangeIndex(len(known_good_df_cell))),
        check_dtype=False,
    )


@pytest.mark.basecalls
def test_correct_mismatches():
    barcodes = pd.DataFrame(data=["AAAA", "GGGG", "CCCC", "TTTT"], columns=["barcode"])
    reads = pd.DataFrame(
        data=["AAAA", "AAAA", "AAAG", "ACCC", "ACAC", "ACAC"], columns=["barcode"]
    )

    corrected_reads = correct_mismatches(reads=reads, barcodes=barcodes, n_mismatches=2)
    # ACAC is equidistant to more than one barcode so not corrected
    # AAAG -> AAAA
    # ACCC -> CCCC
    expected_result = pd.DataFrame(
        data=[
            ["AAAA", True, np.nan, np.nan, np.nan, np.nan, np.nan],
            ["AAAA", True, np.nan, np.nan, np.nan, np.nan, np.nan],
            ["AAAA", True, "AAAG", 1, "AAAA", 3, "GGGG"],
            ["CCCC", True, "ACCC", 1, "CCCC", 3, "AAAA"],
            ["ACAC", False, np.nan, 2, "AAAA", 2, "CCCC"],
            ["ACAC", False, np.nan, 2, "AAAA", 2, "CCCC"],
        ],
        columns=[
            "barcode",
            "barcode_match",
            "barcode_uncorrected",
            "mismatches",
            "closest_match",
            "mismatches2",
            "closest_match2",
        ],
    )
    pd.testing.assert_frame_equal(
        corrected_reads[expected_result.columns], expected_result
    )


@pytest.mark.basecalls
def test_decoders_4ch(experiment_c_A1_102_aligned, experiment_c_A1_102_cells):
    """SE, max, and polar decoders on 4-channel ExperimentC, shared preprocessing."""

    cells = experiment_c_A1_102_cells.squeeze()
    n_cells = int(cells.max())

    image = experiment_c_A1_102_aligned.isel(z=0, c=[1, 2, 3, 4])
    barcodes_A1_102 = read_barcodes(
        str(DATA_DIR.joinpath("experimentC", "barcodes.csv")),
        image.t.values - 1,
    )
    loged = transform_log(image)
    bases_array = peaks_to_bases(
        maxed=max_filter(loged),
        peaks=find_peaks(std(loged))[lambda p: p["peak"] >= 50],
        bases=["G", "T", "A", "C"],
        labels=cells,
    )
    thr_x = peak_thresholds_from_bases(bases_array=bases_array).iloc[0]["threshold"]
    w = channel_crosstalk_matrix(bases_array.where(bases_array.peak > thr_x, drop=True))
    corrected = apply_channel_crosstalk_matrix(bases_array, w)
    df_max = decode_max(corrected, barcodes=barcodes_A1_102)
    thr_r = peak_thresholds_from_reads(df_max.query("barcode_match")).iloc[0][
        "threshold"
    ]

    def s(df):
        return read_statistics(df.query(f"peak>{thr_r}"))

    se_stats = s(decode_se(corrected, barcodes=barcodes_A1_102))
    pol_stats = s(decode_polar(corrected, barcodes=barcodes_A1_102))
    max_stats = s(df_max)
    assert se_stats["mapping_rate"] > 0.80  # 0.84
    assert se_stats["labels_with_mapped_reads"] / n_cells > 0.80  # 0.85
    assert pol_stats["mapping_rate"] > 0.77  # 0.81
    assert pol_stats["labels_with_mapped_reads"] / n_cells > 0.80  # 0.85
    assert max_stats["mapping_rate"] > 0.77  # 0.81
    assert max_stats["labels_with_mapped_reads"] / n_cells > 0.80  # 0.85


@pytest.fixture(scope="module")
def nis_seq_fixtures(nis_seq_experiment, nis_seq_nuclear_mask, nis_seq_barcodes):
    """Fully preprocessed NIS-seq fixtures: aligned, xtalk-corrected spots,
    nuclear labels, whitelist and thresholds.

    Attributes
    ----------
    iss : xr.DataArray
        Raw aligned NIS-seq image (well C10, tile 0040).
    nuclei : np.ndarray
        2D CellPose nuclear label mask.
    df_bcn : pd.DataFrame
        Whitelist with column 'barcode' (14-mer RC).
    ba3 : xr.DataArray
        peaks_to_bases output (3 SBS channels, labels=nuclei).
    cor3 : xr.DataArray
        Xtalk-corrected peaks_to_bases output.
    w3 : np.ndarray
        Xtalk correction matrix (3×3).
    thr_r3 : float
        Secondary peak threshold for 3-ch.
    n_nuc : int
        Number of nuclei in the mask.
    """

    nuclei = nis_seq_nuclear_mask
    df_bcn = nis_seq_barcodes
    n_nuc = int(nuclei.max())

    # Align across cycles (no within-cycle channel alignment for NIS-seq)
    iss = nis_seq_experiment.images["C10-0040"].squeeze()
    iss = align_image(
        iss,
        align_within_time_channels=None,
        align_between_time_channel=0,
        filter_percentiles=[0, 90],
    )

    # Channels 1,2,3 → ch03(A), ch04(T), ch06(C)
    loged3 = transform_log(iss.isel(c=[1, 2, 3]))
    ba3 = peaks_to_bases(
        maxed=max_filter(loged3, width=5),
        peaks=find_peaks(std(loged3)),
        labels=nuclei,
        bases=["A", "T", "C"],
    )
    thr_x3 = peak_thresholds_from_bases(ba3).iloc[0]["threshold"]
    w3 = channel_crosstalk_matrix(ba3.where(ba3.peak > thr_x3, drop=True))
    cor3 = apply_channel_crosstalk_matrix(ba3, w3)

    df_tmp = decode_max(cor3, barcodes=df_bcn)
    thr_r3 = peak_thresholds_from_reads(df_tmp.query("barcode_match")).iloc[0][
        "threshold"
    ]

    # the synthesized 2-color spots are the 3-color spots, so they share its threshold
    thr_r2 = thr_r3

    return SimpleNamespace(
        iss=iss,
        nuclei=nuclei,
        df_bcn=df_bcn,
        ba3=ba3,
        cor3=cor3,
        w3=w3,
        thr_r3=thr_r3,
        thr_r2=thr_r2,
        n_nuc=n_nuc,
    )


@pytest.mark.basecalls
def test_decoders_3ch_nis_seq(nis_seq_fixtures):
    """SE, max, and polar decoders on NIS-seq 3-channel (G dark), shared xtalk-corrected input.

    Notebook base_calling_methods.ipynb values:
      decode_se    map=44.90%   nuclei/1,001 = 84.58%
      decode_polar map=43.84%   nuclei/1,001 = 85.39%
    """

    f = nis_seq_fixtures

    def s(df):
        return read_statistics(df.query(f"peak>{f.thr_r3}"))

    max_stats = s(
        decode_max(
            f.cor3,
            barcodes=f.df_bcn,
            thresholded_bases=[
                dict(base="G", channels=[0, 1, 2], direction="<", threshold=0.2)
            ],
        )
    )
    se_stats = s(decode_se(f.cor3, barcodes=f.df_bcn, dark_bases=["G"]))
    pol_stats = s(decode_polar(f.cor3, barcodes=f.df_bcn, dark_bases=["G"], w_cor=f.w3))

    assert se_stats["mapping_rate"] > 0.43  # 0.46
    assert se_stats["labels_with_mapped_reads"] / f.n_nuc > 0.80  # 0.83
    assert pol_stats["mapping_rate"] > 0.42  # 0.45
    assert pol_stats["labels_with_mapped_reads"] / f.n_nuc > 0.81  # 0.84
    assert max_stats["mapping_rate"] > 0.40  # 0.43
    assert max_stats["labels_with_mapped_reads"] / f.n_nuc > 0.80  # 0.83


@pytest.mark.basecalls
def test_decoders_2col_nis_seq(nis_seq_fixtures):
    """SE and polar decoders on synthesized 2-color NIS-seq (G dark, non-orthogonal).

    Channels: ch0=max(A,C), ch1=max(A,T).  Notebook base_calling_methods.ipynb values:
      decode_se    map=23.9%   nuclei/1,001 = 70.2%
      decode_polar map=39.7%   nuclei/1,001 = 83.1%
    Reads are counted above the 3-color threshold, since the spots are the same.
    Polar outperforms SE because θ=atan2(ch1,ch0) resolves the A/C score ambiguity.
    """

    f = nis_seq_fixtures
    sp3 = f.cor3.values  # (n, T, 3): A=0, T=1, C=2
    ch0 = np.maximum(sp3[..., 0], sp3[..., 2])  # max(A, C)
    ch1 = np.maximum(sp3[..., 0], sp3[..., 1])  # max(A, T)
    spots_2col = xr.DataArray(
        np.stack([ch0, ch1], axis=-1),
        dims=["read", "t", "c"],
        coords={
            "read": f.cor3.read.values,
            "t": f.cor3.t.values,
            "c": ["ch0", "ch1"],
            "peak": ("read", f.cor3.peak.values),
            "label": ("read", f.cor3.label.values),
            "y": ("read", f.cor3.y.values),
            "x": ("read", f.cor3.x.values),
        },
    )
    E2 = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float)

    def s(df):
        return read_statistics(df.query(f"peak>{f.thr_r2}"))

    se_stats = s(
        decode_se(
            spots_2col, barcodes=f.df_bcn, encoding=E2, base_labels=["G", "T", "A", "C"]
        )
    )
    pol_stats = s(
        decode_polar(
            spots_2col,
            barcodes=f.df_bcn,
            encoding=E2,
            base_labels=["G", "T", "A", "C"],
            w_cor=f.w3,
            w_cor_bases=list(f.ba3.c.values),
        )
    )

    assert se_stats["mapping_rate"] > 0.21  # notebook: ~23.9%
    assert se_stats["labels_with_mapped_reads"] / f.n_nuc > 0.68  # notebook: ~70.2%
    assert pol_stats["mapping_rate"] > 0.37  # notebook: ~39.7%
    assert pol_stats["labels_with_mapped_reads"] / f.n_nuc > 0.81  # notebook: ~83.1%


@pytest.mark.basecalls
def test_decode_polar_quality():
    """Q reflects the margin of the polar call: ambiguous calls score lower than clear ones."""
    # orthogonal: clear A, A vs C ambiguous, dark, near dark cutoff, clear C, clear T
    x = np.array(
        [[[100, 0, 0], [100, 95, 0], [0, 0, 0], [21, 0, 0], [0, 100, 0], [0, 0, 100]]],
        dtype=float,
    )
    spots = xr.DataArray(
        x, dims=("read", "t", "c"), coords={"read": [0], "c": list("ACT")}
    )
    df = decode_polar(spots, dark_bases=["G"], r_frac=0.2)
    q = df["Q"].iloc[0]
    assert df["barcode"].iloc[0] == "AAGGCT"
    clear = q[[0, 2, 4, 5]]
    assert clear.min() > 50
    assert q[1] < clear.min() and q[3] < clear.min()
    assert q[1] > 3 and q[3] > 3  # not capped like the old 2-class min

    # non-orthogonal 2-color: clear T/A/C/dark, then a call near the t_lo bin edge
    E = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], dtype=float)
    x2 = np.array(
        [[[100, 100], [100, 0], [0, 100], [0, 0], [100, 70], [100, 45]]], dtype=float
    )
    spots2 = xr.DataArray(x2, dims=("read", "t", "c"), coords={"read": [0]})
    df2 = decode_polar(spots2, encoding=E, base_labels=list("TACG"), r_frac=0.2)
    q2 = df2["Q"].iloc[0]
    assert df2["barcode"].iloc[0] == "ACTGAA"
    assert q2[:5].min() > 50
    assert q2[5] < q2[:5].min()


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "encoding, base_labels, x, expected",
    [
        # ch0-only = C, both = A, ch1-only = T, none = G; only differs in row order
        pytest.param(
            [[0, 1], [1, 1], [1, 0], [0, 0]],
            "TACG",
            [[100, 100], [100, 0], [0, 100], [0, 0]],
            "ACTG",
            id="rows-TAC",
        ),
        pytest.param(
            [[1, 1], [0, 1], [1, 0], [0, 0]],
            "ATCG",
            [[100, 100], [100, 0], [0, 100], [0, 0]],
            "ACTG",
            id="rows-ATC",
        ),
        pytest.param(
            [[1, 0], [1, 1], [0, 1], [0, 0]],
            "CATG",
            [[100, 100], [100, 0], [0, 100], [0, 0]],
            "ACTG",
            id="rows-CAT",
        ),
        # only 2 bright bases
        pytest.param(
            [[1, 1], [1, 0], [0, 0]],
            "ACG",
            [[100, 100], [100, 0], [0, 0]],
            "ACG",
            id="2-bright-bases",
        ),
    ],
)
def test_decode_polar_non_orthogonal_row_order(encoding, base_labels, x, expected):
    """Non-orthogonal calls should not depend on the row order of the encoding matrix."""
    spots = xr.DataArray(
        np.array([x], dtype=float), dims=("read", "t", "c"), coords={"read": [0]}
    )
    df = decode_polar(
        spots,
        encoding=np.array(encoding, dtype=float),
        base_labels=list(base_labels),
        r_frac=0.2,
    )
    assert df["barcode"].iloc[0] == expected


def _polar_2col_spots(n_reads=200, n_t=8, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 100, (n_reads, n_t, 2))
    return xr.DataArray(x, dims=("read", "t", "c"), coords={"read": np.arange(n_reads)})


@pytest.mark.basecalls
def test_decode_polar_w_cor_channel_order():
    """Thresholds from a 3-channel w_cor depend on channel names, not channel order."""
    E = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float)
    labels = ["G", "T", "A", "C"]
    # forward model over physical channels A, T, C: A bleeds into T, C into A
    fwd = np.array([[1.0, 0.0, 0.3], [0.4, 1.0, 0.0], [0.0, 0.0, 1.0]])
    w = np.linalg.inv(fwd)
    p = [2, 0, 1]  # same physics with channels stored as C, A, T
    spots = _polar_2col_spots()
    kwargs = dict(encoding=E, base_labels=labels, r_frac=0.2)
    df = decode_polar(spots, w_cor=w, w_cor_bases=["A", "T", "C"], **kwargs)
    df_perm = decode_polar(
        spots, w_cor=w[np.ix_(p, p)], w_cor_bases=["C", "A", "T"], **kwargs
    )
    df_default = decode_polar(spots, **kwargs)
    assert (df["barcode"] == df_perm["barcode"]).all()
    assert (df["barcode"] != df_default["barcode"]).any()  # w_cor is used

    with pytest.raises(ValueError, match="w_cor_bases"):
        decode_polar(spots, w_cor=w, **kwargs)


@pytest.mark.basecalls
def test_decode_polar_w_cor_2_channels():
    """A 2x2 w_cor (channels = dyes) gives distinct bin edges, so A is still called."""
    E = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float)
    # ch1 dye bleeds 20% into ch0: expected angles C = 0, A ~ 35.5, T ~ 78.7 degrees
    w = np.linalg.inv(np.array([[1.0, 0.2], [0.0, 1.0]]))
    x = np.array([[[100, 70], [100, 0], [20, 100], [0, 0]]], dtype=float)
    spots = xr.DataArray(x, dims=("read", "t", "c"), coords={"read": [0]})
    df = decode_polar(spots, encoding=E, base_labels=list("GTAC"), w_cor=w, r_frac=0.2)
    assert df["barcode"].iloc[0] == "ACTG"


@pytest.mark.basecalls
def test_decode_polar_w_cor_2_channels_order():
    """A 2x2 w_cor stored in the opposite channel order is reordered by w_cor_bases."""
    E = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float)
    labels = list("GTAC")  # C fires ch0, T fires ch1
    w = np.linalg.inv(np.array([[1.0, 0.2], [0.0, 1.0]]))
    w_swapped = w[::-1, ::-1]  # same physics, w_cor channels stored as T, C
    spots = _polar_2col_spots()
    kwargs = dict(encoding=E, base_labels=labels, r_frac=0.2)
    df = decode_polar(spots, w_cor=w, **kwargs)
    df_named = decode_polar(spots, w_cor=w, w_cor_bases=["C", "T"], **kwargs)
    df_swapped = decode_polar(spots, w_cor=w_swapped, w_cor_bases=["T", "C"], **kwargs)
    assert (df["barcode"] == df_named["barcode"]).all()
    assert (df["barcode"] == df_swapped["barcode"]).all()

    with pytest.raises(ValueError, match="exactly one data channel"):
        decode_polar(spots, w_cor=w, w_cor_bases=["A", "T"], **kwargs)
    with pytest.raises(ValueError, match="one base per data channel"):
        decode_polar(spots, w_cor=w, w_cor_bases=["T", "T"], **kwargs)


@pytest.mark.basecalls
def test_decode_polar_single_bright_base():
    """A non-orthogonal encoding with one bright base has no angle bin edges."""
    E = np.array([[1, 1], [0, 0]], dtype=float)
    x = np.array([[[100, 100], [0, 0], [100, 90]]], dtype=float)
    spots = xr.DataArray(x, dims=("read", "t", "c"), coords={"read": [0]})
    df = decode_polar(spots, encoding=E, base_labels=["A", "G"], r_frac=0.2)
    assert df["barcode"].iloc[0] == "AGA"
    assert np.all(df["Q"].iloc[0] > 50)


@pytest.mark.basecalls
def test_decode_polar_w_cor_out_of_order_falls_back(caplog):
    """w_cor angles out of encoding order fall back to the encoding angles."""
    E = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float)
    # w_cor channels swapped relative to the data: C's dye points along ch1 and
    # T's along ch0, so C's expected angle is above T's
    w = np.linalg.inv(np.array([[0.2, 1.0], [1.0, 0.2]]))
    spots = _polar_2col_spots()
    kwargs = dict(encoding=E, base_labels=list("GTAC"), r_frac=0.2)
    with caplog.at_level("WARNING", logger="scallops"):
        df = decode_polar(spots, w_cor=w, **kwargs)
    assert "not in encoding order" in caplog.text
    assert (df["barcode"] == decode_polar(spots, **kwargs)["barcode"]).all()


@pytest.mark.basecalls
def test_correct_mismatches_duplicate_barcodes():
    """Duplicate whitelist barcodes (e.g. barcodes truncated to the sequenced cycles)
    do not block correction of their reads."""
    barcodes = pd.DataFrame({"barcode": ["ACGTACGT", "ACGTACGT", "TTTTGGGG"]})
    reads = pd.DataFrame({"barcode": ["ACGTACGA", "TTTTGGGC", "CCCCCCCC"]})
    corrected = correct_mismatches(reads, barcodes, n_mismatches=1)
    assert corrected["barcode_match"].tolist() == [True, True, False]
    assert corrected["barcode"].tolist()[:2] == ["ACGTACGT", "TTTTGGGG"]


@pytest.mark.basecalls
@pytest.mark.parametrize("dask_reads", [False, True])
def test_correct_mismatches_single_barcode(dask_reads):
    """A barcode table with one distinct barcode (e.g. rows sharing a prefix after
    truncation to the sequenced cycles) corrects reads one mismatch from it."""
    barcodes = pd.DataFrame({"barcode": ["AAAC", "AAAC"]})
    reads = pd.DataFrame({"barcode": ["AAAC", "AAAG", "AATT", "CCCC"]})
    if dask_reads:
        reads = dd.from_pandas(reads, npartitions=2)
    corrected = correct_mismatches(reads, barcodes, n_mismatches=1)
    if dask_reads:
        corrected = corrected.compute()
    assert corrected["barcode_match"].tolist() == [True, True, False, False]
    assert corrected["barcode"].tolist() == ["AAAC", "AAAC", "AATT", "CCCC"]
    assert corrected["mismatches2"].iloc[1] == 5  # no second barcode: length + 1


@pytest.mark.basecalls
def test_decode_se_encoding_needs_base_labels():
    spots = _polar_2col_spots()
    with pytest.raises(ValueError, match="base_labels is required"):
        decode_se(spots, encoding=[[1, 1], [0, 1], [1, 0], [0, 0]])


@pytest.mark.basecalls
def test_decode_multiple_dark_bases():
    """Dark bases cannot be told apart, so more than one is rejected."""
    spots = _polar_2col_spots()
    with pytest.raises(ValueError, match="at most one dark base"):
        decode_polar(spots, dark_bases=["G", "N"])
    with pytest.raises(ValueError, match="at most one dark base"):
        decode_se(spots, dark_bases=["G", "N"])


@pytest.mark.basecalls
def test_peaks_to_bases(experiment_c_A1_102_aligned, experiment_c_A1_102_cells):
    with dask.config.set({"dataframe.convert-string": False}):
        image = experiment_c_A1_102_aligned

        image = image.isel(z=0, c=np.delete(np.arange(image.sizes["c"]), 0))
        loged = transform_log(image)
        std_arr = std(loged)
        peaks = find_peaks(std_arr)
        maxed = max_filter(loged)
        bases_array = peaks_to_bases(
            maxed=maxed,
            peaks=peaks[peaks["peak"] >= 50],
            labels=experiment_c_A1_102_cells.squeeze().values,
        )
        bases_array = bases_array.sortby(["y", "x"])

        maxed2 = maxed.copy()
        maxed2.data = da.from_array(maxed2.data, chunks=(-1, -1, -1, 255, 255))
        bases_array_dask = peaks_to_bases(
            maxed=maxed2,
            peaks=peaks[peaks["peak"] >= 50],
            labels=experiment_c_A1_102_cells.squeeze().values,
        )
        df_reads = decode_max(bases_array).sort_values(["y", "x"])
        df_reads_dask = decode_max(bases_array_dask).sort_values(["y", "x"])

        bases_array_dask = bases_array_dask.sortby(["y", "x"])
        np.testing.assert_array_equal(bases_array_dask.values, bases_array.values)
        for c in ["y", "x", "sigma", "peak", "label"]:
            np.testing.assert_array_equal(
                bases_array_dask[c].values, bases_array[c].values
            )

        df_reads_dask = (
            df_reads_dask.compute().reset_index(drop=True).drop("read", axis=1)
        )
        df_reads = df_reads.reset_index(drop=True).drop("read", axis=1)

        pd.testing.assert_frame_equal(
            df_reads_dask,
            df_reads,
            check_dtype=False,
        )


@pytest.mark.parametrize(
    "threshold_peaks, method, decoder, criterion, rate, expected",
    [
        ("auto", "decoy", "max", "overall", 0.02, None),
        ("auto", "quality", "max", None, None, None),
        ("auto", "quality", "max", None, 0.02, "--max-false-match-rate only apply"),
        (
            "50",
            "decoy",
            "max",
            None,
            None,
            "has no effect unless --threshold-peaks is auto",
        ),
        (
            "none",
            "quality",
            "max",
            "local",
            None,
            "--false-match-rate-criterion only apply",
        ),
        # default method: decoy for the non-max decoders, quality for max
        ("auto", None, "mixture", None, 0.02, None),
        ("auto", None, "max", None, 0.02, "--max-false-match-rate only apply"),
        ("50", None, "mixture", None, None, None),
    ],
)
def test_check_decoy_options(
    caplog, threshold_peaks, method, decoder, criterion, rate, expected
):
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks=threshold_peaks,
        threshold_peaks_method=method,
        decoder=decoder,
        false_match_rate_criterion=criterion,
        max_false_match_rate=rate,
    )
    with caplog.at_level("WARNING", logger="scallops"):
        _check_decoy_options(arguments)
    if expected is None:
        assert caplog.text == ""
    else:
        assert expected in caplog.text


@pytest.mark.parametrize(
    "method, decoder, expected",
    [
        (None, "max", "quality"),
        (None, "mixture", "decoy"),
        (None, "se", "decoy"),
        (None, "polar", "decoy"),
        ("quality", "mixture", "quality"),
        ("decoy", "max", "decoy"),
    ],
)
def test_resolve_threshold_peaks_method(method, decoder, expected):
    from scallops.cli.pooled_if_sbs import _resolve_threshold_peaks_method

    assert _resolve_threshold_peaks_method(method, decoder) == expected


@pytest.mark.parametrize(
    "threshold_peaks, n_mismatches, warned",
    [("auto", 1, False), ("auto", None, True), ("100", 1, True)],
)
def test_check_decoy_options_threshold_reads(
    caplog, threshold_peaks, n_mismatches, warned
):
    """--decoy-threshold-reads needs --mismatches and the decoy method."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks=threshold_peaks,
        threshold_peaks_method="decoy",
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        n_mismatches=n_mismatches,
        decoy_threshold_reads="exact",
    )
    with caplog.at_level("WARNING", logger="scallops"):
        _check_decoy_options(arguments)
    assert ("--decoy-threshold-reads only applies" in caplog.text) == warned


def test_check_decoy_options_rate_range():
    """An out-of-range rate is an error only when the decoy method uses it."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    used = argparse.Namespace(
        threshold_peaks="auto",
        threshold_peaks_method="decoy",
        decoder="max",
        false_match_rate_criterion=None,
        max_false_match_rate=5.0,
    )
    with pytest.raises(ValueError, match="must be in"):
        _check_decoy_options(used)
    _check_decoy_options(argparse.Namespace(**{**vars(used), "threshold_peaks": "100"}))


def _run_pipeline(image, cells):
    with dask.config.set({"dataframe.convert-string": False}):
        image = image.isel(c=np.delete(np.arange(image.sizes["c"]), 0))
        loged = transform_log(image)
        std_arr = std(loged)
        peaks = find_peaks(std_arr)
        peaks = peaks.sort_values(["y", "x"]).reset_index(
            drop=True
        )  # match dask and non-dask
        maxed = max_filter(loged)

        bases_array = peaks_to_bases(
            maxed=maxed,
            peaks=peaks,
            labels=cells,
        )
        df_cutoff = peak_thresholds_from_bases(
            bases_array=bases_array, min_unique_bases=0
        )
        cutoff = df_cutoff.iloc[0]["threshold"]
        assert np.abs(cutoff - 85) < 1, f"cutoff is {cutoff}"
        bases_array = bases_array.query(dict(read=f"peak>{cutoff}"))

        w = channel_crosstalk_matrix(bases_array)

        corrected_bases_array = apply_channel_crosstalk_matrix(bases_array, w)
        df_reads = decode_max(corrected_bases_array)
        df_cells = assign_barcodes_to_labels(df_reads)

        return {
            "w": w,
            "loged": loged,
            "maxed": maxed,
            "std_arr": std_arr,
            "peaks": peaks,
            "bases_array": bases_array,
            "corrected_bases_array": corrected_bases_array,
            "df_reads": df_reads,
            "df_cells": df_cells,
        }


@pytest.mark.basecalls
def test_sbs_dask(experiment_c_A1_102_aligned, experiment_c_A1_102_cells):
    image = experiment_c_A1_102_aligned
    image = image.isel(z=0)
    image1 = image.copy()
    image1.data = da.from_array(image1.data, chunks=(-1, -1, 256, 256))
    image2 = image.copy()

    np_results = _run_pipeline(image2, experiment_c_A1_102_cells.data.squeeze())
    dask_results = _run_pipeline(image1, experiment_c_A1_102_cells.data.squeeze())

    for k in ["loged", "maxed", "std_arr", "bases_array", "corrected_bases_array"]:
        np.testing.assert_array_equal(
            dask_results[k], np_results[k], err_msg=f"{k} not equal"
        )

    dask_w = dask_results["w"].compute()
    w_delta = np.max(np.abs(dask_w - np_results["w"]))

    assert w_delta < 4.45e-16
    np.testing.assert_array_almost_equal(dask_w, np_results["w"], err_msg="w not equal")
    for k in ["peaks", "df_reads", "df_cells"]:
        dask_df = dask_results[k]
        np_df = np_results[k]

        if isinstance(dask_df, dd.DataFrame):
            dask_df = dask_df.compute()
        if "label" in np_df.columns:
            np_df = np_df.sort_values("label")
            dask_df = dask_df.sort_values("label")
        if "read" in np_df.columns:
            np_df = np_df.drop("read", axis=1)
            dask_df = dask_df.drop("read", axis=1)
        dask_df = dask_df.reset_index(drop=True)
        np_df = np_df.reset_index(drop=True)

        pd.testing.assert_frame_equal(np_df, dask_df, check_dtype=False)


@pytest.mark.basecalls
def test_annotated(experiment_c_A1_102_cells):
    path = DATA_DIR.joinpath("annotated", "10X_A1_Tile-102.annotated.npz")
    aln_path = DATA_DIR.joinpath("process_fig4")
    cells = experiment_c_A1_102_cells.values.squeeze()
    maxed = read_image(f"{aln_path.joinpath('10X_A1_Tile-102.maxed.tif')}").isel(z=0)
    peaks = read_image(f"{aln_path.joinpath('10X_A1_Tile-102.peaks.tif')}").squeeze()
    peaks = peaks.to_dataframe(name="peak").reset_index()
    peaks = peaks[peaks["peak"] >= 50]
    bases_array = peaks_to_bases(
        maxed=maxed, peaks=peaks, labels=cells, labels_only=False
    ).sortby(["y", "x"])
    bases_array = bases_array.assign_coords(c=["G", "T", "A", "C"])
    bases_array = bases_array.sel(c=["A", "C", "G", "T"])
    bases_array = bases_array.assign_coords(t=np.arange(1, 1 + len(bases_array.t)))
    w = channel_crosstalk_matrix(bases_array.where(bases_array.label > 0, drop=True))
    corrected_bases_array = apply_channel_crosstalk_matrix(bases_array, w)
    corrected_bases_array = corrected_bases_array.astype(int)
    df_reads = decode_max(corrected_bases_array)
    outputs = np.load(f"{path}")
    for width in range(4):
        annotated = annotated_spots(
            df_reads,
            shape=maxed.shape,
            bases_order=["A", "C", "G", "T"],
            expand_width=width,
        )
        expected = outputs[f"width_{width}"]
        np.testing.assert_array_equal(expected, annotated)


def _simulate_spots(
    E,
    labels,
    n=1500,
    T=12,
    gains=None,
    noise=0.05,
    seed=0,
    phasing=None,
    cycles=None,
):
    """Simulated spots with known calls: per-read amplitude, background, decay.

    With ``phasing=(p, q)``, cycle ``t`` keeps ``1 - p - q`` of its base's signal
    and receives ``p`` of the previous cycle's and ``q`` of the next cycle's, between
    consecutive ``cycles`` (the ``t`` coordinate, default 1 to ``T``).
    """
    rng = np.random.default_rng(seed)
    E = np.asarray(E, dtype=float)
    B, C = E.shape
    gains = np.ones(C) if gains is None else np.asarray(gains, dtype=float)
    cycles = np.arange(1, T + 1) if cycles is None else np.asarray(cycles)
    truth = rng.integers(0, B, (n, T))
    amp = rng.lognormal(0, 0.4, (n, 1, 1))
    signal = E[truth] * gains * amp * 0.97 ** np.arange(T)[np.newaxis, :, np.newaxis]
    if phasing is not None:
        p, q = phasing
        adjacent = np.diff(cycles) == 1
        M = (1 - p - q) * np.eye(T)
        M += np.diag(np.where(adjacent, p, 0.0), k=-1)
        M += np.diag(np.where(adjacent, q, 0.0), k=1)
        signal = np.einsum("st,rtc->rsc", M, signal)
    x = (
        0.2 * rng.uniform(0.5, 1.5, (n, 1, C))
        + signal
        + rng.normal(0, noise, (n, T, C)) * (1 + 0.5 * signal)
    )
    spots = xr.DataArray(
        x,
        dims=("read", "t", "c"),
        coords={"read": np.arange(n), "t": cycles, "peak": ("read", amp.ravel())},
    )
    return spots, np.asarray(labels)[truth]


def _calls(df):
    return np.array([list(b) for b in df["barcode"]])


@pytest.mark.basecalls
def test_decode_mixture_dark_base():
    """Unsupervised EM recovers a dark base without a whitelist or other decoder."""
    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    spots, truth = _simulate_spots(E, list("ATCG"))
    spots = spots.assign_coords(c=list("ATC"))
    calls = _calls(decode_mixture(spots, dark_bases=["G"], n_restarts=2))
    assert np.mean(calls == truth) > 0.99  # 0.999
    assert np.mean(calls[truth == "G"] == "G") > 0.98  # 0.999
    assert np.mean((calls == truth).all(axis=1)) > 0.95  # 0.996
    # better than the signed-encoding decoder on the same reads (0.967)
    se = _calls(decode_se(spots, dark_bases=["G"]))
    assert np.mean(calls == truth) > np.mean(se == truth)


@pytest.mark.basecalls
def test_fit_base_mixture_base_prior():
    """A fixed base prior (library composition or array) is held through fitting."""
    E = np.eye(4, dtype=int)
    labels = list("ATCG")
    spots, truth = _simulate_spots(E, labels, n=800, seed=3)
    spots = spots.assign_coords(c=labels)
    T = spots.sizes["t"]
    rng = np.random.default_rng(0)
    # library with an uneven composition: cycle 0 is mostly A and has no G
    lib = ["".join(rng.choice(labels, T)) for _ in range(400)]
    lib = [
        "A" + bc[1:] if i % 2 else bc.replace("G", "T")[:1] + bc[1:]
        for i, bc in enumerate(lib)
    ]
    lib += ["ACGT"]  # wrong length: ignored
    chars = np.array([list(bc) for bc in np.unique([b for b in lib if len(b) == T])])
    expected = (chars[:, :, None] == np.array(labels)).mean(axis=0)
    expected = np.maximum(expected, 0.01)
    expected /= expected.sum(axis=1, keepdims=True)
    assert expected[0, 3] < 0.011  # G floored at cycle 0

    model = fit_base_mixture(spots, base_prior="library", library=lib, n_restarts=2)
    assert model["base_prior"] == "library"
    np.testing.assert_allclose(model["pi"], expected)
    calls = _calls(decode_mixture(spots, model=model))
    assert np.mean(calls == truth) > 0.98

    learned = fit_base_mixture(spots, n_restarts=2)
    assert learned["base_prior"] == "learned"
    assert not np.allclose(learned["pi"], expected)

    prior = np.tile([2.0, 1.0, 1.0, 0.0], (T, 1))
    model = fit_base_mixture(spots, base_prior=prior, n_restarts=2)
    assert model["base_prior"] == "fixed"
    floored = np.maximum(prior / prior.sum(axis=1, keepdims=True), 0.01)
    np.testing.assert_allclose(
        model["pi"], floored / floored.sum(axis=1, keepdims=True)
    )

    # the library defaults to the whitelist
    model = fit_base_mixture(spots, base_prior="library", whitelist=lib, n_restarts=2)
    np.testing.assert_allclose(model["pi"], expected)

    # library bases match the labels ignoring case, as in likelihood decoding
    model = fit_base_mixture(
        spots, base_prior="library", library=[b.lower() for b in lib], n_restarts=2
    )
    np.testing.assert_allclose(model["pi"], expected)

    with pytest.raises(ValueError, match="needs library barcodes"):
        fit_base_mixture(spots, base_prior="library")
    with pytest.raises(ValueError, match="of length"):
        fit_base_mixture(spots, base_prior="library", library=["ACGT"])
    with pytest.raises(ValueError, match="shape"):
        fit_base_mixture(spots, base_prior=np.ones((T, 3)))
    with pytest.raises(ValueError, match="non-negative"):
        fit_base_mixture(spots, base_prior=-np.ones((T, 4)))
    with pytest.raises(ValueError, match="'learned', 'library', 'uniform'"):
        fit_base_mixture(spots, base_prior="dirichlet")

    # uniform: every base at the same frequency, held through fitting
    model = fit_base_mixture(spots, base_prior="uniform", n_restarts=2)
    assert model["base_prior"] == "uniform"
    np.testing.assert_allclose(model["pi"], np.full((T, 4), 0.25))
    calls = _calls(decode_mixture(spots, model=model))
    assert np.mean(calls == truth) > 0.98


@pytest.mark.basecalls
def test_decode_mixture_base_prior_library():
    """decode_mixture takes the library for base_prior="library" from barcodes."""
    E = np.eye(4, dtype=int)
    labels = list("ATCG")
    spots, truth = _simulate_spots(E, labels, n=800, seed=4)
    spots = spots.assign_coords(c=labels)
    barcodes = pd.DataFrame({"barcode": np.unique(["".join(r) for r in truth])})
    reads = decode_mixture(spots, barcodes=barcodes, base_prior="library", n_restarts=2)
    assert np.mean(_calls(reads) == truth) > 0.98
    assert reads["barcode_match"].mean() > 0.9
    with pytest.raises(ValueError, match="needs barcodes"):
        decode_mixture(spots, base_prior="library")
    # uniform needs no library
    reads = decode_mixture(spots, base_prior="uniform", n_restarts=2)
    assert np.mean(_calls(reads) == truth) > 0.98


@pytest.mark.basecalls
def test_decode_mixture_non_orthogonal():
    """EM handles a 2-color encoding where A fires both channels and G is dark."""
    E = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    labels = list("GTAC")
    spots, truth = _simulate_spots(E, labels, gains=[1, 0.6], seed=1)
    calls = _calls(decode_mixture(spots, encoding=E, base_labels=labels, n_restarts=2))
    assert np.mean(calls == truth) > 0.98  # 0.993


@pytest.mark.basecalls
def test_decode_mixture_chunking_and_whitelist():
    """Calls do not depend on Dask chunking, and barcodes are only used for matching."""
    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    spots, truth = _simulate_spots(E, list("ATCG"), n=600)
    spots = spots.assign_coords(c=list("ATC"))
    model = fit_base_mixture(spots, dark_bases=["G"], n_restarts=2)
    df = decode_mixture(spots, model=model)
    chunked = spots.copy(data=da.from_array(spots.data, chunks=(100, -1, -1)))
    df_dask = decode_mixture(chunked, model=model).compute()
    assert (df["barcode"].values == df_dask["barcode"].values).all()

    whitelist = pd.DataFrame({"barcode": ["".join(r) for r in truth[:50]]})
    df_wl = decode_mixture(spots, barcodes=whitelist, model=model)
    assert (df["barcode"].values == df_wl["barcode"].values).all()
    assert df_wl["barcode_match"].iloc[:50].mean() > 0.8


@pytest.mark.basecalls
def test_decode_se_chunking():
    """SE calls do not depend on Dask chunking: the offset is estimated once."""
    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    spots, _ = _simulate_spots(E, list("ATCG"), n=600)
    spots = spots.assign_coords(c=list("ATC"))
    # one chunk of noise spots, so a per-chunk offset would differ from the global
    # one (dimming would not: each read is scaled to [0, 1] first)
    data = spots.data.copy()
    data[:100] = np.random.default_rng(0).uniform(0, data.max(), data[:100].shape)
    spots = spots.copy(data=data)
    df = decode_se(spots, dark_bases=["G"])
    chunked = spots.copy(data=da.from_array(spots.data, chunks=(100, -1, -1)))
    df_dask = decode_se(chunked, dark_bases=["G"]).compute()
    assert (df["barcode"].values == df_dask["barcode"].values).all()
    np.testing.assert_allclose(df["Q_mean"].values, df_dask["Q_mean"].values)
    # a sample of reads gives the same offset with any chunking
    sampled = decode_se(spots, dark_bases=["G"], n_reads=300)
    sampled_dask = decode_se(chunked, dark_bases=["G"], n_reads=300).compute()
    assert (sampled["barcode"].values == sampled_dask["barcode"].values).all()


@pytest.mark.basecalls
def test_decode_max_dark_base_negative_read():
    """A read with no positive intensity is not called dark in every cycle."""
    values = np.array(
        [
            [[-10.0, -12.0, -15.0], [-11.0, -9.0, -14.0]],  # all negative
            [[100.0, 1.0, 2.0], [1.0, 2.0, 3.0]],  # bright A, then dark
        ]
    )
    spots = xr.DataArray(
        values,
        dims=("read", "t", "c"),
        coords={"read": [0, 1], "c": list("ATC")},
    )
    df = decode_max(
        spots,
        thresholded_bases=[
            dict(base="G", channels=[0, 1, 2], direction="<", threshold=0.2)
        ],
    )
    assert df["barcode"].tolist() == ["AT", "AG"]


@pytest.mark.basecalls
def test_decode_max_dark_base_quality_unclipped():
    """The quality of a dark call uses the unclipped intensities: a cycle well below
    zero is more clearly dark than one at zero."""
    from scipy.special import softmax as _softmax

    values = np.array([[[1.0, 0.01, 0.02], [-0.5, -0.5, -0.5]]])
    spots = xr.DataArray(
        values, dims=("read", "t", "c"), coords={"read": [0], "c": list("ATC")}
    )
    df = decode_max(
        spots,
        thresholded_bases=[
            dict(base="G", channels=[0, 1, 2], direction="<", threshold=0.2)
        ],
    )
    assert df["barcode"].iloc[0] == "AG"
    cutoff = 0.2 * 1.0
    p = _softmax([-0.5, cutoff]).max()
    assert df["Q"].iloc[0][1] == pytest.approx(-10 * np.log10(1 - p))


@pytest.mark.basecalls
def test_decode_mixture_use_whitelist():
    """Refitting on whitelist-matched reads keeps calls accurate and uses the matches."""
    E = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    labels = list("GTAC")
    spots, truth = _simulate_spots(E, labels, gains=[1, 0.6], seed=1)
    whitelist = pd.DataFrame({"barcode": np.unique(["".join(r) for r in truth])})
    model = fit_base_mixture(
        spots,
        encoding=E,
        base_labels=labels,
        n_restarts=2,
        whitelist=whitelist["barcode"],
    )
    assert len(model["n_whitelist_matched"]) > 0
    assert model["n_whitelist_matched"][-1] > 0.9 * len(truth) / 2  # most fit reads
    calls = _calls(decode_mixture(spots, barcodes=whitelist, model=model))
    assert np.mean(calls == truth) > 0.98

    # use_whitelist passes the barcodes to the fit
    df = decode_mixture(
        spots,
        barcodes=whitelist,
        encoding=E,
        base_labels=labels,
        n_restarts=2,
        use_whitelist=True,
    )
    assert np.mean(_calls(df) == truth) > 0.98


@pytest.mark.basecalls
def test_decode_mixture_crosstalk():
    """Uncorrected crosstalk is estimated and corrected; corrected spots are left as is."""
    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    spots, truth = _simulate_spots(E, list("ATCG"), n=800)
    spots = spots.assign_coords(c=list("ATC"))
    # A bleeds into T and C into A, as in the NIS-seq test data
    M = np.array([[1.0, 0.0, 0.35], [0.35, 1.0, 0.0], [0.0, 0.0, 1.0]])
    mixed = spots.copy(data=spots.data @ M.T)
    model = fit_base_mixture(mixed, dark_bases=["G"], n_restarts=2)
    assert model["xtalk"] is not None
    df = decode_mixture(mixed, model=model)
    assert np.mean(_calls(df) == truth) > 0.99
    chunked = mixed.copy(data=da.from_array(mixed.data, chunks=(100, -1, -1)))
    df_dask = decode_mixture(chunked, model=model).compute()
    assert (df["barcode"].values == df_dask["barcode"].values).all()

    corrected = apply_channel_crosstalk_matrix(mixed, model["xtalk"])
    assert fit_base_mixture(corrected, dark_bases=["G"], n_restarts=2)["xtalk"] is None
    off = fit_base_mixture(mixed, dark_bases=["G"], n_restarts=2, xtalk_tol=None)
    assert off["xtalk"] is None


@pytest.mark.basecalls
def test_em_joint_covariance_ignores_outliers():
    """Cycles the outlier component absorbs do not shrink the joint covariance."""
    from scallops.reads import _em_run

    rng = np.random.default_rng(0)
    E = np.eye(2)
    n, sd_on, sd_off = 4000, 0.2, 0.15
    base = rng.integers(0, 2, n)
    u = np.empty((n, 1, 2))
    for b in (0, 1):
        m = base == b
        u[m, 0, b] = np.exp(rng.normal(0, sd_on, m.sum()))  # on: lognormal near 1
        u[m, 0, 1 - b] = rng.normal(0, sd_off, m.sum())  # off: Gaussian near 0
    # a fifth of the cycles get an off channel far outside its state
    outlier = rng.random(n) < 0.2
    u[outlier, 0, 1 - base[outlier]] = 2.5
    expected = np.diag([sd_on**2, sd_off**2])
    model = dict(
        mu=np.zeros((2, 2)),
        sd=np.full((2, 2), 0.3),
        cov=np.stack([np.diag([0.09, 0.09])] * 2),
        pi=np.full((1, 2), 0.5),
        outlier=0.01,
        t_dof=None,  # Gaussian, so the covariance is the inliers' covariance
    )
    fit, _ = _em_run(
        u,
        E,
        model,
        n_iter=50,
        tol=1e-9,
        var_floor=1e-6,
        tied=False,
        anneal=False,
        full=True,
        fixed_w=np.eye(2)[base][:, np.newaxis, :],
    )
    for b in (0, 1):
        # base b's on channel is b; the expected covariance is ordered (on, off)
        cov = fit["cov"][b][np.ix_([b, 1 - b], [b, 1 - b])]
        np.testing.assert_allclose(np.diag(cov), np.diag(expected), rtol=0.1)

    # non-orthogonal encodings are not corrected
    E2 = np.array([[0, 0], [0, 1], [1, 1], [1, 0]])
    spots2, _ = _simulate_spots(E2, list("GTAC"), n=400, seed=1)
    model2 = fit_base_mixture(spots2, encoding=E2, base_labels=list("GTAC"))
    assert model2["xtalk"] is None


@pytest.mark.basecalls
def test_fit_base_mixture_duplicate_rows():
    spots, _ = _simulate_spots(np.eye(2), ["A", "C"], n=50)
    with pytest.raises(ValueError, match="distinct"):
        fit_base_mixture(
            spots, encoding=[[1, 0], [0, 0], [0, 0]], base_labels=list("ACG")
        )


def test_phasing_unmix():
    """Inverse of the row-normalized carryover matrix; no mixing across a gap."""
    unmix = _phasing_unmix([1, 2, 3, 5, 6], 0.1, 0.05)
    M = np.linalg.inv(unmix)
    np.testing.assert_allclose(M.sum(axis=1), 1)  # constant background kept
    np.testing.assert_allclose(unmix @ np.ones(5), 1)
    assert M[3, 2] == 0 and M[2, 3] == 0  # cycles 3 and 5 are not consecutive
    np.testing.assert_allclose(M[1], [0.1, 0.85, 0.05, 0, 0])
    np.testing.assert_allclose(_phasing_unmix(np.arange(4), 0, 0), np.eye(4))


_PHASING_ENCODINGS = {
    "4-color": (np.eye(4, dtype=int), list("GTAC")),
    "3-color, dark G": (
        np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]]),
        list("ATCG"),
    ),
    "2-color": (np.array([[0, 0], [0, 1], [1, 1], [1, 0]]), list("GTAC")),
}


@pytest.mark.basecalls
@pytest.mark.parametrize("name", list(_PHASING_ENCODINGS))
def test_fit_base_mixture_phasing_auto(name):
    """``phasing="auto"`` recovers known carryover and calls more bases correctly.

    The noise is low enough that carryover, not noise, causes most miscalls: with
    more noise the estimates stay accurate, but correcting changes accuracy little,
    since the noise of a bright neighbor is subtracted along with its carryover.
    """
    E, labels = _PHASING_ENCODINGS[name]
    p, q = 0.15, 0.08
    spots, truth = _simulate_spots(E, labels, phasing=(p, q), noise=0.08, seed=2)
    kw = dict(encoding=E, base_labels=labels, n_restarts=2)
    model = fit_base_mixture(spots, phasing="auto", **kw)
    est = model["phasing_estimate"]
    assert est["phasing"] == pytest.approx(p, abs=0.02)
    assert est["prephasing"] == pytest.approx(q, abs=0.02)
    assert model["phasing"] == pytest.approx((est["phasing"], est["prephasing"]))
    acc = np.mean(_calls(decode_mixture(spots, model=model)) == truth)
    acc_none = np.mean(_calls(decode_mixture(spots, **kw)) == truth)
    # 4-color 0.9940 vs 0.9933, 3-color 0.975 vs 0.969, 2-color 0.969 vs 0.956
    assert acc > acc_none


@pytest.mark.basecalls
def test_fit_base_mixture_phasing_gap():
    """Carryover is estimated and corrected only between consecutive cycles."""
    E, labels = _PHASING_ENCODINGS["4-color"]
    cycles = [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]
    spots, _ = _simulate_spots(
        E, labels, phasing=(0.12, 0.0), cycles=cycles, noise=0.1, seed=3
    )
    model = fit_base_mixture(
        spots, encoding=E, base_labels=labels, n_restarts=2, phasing="auto"
    )
    assert model["phasing_estimate"]["phasing"] == pytest.approx(0.12, abs=0.02)
    M = np.linalg.inv(model["unmix"])
    assert M[6, 5] == 0 and M[5, 6] == 0


@pytest.mark.basecalls
def test_fit_base_mixture_phasing_fixed():
    """A fixed correction is applied alike to every chunk; zero is no correction."""
    E, labels = _PHASING_ENCODINGS["3-color, dark G"]
    spots, _ = _simulate_spots(E, labels, n=600, phasing=(0.05, 0.05))
    kw = dict(encoding=E, base_labels=labels, n_restarts=2)
    model = fit_base_mixture(spots, phasing=(0.05, 0.05), **kw)
    df = decode_mixture(spots, model=model)
    chunked = spots.copy(data=da.from_array(spots.data, chunks=(100, -1, -1)))
    df_dask = decode_mixture(chunked, model=model).compute()
    assert (df["barcode"].values == df_dask["barcode"].values).all()

    none = fit_base_mixture(spots, **kw)
    assert none["phasing"] is None and none["unmix"] is None
    zero = fit_base_mixture(spots, phasing=(0, 0), **kw)
    df_none = decode_mixture(spots, model=none)
    df_zero = decode_mixture(spots, model=zero)
    assert (df_none["barcode"].values == df_zero["barcode"].values).all()
    np.testing.assert_array_equal(
        np.stack(df_none["Q"].values), np.stack(df_zero["Q"].values)
    )


@pytest.mark.basecalls
def test_decode_mixture_phasing_none_untouched(monkeypatch):
    """Without ``phasing``, no carryover code runs, so calls are as before it."""
    import scallops.reads as reads

    def fail(*args, **kwargs):
        raise AssertionError("carryover code ran with phasing=None")

    for name in ("_apply_unmix", "_phasing_unmix", "_fit_base_mixture_phasing"):
        monkeypatch.setattr(reads, name, fail)
    E, labels = _PHASING_ENCODINGS["3-color, dark G"]
    spots, _ = _simulate_spots(E, labels, n=400)
    model = fit_base_mixture(spots, encoding=E, base_labels=labels, n_restarts=2)
    assert model["phasing"] is None and model["unmix"] is None
    decode_mixture(spots, model=model)
    chunked = spots.copy(data=da.from_array(spots.data, chunks=(100, -1, -1)))
    decode_mixture(chunked, model=model).compute()


@pytest.mark.basecalls
def test_fit_base_mixture_phasing_rejected(monkeypatch, caplog):
    """A correction that loses many confident reads is undone."""
    import scallops.reads as reads

    E, labels = _PHASING_ENCODINGS["4-color"]
    spots, _ = _simulate_spots(E, labels, n=800, noise=0.1)
    # a wildly wrong estimate, as from fit reads that are mostly not reads
    monkeypatch.setattr(reads, "_em_carryover", lambda *a: (0.0, 0.45, 1, 1))
    monkeypatch.setattr(reads, "_PHASING_MAX", 0.45)
    with caplog.at_level("WARNING"):
        model = fit_base_mixture(
            spots, encoding=E, base_labels=labels, n_restarts=2, phasing="auto"
        )
    assert "confident fit reads" in caplog.text
    assert model["phasing"] is None
    assert model["phasing_estimate"]["prephasing"] == 0
    assert model["phasing_estimate"]["rounds"][-1]["rejected"]


def test_fit_base_mixture_phasing_invalid():
    spots, _ = _simulate_spots(np.eye(2), ["A", "C"], n=50)
    with pytest.raises(ValueError, match="phasing must be"):
        fit_base_mixture(spots, phasing="yes")
    with pytest.raises(ValueError, match="phasing must be a pair"):
        fit_base_mixture(spots, phasing=(0.1,))
    with pytest.raises(ValueError, match="finite"):
        fit_base_mixture(spots, phasing=(np.nan, 0.1))
    with pytest.raises(ValueError, match="below 0.5"):
        fit_base_mixture(spots, phasing=(0.3, 0.3))
    # a quantile chosen with barcodes is reported as such, also with "auto"
    with pytest.raises(ValueError, match="only supported by decode_mixture"):
        fit_base_mixture(spots, phasing="auto", fit_peak_quantile="auto")


@pytest.mark.basecalls
def test_fit_base_mixture_phasing_negative():
    """Negative carryover, as estimates can give, is taken as 0."""
    E, labels = _PHASING_ENCODINGS["4-color"]
    spots, _ = _simulate_spots(E, labels, n=300)
    model = fit_base_mixture(
        spots, encoding=E, base_labels=labels, n_restarts=2, phasing=(0.1, -0.02)
    )
    assert model["phasing"] == (0.1, 0.0)


@pytest.mark.basecalls
def test_decode_mixture_phasing_other_cycles():
    """A model that corrects carryover only calls spots with its own cycles."""
    E, labels = _PHASING_ENCODINGS["4-color"]
    spots, _ = _simulate_spots(E, labels, n=300)
    model = fit_base_mixture(
        spots, encoding=E, base_labels=labels, n_restarts=2, phasing=(0.1, 0.05)
    )
    np.testing.assert_array_equal(model["cycles"], spots.t.values)
    other = spots.assign_coords(t=[1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13])
    with pytest.raises(ValueError, match="cycles it was fit on"):
        decode_mixture(other, model=model)
    with pytest.raises(ValueError, match="cycles it was fit on"):
        decode_mixture(spots.isel(t=slice(0, 10)), model=model)
    # without carryover correction, spots are not checked
    plain = fit_base_mixture(spots, encoding=E, base_labels=labels, n_restarts=2)
    decode_mixture(other, model=plain)


@pytest.mark.basecalls
def test_decode_mixture_phasing_auto_quantile(monkeypatch):
    """With both "auto" options, only the final fit estimates carryover."""
    import scallops.reads as reads

    calls = []

    def fake(args):  # records the call, fits without correction to stay quick
        calls.append(args["fit_peak_quantile"])
        return reads.fit_base_mixture(**{**args, "phasing": None})

    monkeypatch.setattr(reads, "_fit_base_mixture_phasing", fake)
    E, labels = _PHASING_ENCODINGS["4-color"]
    spots, truth = _simulate_spots(E, labels, n=600)
    barcodes = pd.DataFrame({"barcode": ["".join(r) for r in truth[:300]]})
    decode_mixture(
        spots,
        barcodes=barcodes,
        encoding=E,
        base_labels=labels,
        n_restarts=2,
        fit_peak_quantile="auto",
        phasing="auto",
    )
    assert len(calls) == 1 and not isinstance(calls[0], str)


def _stub_phasing_search(monkeypatch, matches, estimate=(0.1, 0.02), n=1000):
    """Stub the fits and scoring of _search_phasing: the "auto" fit estimates
    ``estimate``, and the fit at ``k`` times it calls ``matches[k]`` of ``n`` score
    reads as whitelist barcodes.  :return: the multipliers fit, in order."""
    import scallops.reads as reads

    monkeypatch.setenv("SCALLOPS_EM_THREADS", "1")
    monkeypatch.setattr(
        reads, "_PHASING_SEARCH_MULTS", (0.75, 1.0, 1.25, 1.5, 1.75, 2.0)
    )
    fitted = []

    def fake_fit(sp, **kwargs):
        assert kwargs["fit_peak_quantile"] is None
        if kwargs["phasing"] == "auto":
            fitted.append(1.0)
            return {"phasing": estimate}
        k = round(kwargs["phasing"][0] / estimate[0], 6)
        fitted.append(k)
        return {"phasing": kwargs["phasing"]}

    def fake_score(context, model, n_threads=1):
        k = round(model["phasing"][0] / estimate[0], 6) if estimate[0] else 1.0
        return (np.arange(n) < matches[k]).astype(float)

    monkeypatch.setattr(reads, "fit_base_mixture", fake_fit)
    monkeypatch.setattr(reads, "_score_reads", fake_score)
    return fitted


@pytest.mark.parametrize(
    "matches, expected",
    [
        # best 1.5 (tied with 1.75: the smaller wins), +60 >> 2 SE (2 * 7.7)
        ({0.75: 90, 1.0: 100, 1.25: 150, 1.5: 160, 1.75: 160, 2.0: 120}, 1.5),
        # best 1.25 by +3 < 2 SE (2 * 1.7): stays at 1
        ({0.75: 90, 1.0: 100, 1.25: 103, 1.5: 101, 1.75: 99, 2.0: 90}, 1.0),
        # +5 > 2 SE (2 * 2.2)
        ({0.75: 90, 1.0: 100, 1.25: 105, 1.5: 101, 1.75: 99, 2.0: 90}, 1.25),
        # below 1 can win too
        ({0.75: 150, 1.0: 100, 1.25: 90, 1.5: 80, 1.75: 70, 2.0: 60}, 0.75),
    ],
)
def test_search_phasing_pick(monkeypatch, matches, expected):
    from scallops.reads import _search_phasing

    fitted = _stub_phasing_search(monkeypatch, matches)
    spots, _ = _simulate_spots(np.eye(4, dtype=int), list("GTAC"), n=200)
    phasing, info = _search_phasing(spots, {}, {"n_reads": 100}, {})
    assert info["multiplier"] == expected
    assert phasing == pytest.approx((0.1 * expected, 0.02 * expected))
    assert info["estimate"] == (0.1, 0.02)
    assert sorted(info["scores"]) == sorted(matches)
    assert fitted[0] == 1.0 and sorted(fitted[1:]) == [0.75, 1.25, 1.5, 1.75, 2.0]


def test_search_phasing_cap_and_none(monkeypatch):
    """Multipliers past _PHASING_MAX are skipped; no estimate, no correction."""
    from scallops.reads import _search_phasing

    matches = {0.75: 0, 1.0: 100, 1.25: 0, 1.5: 0}
    fitted = _stub_phasing_search(monkeypatch, matches, estimate=(0.2, 0.05))
    spots, _ = _simulate_spots(np.eye(4, dtype=int), list("GTAC"), n=200)
    phasing, info = _search_phasing(spots, {}, {"n_reads": 100}, {})
    assert sorted(fitted) == [0.75, 1.0, 1.25, 1.5]  # 1.75 * 0.25 > 0.4
    assert info["multiplier"] == 1.0 and phasing == pytest.approx((0.2, 0.05))

    _stub_phasing_search(monkeypatch, {1.0: 0}, estimate=(0.0, 0.0))
    phasing, info = _search_phasing(spots, {}, {"n_reads": 100}, {})
    assert phasing is None and info["multiplier"] is None


@pytest.mark.basecalls
def test_decode_mixture_phasing_search(monkeypatch):
    """phasing="search" fits the final model with a fixed multiple of the estimate
    (after the quantile search, or at a fixed quantile); it needs barcodes and is
    only supported by decode_mixture."""
    import scallops.reads as reads

    E, labels = _PHASING_ENCODINGS["4-color"]
    spots, truth = _simulate_spots(
        E, labels, n=1500, phasing=(0.15, 0.0), noise=0.08, seed=2
    )
    barcodes = pd.DataFrame({"barcode": ["".join(r) for r in truth[:500]]})
    kw = dict(encoding=E, base_labels=labels, n_restarts=2)
    with pytest.raises(ValueError, match="needs barcodes"):
        decode_mixture(spots, phasing="search", **kw)
    with pytest.raises(ValueError, match="only supported by decode_mixture"):
        fit_base_mixture(spots, phasing="search", **kw)

    searched, final = [], []
    orig_search, orig_fit = reads._search_phasing, reads.fit_base_mixture

    def spy_search(*args):
        out = orig_search(*args)
        searched.append(out)
        return out

    def spy_fit(*args, **kwargs):
        sp = args[0] if args else kwargs["spots"]
        quantile = kwargs.get("fit_peak_quantile")
        if sp.sizes["read"] == spots.sizes["read"] and quantile is not None:
            final.append(kwargs["phasing"])
        return orig_fit(*args, **kwargs)

    monkeypatch.setattr(reads, "_search_phasing", spy_search)
    monkeypatch.setattr(reads, "fit_base_mixture", spy_fit)
    for quantile in ("auto", 0.5):
        searched.clear(), final.clear()
        decode_mixture(
            spots, barcodes=barcodes, phasing="search", fit_peak_quantile=quantile, **kw
        )
        ((phasing, info),) = searched
        assert info["estimate"][0] == pytest.approx(0.15, abs=0.03)
        assert phasing == pytest.approx(
            tuple(info["multiplier"] * v for v in info["estimate"])
        )
        assert final == [phasing]  # the final fit corrects it, not "search"


def _spots_cycle1_offset(n=3000, offset=0.5):
    """4-color spots with extra A-channel signal in cycle 1 for bases other than A,
    as on PerturbView wells; and their true barcodes."""
    E, labels = np.eye(4, dtype=int), list("GTAC")
    spots, truth = _simulate_spots(E, labels, n=n, noise=0.1, seed=3)
    v = spots.values.copy()
    amp = spots["peak"].values
    not_a = truth[:, 0] != "A"
    v[not_a, 0, 2] += offset * amp[not_a]
    return spots.copy(data=v), truth, E, labels


@pytest.mark.basecalls
def test_fit_base_mixture_cycle_states():
    """Per-cycle states follow a cycle-specific offset that shared states miss."""
    spots, truth, E, labels = _spots_cycle1_offset()
    wl = ["".join(r) for r in truth]
    kw = dict(
        encoding=E,
        base_labels=labels,
        n_restarts=2,
        whitelist=wl,
        fit_peak_quantile=None,
    )
    shared = fit_base_mixture(spots, **kw)
    per_cycle = fit_base_mixture(spots, cycle_states=True, **kw)
    assert "cycle_states" not in shared
    states = per_cycle["cycle_states"]
    assert len(states) == spots.sizes["t"]
    assert {"mu", "sd", "cov", "outlier"} <= set(states[0])
    c0 = _calls(decode_mixture(spots, model=shared))
    c1 = _calls(decode_mixture(spots, model=per_cycle))
    # cycle 1: 0.9947 shared, 0.9980 per cycle; other cycles about equal
    assert (c1[:, 0] == truth[:, 0]).mean() > (c0[:, 0] == truth[:, 0]).mean() + 0.002
    assert (c1[:, 1:] == truth[:, 1:]).mean() >= (
        c0[:, 1:] == truth[:, 1:]
    ).mean() - 0.001


@pytest.mark.basecalls
def test_fit_base_mixture_cycle_states_sparse_base():
    """A base that no whitelist-matched read calls at a cycle keeps its shared
    state there instead of a degenerate one."""
    spots, truth, E, labels = _spots_cycle1_offset()
    # no whitelist barcode has the first base at cycle 1
    wl = ["".join(r) for r in truth if r[0] != labels[0]]
    model = fit_base_mixture(
        spots,
        encoding=E,
        base_labels=labels,
        n_restarts=2,
        whitelist=wl,
        fit_peak_quantile=None,
        cycle_states=True,
    )
    states = model["cycle_states"]
    for k in ("mu", "sd", "cov"):
        np.testing.assert_array_equal(states[0][k][0], model[k][0])
        assert not np.array_equal(states[0][k][1:], model[k][1:])
    assert not np.array_equal(states[1]["mu"][0], model["mu"][0])


@pytest.mark.parametrize("barcodes", [["acgt", "ACGA"], ["AcGt", "acga"]])
def test_library_index_case_insensitive(barcodes):
    """Library barcodes match the base labels ignoring case and are kept as given."""
    import scallops.reads as reads

    lib = reads._library_index(barcodes, list("ACGT"), 4, 1)
    assert sorted(lib["seqs"]) == sorted(barcodes)
    order = list(lib["seqs"]).index(barcodes[0])
    np.testing.assert_array_equal(lib["idx"][order], [0, 1, 2, 3])


def test_library_index_dropped_warning(caplog):
    """Barcodes of another length or with bases outside the labels are dropped
    with a warning; with none left, the index is empty but well shaped."""
    import scallops.reads as reads

    with caplog.at_level("WARNING", logger="scallops"):
        lib = reads._library_index(["ACGTA", "ACGN", "ACGT"], list("ACGT"), 4, 1)
    assert list(lib["seqs"]) == ["ACGT"]
    assert "Dropped 2 of 3 library barcodes" in caplog.text
    assert "1 not 4 bases long, 1 with bases other than ACGT" in caplog.text
    caplog.clear()
    with caplog.at_level("WARNING", logger="scallops"):
        lib = reads._library_index(["ACGTA"], list("ACGT"), 4, 1)
    assert lib["idx"].shape == (0, 4)
    assert "Dropped 1 of 1" in caplog.text
    with caplog.at_level("WARNING", logger="scallops"):
        caplog.clear()
        reads._library_index(["ACGT"], list("ACGT"), 4, 1)
    assert caplog.text == ""


@pytest.mark.basecalls
def test_fit_base_mixture_cycle_states_errors(monkeypatch, caplog):
    """cycle_states needs a whitelist and per-base states; with too few matched
    reads the shared states are kept."""
    import scallops.reads as reads

    spots, truth, E, labels = _spots_cycle1_offset(n=600)
    kw = dict(encoding=E, base_labels=labels, n_restarts=2, fit_peak_quantile=None)
    with pytest.raises(ValueError, match="needs a whitelist"):
        fit_base_mixture(spots, cycle_states=True, **kw)
    wl = ["".join(r) for r in truth]
    with pytest.raises(ValueError, match="needs a whitelist"):
        fit_base_mixture(spots, cycle_states=True, whitelist=wl, tied=True, **kw)
    monkeypatch.setattr(reads, "_CYCLE_STATES_MIN_READS", 10_000)
    with caplog.at_level("WARNING", logger="scallops"):
        model = fit_base_mixture(spots, cycle_states=True, whitelist=wl, **kw)
    assert "cycle_states" not in model
    assert "keeping the base states shared" in caplog.text


def test_search_quick_fits_without_cycle_states(monkeypatch):
    """The quick fits of the quantile and carryover searches use no whitelist, so
    they are not given cycle_states."""
    import scallops.reads as reads
    from scallops.reads import _AUTO_FIT_QUANTILES, _select_fit_peak_quantile

    spots, whitelist, fits = _stub_auto_search(
        monkeypatch, [100] * len(_AUTO_FIT_QUANTILES)
    )
    stub = reads.fit_base_mixture
    seen = []

    def spy(sp, **kwargs):
        seen.append("cycle_states" in kwargs)
        return stub(sp, **kwargs)

    monkeypatch.setattr(reads, "fit_base_mixture", spy)
    _select_fit_peak_quantile(
        spots,
        whitelist,
        {},
        {"seed": 0, "n_reads": 500, "cycle_states": True, "whitelist": whitelist},
    )
    assert seen and not any(seen)

    fitted = _stub_phasing_search(monkeypatch, {k: 100 for k in (0.75, 1.0, 1.25)})
    stub2 = reads.fit_base_mixture
    seen.clear()

    def spy2(sp, **kwargs):
        seen.append("cycle_states" in kwargs)
        return stub2(sp, **kwargs)

    monkeypatch.setattr(reads, "fit_base_mixture", spy2)
    monkeypatch.setattr(reads, "_PHASING_SEARCH_MULTS", (0.75, 1.0, 1.25))
    sim, _ = _simulate_spots(np.eye(4, dtype=int), list("GTAC"), n=200)
    reads._search_phasing(sim, {}, {"n_reads": 100, "cycle_states": True}, {})
    assert fitted and seen and not any(seen)


def _assign_barcodes_to_labels_reference(
    df_reads: pd.DataFrame, sort_by=("Q_mean", "peak")
) -> pd.DataFrame:
    """Original per-label groupby/apply implementation of assign_barcodes_to_labels."""
    sort_by = list(sort_by)
    agg_columns = [c for c in ["Q_mean", "Q_min", "peak"] if c in df_reads.columns]
    top2_columns = [c for c in ["Q"] if c in df_reads.columns]

    def _agg(df):
        df_perfect_match = (
            df[df["mismatches"].isna()] if "mismatches" in df.columns else df
        )
        mismatch = False
        if len(df_perfect_match) > 0:
            df = df_perfect_match
        else:
            df = df[~df["mismatches"].isna()]
            mismatch = True
        barcode_groupby = df.groupby("barcode", sort=False, dropna=False)
        barcode_sizes = barcode_groupby.size()
        top2 = barcode_groupby.agg("sum").nlargest(n=2, columns=sort_by)
        barcode_0 = top2.iloc[0].name
        barcode_1 = top2.iloc[1].name if len(top2) > 1 else ""
        d = {
            "label": [df.iloc[0]["label"]],
            "barcode_0": [barcode_0],
            "barcode_1": [barcode_1],
            "mismatch": [mismatch],
            "barcode_count": [len(df)],
            "barcode_count_0": [barcode_sizes.loc[barcode_0]],
        }
        for c in agg_columns + top2_columns:
            d[f"barcode_{c}_0"] = [top2.iloc[0][c]]
        d["barcode_count_1"] = [barcode_sizes.loc[barcode_1] if len(top2) > 1 else 0]
        default_values = {"Q_min": 0.0, "Q_mean": 0.0, "peak": np.nan}
        for c in agg_columns + top2_columns:
            d[f"barcode_{c}_1"] = [
                top2.iloc[1][c] if len(top2) > 1 else default_values.get(c)
            ]
        return pd.DataFrame.from_dict(d)

    return df_reads.groupby("label", group_keys=False, sort=False, dropna=False)[
        list(df_reads.columns)
    ].apply(_agg)


def _synthetic_reads(n_reads=20_000, n_labels=2_000, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "label": rng.integers(1, n_labels, n_reads),
            "barcode": rng.choice(["AAAA", "CCCC", "GGGG", "TTTT", "ACGT"], n_reads),
            # coarse values to create many exact ties between barcodes
            "Q_mean": rng.choice([10.0, 20.0, 30.0], n_reads),
            "Q_min": rng.random(n_reads),
            "peak": rng.choice([1.0, 2.0], n_reads),
        }
    )
    df["Q"] = list(rng.random((n_reads, 4)))
    df["mismatches"] = np.where(rng.random(n_reads) < 0.5, np.nan, 1.0)
    df.loc[df["label"] % 7 == 0, "mismatches"] = 1.0  # labels with only mismatches
    return df


def _assert_labels_equal(expected: pd.DataFrame, actual: pd.DataFrame):
    expected = expected.reset_index(drop=True)
    actual = actual.reset_index(drop=True)
    assert list(expected.columns) == list(actual.columns)
    for c in ["barcode_Q_0", "barcode_Q_1"]:
        for x, y in zip(expected[c], actual[c]):
            assert (x is None) == (y is None)
            if x is not None:
                np.testing.assert_allclose(x, y, rtol=1e-14, atol=0)
    q_columns = ["barcode_Q_0", "barcode_Q_1"]
    # sums can differ in the last bit depending on how pandas groups the summation
    pd.testing.assert_frame_equal(
        expected.drop(columns=q_columns),
        actual.drop(columns=q_columns),
        check_exact=False,
        rtol=1e-14,
        atol=0,
        check_dtype=False,
    )


@pytest.mark.basecalls
@pytest.mark.parametrize("mismatches", [True, False])
def test_assign_barcodes_to_labels_matches_reference(mismatches):
    df = _synthetic_reads()
    if not mismatches:
        df = df.drop(columns="mismatches")
    _assert_labels_equal(
        _assign_barcodes_to_labels_reference(df), assign_barcodes_to_labels(df)
    )


@pytest.mark.basecalls
@pytest.mark.parametrize("by_t", [False, True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_channel_crosstalk_matrix_median_dask_exact(by_t, dtype):
    import xarray as xr

    from scallops.reads import _crosstalk_median_ratio

    rng = np.random.default_rng(0)
    x = rng.gamma(2.0, 100.0, (5_001, 3, 4)).astype(dtype)
    x[::3, :, 2] *= 3  # uneven number of rows per max channel
    if by_t:
        expected = np.stack(
            [
                np.linalg.inv(_crosstalk_median_ratio(x[:, t]).astype(np.float64))
                for t in range(x.shape[1])
            ]
        )
    else:
        expected = np.linalg.inv(
            _crosstalk_median_ratio(x.reshape(-1, 4)).astype(np.float64)
        )
    for read_chunks in [-1, 997, 2000]:
        a = xr.DataArray(
            da.from_array(x, chunks=(read_chunks, -1, -1)), dims=("read", "t", "c")
        )
        w = channel_crosstalk_matrix(a, by_t=by_t)
        assert isinstance(w, da.Array)
        # exact global median regardless of chunking
        np.testing.assert_array_equal(w.compute(), expected)


@pytest.mark.basecalls
@pytest.mark.parametrize("use_dask", [False, True])
def test_filter_low_complexity_reads(use_dask):
    import xarray as xr

    from scallops.reads import (
        filter_low_complexity_reads,
        longest_homopolymer_run,
        n_unique_bases,
    )

    # brightest channel per cycle for each read
    calls = np.array(
        [
            [0, 0, 0],  # 1 unique base
            [1, 1, 2],  # 2
            [3, 2, 1],  # 3
            [2, 2, 2],  # 1
            [0, 3, 0],  # 2
        ]
    )
    x = np.ones(calls.shape + (4,), dtype=np.float32)
    np.put_along_axis(x, calls[..., np.newaxis], 10.0, axis=2)
    data = da.from_array(x, chunks=(2, 1, -1)) if use_dask else x
    a = xr.DataArray(
        data,
        dims=("read", "t", "c"),
        coords={"read": np.arange(len(x)), "peak": ("read", np.arange(len(x)) * 1.0)},
    )
    np.testing.assert_array_equal(n_unique_bases(a), [1, 2, 3, 1, 2])
    np.testing.assert_array_equal(
        filter_low_complexity_reads(a, 2)["read"].values, [1, 2, 4]
    )
    np.testing.assert_array_equal(
        filter_low_complexity_reads(a, 3)["peak"].values, [2.0]
    )
    assert filter_low_complexity_reads(a, 1) is a
    np.testing.assert_array_equal(longest_homopolymer_run(a), [3, 2, 1, 3, 1])
    np.testing.assert_array_equal(
        filter_low_complexity_reads(a, 1, max_homopolymer_run=2)["read"].values,
        [1, 2, 4],
    )
    np.testing.assert_array_equal(
        filter_low_complexity_reads(a, 2, max_homopolymer_run=1)["read"].values,
        [2, 4],
    )
    with pytest.raises(ValueError):
        filter_low_complexity_reads(a, 2, max_homopolymer_run=0)


def _label_columns_meta() -> dict[str, str]:
    # barcode columns keep the input string dtype (object, or str with pandas >= 3)
    barcode_dtype = str(pd.Series(["A"]).dtype)
    return {
        "label": "int32",
        "barcode_0": barcode_dtype,
        "barcode_1": barcode_dtype,
        "mismatch": "bool",
        "barcode_count": "int64",
        "barcode_count_0": "int64",
        "barcode_Q_mean_0": "float64",
        "barcode_Q_min_0": "float64",
        "barcode_peak_0": "float64",
        "barcode_Q_0": "object",
        "barcode_count_1": "int64",
        "barcode_Q_mean_1": "float64",
        "barcode_Q_min_1": "float64",
        "barcode_peak_1": "float64",
        "barcode_Q_1": "object",
    }


def _to_float32(df: pd.DataFrame) -> pd.DataFrame:
    """Use float32 Q columns, as produced by decode_max from float32 intensities."""
    df = df.copy()
    df["label"] = df["label"].astype(np.int32)
    df["Q_mean"] = df["Q_mean"].astype(np.float32)
    df["Q_min"] = df["Q_min"].astype(np.float32)
    df["Q"] = [np.asarray(q, dtype=np.float32) for q in df["Q"]]
    return df


@pytest.mark.basecalls
def test_assign_barcodes_to_labels_float32():
    df32 = _to_float32(_synthetic_reads())
    # same values in float64 (float32 -> float64 is exact)
    df64 = df32.astype({"Q_mean": np.float64, "Q_min": np.float64})
    df64["Q"] = [q.astype(np.float64) for q in df64["Q"]]

    result32 = assign_barcodes_to_labels(df32)
    # sums are computed in float64, so the result doesn't depend on the input dtype,
    # which can change from float32 to float64 when dask shuffles reads
    _assert_labels_equal(assign_barcodes_to_labels(df64), result32)
    _assert_labels_equal(_assign_barcodes_to_labels_reference(df64), result32)
    assert result32.dtypes.astype(str).to_dict() == _label_columns_meta()
    assert all(q.dtype == np.float64 for q in result32["barcode_Q_0"])


@pytest.mark.basecalls
def test_assign_barcodes_to_labels_empty():
    df = _to_float32(_synthetic_reads()).iloc[:0]
    result = assign_barcodes_to_labels(df)
    assert len(result) == 0
    assert result.dtypes.astype(str).to_dict() == _label_columns_meta()


@pytest.mark.basecalls
def test_assign_barcodes_to_labels_single_barcode_per_label():
    # labels 3 and 1 each have one barcode; label order is first appearance
    df = pd.DataFrame(
        {
            "label": np.array([3, 1, 3], dtype=np.int32),
            "barcode": ["ACGT", "TTTT", "ACGT"],
            "Q_mean": np.array([30.0, 20.0, 40.0], dtype=np.float32),
            "Q_min": np.array([10.0, 5.0, 15.0], dtype=np.float32),
            "peak": [100.0, 50.0, 200.0],
            "Q": [
                np.float32([30, 30]),
                np.float32([20, 20]),
                np.float32([40, 40]),
            ],
        }
    )
    result = assign_barcodes_to_labels(df)
    assert result.dtypes.astype(str).to_dict() == _label_columns_meta()
    assert result["label"].tolist() == [3, 1]
    assert result["barcode_0"].tolist() == ["ACGT", "TTTT"]
    assert result["barcode_count"].tolist() == [2, 1]
    assert result["barcode_count_0"].tolist() == [2, 1]
    assert result["barcode_Q_mean_0"].tolist() == [70.0, 20.0]
    assert result["barcode_peak_0"].tolist() == [300.0, 50.0]
    np.testing.assert_array_equal(result["barcode_Q_0"].iloc[0], [70.0, 70.0])
    # no second barcode
    assert result["barcode_1"].tolist() == ["", ""]
    assert result["barcode_count_1"].tolist() == [0, 0]
    assert result["barcode_Q_mean_1"].tolist() == [0.0, 0.0]
    assert result["barcode_Q_min_1"].tolist() == [0.0, 0.0]
    assert result["barcode_peak_1"].isna().all()
    assert result["barcode_Q_1"].tolist() == [None, None]
    assert not result["mismatch"].any()


@pytest.mark.basecalls
def test_assign_barcodes_to_labels_distributed(client):
    # the distributed (p2p) shuffle converts partitions to Arrow and back, which can
    # change dtypes and leave some partitions empty
    df = _to_float32(_synthetic_reads(n_reads=5_000, n_labels=20))
    expected = assign_barcodes_to_labels(df).sort_values("label")
    with dask.config.set(
        {"dataframe.convert-string": False, "dataframe.shuffle.method": "p2p"}
    ):
        result = assign_barcodes_to_labels(dd.from_pandas(df, npartitions=8))
        partitions = client.compute(result.to_delayed(), sync=True)
    assert any(len(p) == 0 for p in partitions)  # only 20 labels in 8 partitions
    for p in partitions:
        assert p.dtypes.astype(str).to_dict() == _label_columns_meta()
    actual = pd.concat(partitions).sort_values("label")
    _assert_labels_equal(expected, actual)


@pytest.mark.basecalls
def test_encoding_entry():
    from scallops.cli.pooled_if_sbs_main import _encoding_entry

    assert _encoding_entry("A=11") == ("A", (1, 1))
    assert _encoding_entry("G=000") == ("G", (0, 0, 0))
    for value in ["A", "A=", "=11", "A=12", "AB=10"]:
        with pytest.raises(argparse.ArgumentTypeError):
            _encoding_entry(value)


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "encoding,decoder,match",
    [
        ([("AB", (1, 1)), ("C", (1, 0))], "mixture", "single characters"),
        ([("A", (1, 1)), ("A", (1, 0))], "mixture", "Duplicate"),
        ([("A", (1, 1)), ("C", (1,))], "mixture", "bits"),
        ([("A", (1, 0)), ("C", (1, 0))], "mixture", "different channels"),
        ([("A", (1, 0)), ("G", (0, 0)), ("T", (0, 0))], "mixture", "no channel"),
        ([("A", (1, 1)), ("C", (1, 0))], "max", "at most one channel"),
        ([("A", (1, 0)), ("G", (0, 0))], "max", "every channel"),
    ],
)
def test_validate_encoding(encoding, decoder, match):
    from scallops.cli.pooled_if_sbs import _validate_encoding

    with pytest.raises(ValueError, match=match):
        _validate_encoding(encoding, n_channels=2, decoder=decoder)


@pytest.mark.basecalls
def test_validate_encoding_polar_multichannel():
    """Polar supports bases firing several channels only with 2 channels."""
    from scallops.cli.pooled_if_sbs import _validate_encoding

    encoding = [("A", (1, 1, 0)), ("C", (0, 1, 1)), ("T", (0, 0, 1)), ("G", (0, 0, 0))]
    with pytest.raises(ValueError, match="only with 2 channels"):
        _validate_encoding(encoding, n_channels=3, decoder="polar")
    _validate_encoding(encoding, n_channels=3, decoder="mixture")
    orthogonal = [
        ("A", (1, 0, 0)),
        ("C", (0, 1, 0)),
        ("T", (0, 0, 1)),
        ("G", (0, 0, 0)),
    ]
    _validate_encoding(orthogonal, n_channels=3, decoder="polar")
    _validate_encoding([("A", (1, 1)), ("C", (1, 0))], n_channels=2, decoder="polar")


@pytest.mark.basecalls
@pytest.mark.parametrize("decoder", ["mixture", "polar", "se"])
def test_decode_reads_2_color(decoder):
    """The reads command decodes 2-color data given an encoding."""
    from scallops.cli.pooled_if_sbs import _decode_reads

    encoding = [("G", (0, 0)), ("T", (0, 1)), ("A", (1, 1)), ("C", (1, 0))]
    spots, truth = _simulate_spots([bits for _, bits in encoding], list("GTAC"), seed=1)
    spots = spots.assign_coords(c=["red", "green"])
    barcodes = pd.DataFrame({"barcode": ["".join(row) for row in truth[:100]]})
    reads = _decode_reads(spots, barcodes, decoder=decoder, encoding=encoding)
    assert np.mean(_calls(reads) == truth) > 0.95
    assert reads["barcode_match"].iloc[:100].mean() > 0.5


@pytest.mark.basecalls
@pytest.mark.parametrize("decoder", ["max", "mixture", "polar", "se"])
def test_decode_reads_dark_base(decoder):
    """3-color data with a base that fires no channel, channels not in base order."""
    from scallops.cli.pooled_if_sbs import _decode_reads

    encoding = [("T", (0, 1, 0)), ("A", (1, 0, 0)), ("C", (0, 0, 1)), ("G", (0, 0, 0))]
    spots, truth = _simulate_spots([bits for _, bits in encoding], list("TACG"))
    spots = spots.assign_coords(c=["ch1", "ch2", "ch3"])
    # every read's barcode: with only 100, the mixture fit's default
    # fit_peak_quantile="auto" scores candidates on too few matches to choose well
    barcodes = pd.DataFrame({"barcode": ["".join(row) for row in truth]})
    # the max decoder's threshold is relative to the raw maximum, which includes the
    # simulated background (0.1-0.3 of the signal)
    reads = _decode_reads(
        spots, barcodes, decoder=decoder, encoding=encoding, dark_base_threshold=0.5
    )
    calls = _calls(reads)
    assert np.mean(calls[truth != "G"] == truth[truth != "G"]) > 0.99
    assert np.mean(calls == truth) > 0.95  # se calls G less well (0.87) than others


@pytest.mark.basecalls
@pytest.mark.parametrize("use_dask", [False, True])
def test_decode_mixture_no_reads(use_dask):
    """An image with no spots gives an empty reads data frame, as decode_max does."""
    x = np.zeros((0, 4, 4))
    spots = xr.DataArray(
        da.from_array(x) if use_dask else x,
        dims=("read", "t", "c"),
        coords={"read": np.arange(0), "peak": ("read", np.zeros(0)), "c": list("GTAC")},
    )
    barcodes = pd.DataFrame({"barcode": ["GTAC"]})
    reads = decode_mixture(spots, barcodes=barcodes)
    expected = decode_max(spots, barcodes=barcodes)
    if use_dask:
        reads, expected = reads.compute(), expected.compute()
    assert len(reads) == 0
    assert list(reads.columns) == list(expected.columns)


@pytest.mark.basecalls
def test_auto_read_chunk_size():
    from scallops.cli.pooled_if_sbs_main import _read_chunk_size
    from scallops.reads import _auto_read_chunk_size

    # ~3 chunks per thread
    assert _auto_read_chunk_size(9_000_000, 30) == 100_000
    # clamped to the minimum: small wells stay in one chunk
    assert _auto_read_chunk_size(5_000, 8) == 50_000
    # clamped to the maximum
    assert _auto_read_chunk_size(100_000_000, 4) == 500_000
    assert _auto_read_chunk_size(1_000_000, 0) == 333_334  # at least one thread
    assert _read_chunk_size("auto") == "auto"
    assert _read_chunk_size("-1") == -1
    with pytest.raises(argparse.ArgumentTypeError):
        _read_chunk_size("big")


@pytest.mark.basecalls
def test_channel_crosstalk_matrix_by_t_single_cycle():
    import xarray as xr

    x = np.random.default_rng(0).gamma(2.0, 100.0, (1_000, 1, 4))
    a = xr.DataArray(da.from_array(x, chunks=(300, -1, -1)), dims=("read", "t", "c"))
    w_by_t = channel_crosstalk_matrix(a, by_t=True).compute()
    assert w_by_t.shape == (4, 4)
    np.testing.assert_array_equal(w_by_t, channel_crosstalk_matrix(a).compute())


@pytest.mark.basecalls
def test_barcode_n_unique_bases():
    from scallops.reads import barcode_n_unique_bases, n_unique_bases

    barcodes = ["AAA", "ACA", "GTC", "TTG"]
    np.testing.assert_array_equal(barcode_n_unique_bases(barcodes), [1, 2, 3, 2])
    np.testing.assert_array_equal(
        barcode_n_unique_bases(pd.Series(["AC", "GG", "TA"])), [2, 1, 2]
    )
    assert len(barcode_n_unique_bases([])) == 0
    # same counts as n_unique_bases on intensities whose maximum gives the barcodes
    import xarray as xr

    bases = "GTAC"
    x = np.zeros((len(barcodes), 3, 4))
    for i, barcode in enumerate(barcodes):
        for t, base in enumerate(barcode):
            x[i, t, bases.index(base)] = 1
    np.testing.assert_array_equal(
        n_unique_bases(xr.DataArray(x, dims=("read", "t", "c"))),
        barcode_n_unique_bases(barcodes),
    )


@pytest.mark.basecalls
def test_make_decoy_barcodes():
    rng = np.random.default_rng(0)
    library = np.unique(["".join(rng.choice(list("ACGT"), 10)) for _ in range(500)])
    decoys = make_decoy_barcodes(library, seed=1)
    assert len(decoys) == len(library)
    assert len(set(decoys)) == len(decoys)
    assert not set(decoys) & set(library)
    lib_codes = np.array([list(b) for b in library])
    dec_codes = np.array([list(b) for b in decoys])
    min_dist = (dec_codes[:, None, :] != lib_codes[None, :, :]).sum(axis=2).min()
    assert min_dist >= 2
    # per-position base frequencies follow the library
    for j in range(10):
        lib_freq = pd.Series(lib_codes[:, j]).value_counts(normalize=True)
        dec_freq = pd.Series(dec_codes[:, j]).value_counts(normalize=True)
        assert (
            lib_freq - dec_freq.reindex(lib_freq.index, fill_value=0)
        ).abs().max() < 0.05
    np.testing.assert_array_equal(decoys, make_decoy_barcodes(library, seed=1))
    assert len(make_decoy_barcodes(library, n=50)) == 50
    with pytest.raises(ValueError, match="same length"):
        make_decoy_barcodes(["ACG", "ACGT"])
    with pytest.raises(ValueError, match="at least 1"):
        make_decoy_barcodes(library, n=0)
    with pytest.raises(ValueError, match="at least 2 unique"):
        make_decoy_barcodes(["ACGTACGT", "ACGTACGT"], min_mismatches=3)
    assert all(type(d) is str for d in decoys)
    assert all(
        type(d) is str for d in make_decoy_barcodes(library, match_density=False)
    )
    with pytest.raises(ValueError, match="one-dimensional"):
        make_decoy_barcodes(pd.DataFrame({"barcode": library, "gene": "g"}))
    # a single column is fine
    np.testing.assert_array_equal(
        decoys, make_decoy_barcodes(pd.Series(library), seed=1)
    )


def _mean_capture(targets, decoys):
    from scallops.reads import _encode_alphabet, _OneMismatchIndex

    alphabet = sorted(set("".join(targets)))
    codes = _encode_alphabet(np.concatenate([targets, decoys]), alphabet)
    cap = _OneMismatchIndex(codes, alphabet).capture()
    return cap[: len(targets)].mean(), cap[len(targets) :].mean()


@pytest.mark.basecalls
def test_make_decoy_barcodes_density():
    """Decoys are as crowded as a library with many close pairs."""
    rng = np.random.default_rng(0)
    seeds = ["".join(rng.choice(list("ACGT"), 10)) for _ in range(400)]
    mutants = []
    for b in seeds:  # a partner 1 or 2 mismatches away, as in crowded libraries
        b = list(b)
        for j in rng.choice(10, int(rng.integers(1, 3)), replace=False):
            b[j] = rng.choice([c for c in "ACGT" if c != b[j]])
        mutants.append("".join(b))
    library = np.unique(seeds + mutants)
    t_rand, d_rand = _mean_capture(
        library, make_decoy_barcodes(library, seed=1, match_density=False)
    )
    decoys = make_decoy_barcodes(library, seed=1)
    assert len(decoys) == len(library)
    assert not set(decoys) & set(library)
    t_match, d_match = _mean_capture(library, decoys)
    assert d_rand - t_rand > 1  # random decoys are sparser than the library
    assert abs(d_match - t_match) < 0.25


@pytest.mark.basecalls
@pytest.mark.parametrize("length", [5, 24])  # integer and byte-string keys
def test_one_mismatch_index_capture(length):
    """capture matches a brute-force count, for all barcodes and for a subset,
    with close pairs and duplicates."""
    from scallops.reads import _encode_alphabet, _OneMismatchIndex

    rng = np.random.default_rng(0)
    base = ["".join(r) for r in rng.choice(list("ACGT"), (50, length))]
    close = []
    for b in base[:30]:  # partners 1 or 2 mismatches away
        b = list(b)
        for j in rng.choice(length, int(rng.integers(1, 3)), replace=False):
            b[j] = rng.choice([c for c in "ACGT" if c != b[j]])
        close.append("".join(b))
    codes = _encode_alphabet(base + close + base[:3], "ACGT")
    index = _OneMismatchIndex(codes, "ACGT")
    assert index.int_keys == (length == 5)

    def brute(sel):
        members = codes[sel]
        cap = np.zeros(len(codes), dtype=int)
        for i in np.flatnonzero(sel):
            for j in range(length):
                for d in (1, 2, 3):
                    v = codes[i].copy()
                    v[j] = (v[j] - 1 + d) % 4 + 1
                    cap[i] += ((members != v).sum(axis=1) <= 1).sum() == 1
        return cap

    for sel in (np.ones(len(codes), bool), rng.random(len(codes)) < 0.6):
        np.testing.assert_array_equal(index.capture(sel)[sel], brute(sel)[sel])


@pytest.mark.basecalls
@pytest.mark.parametrize("length", [5, 24])  # integer and byte-string keys
def test_one_mismatch_index_extend(length):
    """An extended index matches one built from scratch, and count_within matches
    a brute-force count."""
    from scallops.reads import _encode_alphabet, _OneMismatchIndex

    rng = np.random.default_rng(0)
    bc = np.unique(["".join(r) for r in rng.choice(list("ACGT"), (120, length))])
    a = _encode_alphabet(bc[:80], "ACGT")
    b = _encode_alphabet(bc[80:], "ACGT")
    extended = _OneMismatchIndex(a, "ACGT").extend(b)
    full = _OneMismatchIndex(np.vstack([a, b]), "ACGT")
    np.testing.assert_array_equal(extended.capture(), full.capture())
    queries = np.vstack(
        [
            _encode_alphabet(
                ["".join(r) for r in rng.choice(list("ACGT"), (200, length))], "ACGT"
            ),
            b[:10],
        ]
    )
    queries[:20, 0] = full.codes[:20, 0]  # some queries one mismatch away
    expected = ((queries[:, None] != full.codes[None]).sum(axis=2) <= 1).sum(axis=1)
    np.testing.assert_array_equal(extended.count_within(queries), expected)


@pytest.mark.basecalls
def test_decoy_partners():
    """Each partner is one or two mismatches from its barcode, never changes a
    position that is constant in the whitelist, and only uses whitelist bases at
    each position."""
    from scallops.reads import _base_frequencies, _decoy_partners, _encode_alphabet

    rng = np.random.default_rng(0)
    library = np.array(
        [
            "".join(r)
            for r in rng.choice(list("ACGT"), (300, 10), p=[0.7, 0.1, 0.1, 0.1])
        ]
    )
    library = np.char.add(library, "AC")  # two constant positions
    targets = _encode_alphabet(library, "ACGT")
    codes = targets[rng.permutation(len(targets))]
    for _ in range(20):
        mut = _decoy_partners(codes, _base_frequencies(targets, 4), rng)
        dist = (mut != codes).sum(axis=1)
        assert set(dist) <= {1, 2} and 2 in dist
        np.testing.assert_array_equal(mut[:, -2:], codes[:, -2:])
        for j in range(10):
            assert set(mut[:, j]) <= set(targets[:, j])


@pytest.mark.basecalls
def test_draw_never_zero_weight():
    """_draw picks only positive-weight columns, even when the uniform draw
    rounds up to the row total."""
    from scallops.reads import _draw

    weights = np.array([[0.0, 1.0, 0.0, 2.0, 0.0], [3.0, 0.0, 0.0, 0.0, 0.0]])

    class Top:  # uniform draws at the top of [0, 1)
        def random(self, n):
            return np.ones(n)

    np.testing.assert_array_equal(_draw(weights, Top()), [3, 0])
    rng = np.random.default_rng(0)
    picks = np.stack([_draw(weights, rng) for _ in range(300)])
    assert set(picks[:, 0]) == {1, 3} and set(picks[:, 1]) == {0}


def _simulate_noisy_library(
    n_real=500, n_noise=2000, n_empty=800, n_lib=1500, T=8, seed=0
):
    """3-color dark-G spots: real reads from a barcode library, noise spots with
    unstructured, dimmer signal whose peaks overlap the real reads', and empty spots
    (background only, lowest peaks), the most common false positive in the NIS-seq
    test data.
    """
    rng = np.random.default_rng(seed)
    labels = np.array(list("ATCG"))
    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=float)
    library = np.unique(["".join(rng.choice(labels, T)) for _ in range(n_lib)])
    lib_idx = np.array([["ATCG".index(ch) for ch in bc] for bc in library])
    truth = lib_idx[rng.integers(0, len(library), n_real)]
    amp = rng.lognormal(0, 0.4, (n_real, 1, 1))
    signal = E[truth] * amp * 0.97 ** np.arange(T)[np.newaxis, :, np.newaxis]
    real = (
        0.2 * rng.uniform(0.5, 1.5, (n_real, 1, 3))
        + signal
        + rng.normal(0, 0.05, (n_real, T, 3)) * (1 + 0.5 * signal)
    )
    noise_amp = rng.lognormal(-0.7, 0.4, (n_noise, 1, 1))
    noise = 0.2 * rng.uniform(0.5, 1.5, (n_noise, 1, 3)) + noise_amp * rng.exponential(
        0.5, (n_noise, T, 3)
    )
    empty = 0.2 * rng.uniform(0.5, 1.5, (n_empty, 1, 3)) + rng.normal(
        0, 0.01, (n_empty, T, 3)
    )
    x = np.concatenate([real, noise, empty])
    peak = np.concatenate(
        [amp.ravel(), 1.5 * noise_amp.ravel(), rng.uniform(0.05, 0.3, n_empty)]
    )
    spots = xr.DataArray(
        x,
        dims=("read", "t", "c"),
        coords={"read": np.arange(len(x)), "peak": ("read", peak), "c": list("ATC")},
    )
    is_real = np.r_[np.ones(n_real, bool), np.zeros(n_noise + n_empty, bool)]
    true_bc = np.r_[["".join(labels[r]) for r in truth], [""] * (n_noise + n_empty)]
    return spots, is_real, true_bc, library


@pytest.fixture(scope="module")
def noisy_library():
    return _simulate_noisy_library()


@pytest.mark.basecalls
def test_decode_mixture_auto_fit_peak_quantile(noisy_library, caplog):
    """fit_peak_quantile='auto' picks a candidate quantile by whitelist matches
    beyond decoy matches, and calls at least as many reads correctly as 0.5."""
    from scallops.reads import _AUTO_FIT_QUANTILES

    spots, is_real, true_bc, library = noisy_library
    barcodes = pd.DataFrame({"barcode": library})
    # carryover is left uncorrected: the quantile choice is tested here
    kw = dict(barcodes=barcodes, dark_bases=["G"], n_restarts=2, phasing=None)
    with caplog.at_level("INFO", logger="scallops"):
        auto = decode_mixture(spots, fit_peak_quantile="auto", **kw)
    assert "Selected fit_peak_quantile" in caplog.text
    fit_info: dict = {}
    decode_mixture(
        spots.isel(read=slice(0, 2000)),
        fit_peak_quantile="auto",
        fit_info=fit_info,
        **kw,
    )
    assert fit_info["fit_peak_quantile"] in _AUTO_FIT_QUANTILES
    assert fit_info["phasing"] is None and "phasing_multiplier" not in fit_info
    # requested by default, but skipped with under 1000 whitelist-matched fit reads
    assert fit_info["cycle_states"] is False
    fixed = decode_mixture(spots, fit_peak_quantile=0.5, **kw)
    n_auto = (auto["barcode"].values[is_real] == true_bc[is_real]).sum()
    n_fixed = (fixed["barcode"].values[is_real] == true_bc[is_real]).sum()
    assert n_auto >= 0.98 * n_fixed

    model = fit_base_mixture(spots, dark_bases=["G"], n_restarts=2)
    assert "fit_peak_quantile_scores" not in model
    with pytest.raises(ValueError, match="needs barcodes"):
        decode_mixture(spots, dark_bases=["G"], fit_peak_quantile="auto")
    with pytest.raises(ValueError, match="only supported by decode_mixture"):
        fit_base_mixture(spots, dark_bases=["G"], fit_peak_quantile="auto")
    with pytest.raises(ValueError, match="must be a number"):
        decode_mixture(spots, fit_peak_quantile="best", **kw)
    assert set(_AUTO_FIT_QUANTILES) >= {0.0, 0.25, 0.5}


def _stub_auto_search(monkeypatch, n_matches, n_reads=3000, T=8, seed=0):
    """Stub the fits and calls of _select_fit_peak_quantile: the i-th fit (from the
    highest quantile down) calls ``n_matches[i]`` reads as a whitelist barcode.

    :return: ``(spots, whitelist, fits)``: Dask-backed spots, the whitelist, and the
        spots passed to each fit.
    """
    import scallops.reads as reads

    # one thread, so candidates are fit one at a time, in order
    monkeypatch.setenv("SCALLOPS_EM_THREADS", "1")
    rng = np.random.default_rng(seed)
    whitelist = np.unique(["".join(rng.choice(list("ACGT"), T)) for _ in range(300)])
    spots = xr.DataArray(
        da.from_array(rng.random((n_reads, T, 4)), chunks=(500, -1, -1)),
        dims=("read", "t", "c"),
        coords={"read": np.arange(n_reads), "peak": ("read", rng.random(n_reads))},
    )
    fits = []

    def fake_fit(sp, **kwargs):
        assert kwargs["fit_peak_quantile"] is None
        fits.append(sp)
        return len(fits) - 1

    def fake_decode(sp, model, n_threads=1):
        n_t = n_matches[model]
        return pd.DataFrame(
            {"barcode": [whitelist[0]] * n_t + ["N" * T] * (sp.sizes["read"] - n_t)}
        )

    monkeypatch.setattr(reads, "fit_base_mixture", fake_fit)
    monkeypatch.setattr(reads, "decode_mixture", fake_decode)
    return spots, whitelist, fits


@pytest.mark.basecalls
def test_select_fit_peak_quantile_loads_once(monkeypatch):
    """The fit reads of every candidate and the score reads are loaded from Dask in
    one compute, and each candidate fits only reads at or above its quantile."""
    from dask.callbacks import Callback

    from scallops.reads import (
        _AUTO_FIT_QUANTILES,
        _AUTO_FIT_READS,
        _select_fit_peak_quantile,
    )

    quantiles = sorted(_AUTO_FIT_QUANTILES, reverse=True)
    # rising scores (clear gains), so every quantile is tried
    n_matches = [100 * (i + 1) for i in range(len(quantiles))]
    spots, whitelist, fits = _stub_auto_search(monkeypatch, n_matches)
    n_computes = []

    class Count(Callback):
        def _start(self, dsk):
            n_computes.append(1)

    # local callbacks do not see a distributed client (the module-scoped `client`
    # fixture stays the default scheduler after the tests that use it)
    with dask.config.set(scheduler="synchronous"), Count():
        q, scores = _select_fit_peak_quantile(
            spots, whitelist, {}, {"n_reads": 500, "seed": 0}
        )
    assert len(n_computes) == 1
    assert q == quantiles[-1] and list(scores) == quantiles
    assert len(fits) == len(quantiles)
    peak = spots["peak"].values
    for qq, sp in zip(quantiles, fits):
        assert isinstance(sp.data, np.ndarray)  # already loaded
        n_cand = (peak >= np.quantile(peak, qq)).sum()
        assert sp.sizes["read"] == min(500, _AUTO_FIT_READS, n_cand)
        assert (sp["peak"].values >= np.quantile(peak, qq)).all()
        # the data of the same reads in spots
        np.testing.assert_array_equal(
            sp.values, spots.sel(read=sp["read"].values).values
        )


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "n_matches, q_index",
    [
        # a dip, then a gain at lower quantiles: every quantile is tried, and of
        # two equal best scores the higher quantile is chosen
        ([1000, 900, 800, 2000, 2000, 1999], 3),
        # a score within noise (paired: 1 read) of the best, at a higher quantile
        ([1000, 1499, 1500, 1200, 1100, 1000], 1),
        # 2 reads below the best is beyond noise
        ([1000, 1498, 1500, 1200, 1100, 1000], 2),
    ],
)
def test_select_fit_peak_quantile_pick(monkeypatch, n_matches, q_index):
    """Every candidate is scored (no early stop), and the highest quantile within
    one paired standard error of the best score is chosen."""
    import scallops.reads
    from scallops.reads import _select_fit_peak_quantile

    grid = (0.5, 0.75, 0.9, 0.95, 0.98, 0.99)
    monkeypatch.setattr(scallops.reads, "_AUTO_FIT_QUANTILES", grid)
    quantiles = sorted(grid, reverse=True)
    spots, whitelist, fits = _stub_auto_search(monkeypatch, n_matches)
    q, scores, context = _select_fit_peak_quantile(
        spots, whitelist, {}, {"seed": 0}, return_context=True
    )
    assert q == quantiles[q_index]
    assert scores == {qq: float(n) for qq, n in zip(quantiles, n_matches)}
    rest = sorted((qq for qq in quantiles if qq != q), key=lambda qq: -scores[qq])
    assert context["order"] == [q] + rest


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "phasing, expected", [((0.05, 0.01), (0.05, 0.01)), ("auto", None), (None, None)]
)
def test_select_fit_peak_quantile_phasing(monkeypatch, phasing, expected):
    """A known carryover is corrected in the candidate fits; "auto" is not."""
    import scallops.reads as reads
    from scallops.reads import _AUTO_FIT_QUANTILES, _select_fit_peak_quantile

    n = len(_AUTO_FIT_QUANTILES)
    spots, whitelist, fits = _stub_auto_search(monkeypatch, [100] * n)
    stub = reads.fit_base_mixture
    seen = []

    def spy(sp, **kwargs):
        seen.append(kwargs.get("phasing"))
        return stub(sp, **kwargs)

    monkeypatch.setattr(reads, "fit_base_mixture", spy)
    _select_fit_peak_quantile(
        spots, whitelist, {}, {"seed": 0, "n_reads": 500, "phasing": phasing}
    )
    assert seen == [expected] * n


@pytest.mark.basecalls
def test_select_fit_peak_quantile_failed_candidate(monkeypatch, caplog):
    """A candidate whose fit fails is skipped; if all fail, an error is raised."""
    import scallops.reads
    from scallops.reads import _select_fit_peak_quantile

    grid = (0.5, 0.9, 0.99)
    monkeypatch.setattr(scallops.reads, "_AUTO_FIT_QUANTILES", grid)
    spots, whitelist, fits = _stub_auto_search(monkeypatch, [100, 300, 200])
    fake_fit = scallops.reads.fit_base_mixture

    def failing_fit(sp, **kwargs):
        model = fake_fit(sp, **kwargs)
        if model == 1:  # the second candidate, 0.9
            raise ValueError("too few reads")
        return model

    monkeypatch.setattr(scallops.reads, "fit_base_mixture", failing_fit)
    with caplog.at_level("DEBUG", logger="scallops"):
        q, scores = _select_fit_peak_quantile(spots, whitelist, {}, {"seed": 0})
    assert "fit failed" in caplog.text
    assert scores == {0.99: 100.0, 0.5: 200.0} and q == 0.5

    def always_fails(sp, **kwargs):
        raise ValueError("no")

    monkeypatch.setattr(scallops.reads, "fit_base_mixture", always_fails)
    with pytest.raises(ValueError, match="every candidate fit failed"):
        _select_fit_peak_quantile(spots, whitelist, {}, {"seed": 0})


@pytest.mark.basecalls
def test_decode_mixture_auto_refits_collapsed(noisy_library, monkeypatch, caplog):
    """A final fit scoring far below its candidate is replaced by a fit at the next
    candidate, and the rejected quantile is recorded."""
    import scallops.reads

    spots, _, _, library = noisy_library
    barcodes = pd.DataFrame({"barcode": library})
    real_score = scallops.reads._auto_score
    calls = []

    def first_final_collapses(context, model, n_threads=1):
        calls.append(1)
        if len(calls) == 1:
            return 0, 0
        return real_score(context, model)

    monkeypatch.setattr(scallops.reads, "_auto_score", first_final_collapses)
    fits = []
    real_fit = scallops.reads.fit_base_mixture

    def record_fit(*args, **kwargs):
        model = real_fit(*args, **kwargs)
        model["_q"] = kwargs.get("fit_peak_quantile")
        fits.append(model)
        return model

    monkeypatch.setattr(scallops.reads, "fit_base_mixture", record_fit)
    with caplog.at_level("WARNING", logger="scallops"):
        reads = decode_mixture(
            spots,
            barcodes=barcodes,
            dark_bases=["G"],
            n_restarts=2,
            fit_peak_quantile="auto",
            phasing=None,
            use_whitelist=False,
        )
    assert "converged to a wrong solution" in caplog.text
    final = fits[-1]
    assert final["fit_peak_quantile_collapsed"] == [fits[-2]["_q"]]
    assert final["fit_peak_quantile"] == final["_q"] != fits[-2]["_q"]
    assert len(reads) == spots.sizes["read"]


def test_fit_auto_guarded_searches_phasing_per_quantile(monkeypatch):
    """With phasing="search", a refit at the next quantile searches the carryover on
    that quantile's reads rather than reusing the collapsed fit's."""
    import scallops.reads as reads

    searched, fitted = [], []

    def fake_search(spots, enc, kw, context):
        q = kw["fit_peak_quantile"]
        searched.append(q)
        return (q / 10, 0.0), {"estimate": (q / 10, 0.0), "multiplier": 1.0}

    def fake_fit(spots, **kw):
        fitted.append((kw["fit_peak_quantile"], kw["phasing"]))
        return {"q": kw["fit_peak_quantile"]}

    def fake_score(context, model, n_threads=1):
        return (0, 0) if model["q"] == 0.9 else (100, 0)  # the fit at 0.9 collapses

    monkeypatch.setattr(reads, "_search_phasing", fake_search)
    monkeypatch.setattr(reads, "fit_base_mixture", fake_fit)
    monkeypatch.setattr(reads, "_auto_score", fake_score)
    fit_kwargs = {"phasing": "search"}
    context = {"order": [0.9, 0.5, 0.0], "ratio": 1.0}
    model = reads._fit_auto_guarded(
        None, {}, fit_kwargs, {0.9: 100.0, 0.5: 90.0}, context, search_phasing=True
    )
    assert searched == [0.9, 0.5]
    assert fitted == [(0.9, (0.09, 0.0)), (0.5, (0.05, 0.0))]
    assert model["phasing_search"]["estimate"] == (0.05, 0.0)
    assert model["fit_peak_quantile_collapsed"] == [0.9]
    assert fit_kwargs == {"phasing": (0.05, 0.0), "fit_peak_quantile": 0.5}


@pytest.mark.basecalls
def test_decode_mixture_warns_if_collapsed(noisy_library, caplog):
    """With a fixed quantile, a fit whose calls match the whitelist hardly more often
    than decoys gets a warning; a good fit does not."""
    spots, _, _, library = noisy_library
    with caplog.at_level("WARNING", logger="scallops"):
        decode_mixture(
            spots,
            barcodes=pd.DataFrame({"barcode": library}),
            dark_bases=["G"],
            n_restarts=2,
            fit_peak_quantile=0.5,
            phasing=None,
        )
    assert "converged to a wrong solution" not in caplog.text
    # an unrelated library is matched only by chance
    rng = np.random.default_rng(1)
    T = spots.sizes["t"]
    other = np.unique(
        ["".join(rng.choice(list("ACGT"), T)) for _ in range(len(library))]
    )
    with caplog.at_level("WARNING", logger="scallops"):
        decode_mixture(
            spots,
            barcodes=pd.DataFrame({"barcode": other}),
            dark_bases=["G"],
            n_restarts=2,
            fit_peak_quantile=0.5,
            phasing=None,
        )
    assert "converged to a wrong solution" in caplog.text


@pytest.mark.basecalls
@pytest.mark.parametrize("n_t", [3, 4, 5, 6, 8])
def test_em_min_dominant_count(n_t):
    """The cutoff is the fewest cycles of one base that uniformly random barcodes
    reach with probability (union bound) at most _EM_DOMINANT_ALPHA; the exact
    probability, by enumerating every barcode, is below the bound."""
    from itertools import product

    from scipy.stats import binom

    from scallops.reads import _EM_DOMINANT_ALPHA, _em_min_dominant_count

    n_bases = 4
    k = _em_min_dominant_count(n_t, n_bases)
    counts = np.array(
        [np.bincount(b, minlength=n_bases).max() for b in product(range(4), repeat=n_t)]
    )
    bound = lambda k: n_bases * binom.sf(k - 1, n_t, 1 / n_bases)  # noqa: E731
    if k <= n_t:
        assert (counts >= k).mean() <= bound(k) <= _EM_DOMINANT_ALPHA
    assert bound(k - 1) > _EM_DOMINANT_ALPHA
    assert {4: 5, 6: 6}.get(n_t, k) == k  # none dropped with 4 cycles
    assert _em_min_dominant_count(12, 4) == 9  # the documented 9 of 12


@pytest.mark.basecalls
@pytest.mark.parametrize("n_t, dropped", [(4, False), (8, True)])
def test_fit_max_base_fraction_scales_with_cycles(caplog, n_t, dropped):
    """Bright reads with one base in all but one cycle are dropped from the fit with
    8 cycles (7 of 8), but not with 4 (3 of 4 is common in real barcodes)."""
    spots, *_ = _simulate_noisy_library(
        n_real=1000, n_noise=0, n_empty=0, n_lib=256, T=n_t
    )
    rng = np.random.default_rng(1)
    # low-complexity reads: A in every cycle but one, which is T
    n_low = 300
    x = np.full((n_low, n_t, 3), 0.2) + rng.normal(0, 0.05, (n_low, n_t, 3))
    x[:, :, 0] += 1.0
    x[:, 0, 0] -= 1.0
    x[:, 0, 1] += 1.0
    low = xr.DataArray(
        x,
        dims=("read", "t", "c"),
        coords={
            "read": np.arange(len(spots), len(spots) + n_low),
            "peak": ("read", np.full(n_low, 2.0)),
            "c": list("ATC"),
        },
    )
    spots = xr.concat([spots, low], dim="read")
    with caplog.at_level("DEBUG", logger="scallops"):
        fit_base_mixture(spots, dark_bases=["G"], n_restarts=2, n_iter=20)
    assert ("Dropping" in caplog.text) == dropped
    assert "too few would be left" not in caplog.text


@pytest.mark.basecalls
def test_calls_to_strings():
    """Byte-view joining matches a Python join, including multi-character labels."""
    from scallops.reads import _calls_to_strings

    rng = np.random.default_rng(0)
    idx = rng.integers(0, 4, (50, 7))
    for labels in (list("ACGT"), ["A", "CC", "G", "T"]):
        expected = ["".join(np.asarray(labels)[r]) for r in idx]
        assert list(_calls_to_strings(labels, idx)) == expected


def _simulate_carryover(p, q, barcodes, channels, noise=0.05, seed=0, cycles=None):
    """Spots for known barcodes with phasing p and pre-phasing q, between
    consecutive ``cycles`` (default 1 to the barcode length)."""
    rng = np.random.default_rng(seed)
    chars = np.array([list(b) for b in barcodes])
    on = np.stack([chars == c for c in channels], axis=-1).astype(float)
    n, T, C = on.shape
    cycles = np.arange(1, T + 1) if cycles is None else np.asarray(cycles)
    adjacent = (np.diff(cycles) == 1)[np.newaxis, :, np.newaxis]
    prev = np.zeros_like(on)
    prev[:, 1:] = on[:, :-1] * adjacent
    nxt = np.zeros_like(on)
    nxt[:, :-1] = on[:, 1:] * adjacent
    signal = (1 - p - q) * on + p * prev + q * nxt
    amplitude = rng.lognormal(0, 0.4, (n, 1, 1))
    background = rng.uniform(0.1, 0.3, (n, 1, C))
    x = background + amplitude * signal + rng.normal(0, noise, (n, T, C))
    return xr.DataArray(
        x,
        dims=["read", "t", "c"],
        coords={"t": cycles, "c": list(channels)},
    )


def _carryover_barcodes(n, T, alphabet, seed=0):
    rng = np.random.default_rng(seed)
    return ["".join(r) for r in rng.choice(list(alphabet), (n, T))]


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "p, q, channels, alphabet",
    [
        (0.0, 0.0, "GTAC", "GTAC"),
        (0.02, 0.01, "GTAC", "GTAC"),
        (0.01, 0.04, "GTAC", "GTAC"),
        (0.02, 0.03, "ATC", "ATCG"),  # G fires no channel
    ],
)
def test_estimate_phasing(p, q, channels, alphabet):
    barcodes = _carryover_barcodes(3000, 12, alphabet)
    spots = _simulate_carryover(p, q, barcodes, channels)
    est = estimate_phasing(spots, barcodes)
    assert est["n_reads"] > 2950  # a few reads may lack a clean or on cycle
    assert est["phasing"] == pytest.approx(p, abs=0.003)
    assert est["prephasing"] == pytest.approx(q, abs=0.003)

    by_t = estimate_phasing(spots, barcodes, by_t=True)
    assert list(by_t.index) == list(range(1, 13))
    assert np.isnan(by_t["phasing"].iloc[0]) and np.isnan(by_t["prephasing"].iloc[-1])
    assert by_t["phasing"].iloc[1:].mean() == pytest.approx(p, abs=0.005)


@pytest.mark.basecalls
def test_estimate_phasing_whitelist():
    """Calls are matched to the library, and reads with a mismatch use its bases."""
    rng = np.random.default_rng(1)
    library = np.array(_carryover_barcodes(500, 12, "GTAC", seed=1))
    truth = library[rng.integers(0, len(library), 3000)]
    spots = _simulate_carryover(0.03, 0.01, truth, "GTAC")
    calls = truth.copy()
    # one miscalled cycle in a fifth of the reads, and unrelated calls in a tenth
    for i in np.flatnonzero(rng.random(len(calls)) < 0.2):
        t = rng.integers(12)
        calls[i] = (
            calls[i][:t] + ("A" if calls[i][t] != "A" else "C") + calls[i][t + 1 :]
        )
    junk = rng.random(len(calls)) < 0.1
    calls[junk] = _carryover_barcodes(int(junk.sum()), 12, "GTAC", seed=2)

    exact = estimate_phasing(spots, calls, whitelist=library, n_mismatches=0)
    est = estimate_phasing(spots, calls, whitelist=pd.DataFrame({"barcode": library}))
    assert exact["n_reads"] < est["n_reads"] < len(calls)
    assert est["phasing"] == pytest.approx(0.03, abs=0.003)
    assert est["prephasing"] == pytest.approx(0.01, abs=0.003)


@pytest.mark.basecalls
def test_estimate_phasing_invalid():
    barcodes = _carryover_barcodes(10, 6, "GTAC")
    spots = _simulate_carryover(0.0, 0.0, barcodes, "GTAC")
    with pytest.raises(ValueError, match="barcodes for"):
        estimate_phasing(spots, barcodes[:5])
    with pytest.raises(ValueError, match="one base per cycle"):
        estimate_phasing(spots, [b[:5] for b in barcodes])
    with pytest.raises(ValueError, match="single bases"):
        estimate_phasing(spots.assign_coords(c=["G1", "T", "A", "C"]), barcodes)


@pytest.mark.basecalls
def test_estimate_phasing_perfect_counts():
    """Correcting heavy carryover recovers reads that brightest-channel calls miss."""
    rng = np.random.default_rng(3)
    library = np.array(_carryover_barcodes(300, 12, "GTAC", seed=3))
    truth = library[rng.integers(0, len(library), 3000)]
    spots = _simulate_carryover(0.25, 0.15, truth, "GTAC", noise=0.15)
    calls = decode_max(spots)["barcode"].values
    est = estimate_phasing(spots, calls, whitelist=library)
    assert est["n_perfect"] == np.isin(calls, library).sum()
    assert est["n_perfect_corrected"] > est["n_perfect"] + 100
    by_t = estimate_phasing(spots, calls, whitelist=library, by_t=True)
    assert by_t.attrs["n_perfect"] == est["n_perfect"]
    assert by_t.attrs["n_perfect_corrected"] == est["n_perfect_corrected"]
    chunked = spots.copy(data=da.from_array(spots.data, chunks=(500, -1, -1)))
    est_dask = estimate_phasing(chunked, calls, whitelist=library)
    assert est_dask["n_perfect_corrected"] == est["n_perfect_corrected"]

    # brightest-channel calls cannot give a base that fires no channel
    library3 = np.array(_carryover_barcodes(300, 12, "ATCG", seed=4))
    truth3 = library3[rng.integers(0, len(library3), 1000)]
    spots3 = _simulate_carryover(0.02, 0.01, truth3, "ATC")
    est3 = estimate_phasing(spots3, truth3, whitelist=library3)
    assert est3["n_perfect"] == 1000 and est3["n_perfect_corrected"] is None
    assert "n_perfect" not in estimate_phasing(spots3, truth3)


@pytest.mark.basecalls
def test_estimate_phasing_no_reads():
    """No reads left gives NaN estimates instead of an error."""
    barcodes = _carryover_barcodes(200, 8, "GTAC")
    spots = _simulate_carryover(0.05, 0.02, barcodes, "GTAC")
    library = _carryover_barcodes(50, 8, "GTAC", seed=9)
    calls = np.array(["AAAAAAAA"] * 200)  # far from every library barcode
    est = estimate_phasing(spots, calls, whitelist=library)
    assert est["n_reads"] == 0 and est["n_phasing"] == 0
    assert np.isnan(est["phasing"]) and np.isnan(est["prephasing"])
    empty = estimate_phasing(spots.isel(read=slice(0, 0)), calls[:0])
    assert empty["n_reads"] == 0 and np.isnan(empty["phasing"])
    by_t = estimate_phasing(spots.isel(read=slice(0, 0)), calls[:0], by_t=True)
    assert by_t["phasing"].isna().all()


@pytest.mark.basecalls
def test_estimate_phasing_one_barcode():
    """Reads within a mismatch of a one-barcode library are used too."""
    library = ["GTACGTAC"]
    truth = np.array(library * 400)
    spots = _simulate_carryover(0.05, 0.02, truth, "GTAC")
    calls = truth.copy()
    calls[:200] = "ATACGTAC"  # one mismatch
    exact = estimate_phasing(spots, calls, whitelist=library, n_mismatches=0)
    est = estimate_phasing(spots, calls, whitelist=library)
    assert exact["n_reads"] == 200 and est["n_reads"] == 400


@pytest.mark.basecalls
def test_estimate_phasing_gap():
    """Cycles on either side of a cycle that was not imaged are not neighbors."""
    cycles = [1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13]
    barcodes = _carryover_barcodes(3000, 12, "GTAC")
    spots = _simulate_carryover(0.05, 0.02, barcodes, "GTAC", cycles=cycles)
    est = estimate_phasing(spots, barcodes)
    assert est["phasing"] == pytest.approx(0.05, abs=0.003)
    assert est["prephasing"] == pytest.approx(0.02, abs=0.003)
    by_t = estimate_phasing(spots, barcodes, by_t=True)
    assert np.isnan(by_t.loc[7, "phasing"]) and np.isnan(by_t.loc[5, "prephasing"])


def test_em_run_threads_match_single_pass(monkeypatch):
    """The block-parallel EM gives the same fit as one pass, whatever the threads."""
    import scallops.reads as reads

    E = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0]])
    spots, _ = _simulate_spots(E, list("ATCG"), n=3000)
    spots = spots.assign_coords(c=list("ATC"))
    model_one = fit_base_mixture(spots, dark_bases=["G"], n_restarts=2, n_threads=1)
    monkeypatch.setattr(reads, "_EM_BLOCK_READS", 256)  # many blocks
    model_many = fit_base_mixture(spots, dark_bases=["G"], n_restarts=2, n_threads=4)
    for key in ("mu", "cov", "pi"):
        np.testing.assert_allclose(
            model_one[key], model_many[key], rtol=1e-4, atol=1e-6
        )
    assert model_one["loglik"] == pytest.approx(model_many["loglik"], rel=1e-5)


def test_mixture_cli_options(caplog):
    from scallops.cli.pooled_if_sbs import _mixture_kwargs
    from scallops.cli.pooled_if_sbs_main import (
        _mixture_fit_peak_quantile,
        _mixture_phasing,
    )

    assert _mixture_fit_peak_quantile("0.9") == 0.9
    assert _mixture_fit_peak_quantile("AUTO") == "auto"
    assert _mixture_fit_peak_quantile("none") == "none"
    assert _mixture_phasing("auto") == "auto"
    assert _mixture_phasing("search") == "search"
    assert _mixture_phasing("none") == "none"
    assert _mixture_phasing("0.05,0.02") == (0.05, 0.02)
    for bad in ("1.0", "-0.1", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            _mixture_fit_peak_quantile(bad)
    for bad in ("0.3,0.3", "-0.1,0", "0.1", "a,b"):
        with pytest.raises(argparse.ArgumentTypeError):
            _mixture_phasing(bad)

    options = {
        "mixture_fit_reads": 100_000,
        "mixture_fit_peak_quantile": "none",
        "mixture_phasing": (0.05, 0.02),
        "mixture_base_prior": "library",
        "mixture_use_whitelist": None,
        "mixture_cycle_states": None,
        "mixture_restarts": None,
        "mixture_seed": None,
    }
    args = argparse.Namespace(decoder="mixture", **options)
    assert _mixture_kwargs(args) == {
        "n_reads": 100_000,
        "fit_peak_quantile": None,
        "phasing": (0.05, 0.02),
        "base_prior": "library",
        "use_whitelist": True,
        "cycle_states": True,
    }
    unset = {k: None for k in options}
    assert _mixture_kwargs(argparse.Namespace(decoder="mixture", **unset)) == {
        "fit_peak_quantile": "auto",
        "phasing": "search",
        "use_whitelist": True,
        "cycle_states": True,
        "base_prior": "uniform",
    }
    learned = argparse.Namespace(
        decoder="mixture", **{**unset, "mixture_base_prior": "learned"}
    )
    assert _mixture_kwargs(learned)["base_prior"] == "learned"
    no_phasing = argparse.Namespace(
        decoder="mixture", **{**unset, "mixture_phasing": "none"}
    )
    assert _mixture_kwargs(no_phasing)["phasing"] is None
    assert _mixture_kwargs(argparse.Namespace(decoder="max", **unset)) == {}
    with caplog.at_level("WARNING", logger="scallops"):
        assert _mixture_kwargs(argparse.Namespace(decoder="max", **options)) == {}
    assert "only apply with --decoder mixture" in caplog.text
    with pytest.raises(ValueError, match="at least 1"):
        _mixture_kwargs(
            argparse.Namespace(decoder="mixture", **{**unset, "mixture_restarts": 0})
        )
    # the off switches are named as given
    caplog.clear()
    with caplog.at_level("WARNING", logger="scallops"):
        _mixture_kwargs(
            argparse.Namespace(
                decoder="max", **{**unset, "mixture_use_whitelist": False}
            )
        )
    assert "--no-mixture-use-whitelist only apply" in caplog.text
    no_wl = {**unset, "mixture_use_whitelist": False}
    kwargs = _mixture_kwargs(argparse.Namespace(decoder="mixture", **no_wl))
    # per-cycle states follow the whitelist refit unless given
    assert kwargs["use_whitelist"] is False and kwargs["cycle_states"] is False
    shared = {**unset, "mixture_cycle_states": False}
    kwargs = _mixture_kwargs(argparse.Namespace(decoder="mixture", **shared))
    assert kwargs["use_whitelist"] is True and kwargs["cycle_states"] is False


@pytest.mark.parametrize(
    "decoder, given, expected",
    [
        ("mixture", None, "none"),
        ("max", None, "median"),
        ("se", None, "median"),
        ("mixture", "median", "median"),
        ("max", "none", "none"),
    ],
)
def test_crosstalk_method_default(decoder, given, expected):
    """Crosstalk correction defaults to none for the mixture decoder only."""
    from scallops.cli.pooled_if_sbs import _crosstalk_method

    args = argparse.Namespace(decoder=decoder, crosstalk_correction_method=given)
    assert _crosstalk_method(args) == expected


def test_reads_parser_defaults():
    """The reads options leave the decoder-dependent defaults unset (None), and the
    whitelist refit can be turned off."""
    from scallops.cli.pooled_if_sbs_main import _create_reads_parser

    root = argparse.ArgumentParser()
    _create_reads_parser(root.add_subparsers(), False)
    reads = next(
        a for a in root._actions if isinstance(a, argparse._SubParsersAction)
    ).choices["reads"]
    actions = {a.dest: a for a in reads._actions}
    assert actions["crosstalk_correction_method"].default is None
    # on by default: only the off switches exist
    whitelist = actions["mixture_use_whitelist"]
    assert whitelist.default is None
    assert whitelist.option_strings == ["--no-mixture-use-whitelist"]
    states = actions["mixture_cycle_states"]
    assert states.default is None
    assert states.option_strings == ["--no-mixture-cycle-states"]
    assert whitelist.const is False and states.const is False
    # the base prior choices, passed through to decode_mixture
    assert actions["mixture_base_prior"].choices == ["learned", "library", "uniform"]
    from scallops.cli.pooled_if_sbs import _MIXTURE_OPTIONS, _mixture_kwargs

    unset = {k: None for k in _MIXTURE_OPTIONS}
    args = argparse.Namespace(
        decoder="mixture", **{**unset, "mixture_base_prior": "uniform"}
    )
    assert _mixture_kwargs(args)["base_prior"] == "uniform"
    for removed in (
        "--mixture-use-whitelist",
        "--mixture-cycle-states",
        "--mixture-covariance",
    ):
        assert removed not in reads._option_string_actions
    # unset unless given, so that the CLI can warn when they are ignored
    for dest in (
        "dark_base_threshold",
        "threshold_peaks_crosstalk",
        "crosstalk_nreads",
        "crosstalk_min_unique_bases",
    ):
        assert actions[dest].default is None


@pytest.mark.parametrize(
    "decoder, encoding, method, given, warned",
    [
        # --dark-base-threshold: only max with a base firing no channel
        (
            "max",
            [("A", (1, 0)), ("C", (0, 1)), ("G", (0, 0))],
            "median",
            {"dark_base_threshold": 0.3},
            [],
        ),
        (
            "mixture",
            [("A", (1, 0)), ("C", (0, 1)), ("G", (0, 0))],
            "none",
            {"dark_base_threshold": 0.3},
            ["--dark-base-threshold"],
        ),
        (
            "max",
            None,
            "median",
            {"dark_base_threshold": 0.3},
            ["--dark-base-threshold"],
        ),
        # crosstalk tuning: ignored when correction is off
        (
            "mixture",
            None,
            "none",
            {"crosstalk_nreads": 1000, "crosstalk_correction_by_t": True},
            [
                "--crosstalk-correction-by-t",
                "--crosstalk-nreads",
                "default with --decoder mixture",
            ],
        ),
        (
            "max",
            None,
            "none",
            {
                "threshold_peaks_crosstalk": "auto",
                "crosstalk_correction_method": "none",
            },
            ["--threshold-peaks-crosstalk", "--crosstalk-correction-method none"],
        ),
        ("max", None, "median", {"crosstalk_min_unique_bases": 2}, []),
        (
            "mixture",
            [("A", (1, 1)), ("C", (1, 0)), ("G", (0, 1)), ("T", (0, 0))],
            "median",
            {"crosstalk_min_unique_bases": 2},
            ["--crosstalk-min-unique-bases", "several channels"],
        ),
        ("mixture", None, "none", {}, []),
    ],
)
def test_check_ignored_options(caplog, decoder, encoding, method, given, warned):
    """Options the decoder or settings make no use of are warned about."""
    from scallops.cli.pooled_if_sbs import _check_ignored_options

    arguments = argparse.Namespace(
        decoder=decoder,
        encoding=encoding,
        dark_base_threshold=None,
        threshold_peaks_crosstalk=None,
        crosstalk_correction_by_t=False,
        crosstalk_nreads=None,
        crosstalk_min_unique_bases=None,
        crosstalk_correction_method=None,
    )
    for key, value in given.items():
        setattr(arguments, key, value)
    with caplog.at_level("WARNING", logger="scallops"):
        _check_ignored_options(arguments, method)
    if warned:
        for text in warned:
            assert text in caplog.text
    else:
        assert "ignored" not in caplog.text


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        (dict(), True),  # on with the whitelist refit (the default)
        (dict(cycle_states=False), False),
        (dict(use_whitelist=False), None),
        (dict(tied=True), None),
    ],
)
def test_decode_mixture_cycle_states_default(monkeypatch, kwargs, expected):
    """With barcodes, per-cycle states are on whenever the whitelist refit is (and
    the states are per base), unless given."""
    import scallops.reads

    seen = {}

    def stop(*args, **fit_kwargs):
        seen.update(fit_kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(scallops.reads, "fit_base_mixture", stop)
    spots = xr.DataArray(
        np.random.default_rng(0).random((5, 3, 4)), dims=("read", "t", "c")
    )
    barcodes = pd.DataFrame({"barcode": ["ACG", "TGA"]})
    with pytest.raises(RuntimeError, match="stop"):
        decode_mixture(spots, barcodes=barcodes, phasing=None, **kwargs)
    assert seen.get("cycle_states") is expected


@pytest.mark.basecalls
def test_library_decode_rules():
    """Candidates within the distance replace the call by cost and margin."""
    from scallops.reads import _library_decode, _library_index

    labels = list("ACGT")
    lib = _library_index(["AAAA", "CCCC", "AACC", "TTTT", "AC"], labels, 4, 2)
    assert set(lib["seqs"]) == {"AAAA", "AACC", "CCCC", "TTTT"}

    def post(calls, alt=None):
        # confident bases (cost of a mismatch: log(0.997 / 0.001) = 6.9), and
        # uncertain ones (0.5 called base, 0.4 alternative: cost 0.22)
        out = np.full((len(calls), 4, 4), 0.001)
        for r, c in enumerate(calls):
            for t, b in enumerate(c):
                out[r, t, labels.index(b)] = 0.997
            for t, b in (alt or {}).get(r, []):
                out[r, t] = 0.05
                out[r, t, labels.index(c[t])] = 0.5
                out[r, t, labels.index(b)] = 0.4
        return out

    calls = np.array(["AAAA", "AAAG", "AAAG", "GGGG", "ACAA", "CACC"])
    # 0: exact; 1: uncertain G (A next) -> AAAA; 2: confident G -> kept;
    # 3: nothing within 2; 4: uncertain C -> AAAA (no other candidate);
    # 5: uncertain C (A next) -> AACC, CCCC costs a confident base
    p = post(calls, alt={1: [(3, "A")], 4: [(1, "A")], 5: [(0, "A")]})
    barcode, mism, cost, margin = _library_decode(p, calls, lib, 6.0, 2.0)
    assert list(barcode) == ["AAAA", "AAAA", "AAAG", "GGGG", "AAAA", "AACC"]
    assert list(mism) == [0, 1, 0, 0, 1, 1]
    assert cost[0] == pytest.approx(0)
    assert cost[1] == pytest.approx(np.log(0.5 / 0.4))
    assert cost[2] > 6
    assert np.isinf(cost[3]) and np.isnan(margin[3]) and np.isinf(margin[4])
    assert margin[5] > 6
    # two candidates about as likely: the call is kept
    tie = post(np.array(["AAAC"]))
    tie[0, 3] = [0.3, 0.4, 0.0, 0.3]
    lib2 = _library_index(["AAAA", "AAAT"], labels, 4, 1)
    b, m, c, g = _library_decode(tie, np.array(["AAAC"]), lib2, 6.0, 2.0)
    assert b[0] == "AAAC" and m[0] == 0 and g[0] == pytest.approx(0, abs=1e-9)
    # without the margin rule, ties go to either candidate
    b, m, c, g = _library_decode(tie, np.array(["AAAC"]), lib2, 6.0, 0.0)
    assert b[0] in ("AAAA", "AAAT") and m[0] == 1
    # empty chunk
    b, m, c, g = _library_decode(
        np.zeros((0, 4, 4)), np.array([], dtype=str), lib, 6.0, 2.0
    )
    assert len(b) == len(m) == len(c) == len(g) == 0


def test_library_decode_decoy_margin():
    """The target-decoy margin is the best library candidate's log likelihood minus
    the best decoy's, for exact and changed calls alike; inf without a decoy
    candidate, -inf without a library one, NaN without either."""
    from scallops.reads import _library_decode, _library_index

    labels = list("ACGT")
    lib = _library_index(["AAAA", "CCCC", "AAAT"], labels, 4, 1)
    lib["is_decoy"] = np.isin(np.asarray(lib["seqs"], dtype=str), ["AAAT"])
    calls = np.array(["AAAA", "AAAT", "CCCC", "GGGG", "AAAG"])
    post = np.full((len(calls), 4, 4), 0.001)
    for r, c in enumerate(calls):
        for t, b in enumerate(c):
            post[r, t, labels.index(b)] = 0.997
    post[4, 3] = [0.5, 0.05, 0.05, 0.4]  # AAAG called, A next, T after
    *_, margin = _library_decode(post, calls, lib, 6.0, 2.0, return_decoy_margin=True)
    lp = np.log(np.clip(post, 1e-30, None))
    # 0: exact library call, decoy one base away
    assert margin[0] == pytest.approx(lp[0, 3, 0] - lp[0, 3, 3])
    # 1: exact decoy call: negative
    assert margin[1] == pytest.approx(lp[1, 3, 0] - lp[1, 3, 3]) and margin[1] < 0
    # 2: no decoy within 1; 3: no candidate at all
    assert np.isposinf(margin[2]) and np.isnan(margin[3])
    # 4: uncertain call between the library barcode and the decoy
    assert margin[4] == pytest.approx(np.log(0.5 / 0.4))
    # unchanged results without the margin
    plain = _library_decode(post, calls, lib, 6.0, 2.0)
    assert len(plain) == 4


def test_library_decode_lowercase_library():
    """A lowercase library decodes like an uppercase one: a call that is a library
    barcode is exact (no margin test, 0 mismatches), and corrections count only the
    changed bases; decoded barcodes are kept as given."""
    from scallops.reads import _library_decode, _library_index

    labels = list("ACGT")
    calls = np.array(["AAAA", "AAAG"])
    post = np.full((2, 4, 4), 0.001)
    for r, c in enumerate(calls):
        for t, b in enumerate(c):
            post[r, t, labels.index(b)] = 0.997
    # an uncertain last base in read 1 (G called, A next)
    post[1, 3] = [0.4, 0.05, 0.5, 0.05]
    # AAAT is within the margin of AAAA for read 0, but AAAA is exact
    post[0, 3] = [0.5, 0.05, 0.05, 0.4]
    for lib_bcs, expected in (
        (["AAAA", "AAAT"], ["AAAA", "AAAA"]),
        (["aaaa", "aaat"], ["aaaa", "aaaa"]),
    ):
        lib = _library_index(lib_bcs, labels, 4, 1)
        barcode, mism, cost, margin = _library_decode(post, calls, lib, 6.0, 0.1)
        assert list(barcode) == expected
        assert list(mism) == [0, 1]


@pytest.mark.basecalls
@pytest.mark.parametrize("use_dask", [False, True])
def test_decode_mixture_library_mismatches(use_dask):
    """Likelihood decoding rescues more noisy reads than Hamming correction, with
    as few or fewer wrong ones, and decodes to decoys too."""
    E, labels = np.eye(4, dtype=int), list("GTAC")
    spots, truth = _simulate_spots(E, labels, n=4000, noise=0.2, seed=5)
    truth = np.array(["".join(r) for r in truth])
    rng = np.random.default_rng(0)
    # the library: half of the true barcodes; the rest are reads of other barcodes
    lib = np.unique(truth[rng.random(len(truth)) < 0.5])
    decoys = np.unique(truth[~np.isin(truth, lib)])[:50]
    barcodes = pd.DataFrame({"barcode": lib})
    model = fit_base_mixture(spots, encoding=E, base_labels=labels, n_restarts=2)
    if use_dask:
        spots = spots.copy(data=da.from_array(spots.values, chunks=(1000, -1, -1)))
    plain = decode_mixture(spots, barcodes=barcodes, model=model)
    lik = decode_mixture(
        spots,
        barcodes=barcodes,
        model=model,
        library_mismatches=2,
        library_decoys=decoys,
    )
    assert "library_decoy_margin" in lik.columns
    if use_dask:
        assert {"barcode_uncorrected", "library_cost", "library_margin"} <= set(
            lik.columns
        )
        plain, lik = plain.compute(), lik.compute()
    ham = correct_mismatches(plain, barcodes, n_mismatches=1)
    in_lib = np.isin(truth, lib)
    good_lik = ((lik["barcode"].values == truth) & lik["barcode_match"]).sum()
    good_ham = ((ham["barcode"].values == truth) & ham["barcode_match"]).sum()
    bad_lik = ((lik["barcode"].values != truth) & lik["barcode_match"]).sum()
    bad_ham = ((ham["barcode"].values != truth) & ham["barcode_match"]).sum()
    assert good_lik > good_ham
    # 1745 / 6 against 1699 / 11 correct / wrong matches
    assert bad_lik <= bad_ham
    exact = plain["barcode_match"].values
    # exact matches are never changed, and changed reads record their call
    assert (lik["barcode"].values[exact] == plain["barcode"].values[exact]).all()
    changed = lik["barcode"].values != plain["barcode"].values
    assert changed.any()
    assert (
        lik["barcode_uncorrected"].values[changed] == plain["barcode"].values[changed]
    ).all()
    assert lik["barcode_uncorrected"].isna().values[~changed].all()
    assert lik["barcode_match"].sum() <= in_lib.sum() + bad_lik
    # reads of decoy barcodes decode to the decoys, and are not matches
    to_decoy = np.isin(lik["barcode"].values, decoys)
    assert to_decoy.sum() > np.isin(plain["barcode"].values, decoys).sum()
    assert not lik["barcode_match"].values[to_decoy].any()


@pytest.mark.basecalls
def test_decode_mixture_library_decoys_overlapping_library(caplog):
    """Decoys that are library barcodes, exactly or ignoring case, are dropped
    instead of giving that barcode's reads a wrong library_decoy_margin."""
    E, labels = np.eye(4, dtype=int), list("GTAC")
    spots, truth = _simulate_spots(E, labels, n=1000, noise=0.2, seed=6)
    truth = np.array(["".join(r) for r in truth])
    rng = np.random.default_rng(1)
    lib = np.unique(truth[rng.random(len(truth)) < 0.5])
    decoys = list(np.unique(truth[~np.isin(truth, lib)])[:30])
    barcodes = pd.DataFrame({"barcode": lib})
    model = fit_base_mixture(spots, encoding=E, base_labels=labels, n_restarts=2)
    kw = dict(barcodes=barcodes, model=model, library_mismatches=2)
    ref = decode_mixture(spots, library_decoys=decoys, **kw)
    # the most common library barcodes, one as given and one in lower case
    top = pd.Series(truth[np.isin(truth, lib)]).value_counts().index[:2]
    with caplog.at_level(logging.WARNING, logger="scallops"):
        out = decode_mixture(
            spots, library_decoys=decoys + [top[0], top[1].lower()], **kw
        )
    assert "Dropped 2 of 32 library_decoys" in caplog.text
    pd.testing.assert_frame_equal(out, ref)
    for bc in top:
        reads = ref["barcode"].values == bc
        assert reads.any()
        assert (ref["library_decoy_margin"].values[reads] > 0).all()


def test_decode_mixture_library_estimation_decoys(caplog):
    """Estimation decoys are decoded like the others but scored like library
    barcodes in library_decoy_margin, so their reads get a margin over the
    competing decoys; ones that are library barcodes or decoys are dropped."""
    E, labels = np.eye(4, dtype=int), list("GTAC")
    spots, truth = _simulate_spots(E, labels, n=1000, noise=0.2, seed=6)
    truth = np.array(["".join(r) for r in truth])
    rng = np.random.default_rng(1)
    lib = np.unique(truth[rng.random(len(truth)) < 0.5])
    others = np.unique(truth[~np.isin(truth, lib)])
    decoys, estimation = list(others[:30]), list(others[30:60])
    barcodes = pd.DataFrame({"barcode": lib})
    model = fit_base_mixture(spots, encoding=E, base_labels=labels, n_restarts=2)
    kw = dict(barcodes=barcodes, model=model, library_mismatches=2)
    both = decode_mixture(spots, library_decoys=decoys + estimation, **kw)
    with caplog.at_level(logging.WARNING, logger="scallops"):
        out = decode_mixture(
            spots,
            library_decoys=decoys,
            library_estimation_decoys=estimation + [lib[0], decoys[0]],
            **kw,
        )
    assert "Dropped 2 of 32 library_estimation_decoys" in caplog.text
    # same candidates, so the same calls; only the margin changes
    pd.testing.assert_series_equal(out["barcode"], both["barcode"])
    assert not out["barcode_match"][out["barcode"].isin(estimation)].any()
    est = out["barcode"].isin(estimation).to_numpy()
    assert est.any()
    # as decoys their reads had no library candidate as good; as targets, they
    # beat the competing decoys like library reads do
    assert (both["library_decoy_margin"].to_numpy()[est] < 0).all()
    assert (out["library_decoy_margin"].to_numpy()[est] > 0).all()
    lib_reads = out["barcode"].isin(lib).to_numpy()
    np.testing.assert_array_equal(
        out["library_decoy_margin"].to_numpy()[lib_reads] > 0,
        both["library_decoy_margin"].to_numpy()[lib_reads] > 0,
    )
    with pytest.raises(ValueError, match="needs library_decoys"):
        decode_mixture(spots, library_estimation_decoys=estimation, **kw)


def test_decoy_margin_thresholds():
    """The peak x margin grid counts exact library and held-out decoy matches,
    scales decoy matches by library over decoys, and the selection keeps the most
    estimated true matches within the rate's upper bound."""
    from scallops.cli.pooled_if_sbs import (
        _decoy_margin_thresholds,
        _select_decoy_margin,
    )

    library = [f"L{i}" for i in range(100)]
    decoys = [f"D{i}" for i in range(50)]  # scale 2
    rng = np.random.default_rng(0)
    # real reads: high margin; junk: low margin, hitting library and decoys alike
    real = pd.DataFrame(
        dict(
            barcode=rng.choice(library, 5000),
            peak=rng.uniform(10, 100, 5000),
            library_decoy_margin=rng.uniform(5, 30, 5000),
        )
    )
    junk_bc = rng.choice(library + decoys, 1500)
    junk = pd.DataFrame(
        dict(
            barcode=junk_bc,
            peak=rng.uniform(0, 100, 1500),
            library_decoy_margin=rng.uniform(-5, 4, 1500),
        )
    )
    other = pd.DataFrame(dict(barcode=["X"], peak=[50.0], library_decoy_margin=[1.0]))
    reads = pd.concat([real, junk, other], ignore_index=True)
    grid = _decoy_margin_thresholds(reads, library, decoys, peaks=[-np.inf, 50.0])
    assert len(grid) == 2 * 13
    row = grid[np.isneginf(grid.min_decoy_margin) & np.isneginf(grid.threshold)].iloc[0]
    n_decoy = int(np.isin(junk_bc, decoys).sum())
    assert row.library_matches == 5000 + (1500 - n_decoy)
    assert row.decoy_matches == n_decoy
    assert row.false_match_rate == pytest.approx(
        2 * n_decoy / row.library_matches, rel=1e-12
    )
    assert (grid.false_match_rate_upper >= grid.false_match_rate).all()
    # junk margins are below 4, so margin >= 4 is the lowest cut removing all of it
    # (higher cuts tie and lose to it); no peak cut is needed
    selected = _select_decoy_margin(grid, 0.01)
    assert selected.min_decoy_margin == 4 and np.isneginf(selected.threshold)
    assert selected.decoy_matches == 0 and selected.library_matches == 5000
    # nothing qualifies: None, with a warning
    assert _select_decoy_margin(grid, 1e-6) is None
    # default peak cuts: -inf and quantiles of the matched reads' peaks
    auto = _decoy_margin_thresholds(reads, library, decoys)
    peaks = np.sort(auto.threshold.unique())
    assert np.isneginf(peaks[0]) and peaks[-1] <= reads.peak.max()
    with pytest.raises(ValueError, match="No decoys"):
        _decoy_margin_thresholds(reads, library, [])


def test_decoy_margin_thresholds_q_mean():
    """With Q_mean cutoffs, junk with a low Q_mean at high peak and margin is removed
    by a Q_mean cut alone, which keeps the low-peak real reads a peak cut would
    lose."""
    from scallops.cli.pooled_if_sbs import (
        _decoy_margin_thresholds,
        _select_decoy_margin,
    )

    library = [f"L{i}" for i in range(100)]
    decoys = [f"D{i}" for i in range(50)]
    rng = np.random.default_rng(1)
    real = pd.DataFrame(
        dict(
            barcode=rng.choice(library, 5000),
            peak=rng.uniform(5, 100, 5000),
            library_decoy_margin=rng.uniform(0, 30, 5000),
            Q_mean=rng.uniform(25, 60, 5000),
        )
    )
    junk = pd.DataFrame(
        dict(
            barcode=rng.choice(library + decoys, 1500),
            peak=rng.uniform(20, 60, 1500),
            library_decoy_margin=rng.uniform(0, 30, 1500),
            Q_mean=rng.uniform(0, 12, 1500),
        )
    )
    reads = pd.concat([real, junk], ignore_index=True)
    no_q = _decoy_margin_thresholds(reads.drop(columns="Q_mean"), library, decoys)
    assert np.isneginf(no_q.min_q_mean).all()
    grid = _decoy_margin_thresholds(reads, library, decoys, q_means=[-np.inf, 15, 20])
    assert set(grid.min_q_mean) == {-np.inf, 15, 20}
    selected = _select_decoy_margin(grid, 0.01)
    # the lowest Q cut removing the junk, with no peak or margin cut
    assert selected.min_q_mean == 15
    assert np.isneginf(selected.threshold) and np.isneginf(selected.min_decoy_margin)
    assert selected.library_matches == 5000 and selected.decoy_matches == 0
    best_no_q = _select_decoy_margin(no_q, 0.01)
    assert best_no_q is None or best_no_q.library_matches < 5000


def test_thresholds_from_decoys_filter_thresholds():
    """Fixed filter cuts give one block per cut (-inf first), with NaN quantiles,
    and a cut that removes low-score junk lets the selection keep more matches."""
    from scallops.spots import select_threshold_from_decoys, thresholds_from_decoys

    rng = np.random.default_rng(3)
    bases = np.array(list("ACGT"))
    library = ["".join(rng.choice(bases, 10)) for _ in range(300)]
    real = pd.DataFrame(
        dict(
            barcode=rng.choice(library, 6000),
            peak=rng.uniform(5, 100, 6000),
            Q_mean=rng.uniform(25, 60, 6000),
        )
    )
    junk = pd.DataFrame(
        dict(
            barcode=["".join(rng.choice(bases, 10)) for _ in range(6000)],
            peak=rng.uniform(5, 60, 6000),
            Q_mean=rng.uniform(0, 12, 6000),
        )
    )
    reads = pd.concat([real, junk], ignore_index=True)
    grid = thresholds_from_decoys(
        reads, library, filter_column="Q_mean", filter_thresholds=[10, 20]
    )
    cuts = grid.filter_threshold.unique()
    assert np.isneginf(cuts[0]) and list(cuts[1:]) == [10, 20]
    assert grid.filter_quantile.isna().all()
    selected = select_threshold_from_decoys(grid, 0.01, criterion="overall")
    assert selected.filter_threshold == 20 and np.isneginf(selected.threshold)


def test_corrected_q_mean_cuts():
    """The Q_mean cutoff for decoded reads counts only reads decoding changed and
    keeps the most estimated true reads within the rate's upper bound."""
    from scallops.cli.pooled_if_sbs import (
        _corrected_q_mean_cuts,
        _select_corrected_q_mean,
    )

    library = [f"L{i}" for i in range(100)]
    decoys = [f"D{i}" for i in range(100)]  # scale 1
    rng = np.random.default_rng(2)
    real = pd.DataFrame(
        dict(
            barcode=rng.choice(library, 2000),
            barcode_uncorrected="X",
            Q_mean=rng.uniform(22, 50, 2000),
        )
    )
    junk = pd.DataFrame(
        dict(
            barcode=rng.choice(library + decoys, 2000),
            barcode_uncorrected="X",
            Q_mean=rng.uniform(0, 18, 2000),
        )
    )
    # exact calls (barcode_uncorrected NaN) are ignored, even at low Q_mean
    exact = pd.DataFrame(
        dict(barcode=library * 5, barcode_uncorrected=None, Q_mean=1.0)
    )
    reads = pd.concat([real, junk, exact], ignore_index=True)
    grid = _corrected_q_mean_cuts(reads, library, decoys, q_means=[-np.inf, 10, 20, 30])
    first = grid.iloc[0]
    n_junk_decoy = int(junk.barcode.isin(decoys).sum())
    assert first.library_matches == 2000 + (2000 - n_junk_decoy)
    assert first.decoy_matches == n_junk_decoy
    assert _select_corrected_q_mean(grid, 0.05) == 20
    # nothing qualifies: inf (decoded reads dropped), with a warning
    tight = _corrected_q_mean_cuts(reads, library, decoys, q_means=[-np.inf, 10])
    assert np.isposinf(_select_corrected_q_mean(tight, 0.05))
    # no decoded library reads: no cutoff
    assert np.isneginf(
        _select_corrected_q_mean(_corrected_q_mean_cuts(exact, library, decoys), 0.05)
    )


@pytest.mark.parametrize(
    "method, outcome", [("likelihood", None), ("hamming", "needs")]
)
def test_no_likelihood_correction_checked(method, outcome):
    """--no-likelihood-correction needs likelihood decoding."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks="auto",
        threshold_peaks_method=None,
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        decoy_threshold_reads=None,
        mismatch_method=method,
        n_mismatches=1,
        likelihood_decoys=None,
        hotspot_factor=None,
        likelihood_estimation_decoys=None,
        min_decoy_margin=None,
        min_q_mean=None,
        max_false_match_rate_corrected=None,
        no_likelihood_correction=True,
    )
    if outcome is None:
        _check_decoy_options(arguments)
    else:
        with pytest.raises(ValueError, match=outcome):
            _check_decoy_options(arguments)


@pytest.mark.parametrize(
    "q_mean, margin, method, threshold_peaks, outcome",
    [
        ("auto", "auto", "likelihood", "auto", None),
        ("auto", 4.0, "likelihood", "auto", "needs --min-decoy-margin auto"),
        ("auto", None, "likelihood", "auto", "needs --min-decoy-margin auto"),
        # the decoy path without likelihood decoding
        ("auto", None, "hamming", "auto", None),
        ("auto", None, "hamming", "40", "needs --min-decoy-margin auto"),
    ],
)
def test_min_q_mean_checked(q_mean, margin, method, threshold_peaks, outcome):
    """--min-q-mean auto needs --min-decoy-margin auto, or --threshold-peaks auto
    with the decoy method."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks=threshold_peaks,
        threshold_peaks_method=None,
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        decoy_threshold_reads=None,
        mismatch_method=method,
        n_mismatches=1 if method == "likelihood" else None,
        likelihood_decoys=None,
        hotspot_factor=None,
        likelihood_estimation_decoys=None,
        min_decoy_margin=margin,
        min_q_mean=q_mean,
        max_false_match_rate_corrected=None,
    )
    if outcome is None:
        _check_decoy_options(arguments)
    else:
        with pytest.raises(ValueError, match=outcome):
            _check_decoy_options(arguments)


@pytest.mark.parametrize(
    "decoder, q_mean, margin, method, threshold_peaks, criterion, expected",
    [
        # mixture: Q search on by default wherever it applies
        ("mixture", None, None, None, "auto", None, ("auto", "overall")),
        ("mixture", None, "auto", "likelihood", "auto", None, ("auto", None)),
        ("mixture", None, None, "likelihood", "auto", None, (None, None)),
        ("mixture", None, None, None, "40", None, (None, None)),
        ("mixture", "none", None, None, "auto", None, (None, None)),
        ("mixture", None, None, None, "auto", "local", ("auto", "local")),
        # other decoders keep the old defaults
        ("se", None, None, None, "auto", None, (None, None)),
        ("max", None, None, None, "auto", None, (None, None)),
    ],
)
def test_resolve_mixture_defaults(
    decoder, q_mean, margin, method, threshold_peaks, criterion, expected
):
    from scallops.cli.pooled_if_sbs import _resolve_mixture_defaults

    arguments = argparse.Namespace(
        threshold_peaks=threshold_peaks,
        threshold_peaks_method=None,
        decoder=decoder,
        false_match_rate_criterion=criterion,
        mismatch_method=method,
        n_mismatches=1 if method == "likelihood" else None,
        min_decoy_margin=margin,
        min_q_mean=q_mean,
    )
    _resolve_mixture_defaults(arguments)
    assert (arguments.min_q_mean, arguments.false_match_rate_criterion) == expected


@pytest.mark.parametrize(
    "margin, likelihood, threshold_peaks, outcome",
    [
        ("auto", True, "auto", None),
        (6.0, True, "auto", None),
        ("auto", True, "40", None),
        ("auto", True, "none", None),
        ("auto", True, "peak > 10", "needs --threshold-peaks"),
        ("auto", False, "auto", "needs --decoder mixture"),
        (4.0, False, "auto", "needs --decoder mixture"),
    ],
)
def test_min_decoy_margin_checked(margin, likelihood, threshold_peaks, outcome):
    """--min-decoy-margin needs likelihood decoding, and auto a peak threshold it
    can search or fix."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks=threshold_peaks,
        threshold_peaks_method=None,
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        decoy_threshold_reads=None,
        mismatch_method="likelihood" if likelihood else "hamming",
        n_mismatches=2 if likelihood else 1,
        likelihood_decoys=None,
        hotspot_factor=None,
        likelihood_estimation_decoys=None,
        min_decoy_margin=margin,
    )
    if outcome is None:
        _check_decoy_options(arguments)
    else:
        with pytest.raises(ValueError, match=outcome):
            _check_decoy_options(arguments)


def test_min_decoy_margin_parser():
    from scallops.cli.pooled_if_sbs_main import _min_decoy_margin

    assert _min_decoy_margin("auto") == "auto"
    assert _min_decoy_margin(" AUTO ") == "auto"
    assert _min_decoy_margin("6") == 6.0
    assert _min_decoy_margin("-1.5") == -1.5
    for bad in ("inf", "nan", "x"):
        with pytest.raises(argparse.ArgumentTypeError):
            _min_decoy_margin(bad)


def test_decode_mixture_library_mismatches_errors():
    E, labels = np.eye(4, dtype=int), list("GTAC")
    spots, truth = _simulate_spots(E, labels, n=200, seed=1)
    model = fit_base_mixture(spots, encoding=E, base_labels=labels, n_iter=5)
    with pytest.raises(ValueError, match="needs barcodes"):
        decode_mixture(spots, model=model, library_mismatches=1)
    barcodes = pd.DataFrame({"barcode": ["".join(r) for r in truth]})
    with pytest.raises(ValueError, match="1 or 2"):
        decode_mixture(spots, barcodes=barcodes, model=model, library_mismatches=3)
    # no library barcode survives: wrong length or other bases
    short = pd.DataFrame({"barcode": [b[:-1] for b in barcodes["barcode"]]})
    with pytest.raises(ValueError, match="no library barcode"):
        decode_mixture(spots, barcodes=short, model=model, library_mismatches=1)
    with pytest.raises(ValueError, match="no library barcode"):
        decode_mixture(
            spots,
            barcodes=pd.DataFrame({"barcode": ["N" * spots.sizes["t"]]}),
            model=model,
            library_mismatches=1,
            library_decoys=list(barcodes["barcode"][:5]),
        )


@pytest.mark.parametrize(
    "decoder, n_mismatches, error",
    [
        ("mixture", 1, None),
        ("mixture", 2, None),
        ("max", 2, "--decoder mixture"),
        ("mixture", 3, "1 or 2"),
        ("mixture", None, "1 or 2"),
        ("mixture", 0, "1 or 2"),
    ],
)
def test_check_likelihood_options(decoder, n_mismatches, error):
    from scallops.cli.pooled_if_sbs import _check_likelihood_options

    if error is None:
        _check_likelihood_options(decoder, n_mismatches)
    else:
        with pytest.raises(ValueError, match=error):
            _check_likelihood_options(decoder, n_mismatches)


def test_em_posterior_signal_parallel_matches_serial(monkeypatch):
    """Per-read posteriors and levels computed on blocks of reads in parallel match
    a single pass, as is decode_mixture's calling."""
    import scallops.reads as reads

    E, labels = np.eye(4, dtype=int), list("GTAC")
    spots, _ = _simulate_spots(E, labels, n=1500, seed=2)
    model = fit_base_mixture(spots, encoding=E, base_labels=labels, n_restarts=2)
    x = reads._em_correct(spots.values, model).astype(np.float32)
    serial = reads._em_posterior_signal(x, model, model["n_rescale"], n_threads=1)
    monkeypatch.setattr(reads, "_EM_BLOCK_READS", 200)
    parallel = reads._em_posterior_signal(x, model, model["n_rescale"], n_threads=4)
    # BLAS may pick a different kernel for the shorter last block, so results can
    # differ at float32 rounding
    for a, b in zip(serial, parallel):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
    one = decode_mixture(spots, model=model, n_threads=1)
    four = decode_mixture(spots, model=model, n_threads=4)
    pd.testing.assert_frame_equal(one, four)


def test_run_quick_fits_shares_slots():
    """Quick fits and the EM blocks they spread over never run on more threads
    than there are slots, and results keep their order."""
    import threading
    import time

    from scallops import reads as R

    lock = threading.Lock()
    active = [0, 0]  # current, peak

    def block(i):
        with lock:
            active[0] += 1
            active[1] = max(active[1], active[0])
        time.sleep(0.002)
        with lock:
            active[0] -= 1
        return i

    def fit(k, n_threads):
        return R._em_parallel(lambda i: block(k * 100 + i), range(12), n_threads)

    out = R._run_quick_fits(fit, list(range(7)), 3)
    assert out == [[k * 100 + i for i in range(12)] for k in range(7)]
    assert active[1] <= 3

    def bad(i):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        R._run_quick_fits(lambda k, n: R._em_parallel(bad, range(4), n), [0, 1], 2)


def test_fit_auto_guarded_nonpositive_scores(monkeypatch, caplog):
    """When no candidate scored above 0, the first fit is kept with a warning
    rather than accepted as uncollapsed or refit at other quantiles; a final
    fit scoring 0 or less after a positive candidate counts as collapsed."""
    import scallops.reads as reads

    fitted = []
    finals = {0.9: (5, 10), 0.5: (100, 0)}

    def fake_fit(spots, **kw):
        fitted.append(kw["fit_peak_quantile"])
        return {"q": kw["fit_peak_quantile"]}

    monkeypatch.setattr(reads, "fit_base_mixture", fake_fit)
    monkeypatch.setattr(
        reads, "_auto_score", lambda context, model, n_threads=1: finals[model["q"]]
    )
    context = {"order": [0.9, 0.5], "ratio": 1.0}
    with caplog.at_level("WARNING", logger="scallops"):
        model = reads._fit_auto_guarded(None, {}, {}, {0.9: -20.0, 0.5: -30.0}, context)
    assert fitted == [0.9] and model["fit_peak_quantile_collapsed"] == []
    assert "more often than decoys" in caplog.text

    # positive candidate, final at -5 (>= 0.5 * a negative would pass): refit
    fitted.clear()
    model = reads._fit_auto_guarded(None, {}, {}, {0.9: 10.0, 0.5: 8.0}, context)
    assert fitted == [0.9, 0.5] and model["fit_peak_quantile_collapsed"] == [0.9]


def test_score_targets_drops_other_lengths():
    from scallops.reads import _score_targets

    out = _score_targets(["ACGT", "ACG", "ACGT", "TTTT", "ACGTA"], 4)
    assert list(out) == ["ACGT", "TTTT"]


@pytest.mark.parametrize("value", ["nan,0.01", "0.01,inf", "-inf,0"])
def test_mixture_phasing_rejects_non_finite(value):
    import argparse

    from scallops.cli.pooled_if_sbs_main import _mixture_phasing

    with pytest.raises(argparse.ArgumentTypeError, match="finite"):
        _mixture_phasing(value)


def test_hotspot_barcodes():
    """Barcodes, library or decoy, with far more decoded reads than their exact
    matches predict are hotspots; others are not."""
    from scallops.cli.pooled_if_sbs import _hotspot_barcodes

    def reads_of(barcode, n_exact, n_decoded):
        return [(barcode, None)] * n_exact + [(barcode, "NNNN")] * n_decoded

    rows = (
        reads_of("AAAA", 100, 40)  # abundant guide: decoded reads as expected
        + reads_of("CCCC", 2, 60)  # near a junk read
        + reads_of("GGGG", 50, 15)
        + reads_of("TTTT", 0, 500)  # decoy near a junk read
        # decoy with no more decoded reads than a typical library barcode could
        # hide: its own (zero) exact matches would make it a hotspot
        + reads_of("ACAC", 0, 25)
        + reads_of("CACA", 0, 5)  # decoy, few reads
    )
    reads = pd.DataFrame(rows, columns=["barcode", "barcode_uncorrected"])
    library = ["AAAA", "CCCC", "GGGG"]
    # decoys are held to the median library barcode's 50 exact matches
    assert _hotspot_barcodes(reads, library, 10) == {"CCCC", "TTTT"}
    assert _hotspot_barcodes(reads, library, 10, min_reads=100) == {"TTTT"}
    assert _hotspot_barcodes(reads, library, 100) == set()
    # no exact library matches: nothing to compare with
    assert (
        _hotspot_barcodes(reads[reads.barcode_uncorrected.notna()], library, 10)
        == set()
    )


def test_hotspot_barcodes_uniform_junk_keeps_decoy_estimate():
    """Junk decoded evenly to library barcodes and decoys makes no hotspots, so the
    decoy estimate of the false share of decoded reads is unchanged; holding decoys
    to their own (near zero) exact matches made nearly every decoy a hotspot."""
    from scallops.cli.pooled_if_sbs import (
        _hotspot_barcodes,
        _likelihood_false_match_rates,
    )

    rng = np.random.default_rng(0)
    n = 200
    library = [f"L{i:03d}" for i in range(n)]
    decoys = [f"D{i:03d}" for i in range(n)]
    junk = 60  # decoded junk reads per barcode, library or decoy
    exact = np.concatenate([rng.poisson(1000, n), rng.poisson(junk / 30, n)])
    decoded = np.concatenate(
        [rng.poisson(300, n) + rng.poisson(junk, n), rng.poisson(junk, n)]
    )
    barcodes = np.array(library + decoys)
    reads = pd.DataFrame(
        dict(
            barcode=np.concatenate(
                [np.repeat(barcodes, exact), np.repeat(barcodes, decoded)]
            ),
            barcode_uncorrected=[None] * int(exact.sum())
            + ["NNNN"] * int(decoded.sum()),
        )
    )
    assert _hotspot_barcodes(reads, library, 10) == set()
    rate = _likelihood_false_match_rates(reads, library, decoys, 0.0)[
        "false_match_rate_corrected"
    ]
    true_rate = junk / (300 + junk)
    assert rate == pytest.approx(true_rate, abs=0.01)


def test_hotspots_counts():
    """Hotspots, library and decoy, with their decoded reads counted apart."""
    from scallops.cli.pooled_if_sbs import _hotspots

    def reads_of(barcode, n_exact, n_decoded):
        return [(barcode, None)] * n_exact + [(barcode, "NNNN")] * n_decoded

    reads = pd.DataFrame(
        reads_of("AAAA", 100, 40)
        + reads_of("CCCC", 2, 60)
        + reads_of("GGGG", 50, 15)
        + reads_of("TTTT", 0, 500)
        + reads_of("ACAC", 0, 5),
        columns=["barcode", "barcode_uncorrected"],
    )
    hot, counts = _hotspots(reads, ["AAAA", "CCCC", "GGGG"], 10)
    assert hot == {"CCCC", "TTTT"}
    assert counts == dict(
        n_hotspot_library=1,
        n_hotspot_reads=60,
        n_hotspot_decoys=1,
        n_hotspot_decoy_reads=500,
        n_decoded=115,
    )


def test_hot_decoys_near_abundant():
    """A hot decoy is flagged only next to a guide whose expected decoded reads
    could explain it; junk-read decoys and decoys far from it are not."""
    from scallops.cli.pooled_if_sbs import _hot_decoys_near_abundant

    def reads_of(barcode, n_exact, n_decoded):
        return [(barcode, None)] * n_exact + [(barcode, "NNNN")] * n_decoded

    library = ["AAAA", "CCCC", "GGGG", "TTTT"]
    reads = pd.DataFrame(
        reads_of("AAAA", 10000, 3000)  # abundant guide
        + reads_of("CCCC", 100, 30)
        + reads_of("GGGG", 100, 30)
        + reads_of("TTTT", 100, 30)
        + reads_of("AAAC", 0, 25)  # decoy next to the abundant guide
        + reads_of("CCCA", 0, 60)  # decoy next to a guide too small to explain it
        + reads_of("ACGT", 0, 40),  # decoy far from every guide
        columns=["barcode", "barcode_uncorrected"],
    )
    hot = {"AAAC", "CCCA", "ACGT"}
    assert _hot_decoys_near_abundant(reads, library, hot, 1) == [
        ("AAAC", "AAAA", 10000)
    ]
    # library hotspots are not decoys
    assert _hot_decoys_near_abundant(reads, library, {"CCCC"}, 1) == []
    assert _hot_decoys_near_abundant(reads, library, set(), 1) == []


@pytest.mark.parametrize("use_dask", [False, True])
def test_mark_hotspots(use_dask):
    """Only decoded reads of hotspot barcodes are marked, in pandas and dask."""
    import dask.dataframe as dd

    from scallops.cli.pooled_if_sbs import _mark_hotspots

    reads = pd.DataFrame(
        {
            "barcode": ["AAAA", "AAAA", "CCCC", "CCCC"],
            "barcode_uncorrected": [None, "AAAT", None, "CCCA"],
        }
    )
    if use_dask:
        reads = dd.from_pandas(reads, npartitions=2)
    marked = _mark_hotspots(reads, {"AAAA"})
    if use_dask:
        marked = marked.compute()
    assert marked["hotspot"].tolist() == [False, True, False, False]
    assert len(marked.query("~hotspot")) == 3


@pytest.mark.parametrize(
    "mismatch_method, n_mismatches, factor, outcome",
    [
        ("likelihood", 2, 10.0, None),
        ("hamming", 1, 10.0, "only applies"),
        (None, None, 10.0, "only applies"),
        ("likelihood", 2, 0.0, None),
        ("likelihood", 2, 1.0, None),
        ("likelihood", 2, -1.0, ValueError),
        ("likelihood", 2, 0.5, ValueError),
        ("likelihood", 2, float("nan"), ValueError),
        ("likelihood", 2, float("inf"), ValueError),
        # invalid even where the option does not apply (else ignored, then a crash)
        ("hamming", 1, -1.0, ValueError),
    ],
)
def test_hotspot_factor_checked(caplog, mismatch_method, n_mismatches, factor, outcome):
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks="auto",
        threshold_peaks_method=None,
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        decoy_threshold_reads=None,
        mismatch_method=mismatch_method,
        n_mismatches=n_mismatches,
        likelihood_decoys=None,
        hotspot_factor=factor,
    )
    if outcome is ValueError:
        with pytest.raises(ValueError, match="at least 1"):
            _check_decoy_options(arguments)
        return
    with caplog.at_level("WARNING", logger="scallops"):
        _check_decoy_options(arguments)
    if outcome:
        assert "--hotspot-factor only applies" in caplog.text
    else:
        assert "--hotspot-factor" not in caplog.text


def test_read_decoys(tmp_path):
    """Decoys from a CSV with the barcode column (or ``barcode``), or one per line
    without a header; duplicates and blanks dropped."""
    from scallops.cli.pooled_if_sbs import _read_decoys

    (tmp_path / "plain.txt").write_text("ACGT\nTTGA\nACGT\n\n")
    assert list(_read_decoys(str(tmp_path / "plain.txt"))) == ["ACGT", "TTGA"]
    pd.DataFrame({"gene": ["x", "y"], "barcode": ["ACGT", "TTGA"]}).to_csv(
        tmp_path / "default.csv", index=False
    )
    assert list(_read_decoys(str(tmp_path / "default.csv"))) == ["ACGT", "TTGA"]
    pd.DataFrame({"gene": ["x"], "seq": ["GGGA"]}).to_csv(
        tmp_path / "custom.csv", index=False
    )
    assert list(_read_decoys(str(tmp_path / "custom.csv"), "seq")) == ["GGGA"]
    with pytest.raises(ValueError, match="no 'barcode' column"):
        _read_decoys(str(tmp_path / "custom.csv"))
    with pytest.raises(ValueError, match="is not a file"):
        _read_decoys(str(tmp_path / "missing.txt"))
    # remote files (any fsspec URL, as for --barcodes)
    import fsspec

    with fsspec.open("memory://decoys/remote.csv", "w") as f:
        f.write("barcode\nACGT\nTTGA\n")
    assert list(_read_decoys("memory://decoys/remote.csv")) == ["ACGT", "TTGA"]
    with pytest.raises(ValueError, match="is not a file"):
        _read_decoys("memory://decoys/missing.csv")


def test_check_decoys():
    """Precomputed decoys must match the library's length and letters and not be
    library barcodes."""
    from scallops.cli.pooled_if_sbs import _check_decoys

    library = np.array(["ACGT", "CCGA"], dtype=object)
    assert list(_check_decoys(["TTTT", "GGGA", "TTTT"], library, "x")) == [
        "GGGA",
        "TTTT",
    ]
    with pytest.raises(ValueError, match="not 4 long"):
        _check_decoys(["TTT"], library, "x")
    with pytest.raises(ValueError, match="letters outside"):
        _check_decoys(["TTTN"], library, "x")
    with pytest.raises(ValueError, match="are library barcodes"):
        _check_decoys(["ACGT", "TTTT"], library, "x")
    with pytest.raises(ValueError, match="no decoys"):
        _check_decoys([], library, "x")


def test_likelihood_decoys(tmp_path):
    """far, spaced, a file or a sequence of decoys, each named in the metadata;
    anything else is an error, not far decoys."""
    from scallops.cli.pooled_if_sbs import _likelihood_decoys

    rng = np.random.default_rng(0)
    library = np.unique(
        ["".join(rng.choice(list("ACGT"), 8)) for _ in range(300)]
    ).astype(object)
    decoys, name = _likelihood_decoys("far", library, 2)
    assert name == "_default_decoys(library, 2, 0)" and len(decoys)
    decoys, name = _likelihood_decoys("spaced", library, 2)
    assert name == "_spaced_decoys(library, 0)" and len(decoys)
    path = tmp_path / "decoys.txt"
    path.write_text("\n".join(decoys[:50]))
    from_file, name = _likelihood_decoys(str(path), library, 2)
    assert name == str(path) and sorted(from_file) == sorted(decoys[:50])
    given, name = _likelihood_decoys(list(decoys[:10]), library, 2)
    assert name == "10 decoys given" and len(given) == 10
    with pytest.raises(ValueError, match="is not a file"):
        _likelihood_decoys("Spaced", library, 2)
    # a library that fills its sequence space leaves no room for spaced decoys:
    # far decoys (here none either), named as such
    from itertools import product

    full = np.array(["".join(p) for p in product("ACGT", repeat=3)], dtype=object)
    decoys, name = _likelihood_decoys("spaced", full, 1)
    assert name == "_default_decoys(library, 1, 0)"


@pytest.mark.parametrize(
    "exists, likelihood, outcome",
    [
        (True, True, None),
        (False, True, ValueError),
        (False, False, "only applies"),
    ],
)
def test_likelihood_decoys_file_checked(tmp_path, caplog, exists, likelihood, outcome):
    """--likelihood-decoys FILE must exist when it applies; ignored otherwise."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    path = tmp_path / "decoys.txt"
    if exists:
        path.write_text("ACGT\n")
    arguments = argparse.Namespace(
        threshold_peaks="auto",
        threshold_peaks_method=None,
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        decoy_threshold_reads=None,
        mismatch_method="likelihood" if likelihood else "hamming",
        n_mismatches=2 if likelihood else 1,
        likelihood_decoys=str(path),
        hotspot_factor=None,
    )
    if outcome is ValueError:
        with pytest.raises(ValueError, match="is not a file"):
            _check_decoy_options(arguments)
        return
    with caplog.at_level("WARNING", logger="scallops"):
        _check_decoy_options(arguments)
    assert ("--likelihood-decoys only applies" in caplog.text) == bool(outcome)


def test_estimation_decoys(tmp_path):
    """Estimation decoys: a fixed quarter of the spaced decoys, a file or a sequence
    used as given; None when the library leaves no room for spaced decoys."""
    from itertools import product

    from scallops.cli.pooled_if_sbs import _estimation_decoys
    from scallops.spots import _spaced_decoys

    rng = np.random.default_rng(0)
    library = np.unique(
        ["".join(rng.choice(list("ACGT"), 8)) for _ in range(400)]
    ).astype(object)
    decoys, name = _estimation_decoys("spaced", library)
    spaced = _spaced_decoys(library, 0)
    assert len(decoys) == round(0.25 * len(spaced)) and set(decoys) <= set(spaced)
    assert name == "_spaced_decoys(library, 0), 25% (seed 0)"
    assert (decoys == _estimation_decoys("spaced", library)[0]).all()
    path = tmp_path / "est.txt"
    path.write_text("\n".join(spaced[:7]))
    from_file, name = _estimation_decoys(str(path), library)
    assert name == str(path) and len(from_file) == 7
    given, name = _estimation_decoys(list(spaced[:3]), library)
    assert name == "3 decoys given" and len(given) == 3
    full = np.array(["".join(p) for p in product("ACGT", repeat=3)], dtype=object)
    assert _estimation_decoys("spaced", full) is None


@pytest.mark.parametrize(
    "value, likelihood, outcome",
    [
        ("spaced", True, None),
        ("spaced", False, "only applies"),
        ("missing.txt", True, ValueError),
    ],
)
def test_estimation_decoys_checked(tmp_path, caplog, value, likelihood, outcome):
    """--likelihood-estimation-decoys: spaced or an existing file, with likelihood."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks="auto",
        threshold_peaks_method=None,
        decoder="mixture",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        decoy_threshold_reads=None,
        mismatch_method="likelihood" if likelihood else "hamming",
        n_mismatches=2 if likelihood else 1,
        likelihood_decoys=None,
        hotspot_factor=None,
        likelihood_estimation_decoys=value
        if value == "spaced"
        else str(tmp_path / value),
    )
    if outcome is ValueError:
        with pytest.raises(ValueError, match="is not a file"):
            _check_decoy_options(arguments)
        return
    with caplog.at_level("WARNING", logger="scallops"):
        _check_decoy_options(arguments)
    assert ("--likelihood-estimation-decoys only applies" in caplog.text) == bool(
        outcome
    )


def test_likelihood_false_match_rates():
    """Reads decoded to decoys estimate the false share of reads decoded to the
    library (scaled by library over decoys); combined with the exact matches'
    rate for all library matches kept."""
    from scallops.cli.pooled_if_sbs import _likelihood_false_match_rates

    library = ["AAAA", "CCCC", "GGGG", "TTTT"]
    decoys = ["ACAC", "GTGT"]  # half as many: each decoy match counts twice
    reads = pd.DataFrame(
        {
            "barcode": ["AAAA"] * 80 + ["CCCC"] * 20 + ["ACAC"] * 5 + ["ACGT"] * 3,
            "barcode_uncorrected": [np.nan] * 80
            + ["CCCA"] * 20
            + ["ACAA"] * 5
            + [np.nan] * 3,
        }
    )
    rates = _likelihood_false_match_rates(reads, library, decoys, 0.05)
    assert rates["n_corrected"] == 20 and rates["n_corrected_decoy"] == 5
    assert rates["n_exact"] == 80
    assert rates["false_match_rate_corrected"] == pytest.approx(10 / 20)
    assert rates["false_match_rate_kept"] == pytest.approx((0.05 * 80 + 10) / 100)

    # nothing decoded to the library: no rate for corrected reads
    rates = _likelihood_false_match_rates(reads.iloc[:80], library, decoys, 0.05)
    assert np.isnan(rates["false_match_rate_corrected"])
    assert rates["false_match_rate_kept"] == pytest.approx(0.05)
    # the exact matches' rate is unknown: neither is the combined rate
    rates = _likelihood_false_match_rates(reads, library, decoys, np.nan)
    assert np.isnan(rates["false_match_rate_kept"])
    # more decoy matches than library ones: capped at 1
    rates = _likelihood_false_match_rates(reads.iloc[98:], library, decoys, 0.0)
    assert rates["n_corrected"] == 2 and rates["false_match_rate_corrected"] == 1.0
    # no decoys: no estimate for decoded reads, nor for all kept reads
    rates = _likelihood_false_match_rates(reads, library, [], 0.05)
    assert np.isnan(rates["false_match_rate_corrected"])
    assert np.isnan(rates["false_match_rate_kept"])
    # ... unless nothing was decoded to the library
    rates = _likelihood_false_match_rates(reads.iloc[:80], library, [], 0.05)
    assert rates["false_match_rate_kept"] == pytest.approx(0.05)


@pytest.mark.parametrize("n_mismatches, warned", [(None, True), (0, True), (1, False)])
def test_check_decoy_options_mismatch_method_ignored(caplog, n_mismatches, warned):
    """--mismatch-method without --mismatches is ignored with a warning."""
    from scallops.cli.pooled_if_sbs import _check_decoy_options

    arguments = argparse.Namespace(
        threshold_peaks="auto",
        threshold_peaks_method="decoy",
        decoder="max",
        false_match_rate_criterion=None,
        max_false_match_rate=None,
        n_mismatches=n_mismatches,
        decoy_threshold_reads=None,
        mismatch_method="hamming",
    )
    with caplog.at_level("WARNING", logger="scallops"):
        _check_decoy_options(arguments)
    assert ("--mismatch-method hamming only applies" in caplog.text) == warned


def test_decodable_library():
    """Only barcodes as long as the reads and made of the labels (any case) are
    decoded to, as in decode_mixture."""
    from scallops.cli.pooled_if_sbs import _decodable_library

    out = _decodable_library(["ACGT", "acgt", "ACGN", "ACG", "ACGT"], list("GTAC"), 4)
    assert list(out) == ["ACGT", "acgt"]
    # labels differing only in case are matched exactly
    out = _decodable_library(["Aa", "AA", "aa"], ["A", "a"], 2)
    assert list(out) == ["AA", "Aa", "aa"]
    out = _decodable_library(["AB"], ["A", "a"], 2)
    assert len(out) == 0


def test_fit_auto_guarded_all_collapsed(monkeypatch, caplog):
    """When all three fits collapse, the last is kept and not listed as
    collapsed."""
    import scallops.reads as reads

    monkeypatch.setattr(
        reads, "fit_base_mixture", lambda spots, **kw: {"q": kw["fit_peak_quantile"]}
    )
    monkeypatch.setattr(
        reads, "_auto_score", lambda context, model, n_threads=1: (0, 0)
    )
    context = {"order": [0.9, 0.5, 0.2, 0.0], "ratio": 1.0}
    scores = {0.9: 100.0, 0.5: 90.0, 0.2: 80.0, 0.0: 70.0}
    with caplog.at_level("WARNING", logger="scallops"):
        model = reads._fit_auto_guarded(None, {}, {}, scores, context)
    assert "all collapsed" in caplog.text
    assert model["fit_peak_quantile"] == 0.2
    assert model["fit_peak_quantile_collapsed"] == [0.9, 0.5]


@pytest.mark.parametrize(
    "decoder, method, ok",
    [("mixture", None, True), ("mixture", "quality", False), ("max", None, False)],
)
def test_reads_pipeline_min_q_mean_needs_decoy_method(decoder, method, ok):
    """reads_pipeline rejects min_q_mean='auto' when threshold_peaks='auto' is not
    chosen by the decoy method, since the Q_mean grid would never run."""
    from scallops.cli.pooled_if_sbs import reads_pipeline

    kwargs = dict(
        image_key="x",
        spots_root=None,
        label_groups=[],
        barcodes_file="missing.csv",
        file_separator="/",
        threshold_peaks="auto",
        threshold_peaks_crosstalk_correction=None,
        output_dir="out",
        save_keys=[],
        crosstalk_correction_method="none",
        crosstalk_correction_by_t=False,
        crosstalk_correction_method_args={},
        bases=list("GTAC"),
        label_name="cell",
        decoder=decoder,
        threshold_peaks_method=method,
        min_q_mean="auto",
    )
    if ok:
        # passes validation (and may fail later on the missing inputs)
        try:
            reads_pipeline(**kwargs)
        except Exception as e:
            assert "min_q_mean" not in str(e)
    else:
        with pytest.raises(ValueError, match="min_q_mean='auto' needs"):
            reads_pipeline(**kwargs)
