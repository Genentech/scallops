import argparse
import itertools
from types import SimpleNamespace

import dask.array as da
import dask.config
import dask.dataframe as dd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from scipy.stats import chi2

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
    select_threshold_from_decoys,
    std,
    thresholds_from_decoys,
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
def test_thresholds_from_decoys_single_barcode():
    """With a one-barcode library, the decoy estimate counts library matches as the
    pipeline does, corrections included."""
    rng = np.random.default_rng(0)
    library = np.array(["ACGTACGTAC"])
    reads = _random_barcodes(rng, 2000, 10)
    chars = np.array([list(library[0])] * 200)
    chars[np.arange(200), rng.integers(0, 10, 200)] = rng.choice(list("ACGT"), 200)
    reads = np.concatenate([reads, ["".join(c) for c in chars]])
    df = pd.DataFrame({"barcode": reads, "peak": rng.random(len(reads))})
    expected = correct_mismatches(
        df, pd.DataFrame({"barcode": library}), n_mismatches=1
    )["barcode_match"].sum()
    # one barcode has no permutations to make decoys from, so give some
    decoys = ["TTGGCCAATT", "GATCGATCGA", "CCAATTGGCA"]
    thresholds = thresholds_from_decoys(df, library, decoys=decoys, n_mismatches=1)
    assert expected > 200 * 0.7  # most reads with an error are corrected
    assert thresholds["library_matches"].iloc[0] == expected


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


@pytest.mark.basecalls
def test_peak_thresholds_from_reads():
    df = pd.read_csv(f"{DATA_DIR}/process_fig4/10X_A1_Tile-102.reads.csv")
    df["Q_mean"] = df["Q_min"].apply(lambda p: -10 * np.log10(p + 1e-6))
    df_cutoff = peak_thresholds_from_reads(df)
    cutoff = df_cutoff.iloc[0]["threshold"]
    assert abs(cutoff - 50) < 1


@pytest.mark.basecalls
@pytest.mark.parametrize(
    "Q_mean,warns", [(0.0, True), (100.0, True), (np.arange(100.0) + 11, False)]
)
def test_peak_thresholds_from_reads_good_share_warning(caplog, Q_mean, warns):
    df = pd.DataFrame({"peak": np.arange(100.0), "Q_mean": Q_mean})
    with caplog.at_level("WARNING", logger="scallops"):
        peak_thresholds_from_reads(df)
    assert ("cannot separate good from bad reads" in caplog.text) == warns


def _random_barcodes(rng, n, length):
    return np.array(["".join(b) for b in rng.choice(list("ACGT"), size=(n, length))])


def _reads_with_noise(rng, library, n_real, n_noise, error_rate=0.0):
    """Real reads of library barcodes (bright) plus noise spots with random
    sequences whose peaks overlap the real reads' low end."""
    length = len(library[0])
    real = rng.choice(library, n_real)
    if error_rate > 0:
        chars = np.array([list(b) for b in real])
        errors = rng.random(chars.shape) < error_rate
        chars[errors] = rng.choice(list("ACGT"), errors.sum())
        real = np.array(["".join(c) for c in chars])
    df = pd.DataFrame(
        {
            "barcode": np.concatenate([real, _random_barcodes(rng, n_noise, length)]),
            "peak": np.concatenate(
                [rng.uniform(40, 1000, n_real), rng.exponential(20, n_noise)]
            ),
            "noise": np.repeat([False, True], [n_real, n_noise]),
        }
    )
    return df


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_thresholds_from_decoys(n_mismatches):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000, error_rate=0.01)
    thresholds = thresholds_from_decoys(df, library, n_mismatches=n_mismatches)
    assert thresholds["threshold"].is_monotonic_increasing
    best = select_threshold_from_decoys(
        thresholds, max_false_match_rate=0.01, criterion="overall"
    )
    assert best is not None
    assert best["false_match_rate_upper"] <= 0.01
    assert (
        thresholds["false_match_rate_upper"] >= thresholds["false_match_rate"]
    ).all()
    # the estimate agrees with the true share of library matches from noise spots
    match = df["barcode"].isin(library)
    if n_mismatches > 0:
        match = correct_mismatches(
            df, pd.DataFrame({"barcode": library}), n_mismatches=n_mismatches
        )["barcode_match"]
    for _, row in thresholds.iloc[::40].iterrows():
        kept = (df["peak"] > row["threshold"]) & match
        true_rate = df.loc[kept, "noise"].mean()
        assert row["library_matches"] == kept.sum()
        assert abs(row["false_match_rate"] - true_rate) < max(0.5 * true_rate, 0.002)
    # the lowest threshold reaching the target is selected
    ok = thresholds["false_match_rate_upper"] <= 0.01
    assert best["threshold"] == thresholds.loc[ok, "threshold"].min()


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_thresholds_from_decoys_dask(n_mismatches):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = _reads_with_noise(rng, library, 5_000, 20_000, error_rate=0.01)
    expected = thresholds_from_decoys(df, library, n_mismatches=n_mismatches)
    actual = thresholds_from_decoys(
        dd.from_pandas(df, npartitions=4), library, n_mismatches=n_mismatches
    )
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
def test_thresholds_from_decoys_more_decoys_without_correction():
    """Without mismatch correction, the default makes 10 times as many decoys as
    library barcodes, giving about 10 times as many decoy matches, the same estimate,
    and a tighter upper bound than as many decoys as library barcodes."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    default = thresholds_from_decoys(df, library).iloc[0]
    few = thresholds_from_decoys(df, library, decoys=make_decoy_barcodes(library)).iloc[
        0
    ]
    assert default["decoy_matches"] > 7 * few["decoy_matches"]
    assert default["false_match_rate"] == pytest.approx(
        few["false_match_rate"], rel=0.3
    )
    gap = default["false_match_rate_upper"] / default["false_match_rate"]
    assert gap < few["false_match_rate_upper"] / few["false_match_rate"]


@pytest.mark.basecalls
def test_default_decoys_capped_by_room():
    """Without mismatch correction, no more decoys than half the room surely left by
    the library; with it, as many as library barcodes."""
    from scallops.spots import _default_decoys

    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 200, 6))  # 4096 sequences
    free = 4**6 - len(library) * (1 + 6 * 3)
    assert len(_default_decoys(library, 0, 0)) <= max(len(library), free // 2)
    assert len(_default_decoys(library, 1, 0)) == len(library)
    big = np.unique(_random_barcodes(rng, 1000, 12))
    assert len(_default_decoys(big, 0, 0)) == 10 * len(big)


@pytest.mark.basecalls
def test_thresholds_from_decoys_dispersion_poisson():
    """Uniformly random junk follows the chance model: dispersion about 1, so the
    upper bound is the Poisson one."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    thresholds = thresholds_from_decoys(df, library)
    assert (thresholds["decoy_dispersion"] >= 1).all()
    assert (thresholds["decoy_dispersion"].iloc[:150] < 1.2).all()


@pytest.mark.basecalls
@pytest.mark.parametrize("seed", range(4))
def test_thresholds_from_decoys_dispersion_clumped(seed):
    """Low-complexity junk clumps its false matches on a few sequences: the
    dispersion is above 1, and the widened upper bound covers the true false match
    rate, which the estimate alone may not."""
    rng = np.random.default_rng(seed)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 9000, 4000)
    first = thresholds_from_decoys(df, library).iloc[0]
    assert first["decoy_dispersion"] > 2
    poisson_upper = (
        chi2.ppf(0.95, 2 * (first["decoy_matches"] + 1))
        / 2
        * first["false_match_rate"]
        / first["decoy_matches"]
    )
    assert first["false_match_rate_upper"] > poisson_upper
    truth = df.loc[df["barcode"].isin(library), "noise"].mean()
    assert first["false_match_rate_upper"] >= truth


def test_decoy_dispersion():
    """Pearson dispersion per threshold, computed from the matches above it."""
    from scallops.spots import _decoy_dispersion

    rng = np.random.default_rng(0)
    weight = rng.uniform(0.5, 2, 50)
    decoy = rng.integers(0, 50, 400)
    peak = rng.random(400)
    thresholds = np.array([-np.inf, 0.3, 0.9, 2.0])
    actual = _decoy_dispersion(peak, decoy, weight, thresholds)
    for t, value in zip(thresholds, actual):
        counts = np.bincount(decoy[peak > t], minlength=50)
        if counts.sum() == 0:
            assert value == 1
            continue
        mu = counts.sum() * weight / weight.sum()
        expected = max(((counts - mu) ** 2 / mu).sum() / 49, 1)
        assert value == pytest.approx(expected)


@pytest.mark.basecalls
def test_thresholds_from_decoys_first_row_keeps_all_reads():
    """The first row (threshold -inf) counts every read, including reads tied at the
    lowest peak, and is selected when all reads reach the target."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = pd.DataFrame({"barcode": rng.choice(library, 500), "peak": 1.0})
    thresholds = thresholds_from_decoys(df, library)
    first = thresholds.iloc[0]
    assert np.isneginf(first["threshold"]) and np.isnan(first["quantile"])
    assert first["library_matches"] == 500
    assert thresholds.iloc[1]["library_matches"] == 0  # peak > min(peak)
    assert select_threshold_from_decoys(thresholds).name == 0


def _reads_with_junk_pile(rng, library, n_real, n_junk):
    """Bright real reads (some with errors) plus a pile of dim junk spots, mostly
    low-complexity, whose few library matches are by chance."""
    length = len(library[0])
    real = rng.choice(library, n_real)
    chars = np.array([list(b) for b in real])
    errors = rng.random(chars.shape) < 0.02
    chars[errors] = rng.choice(list("ACGT"), errors.sum())
    junk = []
    for u in rng.random(n_junk):
        if u < 0.75:  # one or two bases
            bases = rng.choice(list("ACGT"), 2, replace=False)
            junk.append("".join(rng.choice(bases, length, p=[0.8, 0.2])))
        else:
            junk.append("".join(rng.choice(list("ACGT"), length)))
    return pd.DataFrame(
        {
            "barcode": np.concatenate([["".join(c) for c in chars], junk]),
            "peak": np.concatenate(
                [
                    rng.lognormal(np.log(300), 0.7, n_real),
                    rng.lognormal(np.log(15), 0.6, n_junk),
                ]
            ),
            "noise": np.repeat([False, True], [n_real, n_junk]),
        }
    )


@pytest.mark.basecalls
def test_thresholds_from_decoys_local_cuts_junk_pile():
    """The overall rate tolerates a small pile of dim junk; the local rate cuts it,
    keeping nearly all real matches, and the discarded matches are mostly false."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 9000, 4000)
    match = df["barcode"].isin(library).to_numpy()
    real = match & ~df["noise"].to_numpy()

    local = thresholds_from_decoys(df, library)
    # the junk is low-complexity, so its false matches clump on a few sequences and
    # the estimate is noisy (about 1% here, truly 0.7%; upper bound about 2.3%, as the
    # false library matches clump as well): use a 3% target
    overall = select_threshold_from_decoys(
        local, criterion="overall", max_false_match_rate=0.03
    )
    assert np.isneginf(overall["threshold"])

    best = select_threshold_from_decoys(local)
    assert best["local_false_match_rate"] <= 0.05
    kept = df["peak"].to_numpy() > best["threshold"]
    assert (kept & real).sum() / real.sum() > 0.99
    true_rate = df.loc[kept & match, "noise"].mean()
    assert true_rate < 0.25 * df.loc[match, "noise"].mean()
    assert best["false_match_rate_below"] > 0.25
    # the local rate falls with the threshold (up to small changes in the scaling,
    # which follows the base composition of the reads above the threshold)
    rate = local["local_false_match_rate"].dropna().to_numpy()
    assert (np.diff(rate) <= 1e-2 * rate[:-1]).all()


@pytest.mark.basecalls
def test_thresholds_from_decoys_rate_below():
    """false_match_rate_below is the estimate for the library matches the threshold
    discards: all matches minus the kept ones."""
    rng = np.random.default_rng(1)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 3000, 2000)
    thresholds = thresholds_from_decoys(df, library)
    first = thresholds.iloc[0]
    assert np.isnan(first["false_match_rate_below"])  # nothing discarded
    # false library matches per decoy match, with no filter; the scaling below a
    # threshold follows the base composition of the reads there, so it differs
    # slightly
    ratio = (
        first["false_match_rate"] * first["library_matches"] / first["decoy_matches"]
    )
    for _, row in thresholds.iloc[10::50].iterrows():
        n_library = first["library_matches"] - row["library_matches"]
        n_decoy = first["decoy_matches"] - row["decoy_matches"]
        assert n_library > 0
        assert row["false_match_rate_below"] == pytest.approx(
            ratio * n_decoy / n_library, rel=0.05
        )
    # high for the junk pile, low once it includes many real reads
    assert thresholds["false_match_rate_below"].iloc[10] > 0.5
    assert thresholds["false_match_rate_below"].iloc[-1] < 0.1


@pytest.mark.basecalls
def test_thresholds_from_decoys_exact_matches_only():
    """With one-mismatch correction, a partition whose reads all match the library
    exactly has nothing to correct."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    exact = pd.DataFrame({"barcode": library[:200], "peak": np.arange(200.0)})
    thresholds = thresholds_from_decoys(exact, library, n_mismatches=1)
    assert thresholds["library_matches"].iloc[0] == 200
    # one dask partition with only exact matches, one with noise
    noise = _reads_with_noise(rng, library, 0, 2000)[["barcode", "peak"]]
    df = pd.concat([exact, noise], ignore_index=True)
    expected = thresholds_from_decoys(df, library, n_mismatches=1)
    actual = thresholds_from_decoys(
        dd.from_pandas(df, npartitions=1).repartition(divisions=[0, 200, len(df) - 1]),
        library,
        n_mismatches=1,
    )
    pd.testing.assert_frame_equal(actual, expected)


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


@pytest.mark.basecalls
@pytest.mark.parametrize("n_reads", [500, 2000, 10_000])
@pytest.mark.parametrize("length", [8, 10])
def test_thresholds_from_decoys_local_noise_only(n_reads, length):
    """Every library match is false: above the last decoy match the local rate is 0,
    but too few matches support it, so no threshold is selected."""
    rng = np.random.default_rng(n_reads + length)
    library = np.unique(_random_barcodes(rng, 3000, length))
    df = _reads_with_noise(rng, library, 0, n_reads)
    thresholds = thresholds_from_decoys(df, library)
    assert select_threshold_from_decoys(thresholds) is None


@pytest.mark.basecalls
def test_thresholds_from_decoys_selected_meets_target():
    """The selected row meets the target by both the local rate and the upper bound
    on the rate of all kept matches."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    df = _reads_with_junk_pile(rng, library, 9000, 4000)
    thresholds = thresholds_from_decoys(df, library)
    best = select_threshold_from_decoys(thresholds)
    assert best["local_false_match_rate"] <= 0.05
    assert best["false_match_rate_upper"] <= 0.05
    below = thresholds[thresholds["threshold"] < best["threshold"]]
    assert not (
        (below["local_false_match_rate"] <= 0.05)
        & (below["false_match_rate_upper"] <= 0.05)
    ).any()


@pytest.mark.basecalls
def test_thresholds_from_decoys_nonfinite_peak():
    """Reads without a finite peak are left out."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = _reads_with_noise(rng, library, 2000, 5000)
    expected = thresholds_from_decoys(df, library)
    extra = pd.DataFrame(
        {"barcode": library[:3], "peak": [np.nan, np.inf, -np.inf], "noise": False}
    )
    actual = thresholds_from_decoys(pd.concat([df, extra]), library)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
@pytest.mark.parametrize("use_dask", [False, True])
def test_thresholds_from_decoys_column(use_dask):
    """Thresholding another column gives the same result as that column named peak,
    whatever the peak column holds."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 1000, 10))
    df = _reads_with_noise(rng, library, 2000, 5000)
    expected = thresholds_from_decoys(df, library, n_mismatches=1)
    other = df.rename(columns={"peak": "Q_min"}).assign(peak=rng.random(len(df)))
    if use_dask:
        other = dd.from_pandas(other, npartitions=3)
    actual = thresholds_from_decoys(other, library, n_mismatches=1, column="Q_min")
    pd.testing.assert_frame_equal(actual, expected)
    with pytest.raises(ValueError, match="must not be 'barcode'"):
        thresholds_from_decoys(df, library, column="barcode")


def _reads_with_two_junks(rng, library):
    """Real reads (bright, confident) plus two kinds of junk with random sequences:
    dim spots called confidently, and bright spots called ambiguously, so neither
    score alone removes both."""
    length = len(library[0])
    n_real, n_dim, n_ambiguous = 6000, 3000, 3000
    real = rng.choice(library, n_real)
    junk = _random_barcodes(rng, n_dim + n_ambiguous, length)
    return pd.DataFrame(
        {
            "barcode": np.concatenate([real, junk]),
            "peak": np.concatenate(
                [
                    rng.uniform(50, 1000, n_real),
                    rng.uniform(1, 40, n_dim),
                    rng.uniform(50, 1000, n_ambiguous),
                ]
            ),
            "Q_min": np.concatenate(
                [
                    rng.uniform(20, 40, n_real),
                    rng.uniform(20, 40, n_dim),
                    rng.uniform(0, 15, n_ambiguous),
                ]
            ),
            "noise": np.repeat([False, True], [n_real, n_dim + n_ambiguous]),
        }
    )


@pytest.mark.basecalls
def test_thresholds_from_decoys_grid_blocks():
    """Each block of the grid is the thresholds of the reads above its cut alone; the
    first block keeps all reads."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    df = _reads_with_two_junks(rng, library)
    grid = thresholds_from_decoys(
        df, library, column="Q_min", filter_column="peak", filter_quantiles=[0.3, 0.6]
    )
    assert len(grid) == 3 * 200
    blocks = [b for _, b in grid.groupby("filter_threshold", sort=True)]
    assert np.isneginf(blocks[0]["filter_threshold"].iloc[0])
    assert np.isnan(blocks[0]["filter_quantile"].iloc[0])
    cut = blocks[2]["filter_threshold"].iloc[0]
    assert cut == df["peak"].quantile(0.6)
    for block, kept in ((blocks[0], df), (blocks[2], df[df["peak"] > cut])):
        expected = thresholds_from_decoys(kept, library, column="Q_min")
        actual = block.drop(columns=["filter_threshold", "filter_quantile"])
        pd.testing.assert_frame_equal(actual.reset_index(drop=True), expected)


@pytest.mark.basecalls
def test_thresholds_from_decoys_grid_dask():
    """A dask data frame gives the same grid."""
    rng = np.random.default_rng(1)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    df = _reads_with_two_junks(rng, library)
    kw = dict(column="Q_min", filter_column="peak", filter_quantiles=[0.5])
    expected = thresholds_from_decoys(df, library, **kw)
    actual = thresholds_from_decoys(dd.from_pandas(df, npartitions=3), library, **kw)
    pd.testing.assert_frame_equal(actual, expected)


@pytest.mark.basecalls
def test_select_threshold_from_decoys_grid():
    """With junk that each score misses alone, the grid keeps nearly all real matches
    at the target, which neither score alone can."""
    rng = np.random.default_rng(2)
    library = np.unique(_random_barcodes(rng, 2000, 8))
    df = _reads_with_two_junks(rng, library)
    match = df["barcode"].isin(library).to_numpy()
    real = match & ~df["noise"].to_numpy()
    grid = thresholds_from_decoys(df, library, column="Q_min", filter_column="peak")
    selected = select_threshold_from_decoys(
        grid, max_false_match_rate=0.01, criterion="overall"
    )
    assert selected["filter_threshold"] > 1 and selected["threshold"] > 0
    kept = (df["peak"] > selected["filter_threshold"]) & (
        df["Q_min"] > selected["threshold"]
    )
    kept = kept.to_numpy()
    assert (kept & real).sum() / real.sum() > 0.9
    assert df.loc[kept & match, "noise"].mean() < 0.01
    for column in ("peak", "Q_min"):  # each score alone keeps far fewer real matches
        alone = select_threshold_from_decoys(
            thresholds_from_decoys(df, library, column=column),
            max_false_match_rate=0.01,
            criterion="overall",
        )
        n_alone = 0 if alone is None else alone["library_matches"]
        assert n_alone < 0.5 * (kept & real).sum()


def test_thresholds_from_decoys_grid_errors():
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 100, 8))
    df = _reads_with_two_junks(rng, library)
    with pytest.raises(ValueError, match="must differ"):
        thresholds_from_decoys(df, library, filter_column="peak")
    with pytest.raises(ValueError, match="must not be 'barcode'"):
        thresholds_from_decoys(df, library, filter_column="barcode")
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        thresholds_from_decoys(
            df, library, column="Q_min", filter_column="peak", filter_quantiles=[2]
        )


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


@pytest.mark.basecalls
def test_thresholds_from_decoys_ties_not_decoy_matches():
    """A read the library leaves uncorrected because it ties between two library
    barcodes is not corrected to a decoy instead."""
    library = np.array(["AAAAAAAA", "AAAAAACC"])  # 2 apart
    read = "AAAAAAAC"  # 1 from both: a tie
    decoy = "AAAAATAC"  # 1 from the read, 2 from both library barcodes
    # few reads, so the decoy they would match is not dropped as an outlier
    df = pd.DataFrame({"barcode": [read] * 3 + list(library), "peak": 1.0})
    thresholds = thresholds_from_decoys(
        df, library, decoys=[decoy, "TTTTTTTT"], n_mismatches=1
    )
    assert thresholds["library_matches"].iloc[0] == 2
    assert thresholds["decoy_matches"].iloc[0] == 0


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_thresholds_from_decoys_unbiased_dense_library(n_mismatches):
    """On noise, where every library match is false, the estimated number of false
    matches equals the number of library matches, also with mismatch correction in a
    dense library, where decoys collect fewer corrected reads than library barcodes."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 5000, 9))
    n = 100_000 if n_mismatches else 400_000
    df = pd.DataFrame({"barcode": _random_barcodes(rng, n, 9), "peak": rng.random(n)})
    first = thresholds_from_decoys(df, library, n_mismatches=n_mismatches).iloc[0]
    assert first["false_match_rate"] == pytest.approx(1, abs=0.07)


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
@pytest.mark.parametrize("read_skew", [0.25, 0.55])
def test_thresholds_from_decoys_unbiased_skewed_composition(n_mismatches, read_skew):
    """The estimate stays unbiased when the library and the junk reads favor some
    bases: library and decoy barcodes are weighted by how likely junk reads with the
    junk's base composition are to match them."""
    rng = np.random.default_rng(1)

    def skewed(n, top):
        p = [top] + [(1 - top) / 3] * 3
        return np.array(["".join(r) for r in rng.choice(list("ACGT"), (n, 9), p=p)])

    library = np.unique(skewed(5000, 0.55))
    n = 200_000
    df = pd.DataFrame({"barcode": skewed(n, read_skew), "peak": rng.random(n)})
    first = thresholds_from_decoys(df, library, n_mismatches=n_mismatches).iloc[0]
    assert first["false_match_rate"] == pytest.approx(1, abs=0.07)


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
@pytest.mark.parametrize("dim_skew", [0.5, 0.1])
def test_thresholds_from_decoys_unbiased_composition_varies_with_peak(
    n_mismatches, dim_skew
):
    """The overall and local estimates stay unbiased when the junk's base composition
    changes with peak (dim spots called mostly as one base, or rarely): pooled over
    peaks, the junk's bases are not independent across positions, so the
    composition is estimated in bins of peak, and the local rate is fitted as
    non-increasing in peak rather than from separate fits of library and decoy match
    rates, which the composition can push the wrong way."""
    rng = np.random.default_rng(2)
    letters = np.array(list("ACGT"))
    p = [0.55] + [0.15] * 3
    library = np.unique(["".join(r) for r in rng.choice(letters, (5000, 9), p=p)])
    n = 300_000
    peak = rng.random(n)
    top = (dim_skew + (0.25 - dim_skew) * peak)[:, None]  # share of A, by peak
    u = rng.random((n, 9))
    codes = np.where(
        u < top, 0, 1 + np.minimum(((u - top) / ((1 - top) / 3)).astype(int), 2)
    )
    df = pd.DataFrame({"barcode": ["".join(r) for r in letters[codes]], "peak": peak})
    thresholds = thresholds_from_decoys(df, library, n_mismatches=n_mismatches)
    # every library match is false
    assert thresholds["false_match_rate"].iloc[0] == pytest.approx(1, abs=0.07)
    middle = thresholds.iloc[20:160]  # thresholds keeping enough reads
    assert middle["false_match_rate"].to_numpy() == pytest.approx(1, abs=0.1)
    assert middle["local_false_match_rate"].to_numpy() == pytest.approx(1, abs=0.15)
    assert select_threshold_from_decoys(thresholds) is None


@pytest.mark.basecalls
def test_select_threshold_from_decoys_invalid_arguments():
    library = ["ACGTACGT", "TTGGCCAA"]
    df = pd.DataFrame({"barcode": library, "peak": [1.0, 2.0]})
    thresholds = thresholds_from_decoys(df, library)
    with pytest.raises(ValueError, match="criterion"):
        select_threshold_from_decoys(thresholds, criterion="Local")
    with pytest.raises(ValueError, match="max_false_match_rate"):
        select_threshold_from_decoys(thresholds, max_false_match_rate=0)


@pytest.mark.basecalls
@pytest.mark.parametrize("length", [6, 10, 30])
def test_one_mismatch_matcher_equals_brute_force(length):
    """The one-mismatch index corrects exactly as the nearest-neighbor search."""
    from scallops.spots import _fit_matcher, _match_indices

    rng = np.random.default_rng(length)
    library = _random_barcodes(rng, 400, length)
    # crowd the library: barcodes one mismatch from others, so ties are common
    chars = np.array([list(b) for b in library[:200]])
    chars[np.arange(200), rng.integers(0, length, 200)] = rng.choice(list("ACGT"), 200)
    library = np.unique(np.concatenate([library, ["".join(c) for c in chars]]))
    reads = rng.choice(library, 5000)
    chars = np.array([list(b) for b in reads])
    n_errors = rng.integers(0, 4, len(reads))
    for i in range(3):
        rows = np.flatnonzero(n_errors > i)
        chars[rows, rng.integers(0, length, len(rows))] = rng.choice(
            list("ACGTN"), len(rows)
        )
    reads = np.concatenate(
        [["".join(c) for c in chars], _random_barcodes(rng, 1000, length)]
    )
    called = np.unique(reads).astype(object)
    # positions may include barcodes that are not matched (as for decoy sets)
    subset = library[::2]
    for barcodes, positions in [(library, library), (subset, library)]:
        positions = pd.Index(positions)
        fast, fast_near = _match_indices(
            called, _fit_matcher(barcodes, 1, 1), positions, 1, 1
        )
        brute, brute_near = _match_indices(
            called, _fit_matcher(barcodes, 1, 1, fast=False), positions, 1, 1
        )
        np.testing.assert_array_equal(fast, brute)
        np.testing.assert_array_equal(fast_near, brute_near)
        assert (fast >= 0).sum() > len(np.intersect1d(called, barcodes))  # corrected
        assert not (fast_near & (fast >= 0)).any()
        if len(barcodes) == len(library):  # the crowded library has ties
            assert fast_near.any()


@pytest.mark.basecalls
def test_thresholds_from_decoys_overmatched_decoy(caplog):
    """A decoy matched by many more reads than chance allows is named in a warning,
    and its matches are still counted."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    decoys = make_decoy_barcodes(library)
    expected = thresholds_from_decoys(df, library, decoys=decoys)
    extra = pd.DataFrame(
        {"barcode": decoys[0], "peak": rng.uniform(40, 1000, 300), "noise": False}
    )
    with caplog.at_level("WARNING", logger="scallops"):
        actual = thresholds_from_decoys(pd.concat([df, extra]), library, decoys=decoys)
    assert decoys[0] in caplog.text
    assert actual["decoy_matches"].iloc[0] == expected["decoy_matches"].iloc[0] + 300
    assert actual["false_match_rate"].iloc[0] > expected["false_match_rate"].iloc[0]


@pytest.mark.basecalls
def test_thresholds_from_decoys_overmatched_decoy_with_errors(caplog):
    """Reads one error from a decoy match it only after mismatch correction; the
    decoy is still named in the warning and its matches counted."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 10))
    df = _reads_with_noise(rng, library, 20_000, 100_000)
    decoys = make_decoy_barcodes(library)
    expected = thresholds_from_decoys(df, library, decoys=decoys, n_mismatches=1)
    decoy = decoys[0]
    chars = np.array([list(decoy)] * 300)
    position = rng.integers(0, len(decoy), len(chars))
    chars[np.arange(len(chars)), position] = [
        rng.choice([b for b in "ACGT" if b != decoy[p]]) for p in position
    ]
    extra = pd.DataFrame(
        {
            "barcode": ["".join(c) for c in chars],
            "peak": rng.uniform(40, 1000, len(chars)),
            "noise": False,
        }
    )
    assert not extra["barcode"].eq(decoy).any()
    with caplog.at_level("WARNING", logger="scallops"):
        actual = thresholds_from_decoys(
            pd.concat([df, extra]), library, decoys=decoys, n_mismatches=1
        )
    assert decoy in caplog.text
    added = actual["decoy_matches"].iloc[0] - expected["decoy_matches"].iloc[0]
    # most are corrected to the decoy; the rest are ties with other decoys
    assert added > 200


def _barcodes_min_distance(rng, n, length, min_distance):
    """Random barcodes at least `min_distance` mismatches apart, chosen greedily."""
    chosen = np.empty((0, length), dtype="<U1")
    while len(chosen) < n:
        candidate = rng.choice(list("ACGT"), length)
        if len(chosen) == 0 or (chosen != candidate).sum(axis=1).min() >= min_distance:
            chosen = np.vstack([chosen, candidate])
    return np.array(["".join(c) for c in chosen])


@pytest.mark.basecalls
def test_library_min_distance():
    from scallops.spots import _library_min_distance

    rng = np.random.default_rng(0)
    spaced = _barcodes_min_distance(rng, 200, 8, 3)
    assert _library_min_distance(spaced) == 3
    assert _library_min_distance(spaced, cap=2) == 2
    assert _library_min_distance(np.array(["AAAA", "AACC"])) == 2
    assert _library_min_distance(np.array(["AAAA", "AAAC"])) == 1
    assert _library_min_distance(np.array(["AAAA"])) == 3


@pytest.mark.basecalls
@pytest.mark.parametrize("n_mismatches", [0, 1])
def test_default_decoys_as_far_as_library(n_mismatches):
    """Decoys are as far from the library as library barcodes are from each other,
    so they cannot collect reads with two errors that library barcodes cannot."""
    from scallops.spots import _default_decoys

    rng = np.random.default_rng(0)
    library = _barcodes_min_distance(rng, 300, 10, 3)
    decoys = _default_decoys(library, n_mismatches, 0)
    assert len(decoys) >= len(library)
    lib = np.array([list(b) for b in library])
    for decoy in decoys[:500]:
        assert (lib != np.array(list(decoy))).sum(axis=1).min() >= 3
    # random barcodes have pairs 2 apart (or closer): decoys need only be 2 away
    close = np.unique(_random_barcodes(rng, 3000, 10))
    close_codes = np.array([list(b) for b in close])
    d = _default_decoys(close, n_mismatches, 0)[:200]
    assert min((close_codes != np.array(list(x))).sum(axis=1).min() for x in d) == 2


@pytest.mark.basecalls
def test_default_decoys_beyond_n_mismatches():
    """Decoys are more than n_mismatches from the library, even when library barcodes
    are closer to each other; reads matching closer decoys would count as library."""
    from scallops.spots import _default_decoys

    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 300, 10))
    lib = np.array([list(b) for b in library])
    decoys = _default_decoys(library, 2, 0)
    assert len(decoys) > 0
    for decoy in decoys[:200]:
        assert (lib != np.array(list(decoy))).sum(axis=1).min() >= 3


@pytest.mark.basecalls
def test_thresholds_from_decoys_no_decoys(caplog):
    library = ["".join(p) for p in itertools.product("ACGT", repeat=2)]
    df = pd.DataFrame({"barcode": library, "peak": np.arange(16.0)})
    with caplog.at_level("WARNING", logger="scallops"):
        thresholds = thresholds_from_decoys(df, library)
    assert "No decoy barcodes" in caplog.text
    assert np.isnan(thresholds["threshold"]).all()
    assert select_threshold_from_decoys(thresholds) is None


@pytest.mark.basecalls
def test_thresholds_from_decoys_target_not_reached(caplog):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 8))
    df = _reads_with_noise(rng, library, 0, 50_000)  # noise only
    with caplog.at_level("WARNING", logger="scallops"):
        thresholds = thresholds_from_decoys(df, library)
        selected = select_threshold_from_decoys(thresholds, max_false_match_rate=0.01)
    assert "Reads are not filtered by peak" in caplog.text
    assert selected is None


@pytest.mark.basecalls
def test_thresholds_from_decoys_few_reads_at_top(caplog):
    """A few real reads at the top, above noise that never reaches the target: the
    estimated rate there is 0, but too few reads show it, so nothing is selected."""
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 3000, 8))
    noise = _reads_with_noise(rng, library, 0, 1_500)  # top 1% of reads are real
    real = pd.DataFrame(
        {"barcode": rng.choice(library, 20), "peak": np.linspace(1000, 1100, 20)}
    )
    df = pd.concat([noise, real])
    thresholds = thresholds_from_decoys(df, library)
    assert (thresholds["false_match_rate"] == 0).any()  # the old rule picked these
    for criterion in ["overall", "local"]:
        caplog.clear()
        with caplog.at_level("WARNING", logger="scallops"):
            selected = select_threshold_from_decoys(
                thresholds, max_false_match_rate=0.01, criterion=criterion
            )
        assert selected is None
        assert "Reads are not filtered by peak" in caplog.text


@pytest.mark.basecalls
def test_thresholds_from_decoys_no_library_matches(caplog):
    rng = np.random.default_rng(0)
    library = np.unique(_random_barcodes(rng, 100, 10))
    df = pd.DataFrame({"barcode": ["A" * 10] * 50, "peak": np.arange(50.0)})
    with caplog.at_level("WARNING", logger="scallops"):
        thresholds = thresholds_from_decoys(df, library)
        selected = select_threshold_from_decoys(thresholds)
    assert "No reads match a library barcode" in caplog.text
    assert selected is None


@pytest.mark.basecalls
def test_peak_thresholds_from_reads_empty():
    df = pd.DataFrame({"peak": np.zeros(0), "Q_mean": np.zeros(0)})
    df_cutoff = peak_thresholds_from_reads(df)
    assert len(df_cutoff) > 0
    assert np.isnan(df_cutoff["threshold"]).all()
    assert (df_cutoff[["tp", "fp", "tn", "fn"]] == 0).all().all()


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
def test_assign_barcodes_to_labels_dask():
    df = _synthetic_reads()
    expected = assign_barcodes_to_labels(df).sort_values("label")
    with dask.config.set(
        {"dataframe.convert-string": False, "dataframe.shuffle.method": "tasks"}
    ):
        actual = (
            assign_barcodes_to_labels(dd.from_pandas(df, npartitions=8))
            .compute()
            .sort_values("label")
        )
    _assert_labels_equal(expected, actual)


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
    barcodes = pd.DataFrame({"barcode": ["".join(row) for row in truth[:100]]})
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
    kw = dict(barcodes=barcodes, dark_bases=["G"], n_restarts=2)
    with caplog.at_level("INFO", logger="scallops"):
        auto = decode_mixture(spots, fit_peak_quantile="auto", **kw)
    assert "Selected fit_peak_quantile" in caplog.text
    fixed = decode_mixture(spots, **kw)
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
    assert set(_AUTO_FIT_QUANTILES) >= {0.5}


def _stub_auto_search(monkeypatch, n_matches, n_reads=3000, T=8, seed=0):
    """Stub the fits and calls of _select_fit_peak_quantile: the i-th fit (from the
    highest quantile down) calls ``n_matches[i]`` reads as a whitelist barcode.

    :return: ``(spots, whitelist, fits)``: Dask-backed spots, the whitelist, and the
        spots passed to each fit.
    """
    import scallops.reads as reads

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

    def fake_decode(sp, model):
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
    "n_matches, n_tried, q_index",
    [
        # steady gains, each within noise of the last (~2 SE is ~89): all tried
        ([1000, 1030, 1060, 1090, 1120, 1150], 6, 5),
        # flat with noise: stops after two quantiles without a gain
        ([1000, 990, 1005, 995, 1500, 1500], 4, 2),
        # falling: stops after two
        ([1000, 900, 800, 2000, 2000, 2000], 3, 0),
        # a clear gain resets the count
        ([1000, 990, 1200, 1190, 1180, 1500], 5, 2),
    ],
)
def test_select_fit_peak_quantile_stopping(monkeypatch, n_matches, n_tried, q_index):
    """The search stops after _AUTO_PATIENCE quantiles with no gain; gains within
    noise neither reset nor add to the count, and are compared with the last
    clear gain, so a run of small gains is not cut short."""
    from scallops.reads import (
        _AUTO_FIT_QUANTILES,
        _AUTO_PATIENCE,
        _select_fit_peak_quantile,
    )

    assert _AUTO_PATIENCE == 2 and len(_AUTO_FIT_QUANTILES) == len(n_matches)
    quantiles = sorted(_AUTO_FIT_QUANTILES, reverse=True)
    spots, whitelist, fits = _stub_auto_search(monkeypatch, n_matches)
    q, scores = _select_fit_peak_quantile(spots, whitelist, {}, {"seed": 0})
    assert len(scores) == n_tried
    assert q == quantiles[q_index]
    assert scores == {qq: float(n) for qq, n in zip(quantiles, n_matches[:n_tried])}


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
    with caplog.at_level("INFO", logger="scallops"):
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
