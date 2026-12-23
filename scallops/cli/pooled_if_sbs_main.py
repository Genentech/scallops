import argparse
import math

from scallops.cli.args import (
    add_command,
    barcodes_arg,
    dask_client_arg,
    dask_cluster_arg,
    force_arg,
    groupby_arg,
    image_pattern_arg,
    images_arg,
    labels_arg,
    lazy_handler,
    no_version_arg,
    output_dir_arg,
    subset_arg,
    z_index_arg,
)


def _napari_pooled_if_sbs_main(arguments: argparse.Namespace):
    """Napari wrapper over the ISS pipeline.

    :param arguments: Parsed command-line arguments containing visualization parameters.
    """
    url = arguments.url
    from scallops.visualize.napari import pooled_iss

    _ = pooled_iss(url)
    import napari

    napari.run()


def _create_napari_parser(subparsers, default_help=False):
    """Creates the parser for the Napari command.

    :param subparsers: Subparser object to register the command.
    :param default_help: Boolean flag to enable default help formatting.
    """
    parser = add_command(
        subparsers,
        "napari",
        default_help,
        help="Run Napari with results from `scallops pooled-sbs`",
        description="Run Napari with results from `scallops pooled-sbs`",
    )
    parser.set_defaults(func=_napari_pooled_if_sbs_main)
    parser.add_argument("url", help="URL to pooled-sbs images.zarr directory")


def _create_merge_parser(subparsers, default_help):
    """Creates the parser for the merge command.

    :param subparsers: Subparser object to register the command.
    :param default_help: Boolean flag to enable default help formatting.
    """
    parser = add_command(
        subparsers,
        "merge",
        default_help,
        description="Join in-situ barcodes with phenotype data and output as Parquet.",
    )
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--sbs", required=True, help="Directory containing SBS parquet files."
    )
    required.add_argument(
        "--phenotype",
        nargs="+",
        required=True,
        help="Directories with phenotype parquet files.",
    )
    output_dir_arg(required)

    barcodes_arg(parser, False)
    parser.add_argument(
        "--join-sbs", choices=["inner", "outer"], default="outer", help="SBS join type."
    )
    parser.add_argument(
        "--join-phenotype",
        choices=["inner", "outer"],
        default="outer",
        help="Phenotype join type.",
    )
    parser.add_argument(
        "--phenotype-suffix", nargs="*", help="Suffix for phenotype columns."
    )
    parser.add_argument("--sbs-prefix", help="Prefix for SBS columns.")
    parser.add_argument("--barcode-prefix", help="Prefix for barcode columns.")
    parser.add_argument(
        "--format",
        help="Output file format.",
        default="parquet",
        choices=["parquet", "zarr"],
    )

    subset_arg(parser)
    parser.add_argument(
        "--barcode-col",
        help="Name of the barcode column in `--barcodes`.",
        default="barcode",
    )
    force_arg(parser)
    dask_client_arg(parser, "none")
    dask_cluster_arg(parser)

    no_version_arg(parser)
    parser.set_defaults(func=lazy_handler("scallops.cli.pooled_if_sbs:merge_main"))


def _read_chunk_size(value: str) -> int | str:
    if value == "auto":
        return value
    try:
        return int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be an integer or `auto`, got {value!r}"
        ) from None


def _encoding_entry(value: str) -> tuple[str, tuple[int, ...]]:
    """Parse one ``--encoding`` entry, ``BASE=bits`` (e.g. ``A=11``)."""
    base, sep, bits = value.partition("=")
    if sep == "" or len(base) != 1 or bits == "" or set(bits) - {"0", "1"}:
        raise argparse.ArgumentTypeError(
            "must be BASE=bits with a single-character base and one 0 or 1 per "
            f"channel (e.g. A=11), got {value!r}"
        )
    return base, tuple(int(b) for b in bits)


def _mixture_fit_peak_quantile(value: str) -> float | str:
    """Parse ``--mixture-fit-peak-quantile``: a quantile in [0, 1), ``auto`` or
    ``none`` (kept as the string, so it differs from the option being unset)."""
    v = value.strip().lower()
    if v in ("auto", "none"):
        return v
    try:
        q = float(v)
    except ValueError:
        q = -1.0
    if not 0 <= q < 1:
        raise argparse.ArgumentTypeError(
            f"must be a quantile in [0, 1), 'auto' or 'none', got {value!r}"
        )
    return q


def _mixture_phasing(value: str) -> tuple[float, float] | str | None:
    """Parse ``--mixture-phasing``: ``auto``, ``search``, ``none`` (kept as the
    string, so it differs from the option being unset) or ``P,Q``."""
    v = value.strip().lower()
    if v in ("auto", "search", "none"):
        return v
    try:
        p, q = (float(x) for x in v.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"must be 'auto', 'search', 'none' or P,Q (e.g. 0.05,0.02), got {value!r}"
        ) from None
    if not (math.isfinite(p) and math.isfinite(q)) or p < 0 or q < 0 or p + q >= 0.5:
        raise argparse.ArgumentTypeError(
            f"P and Q must be finite, non-negative and P + Q below 0.5, got {value!r}"
        )
    return p, q


def _min_decoy_margin(value: str) -> float | str:
    """Parse ``--min-decoy-margin``: ``auto`` or a finite number."""
    v = value.strip().lower()
    if v == "auto":
        return v
    try:
        m = float(v)
    except ValueError:
        m = math.nan
    if not math.isfinite(m):
        raise argparse.ArgumentTypeError(f"must be a number or 'auto', got {value!r}")
    return m


def _create_reads_parser(subparsers, default_help):
    """Creates the parser for the reads command.

    :param subparsers: Subparser object to register the command.
    :param default_help: Boolean flag to enable default help formatting.
    """
    parser = add_command(
        subparsers,
        "reads",
        default_help,
        help="In-situ read calling",
        description="Run pooled in-situ sequencing read calling. Outputs reads, "
        "barcode-to-label assignments, the crosstalk matrix (when crosstalk "
        "correction runs), and, with `--save-bases`, per-spot base intensities before "
        "and after crosstalk correction.",
    )
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--spots",
        required=True,
        dest="spots",
        help="Zarr output from `scallops pooled-sbs spot-detect`.",
    )
    labels_arg(required)

    required.add_argument(
        "--label-name",
        help="Name of labels to use. For example `nuclei` or `cell`.",
        required=True,
    )
    barcodes_arg(required)
    output_dir_arg(required)

    parser.add_argument(
        "--decoder",
        default="max",
        choices=["max", "mixture", "polar", "se"],
        help="Base calling method: `max` calls the brightest channel in each cycle; "
        "`mixture` fits a statistical model of each base's channel intensities to the "
        "spots and calls the most probable base; `polar` (2 channels only) calls "
        "bases by the angle of the two channel intensities; `se` calls bases by "
        "projecting intensities onto each base's channel pattern. `mixture`, `polar` "
        "and `se` cap quality scores (Q) at 60 and default to "
        "`--threshold-peaks-method decoy`; `mixture` also defaults to "
        "`--min-q-mean auto` and, with it, `--false-match-rate-criterion overall`.",
    )
    parser.add_argument(
        "--encoding",
        nargs="+",
        type=_encoding_entry,
        help="Channels each base fires, as one `BASE=bits` entry per base with one bit "
        "per channel in channel order. For example `A=11 C=10 T=01 G=00` for 2-color "
        "chemistry or `A=100 T=010 C=001 G=000` for 3-color NIS-seq. At most one base "
        "may fire no channel. `--bases` then only labels the channels. Without "
        "`--encoding`, each channel is the base given in `--bases`. Bases that fire "
        "several channels need `--decoder mixture`, `se`, or `polar` (2 channels "
        "only), and turn off crosstalk correction.",
    )
    parser.add_argument(
        "--dark-base-threshold",
        type=float,
        default=None,
        help="For `--decoder max` with an `--encoding` that has a base firing no "
        "channel (otherwise ignored, with a warning): call that base in a cycle "
        "when every channel is below this fraction of the spot's maximum intensity "
        "across all cycles (default 0.2).",
    )
    mixture = parser.add_argument_group(
        "mixture decoder",
        "Fit settings for `--decoder mixture` (see `scallops.reads.decode_mixture`). "
        "Each option's default is given in its help; the options are ignored, with a "
        "warning, for other decoders.",
    )
    mixture.add_argument(
        "--mixture-fit-reads",
        type=int,
        help="Number of reads sampled to fit the model (default 500,000). Fitting time "
        "grows about linearly with it.",
    )
    mixture.add_argument(
        "--mixture-fit-peak-quantile",
        type=_mixture_fit_peak_quantile,
        help="Fit only on reads whose peak is at or above this quantile, `none` to "
        "fit on all reads, or `auto` (default) to fit a quick model at each quantile "
        "from 0 to 0.99, score it by its library matches minus decoy matches, and use "
        "the highest quantile within one standard error of the best score (a few "
        "minutes on a dense well). The best quantile differs between wells, and fits "
        "at some quantiles can collapse; `auto` avoids those and refits if the final "
        "fit collapses.",
    )
    mixture.add_argument(
        "--mixture-phasing",
        type=_mixture_phasing,
        help="Carryover between neighboring cycles to correct: `search` (default) to "
        "estimate it and scale the estimate by the multiplier (0.75 to 2) whose quick "
        "fit maps the most reads beyond decoys, keeping 1 unless another is clearly "
        "better, `auto` to "
        "use the estimate as is, `P,Q` for known phasing and pre-phasing fractions "
        "(e.g. `0.05,0.02`; non-negative, with P + Q below 0.5), "
        "or `none`. Correcting carryover makes fitting take about three times as "
        "long.",
    )
    mixture.add_argument(
        "--mixture-base-prior",
        choices=["learned", "library", "uniform"],
        help="Per-cycle base frequencies used in fitting and calling: `uniform` "
        "(default) holds every base at the same frequency, which keeps the fit from "
        "drifting toward the most common base (on low-complexity libraries, e.g. rich "
        "in one base, a learned prior can decode background spots as runs of that "
        "base); `learned` estimates them, which can call slightly more reads on "
        "balanced libraries and 2- or 3-channel encodings; "
        "`library` holds them at each cycle's base composition in the barcode "
        "library, which keeps a fit that converges to a wrong solution from "
        "learning it, but assumes barcodes are about equally common.",
    )
    mixture.add_argument(
        "--no-mixture-use-whitelist",
        dest="mixture_use_whitelist",
        action="store_const",
        const=False,
        default=None,
        help="Fit without the barcode library. By default the model is refit on fit "
        "reads whose calls match the library, holding those calls fixed.",
    )
    mixture.add_argument(
        "--no-mixture-cycle-states",
        dest="mixture_cycle_states",
        action="store_const",
        const=False,
        default=None,
        help="Share the base states across cycles. By default, with the whitelist "
        "refit, the base states of each cycle are refit on their own on the "
        "library-matched fit reads, and each cycle is called with its own states.",
    )
    mixture.add_argument(
        "--mixture-restarts",
        type=int,
        help="Number of starting points for the initial fit, in which each channel's "
        "background level is shared by all bases (default 4, at least 1); the best "
        "is refined.",
    )
    mixture.add_argument(
        "--mixture-seed",
        type=int,
        help="Random seed for sampling fit reads and jitter (default 0).",
    )
    parser.add_argument(
        "--read-quality-filter",
        type=float,
        help="Assign to labels only reads with mean base quality `Q_mean` at or above "
        "this value (Phred scale; capped at 60 for the mixture, polar and se "
        "decoders). Also applies to the reads used to choose cutoffs automatically "
        "(`--threshold-peaks auto`, `--min-decoy-margin auto`, `--min-q-mean auto`). "
        "The reads table is not filtered.",
    )

    parser.add_argument(
        "--mismatches",
        dest="n_mismatches",
        type=int,
        help="Correct reads within this many mismatches of a barcode in `--barcodes` "
        "(default: no correction). With `--mismatch-method hamming` (default), a read "
        "is corrected only if exactly one barcode is closest. With `--mismatch-method "
        "likelihood`, how far from each call to look for library and decoy "
        "candidates: they are scored by the read's base posteriors, which gives each "
        "read its margins, and the best one replaces the call (correction) unless "
        "`--no-likelihood-correction` is given. See also `--mismatch-method` and "
        "`--decoy-threshold-reads`.",
    )
    parser.add_argument(
        "--expand-labels-distance",
        type=int,
        help="Grow labels by this many pixels, without overlapping, before assigning "
        "reads to labels (loads the label image into memory).",
    )

    parser.add_argument(
        "--threshold-peaks",
        default="auto",
        dest="threshold_peaks",
        type=str,
        help="Peak threshold for reads assigned to labels (the reads table is not "
        "filtered): a number keeps reads with `peak` above it, `auto` chooses it by "
        "`--threshold-peaks-method`, `none` turns the filter off, and any other value "
        "is a pandas query on the reads (e.g. `peak > 100`).",
    )

    parser.add_argument(
        "--threshold-peaks-method",
        default=None,
        choices=["quality", "decoy"],
        help="How `--threshold-peaks auto` chooses the threshold. `quality` maximizes "
        "F1 against reads with high quality scores (Q_mean >= 60), which depends on "
        "the decoder and image intensity range. `decoy` chooses it from the estimated "
        "rate of chance matches to the barcode library, measured with decoy barcodes "
        "(see `--false-match-rate-criterion`). Default: `quality` for `--decoder max`, "
        "`decoy` for the other decoders, whose quality scores are capped at Q60.",
    )
    parser.add_argument(
        "--false-match-rate-criterion",
        default=None,
        choices=["local", "overall"],
        help="For `--threshold-peaks-method decoy`: `local` takes the "
        "lowest threshold where both the reads just above it and all kept matches "
        "have an estimated false match rate of at most `--max-false-match-rate`, so "
        "a pile of low-peak spots with mostly false matches is cut. `overall` takes "
        "the lowest threshold where all kept matches together have an estimated false "
        "match rate (upper confidence bound) of at most `--max-false-match-rate`. If "
        "no threshold qualifies, reads are not filtered by peak. Default: `overall` "
        "with `--min-q-mean auto` (the `--decoder mixture` default), whose `Q_mean` "
        "cutoff removes the low-peak false matches `local` targets; `local` "
        "otherwise. Ignored, with a "
        "warning, with `--min-decoy-margin auto`, which always uses `overall`.",
    )
    parser.add_argument(
        "--max-false-match-rate",
        type=float,
        default=None,
        help="For `--threshold-peaks-method decoy`: largest acceptable estimated share "
        "of barcode matches that are false, at the threshold for the `local` criterion "
        "(default 0.05) or of all kept matches for `overall` (default 0.01). With "
        "`--min-decoy-margin auto`: of all kept exact matches (default 0.01).",
    )
    parser.add_argument(
        "--decoy-threshold-reads",
        default=None,
        choices=["corrected", "exact"],
        help="With `--mismatches` and `--threshold-peaks-method decoy`: choose the "
        "threshold from the reads after mismatch correction (`corrected`, default) or "
        "from exact library matches only, as without correction, then keep corrected "
        "reads above it too (`exact`). Low-peak corrected reads are mostly false, so "
        "`corrected` can raise the threshold far enough to drop most exact reads; "
        "`exact` keeps them, at a higher share of false calls among the corrected "
        "reads. With `--mismatch-method likelihood`, `exact` is always used.",
    )
    parser.add_argument(
        "--mismatch-method",
        default=None,
        choices=["hamming", "likelihood"],
        help="With `--mismatches`: correct calls to the closest library barcode "
        "(`hamming`, default, any decoder), or decode them by likelihood "
        "(`likelihood`; `--decoder mixture` only, with `--mismatches 1` or `2`). "
        "Likelihood decoding scores every library barcode and decoy within "
        "`--mismatches` of the call (the search radius) by the posteriors of its "
        "bases. Each read gets `library_decoy_margin`, its best library candidate's "
        "log likelihood minus its best decoy's, used by `--min-decoy-margin`. The best "
        "candidate replaces the call if it costs at most 6 log-likelihood units and "
        "beats the next candidate by at least 2; `--no-likelihood-correction` keeps "
        "such corrected reads out of label assignment. The decoy threshold is always "
        "chosen from exact matches, as with `--decoy-threshold-reads exact`; with "
        "`--min-q-mean auto`, corrected reads get their own `Q_mean` cutoff "
        "(`--max-false-match-rate-corrected`), since without one many are false. The "
        "metadata records the estimated false match rates of the corrected reads "
        "(`false_match_rate_corrected`) and of all library matches kept "
        "(`false_match_rate_kept`).",
    )
    parser.add_argument(
        "--no-likelihood-correction",
        action="store_true",
        help="With `--mismatch-method likelihood`: still decode against the library "
        "and decoys within `--mismatches` (for `library_decoy_margin` and the margin "
        "and `Q_mean` cutoffs), but assign only exact calls to labels, not reads whose "
        "call decoding changed. The reads table keeps the decoded calls. Default: "
        "assign corrected reads too (with `--min-q-mean auto`, those above their own "
        "`Q_mean` cutoff).",
    )
    parser.add_argument(
        "--likelihood-decoys",
        default=None,
        metavar="{far,spaced,FILE}",
        help="`--decoder mixture` only. With `--mismatch-method likelihood`, the decoys added to decoding, which "
        "estimate the false share of decoded reads: `far` (default) keeps them "
        "further than `--mismatches` from every library barcode; `spaced` has as many "
        "library barcodes near each decoy as library barcodes have, and matches the "
        "library's sequence complexity, so it sees more of the false calls and "
        "estimates their share more closely. Spaced decoys also compete with library "
        "barcodes in decoding, so somewhat fewer reads are decoded to the library. "
        "Otherwise, a file of precomputed decoys, a local path or URL as for "
        "`--barcodes` (e.g. spaced decoys computed once for a large library): a CSV with the `--barcode-col` column, or one barcode "
        "per line without a header. They must be as long as the library barcodes, "
        "use the library's letters, and not be library barcodes. Their false-rate "
        "estimates assume they collect false calls as library barcodes do.",
    )
    parser.add_argument(
        "--likelihood-estimation-decoys",
        default=None,
        metavar="{spaced,FILE}",
        help="`--decoder mixture` only. With `--mismatch-method likelihood`: decoys "
        "decoded and scored like library barcodes, whose reads estimate the false "
        "share of library reads (corrected reads, and with `--min-decoy-margin auto` "
        "exact matches too) in place of `--likelihood-decoys`, which then only compete "
        "with the library. `spaced`: a fixed random quarter of the spaced decoys (see "
        "`--likelihood-decoys`), which collect false calls as library barcodes do; "
        "with `--likelihood-decoys spaced`, that quarter is taken out of the "
        "competing decoys. Or a file of decoys, a local path or URL, used as given. "
        "Default: `spaced` with `--min-decoy-margin auto`, otherwise none "
        "(`--likelihood-decoys` estimate it).",
    )
    parser.add_argument(
        "--hotspot-factor",
        type=float,
        default=None,
        help="`--decoder mixture` only. With `--mismatch-method likelihood`: drop decoded reads of barcodes "
        "(library or decoy) that collect more than this many times the decoded reads "
        "their exact matches predict (and more than 20), as reads of a recurring junk "
        "sequence decoded to the nearest candidate. Decoys are credited with at least "
        "the median library barcode's exact matches. 0 keeps them; otherwise at least "
        "1. Default: 10. With `--min-q-mean auto`, hotspots are found after the "
        "corrected reads' `Q_mean` cutoff; skipped with `--no-likelihood-correction`. "
        "The reads table keeps all reads, with a `hotspot` column.",
    )
    parser.add_argument(
        "--min-decoy-margin",
        type=_min_decoy_margin,
        default=None,
        help="`--decoder mixture` only. With `--mismatch-method likelihood`: assign "
        "only reads whose likelihood beats that of their best competing decoy by at "
        "least this many log units (`library_decoy_margin`), as junk fits library "
        "barcodes and decoys about equally. A number, or `auto` to choose it jointly "
        "with the peak threshold (with `--threshold-peaks auto`; a number there "
        "fixes the peak cutoff), keeping the most estimated true library matches "
        "whose estimated false match rate (95%% upper bound) is at most "
        "`--max-false-match-rate` (default 0.01). The rate is estimated from "
        "held-out decoys scored like library barcodes, `--likelihood-estimation-"
        "decoys` (`spaced` unless given), since the decoys the margin is measured "
        "against underestimate it; `--likelihood-decoys spaced` is recommended. "
        "Default: no margin cutoff.",
    )
    parser.add_argument(
        "--min-q-mean",
        choices=["auto", "none"],
        default=None,
        help="`--decoder mixture` only. With `--min-decoy-margin auto`: also choose "
        "`Q_mean` cutoffs from the held-out decoys, one for exact library matches "
        "(jointly with the peak and margin cutoffs, at `--max-false-match-rate`) and "
        "one for reads decoding changed (at `--max-false-match-rate-corrected`). "
        "With `--threshold-peaks auto` and the decoy method (no likelihood "
        "decoding): choose one `Q_mean` cutoff, applied to all reads, jointly with "
        "the peak threshold under `--false-match-rate-criterion`. "
        "Spots called without real signal have a low `Q_mean` at any peak, so the "
        "peak cutoff can drop, and most false decoded reads are removed. `none` turns "
        "the cutoffs off. Default: `auto` for `--decoder mixture` wherever one of the "
        "two searches above applies, otherwise no `Q_mean` cutoffs.",
    )
    parser.add_argument(
        "--max-false-match-rate-corrected",
        type=float,
        default=None,
        help="With `--min-q-mean auto` and `--mismatch-method likelihood`: largest "
        "estimated false match rate (95%% upper bound) of the corrected reads kept, "
        "which sets their `Q_mean` cutoff; if no cutoff meets it, corrected reads are "
        "not assigned. Default: 0.05.",
    )
    parser.add_argument(
        "--threshold-peaks-crosstalk",
        type=str,
        default=None,
        help="Spots in labels used to estimate the crosstalk matrix: a number keeps "
        "spots with `peak` above it; `auto` chooses the threshold that best separates "
        "spots with high quality scores (Q_mean >= 60) under the max decoder, from a "
        "sample of `--crosstalk-nreads` spots; `none` uses all spots; any other value "
        "is a pandas query (e.g. `peak > 100`). Default: `auto`. Ignored, with a "
        "warning, when crosstalk correction is off.",
    )

    parser.add_argument(
        "--crosstalk-correction-method",
        default=None,
        help="Method to estimate and remove channel crosstalk (bleed-through of one "
        "channel's dye into others): `median` estimates it from the median intensities "
        "of spots called as each base, `li_and_speed` by the method of Li and Speed "
        "(1999), and `none` turns correction off. Default: `median`, or `none` with "
        "`--decoder mixture`, whose model estimates and absorbs crosstalk itself. "
        "Encodings with bases that fire several channels always use `none`.",
        choices=["li_and_speed", "median", "none"],
    )
    parser.add_argument(
        "--crosstalk-correction-by-t",
        help="Correct crosstalk separately for each cycle. Ignored, with a warning, "
        "when crosstalk correction is off.",
        action="store_true",
    )
    parser.add_argument(
        "--crosstalk-nreads",
        help="With `--threshold-peaks-crosstalk auto`: number of randomly sampled "
        "spots used to choose the crosstalk peak threshold. The crosstalk matrix "
        "itself uses all spots above the threshold. Use -1 (or 0) to sample all "
        "spots (default 500,000). Ignored, with a warning, when crosstalk correction "
        "is off.",
        default=None,
        type=int,
    )

    parser.add_argument(
        "--crosstalk-min-unique-bases",
        help="Minimum number of different bases (A, C, G, T) a read must contain across "
        "all cycles to be used when estimating crosstalk correction. For example, a "
        "read called AAAAAA has 1 unique base and ACAACA has 2. Use 2 to ignore reads "
        "with the same base in every cycle, which are often autofluorescence, debris, "
        "or other false-positive spots. Use 1 to include all reads. Only affects "
        "crosstalk estimation, for which bases are called as the brightest channel; "
        "all reads are still base called and assigned to labels (default 1). Ignored, "
        "with a warning, when crosstalk correction is off.",
        default=None,
        type=int,
    )
    parser.add_argument(
        "--read-chunk-size",
        help="Number of reads per chunk. Reads in different chunks are processed in "
        "parallel. Use `auto` to choose from the number of reads and dask worker "
        "threads (about 3 chunks per thread, 50,000 to 500,000 reads per chunk), or "
        "a value <= 0 (e.g. -1) for a single chunk.",
        default="auto",
        type=_read_chunk_size,
    )
    parser.add_argument(
        "--all-labels",
        action="store_true",
        help="Also call spots outside labels; they are written to the reads table "
        "(`label` 0) but not assigned, and crosstalk is still estimated from spots "
        "in labels. Default: only spots in labels.",
    )

    subset_arg(parser)

    parser.add_argument(
        "--bases",
        dest="bases",
        default="GTAC",
        help="One base letter per image channel, in channel order. With "
        "`--encoding`, it must still have one letter per channel but only names the "
        "channels.",
    )
    parser.add_argument(
        "--barcode-col",
        help="Name of the barcode column in `--barcodes`. Barcodes are cut to the "
        "bases at the sequenced cycles (e.g. the first 12 of a 20-nt sgRNA), so "
        "longer sequences can be given.",
        default="barcode",
    )
    parser.add_argument(
        "--save-bases",
        help="Also write per-spot intensities for each cycle and channel (`bases/`), "
        "before and, if crosstalk correction runs, after correction.",
        action="store_true",
    )

    force_arg(parser)

    no_version_arg(parser)
    dask_client_arg(parser)
    dask_cluster_arg(parser)
    parser.set_defaults(
        func=lazy_handler("scallops.cli.pooled_if_sbs:reads_main"), save=[]
    )


def _create_spot_detect_parser(subparsers, default_help):
    """Creates the parser for the spot-detect command.

    :param subparsers: Subparser object to register the command.
    :param default_help: Boolean flag to enable default help formatting.
    """
    parser = add_command(
        subparsers,
        "spot-detect",
        default_help,
        help="In-situ spot detection",
        description="Run pooled in-situ sequencing spot detection. "
        "Outputs table of all candidate peaks and `max`, the input images with LoG and "
        "maximum filters applied. Optionally also outputs the `std` image, which "
        "contains the standard deviation over cycles, followed by the mean across "
        "channels to identify spot locations and the `LoG` image, which contains the "
        "LoG filtered image.",
    )
    required = parser.add_argument_group("required arguments")
    images_arg(required)

    required.add_argument(
        "-o",
        "--output",
        dest="output",
        help="Path to output Zarr containing `peaks`, `max`, and optionally `std` "
        "and `log`",
        required=True,
    )
    required.add_argument(
        "-c",
        "--channel",
        nargs="+",
        dest="channels",
        type=int,
        required=True,
        help="Channel indices (0-based) to use for spot detection",
    )

    image_pattern_arg(parser)

    parser.add_argument(
        "--max-filter-width",
        dest="max_filter_width",
        help="Neighborhood size for max filtering on Laplacian-of-Gaussian filtered "
        "SBS data, dilating sequencing channels to compensate for single-pixel "
        "alignment error",
        default=3,
        type=int,
    )

    parser.add_argument(
        "--sigma-log",
        dest="sigma_log",
        help="Size of gaussian kernel used in Laplacian-of-Gaussian filter. With "
        "several values, peaks are found at each sigma, then peaks at different sigmas "
        "within 1 pixel of each other are merged, keeping the one with the largest "
        "peak value, so a spot found at several sigmas is reported once.",
        nargs="+",
        default=1,
        type=float,
    )
    parser.add_argument(
        "--peak-neighborhood-size",
        dest="peak_neighborhood_size",
        help="Neighborhood size for peak detection (at least 2). The "
        "peak value is the maximum minus the minimum of the std image in this "
        "neighborhood.",
        default=5,
        type=int,
    )

    parser.add_argument(
        "--cycles",
        nargs="+",
        type=int,
        help="Optional subset of cycle indices (0-based) to include.",
    )
    parser.add_argument(
        "--chunks",
        help="Chunk size to use to perform parallel spot detection. If not specified, "
        "image chunk size is used",
        type=int,
    )
    parser.add_argument(
        "--percentile-min",
        type=float,
        help="Percentile min for normalization",
    )
    parser.add_argument(
        "--percentile-max",
        help="Percentile max for normalization",
        type=float,
    )
    z_index_arg(parser)
    groupby_arg(parser)
    subset_arg(parser)
    force_arg(parser)
    dask_client_arg(parser)
    dask_cluster_arg(parser)

    parser.add_argument(
        "--save",
        help="Additional outputs to save",
        nargs="*",
        choices=["log", "std"],
    )
    parser.add_argument(
        "--expected-cycles",
        help="Validate that the specified number of cycles are provided.",
        type=int,
    )

    no_version_arg(parser)
    parser.add_argument(
        "--spot-detection-method",
        help=argparse.SUPPRESS,
        default="log",
        choices=["log", "spotiflow", "u-fish", "piscis"],
    )
    parser.add_argument(
        "--spot-detection-n-cycles",
        help=argparse.SUPPRESS,
        type=int,
    )
    parser.set_defaults(
        func=lazy_handler("scallops.cli.pooled_if_sbs:spot_detect_main"),
    )


def _create_parser(subparsers, default_help):
    """Creates the top-level parser for the `pooled-sbs` command.

    :param subparsers: Subparser object to register the command.
    :param default_help: Boolean flag to enable default help formatting.
    """
    parser = add_command(
        subparsers,
        "pooled-sbs",
        default_help,
        help="SBS image processing",
        description="SBS image processing pipeline.",
    )
    subparsers = parser.add_subparsers(help="Sub-command help.")
    _create_spot_detect_parser(subparsers, default_help)
    _create_reads_parser(subparsers, default_help)
    _create_merge_parser(subparsers, default_help)


#    _create_napari_parser(subparsers, default_help)
