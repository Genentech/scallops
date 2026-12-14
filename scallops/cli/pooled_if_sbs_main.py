import argparse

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
        help="`Barcode` column in barcodes CSV",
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
        description="Run pooled in-situ sequencing read calling. "
        "Outputs reads, barcodes to labels assignments, crosstalk matrix, and table with corrected and uncorrected base intensities. ",
    )
    required = parser.add_argument_group("required arguments")
    required.add_argument(
        "--spots",
        required=True,
        dest="spots",
        help="Zarr output from `scallops pooled-sbs spot-detect`",
    )
    labels_arg(required)

    required.add_argument(
        "--label-name",
        help="Name of labels to use. For example `nuclei` or `cell`",
        required=True,
    )
    barcodes_arg(required)
    output_dir_arg(required)

    parser.add_argument(
        "--decoder",
        default="max",
        choices=["max", "mixture", "polar", "se"],
        help="Base calling method: `max` assigns the brightest channel, `mixture` "
        "fits a mixture model, `polar` uses polar-coordinate classification, and `se` uses "
        "the signed-encoding decoder.",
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
        default=0.2,
        help="For `--decoder max` only: call the base that fires no channel in a cycle "
        "when every channel is below this fraction of the spot's maximum intensity "
        "across all cycles.",
    )
    parser.add_argument(
        "--read-quality-filter",
        type=float,
        help="Filter reads before assigning reads to labels",
    )

    parser.add_argument(
        "--min-area",
        type=float,
        help="Filter labels with area < `min-area`",
    )
    parser.add_argument(
        "--max-area",
        type=float,
        help="Filter labels with area > `max-area`",
    )

    parser.add_argument(
        "--mismatches",
        dest="n_mismatches",
        type=int,
        help="Correct reads <= `mismatches` from closest match in `barcodes`",
    )
    parser.add_argument(
        "--expand-labels-distance",
        type=int,
        help="Expand labels by `expand-labels-distance` when matching reads to labels.",
    )

    parser.add_argument(
        "--threshold-peaks",
        default="auto",
        dest="threshold_peaks",
        type=str,
        help="Filter reads before assigning reads to labels. Use `auto` to automatically"
        " determine threshold.",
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
        help="For `--threshold-peaks-method decoy`: `local` takes the lowest threshold "
        "where the reads just above it have an estimated false match rate of at most "
        "`--max-false-match-rate`, so a pile of low-peak spots with mostly false "
        "matches is cut. `overall` takes the lowest threshold where all kept matches "
        "together reach it. Default: `local`.",
    )
    parser.add_argument(
        "--max-false-match-rate",
        type=float,
        default=None,
        help="For `--threshold-peaks-method decoy`: largest acceptable estimated share "
        "of barcode matches that are false, at the threshold for the `local` criterion "
        "(default 0.05) or of all kept matches for `overall` (default 0.01).",
    )
    parser.add_argument(
        "--threshold-peaks-crosstalk",
        type=str,
        default="auto",
        help="Threshold for `peaks` for identifying sequencing reads used in "
        "crosstalk correction. Use `auto` to automatically determine threshold.",
    )

    parser.add_argument(
        "--crosstalk-correction-method",
        default="median",
        help="Method to correct channel crosstalk",
        choices=["li_and_speed", "median", "none"],
    )
    parser.add_argument(
        "--crosstalk-correction-by-t",
        help="Correct crosstalk separately for each cycle",
        action="store_true",
    )
    parser.add_argument(
        "--crosstalk-nreads",
        help="Number of reads to sample to compute crosstalk correction using"
        " `auto` crosstalk threshold. Use -1 to include all reads.",
        default=500000,
        type=int,
    )

    parser.add_argument(
        "--crosstalk-min-unique-bases",
        help="Minimum number of different bases (A, C, G, T) a read must contain across "
        "all cycles to be used when estimating crosstalk correction. For example, a "
        "read called AAAAAA has 1 unique base and ACAACA has 2. Use 2 to ignore reads "
        "with the same base in every cycle, which are often autofluorescence, debris, "
        "or other false-positive spots. Use 1 to include all reads. Only affects "
        "crosstalk estimation; all reads are still base called and assigned to labels.",
        default=1,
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
        help="Call reads both in and outside labels.",
    )

    subset_arg(parser)

    parser.add_argument(
        "--bases",
        dest="bases",
        default="GTAC",
        help="ISS bases",
    )
    parser.add_argument(
        "--barcode-col",
        help="`Barcode` column in barcodes CSV",
        default="barcode",
    )
    parser.add_argument(
        "--save-bases",
        help="Save individual base intensities",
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
