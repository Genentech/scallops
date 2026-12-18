*****************
Release Notes
*****************

* Unreleased
    * ``scallops pooled-sbs reads`` has a ``--decoder`` option to choose the base caller:
      ``max`` (default, as before; ``decode_max``) and ``mixture`` (``decode_mixture``).
      ``--encoding`` gives the channels each base fires, one bit per channel, so the
      command can decode 2-color data (``--encoding A=11 C=10 T=01 G=00``) and data with
      a base that fires no channel, such as 3-color NIS-seq
      (``--encoding A=100 T=010 C=001 G=000``). Bases that fire several channels need
      ``--decoder mixture``.


* v1.0.4, December 17, 2026
    * ``scallops pooled-sbs spot-detect`` with several ``--sigma-log`` values reports each
      spot once. Peaks are still found at each sigma, but peaks at different sigmas within 1
      pixel of each other are merged, keeping the one with the largest ``peak`` value.
    * ``scallops registration elastix`` can align on several channels at once:
      ``--moving-channel`` and ``--fixed-channel`` accept more than one index, combined with
      ``--combine-channels median`` (default, as before) or ``mean``. The mean can be weighted
      (``--channel-weights``) and each channel can be scaled to a common range first
      (``--equalize-channels``). The same options are available in ``itk_align_to_reference_time``
      (``channel_combine``, ``channel_weights``, ``equalize_channels``). With in situ sequencing
      cycles that have no DAPI, aligning on the four base channels is a way to register the cycles
      without a nuclear channel.
    * The ``granularity`` and ``neighbors`` features are now measured on the whole image instead
      of on each batch of objects, so its values change.
    * The features (``intensity``, ``intensitydistribution``,
      ``intensitydistributionzernike``, ``sizeshape``, ``colocalization``, ``haralick``) use cp-measure's
      numba backends, 1.4x to 70x faster per block depending on the feature.
    * The ``intensitydistribution`` feature pads each batch of objects by 1 pixel, as
      ``intensity`` does, so its values can change slightly for objects whose bounding box reaches
      the edge of their batch's crop.
    * The OPS WDL workflow can run segmentation on a GPU: set ``segment_nuclei_gpu_count``
      and ``segment_nuclei_gpu_type`` (or the ``segment_cell_`` equivalents), and set
      ``gpu_docker`` to a GPU build of the image, which is used for the tasks that run on a
      GPU. ``nvidia_driver_version`` sets the driver on Cromwell with the PAPI v2 backend.

* v1.0.3, November 20, 2026
    * When registering timepoints of the moving image to each other (no fixed image),
      labels are matched to their timepoint by name (``{image_key}-{t}-...``) and each is
      transformed to the reference timepoint. Labels at the reference timepoint or that
      match no timepoint are skipped with a warning.
    * The WDL ``intersects_boundary`` task uses ``intersects-boundary_*``, adding one
      column per non-reference phenotype round instead of only the first.
    * Add a ``costes`` option to the ``colocalization`` feature to skip the slow Costes
      features.
    * Fix runaway memory use when writing an image whose metadata lists several source
      zarr groups.

* v1.0.2, November 9, 2026
    * The ``norm-features`` and ``rank-features`` commands are replaced by the new ``pert-map``
      command, with subcommands ``normalize``, ``filter``, ``rank``, ``aggregate``, ``pca``,
      ``tvn``, ``similarity-matrix``, ``enrichment`` and ``recall``.
    * ``imcomposite`` now takes separate row and column facets.
    * Add the ``puncta`` feature, which detects small bright spots (vesicles, granules, Golgi
      fragments) in each label and measures their number, size, intensity and spatial
      distribution, using a threshold relative to each cell's local background.
    * Add ``segment overlap`` (also added to the WDL workflow), which computes the overlap
      between nuclei and cells and renumbers cells to match nuclei for non-watershed-based
      cell segmentation algorithms.
    * Segmentation can use a separate channel and smoothing for the threshold mask
      (``--mask-channel``, ``--mask-sigma``).
    * Stitching can correct alignment between channels
      (``--alignment-correction-channels``, ``--alignment-correction-params``,
      ``--alignment-correction-channel-order``). Parameters are estimated per well when not
      given.
    * Stitching detects Araceli JSON metadata automatically.
    * ``--labels`` accepts more than one directory. When a label appears in several, the last
      one wins.
    * Faster read calling and barcode assignment.
    * Stitching releases the GIL, doesn't lock when writing the fused image, and no longer
      needs shared memory.
    * ITK registration loads images it reuses into memory only once.
    * Processes writing to the same zarr store can now create shared groups at the same time
      without failing.
    * When registering timepoints of a moving image with different numbers of channels without
      ``--unroll-channels``, pad timepoints with leading empty channels to match the timepoint
      with the most channels instead of unrolling channels. ``--moving-channel`` indexes the
      padded channels.

* v1.0.1, August 4, 2026
    * Remove support for zarr <3.
    * Only compute features for cells with a valid barcode by default in WDL workflow.
    * Add option to align across channels in stitching within a tile when outputting stitched image.
    * Add option to select time index for illumination correction and stitching (e.g. for live imaging based phenotype data).

* v1.0.0, March 19, 2026
    * Initial release.
