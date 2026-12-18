************
API
************

The Python API exposes the building blocks behind the ``scallops`` command line, so each step of an
optical pooled screen analysis can be run, inspected, or customized from Python. It covers reading
and writing images and experiments, registration and stitching, segmentation, in situ sequencing
decoding (pixel- and spot-based), per-object feature extraction, and visualization.

Images are handled as `xarray <https://xarray.dev>`_ and `dask <https://www.dask.org>`_ arrays, so
most functions compute lazily and in chunks: they scale from a single tile in memory to whole wells
on a cluster. Feature extraction returns pandas or dask DataFrames; feature normalization, ranking,
and aggregation work on `AnnData <https://anndata.readthedocs.io>`_ objects.

Experiment Data Structure
=========================
:class:`~scallops.experiment.elements.Experiment` maps keys (for example a well and tile,
``A01-102``) to images and labels. :func:`~scallops.io.read_experiment` returns one.

.. autosummary::
    :toctree: generated

    scallops.experiment.elements.Experiment


Reading
=======
Read images (TIFF, OME-TIFF, ND2, and OME-Zarr; other formats need an additional bioio reader
plugin), whole experiments, barcode libraries, and in situ sequencing reads, and
convert between physical and pixel coordinates using image metadata.

.. autosummary::
    :toctree: generated

    scallops.io.get_image_spacing
    scallops.io.get_pixel_positions
    scallops.io.physical_coords_to_px
    scallops.io.read_barcodes
    scallops.io.read_experiment
    scallops.io.read_image
    scallops.io.read_in_situ_reads_and_barcodes
    scallops.zarr_io.read_ome_zarr_array


Writing
=======
Save experiments and images as OME-Zarr or OME-TIFF, build ImageJ hyperstacks, and export
per-object crops.

.. autosummary::
    :toctree: generated

    scallops.experiment.elements.Experiment.save
    scallops.io.create_multiscene_hyperstack
    scallops.io.save_ome_tiff
    scallops.io.save_stack_imagej
    scallops.io.to_label_crops
    scallops.zarr_io.write_zarr


Illumination Correction
=======================
Estimate an illumination correction image from many images, and apply it.

.. autosummary::
    :toctree: generated

    scallops.illumination_correction.apply_illumination_correction
    scallops.illumination_correction.smooth_and_rescale


Features
========
Locate labeled objects (for example nuclei or cells) and measure per-object features such as
intensity, size and shape, texture, colocalization, granularity, and puncta.

.. autosummary::
    :toctree: generated

    scallops.features.find_objects.find_objects
    scallops.features.generate.label_features

Perturbation Maps
-----------------
Build perturbation maps from per-object features (the ``scallops pert-map`` command): filter and
normalize the features, reduce them with PCA, rank them for each perturbation against a reference (for example
non-targeting controls), aggregate them per perturbation, apply typical variation normalization, and benchmark the
resulting similarities against known relationships.

.. autosummary::
    :toctree: generated

    scallops.features.preprocessing.filter_data
    scallops.features.normalize.normalize_features
    scallops.features.decomposition.PCA
    scallops.features.normalize.typical_variation_normalization
    scallops.features.rank.rank_features
    scallops.features.agg.agg_features
    scallops.features.map_eval.pairwise_similarities
    scallops.features.map_eval.recall
    scallops.features.map_eval.read_corum
    scallops.features.map_eval.read_gmt


Registration
============
Align images across channels, cycles, and imaging rounds, and apply the resulting transforms to
images and labels.

Cross-Correlation
-----------------
Translation-only alignment with scikit-image's `phase cross-correlation`_, within and between
cycles.

.. autosummary::
    :toctree: generated

    scallops.registration.crosscorrelation.align_image
    scallops.registration.crosscorrelation.align_images

ITK
---
Registration with ITK_ (elastix), configured by an elastix parameter object, of single images or
time series to a reference time point, and transforming images and labels with the result.

.. autosummary::
    :toctree: generated

    scallops.registration.itk.itk_align
    scallops.registration.itk.itk_align_to_reference_time
    scallops.registration.itk.itk_transform_image
    scallops.registration.itk.itk_transform_labels

Landmarks
---------
Find matching landmarks between two images by template matching over a grid. ITK registration
uses them to compute an initial transform between imaging rounds.

.. autosummary::
    :toctree: generated

    scallops.registration.landmarks.find_landmarks
    scallops.registration.landmarks.match_template


Pixel-Based Decoding
====================
Decode barcodes pixel by pixel: reshape a multi-cycle image into per-pixel intensity vectors,
normalize them, and match each to the nearest codeword in a codebook.

.. autosummary::
    :toctree: generated

    scallops.codebook.decode_metric
    scallops.codebook.estimate_scale_factors
    scallops.codebook.image_to_codes
    scallops.codebook.unit_norm


Spot-Based Decoding
===================
In situ sequencing by synthesis (SBS): detect sequencing spots, call a base per spot and cycle,
match the resulting reads to a barcode library, and assign barcodes to cells.

Spot Detection
--------------
Filter the sequencing images, find candidate spots, and choose a peak threshold.

.. autosummary::
    :toctree: generated

    scallops.spots.find_peaks
    scallops.spots.max_filter
    scallops.spots.normalize_base_intensities
    scallops.spots.peak_thresholds_from_bases
    scallops.spots.peak_thresholds_from_reads
    scallops.spots.select_threshold_from_decoys
    scallops.spots.std
    scallops.spots.thresholds_from_decoys
    scallops.spots.transform_log

Base Calling
------------
Correct channel crosstalk, call bases from spot intensities, and score their quality.

.. autosummary::
    :toctree: generated

    scallops.reads.apply_channel_crosstalk_matrix
    scallops.reads.channel_crosstalk_matrix
    scallops.reads.decode_max
    scallops.reads.estimate_phasing
    scallops.reads.peaks_to_bases
    scallops.reads.quality_softmax

Barcodes
--------
Match reads to a barcode library (correcting mismatches), estimate chance matches with decoy
barcodes, assign barcodes to labels, and join the result with phenotype tables.

.. autosummary::
    :toctree: generated

    scallops.reads.assign_barcodes_to_labels
    scallops.reads.barcode_n_unique_bases
    scallops.reads.barcode_to_prefix
    scallops.reads.correct_mismatches
    scallops.reads.decode_mixture
    scallops.reads.decode_max
    scallops.reads.decode_polar
    scallops.reads.decode_se
    scallops.reads.fit_base_mixture
    scallops.reads.longest_homopolymer_run
    scallops.reads.make_decoy_barcodes
    scallops.reads.make_encoding
    scallops.reads.merge_sbs_phenotype

Quality Control
---------------
Summarize base and read statistics, and base-call mismatches against the barcode library.

.. autosummary::
    :toctree: generated

    scallops.reads.base_counts
    scallops.reads.read_statistics
    scallops.reads.summarize_base_call_mismatches


Segmentation
============

Nuclei Segmentation
-------------------
Segment nuclei with Cellpose, StarDist, or watershed.

.. autosummary::
    :toctree: generated

    scallops.segmentation.cellpose.segment_nuclei_cellpose
    scallops.segmentation.stardist.segment_nuclei_stardist
    scallops.segmentation.watershed.segment_nuclei_watershed

Cell Segmentation
-----------------
Segment cells with Cellpose, or by propagation or watershed from nuclei, which matches each
cell's label to its nucleus's.

.. autosummary::
    :toctree: generated

    scallops.segmentation.cellpose.segment_cells_cellpose
    scallops.segmentation.propagation.segment_cells_propagation
    scallops.segmentation.watershed.segment_cells_watershed

Segmentation Utilities
----------------------
Prepare segmentation input (channel summaries, thresholds, masks), filter and clean up labels,
and match labels between segmentations (for example nuclei to cells) by overlap.

.. autosummary::
    :toctree: generated

    scallops.segmentation.util.assign_labels_by_overlap
    scallops.segmentation.util.close_labels
    scallops.segmentation.util.cyto_channel_summary
    scallops.segmentation.util.image2mask
    scallops.segmentation.util.label_overlap
    scallops.segmentation.util.relabel_by_assignment
    scallops.segmentation.util.remove_boundary_labels
    scallops.segmentation.util.remove_labels
    scallops.segmentation.util.remove_labels_regionprops
    scallops.segmentation.util.remove_masked_regions
    scallops.segmentation.util.remove_small_objects_std
    scallops.segmentation.util.threshold_quantile


Stitching Utilities
===================
Helpers for stitched images.

.. autosummary::
    :toctree: generated

    scallops.stitch.utils.tile_overlap_mask


Xarray and Experiment Operations
================================
Apply a function over every combination of an xarray DataArray's dimension values (for example
each time point and channel), or over every image in one or more experiments.

.. autosummary::
    :toctree: generated

    scallops.xr.apply_data_array
    scallops.xr.iter_data_array
    scallops.experiment.util.map_images


Visualization
=============
Plots and viewers for images, labels, sequencing results, and feature distributions.

Composites
----------
Additive-blended color composites of images and experiments, and montages of labeled objects.

.. autosummary::
    :toctree: generated

    scallops.visualize.composite.experiment_composite
    scallops.visualize.composite.imcomposite
    scallops.visualize.composite.label_montage

Crosstalk
---------
Pairwise scatter plots of channel intensities, for inspecting crosstalk between sequencing
channels.

.. autosummary::
    :toctree: generated

    scallops.visualize.crosstalk.pairwise_channel_scatter_plot

Distributions
-------------
Compare feature distributions and effect sizes across perturbations.

.. autosummary::
    :toctree: generated

    scallops.visualize.distribution.cdf_plot
    scallops.visualize.distribution.comparative_effect_scatter
    scallops.visualize.distribution.ridge_plot
    scallops.visualize.distribution.volcano_plot

Heatmaps
--------
Heatmaps of base-call mismatches, read identity per cell, and per-well or per-tile summary
statistics laid out by plate.

.. autosummary::
    :toctree: generated

    scallops.visualize.heatmap.base_call_mismatches_heatmap
    scallops.visualize.heatmap.in_situ_identity_matrix_plot
    scallops.visualize.heatmap.plate_heatmap
    scallops.visualize.heatmap.plot_well_aggregated_heatmaps

Histograms
----------
Histograms of channel intensities and of barcode reads per cell.

.. autosummary::
    :toctree: generated

    scallops.visualize.histogram.channel_hist_plot
    scallops.visualize.histogram.in_situ_barcode_hist_plot

Images
------
Image montages at feature percentiles, whole-plate image layouts, and tile positions over a
stitched image.

.. autosummary::
    :toctree: generated

    scallops.visualize.imshow.plot_percentile_montage
    scallops.visualize.imshow.plot_plate
    scallops.visualize.imshow.tiles_over_stitch

Napari
------
View images, experiments, and base calls in napari_, and estimate radial lens distortion
interactively.

.. autosummary::
    :toctree: generated

    scallops.visualize.napari.imnapari
    scallops.visualize.napari.experiment_napari
    scallops.visualize.napari.add_bases
    scallops.visualize.napari.radial_distortion_estimation

Plot Utilities
--------------
Per-channel contrast thresholds, and axis labels drawn in several colors (for example one per
channel).

.. autosummary::
    :toctree: generated

    scallops.visualize.utils.channel_thresholds
    scallops.visualize.utils.multicolor_labels


Datasets
========
Example datasets, downloaded and cached on first use, for tutorials and testing.

.. autosummary::
    :toctree: generated

    scallops.datasets.example_feature_summary_stats
    scallops.datasets.feldman_2019_small

.. _`phase cross-correlation`: https://scikit-image.org/docs/stable/api/skimage.registration.html#skimage.registration.phase_cross_correlation
.. _ITK: https://itk.org/Doxygen/html/RegistrationPage.html
.. _napari: https://napari.org
