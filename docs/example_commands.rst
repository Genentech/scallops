*********************
Command Line Examples
*********************

Welcome to the command-line guide for SCALLOPS. This documentation walks you through the complete image processing and
analysis pipeline, designed specifically for large-scale optical pooled screens (OPS).

The SCALLOPS pipeline takes you from raw, uncorrected microscope image tiles to fully registered, segmented datasets,
feature extraction, and downstream statistical analysis.

.. note:: The :doc:`End-to-End notebook <notebooks/End-to-End>` walks through this pipeline step by step using data from the `PERISCOPE study <https://github.com/broadinstitute/2022_PERISCOPE>`_.


Illumination Correction
========================
Illumination correction is computed separately for each well, cycle, and channel using all image tiles as
input. It is calculated by aggregating the images (mean by default; median or min with ``--agg-method``), applying a
median filter with a disk-shaped footprint whose area is 1/20 of the image area (change the radius with
``--smooth``), and rescaling using the 2nd
percentile as a robust minimum (disable with ``--no-rescale``). This method is equivalent to CellProfiler's CorrectIlluminationCalculate_
module with option "Regular", "All", "Median Filter". The algorithm was originally benchmarked using ~250 images per
plate to calculate plate-wise illumination correction functions `(Singh et al. J Microscopy, 2014)`_.

Example flat-field image:

.. image:: _static/flatfield.png

Example::

   # illumination correction per cycle in well 3 of ISS data
   scallops illum-corr agg \
   --agg-method mean \
   --images "s3://xxx-input/" \
   --image-pattern "20231010_10x_6W_SBS_c{t}/plate{plate}/Well{well}_Point{skip}_{skip}_Channel{skip}_Seq{skip}.nd2" \
   --output "s3://xxx/stitch/iss/illumination_correction/" \
   --groupby plate well t \
   --subset "A-3-*"

   # illumination correction per cycle in well 3 of IF & FISH data
   scallops illum-corr agg \
   --agg-method mean \
   --images "s3://xxx-input/" \
   --image-pattern "{skip}_20x_6W_{t}/plate{plate}/Well{well}_Point{skip}_{skip}_Channel{skip}_Seq{skip}.nd2" \
   --output "s3://xxx/stitch/pheno/illumination_correction/" \
   --groupby plate well t \
   --subset "A-3-IF" "A-3-FISH"


Stitch
=======

Each well and cycle is stitched independently into an OME Zarr image. The stage positions are read directly from a
large number of file formats (including nd2). Illumination correction is applied by dividing the image intensity by the
flatfield image when writing the stitched image.


Example::

   scallops stitch \
   --images "s3://xxx-input/" \
   --image-pattern "20231010_10x_6W_SBS_c{t}/plate{plate}/Well{well}_Point{skip}_{skip}_Channel{skip}_Seq{skip}.nd2" \
   --ffp "s3://xxx/stitch/iss/illumination_correction/{plate}-{well}-{t}.ome.tiff" \
   --image-output "s3://xxx/stitch/iss/stitch/stitch.zarr" \
   --report-output "s3://xxx/stitch/iss/stitch/report" \
   --groupby plate well t \
   --subset "A-3-*"

   scallops stitch \
   --images "s3://xxx-input/" \
   --image-pattern "{skip}_20x_6W_{t}/plate{plate}/Well{well}_Point{skip}_{skip}_Channel{skip}_Seq{skip}.nd2" \
   --ffp "s3://xxx/stitch/pheno/illumination_correction/{plate}-{well}-{t}.ome.tiff" \
   --image-output "s3://xxx/stitch/pheno/stitch/stitch.zarr"  \
   --report-output "s3://xxx/stitch/pheno/stitch/report"  \
   --groupby plate well t \
   --subset "A-3-IF" "A-3-FISH"


Channels can be aligned to the reference channel (``--align-channel``) when writing the stitched image, to correct
chromatic differences in magnification and position between channels. Give the channels to correct and the name of
every input channel; channels without values in the parameter file are estimated from the tiles of each well.

Example::

   scallops stitch \
   --images "s3://xxx-input/" \
   --image-pattern "{plate}/{skip}/experiment/timepoint0/{skip}_t0_{well}_s{tile}_w{c}_z{z}.tif" \
   --ffp "s3://xxx/stitch/pheno/illumination_correction/{plate}-{well}.ome.tiff" \
   --image-output "s3://xxx/stitch/pheno/stitch/stitch.zarr" \
   --report-output "s3://xxx/stitch/pheno/stitch/report" \
   --groupby plate well \
   --alignment-correction-channels all \
   --alignment-correction-channel-order DAPI FITC TRITC CY5 CY7 \
   --alignment-correction-params "s3://xxx/params/microscope-1-channel-alignment.json"


Register ISS Images
=====================

Register ISS images to first cycle.

Example::

    scallops registration elastix \
    --groupby plate well \
    --moving-image-pattern '{plate}-{well}-{t}' \
    --moving-output s3://xxx/ops/iss-registered-t0.zarr \
    --moving s3://xxx/stitch/iss/stitch/stitch.zarr/ \
    --transform-output s3://xxx/ops/iss-transforms-t0 \
    --subset A-3


Register Phenotype Images
=========================

Create a single image stack registered to the IF DAPI channel. ``--unroll-channels`` stacks the
channels of every phenotype round into the ``c`` dimension of the registered image, and ``--time`` selects
the reference round to align to. Rounds are ordered by their ``t`` value (here FISH before IF; use
``--sort`` to change the order), so the registered image has the FISH channels followed by the IF
channels.

Example::

    scallops registration elastix \
    --groupby plate well \
    --moving-image-pattern '{plate}-{well}-{t}' \
    --moving-output s3://xxx/ops/pheno-registered.zarr \
    --moving s3://xxx/stitch/pheno/stitch/stitch.zarr/ \
    --moving-label s3://xxx/stitch/pheno/stitch/stitch.zarr/ \
    --transform-output s3://xxx/ops/pheno-to-pheno-transforms \
    --subset A-3 \
    --label-output s3://xxx/ops/pheno-registered.zarr \
    --unroll-channels \
    --time IF


Segmentation
============

Segment the phenotype images. Note that there is a one-to-one correspondence between nuclei and cell labels when using
the watershed or propagation algorithms for cell segmentation. Cytosol labels are computed by
taking the difference between cell and nuclei labels.

Nuclei::


    scallops segment nuclei \
    --images s3://xxx/ops/pheno-registered.zarr \
    --groupby plate well \
    --image-pattern '{plate}-{well}' \
    --dapi-channel 4 \
    --output s3://xxx/ops/segment.zarr \
    --subset A-3


Cells::


    scallops segment cell \
    --images s3://xxx/ops/pheno-registered.zarr \
    --groupby plate well \
    --image-pattern '{plate}-{well}' \
    --cyto-channel 6 \
    --nuclei-label s3://xxx/ops/segment.zarr \
    --output s3://xxx/ops/segment.zarr \
    --subset A-3


Register Phenotype to ISS & Transfer Segmentation Labels
========================================================

Register the phenotype image to the ISS image and transfer the segmentation labels
from phenotype image coordinates to ISS coordinates. Also output the registered phenotype DAPI channel, which will be
used later for QC.

Example::

    scallops registration elastix \
    --groupby plate well \
    --moving-image-pattern '{plate}-{well}' \
    --moving-output s3://xxx/ops/pheno-to-iss-registered.zarr \
    --moving s3://xxx/ops/pheno-registered.zarr \
    --moving-label s3://xxx/ops/segment.zarr \
    --fixed s3://xxx/stitch/iss/stitch/stitch.zarr/ \
    --fixed-image-pattern '{plate}-{well}-{t}' \
    --transform-output s3://xxx/ops/pheno-to-iss-transforms \
    --subset A-3 \
    --label-output s3://xxx/ops/pheno-to-iss-registered.zarr \
    --output-aligned-channels-only


Spot Detection
===============

Each ISS channel is filtered with a Laplacian of Gaussian (LoG). Candidate spots are the peaks of the
standard deviation of the LoG images over cycles, averaged across channels. If there is only one cycle, the
standard deviation across channels is used instead. ``--channel`` selects the ISS channels (one per base).


Example::

    scallops pooled-sbs spot-detect \
    --output s3://xxx/ops/spot-detect.zarr \
    --image-pattern '{plate}-{well}' \
    --images s3://xxx/ops/iss-registered-t0.zarr \
    --channel 1 2 3 4 \
    --groupby plate well \
    --subset A-3

Read calling
============
Call a read at each candidate spot: at every cycle, the base is the channel with the highest intensity
after correcting for crosstalk between channels. Reads are assigned to the label that contains them
(``--label-name cell`` uses the ``-cell`` labels in ``--labels``, which here are the segmentation labels
transferred to ISS coordinates) and matched against the barcodes CSV. Channels map to bases in the order
given by ``--bases`` (default ``GTAC``). See :ref:`outputs` for the tables that are written.

Example crosstalk before correction:

.. image:: _static/uncorrected.png


Example crosstalk after correction:

.. image:: _static/corrected.png



Example::

    scallops pooled-sbs reads \
    --spots s3://xxx/ops/spot-detect.zarr \
    --labels s3://xxx/ops/pheno-to-iss-registered.zarr \
    --label-name cell \
    --output s3://xxx/ops/reads \
    --subset A-3 \
    --barcodes s3://xxx/barcodes/dialout-5.csv


Find objects
==================
Find objects in a labeled array (output from segmentation). ``--label-suffix`` accepts several suffixes and
defaults to ``cell cytosol nuclei``, so the three commands below can also be run as one command with a single
``--output`` directory; results are written to one subdirectory per suffix.

Nuclei::

    scallops find-objects \
    --labels s3://xxx/ops/segment.zarr \
    --subset A-3 \
    --label-pattern {plate}-{well} \
    --label-suffix nuclei \
    --output s3://xxx/ops/objects-nuclei

Cells::

    scallops find-objects \
    --labels s3://xxx/ops/segment.zarr \
    --subset A-3 \
    --label-pattern {plate}-{well} \
    --label-suffix cell \
    --output s3://xxx/ops/objects-cell

Cytosol::

    scallops find-objects \
    --labels s3://xxx/ops/segment.zarr \
    --subset A-3 \
    --label-pattern {plate}-{well} \
    --label-suffix cytosol \
    --output s3://xxx/ops/objects-cytosol


Features
==================
Compute phenotype features.

Nuclei::

    scallops features \
    --features-nuclei 'intensity_*' \
    --labels s3://xxx/ops/segment.zarr \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/features-nuclei \
    --images s3://xxx/ops/pheno-registered.zarr \
    --objects s3://xxx/ops/objects-nuclei \
    --image-pattern '{plate}-{well}'

Cells::

    scallops features \
    --features-cell 'intensity_*' \
    --labels s3://xxx/ops/segment.zarr \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/features-cell \
    --images s3://xxx/ops/pheno-registered.zarr \
    --objects s3://xxx/ops/objects-cell \
    --image-pattern '{plate}-{well}'

Cytosol::

    scallops features \
    --features-cytosol 'intensity_*' \
    --labels s3://xxx/ops/segment.zarr \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/features-cytosol \
    --images s3://xxx/ops/pheno-registered.zarr \
    --objects s3://xxx/ops/objects-cytosol \
    --image-pattern '{plate}-{well}'

Mark Cells That Intersect Stitching Boundary
============================================

IF (Reference Phenotype used for registration)::

    scallops features \
    --features-cell intersects-boundary_0 \
    --labels s3://xxx/ops/segment.zarr \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/intersects-boundary \
    --images s3://xxx/stitch/pheno/stitch/stitch.zarr/labels/ \
    --objects s3://xxx/ops/objects-cell \
    --image-pattern '{plate}-{well}-IF-mask'

Non-reference phenotype rounds (e.g. FISH). The transformed masks of all non-reference rounds
are stacked as channels, so ``intersects-boundary_*`` adds one
``Location_IntersectsBoundary_Channel{i}`` column per round::

    scallops features \
    --features-cell 'intersects-boundary_*' \
    --labels s3://xxx/ops/segment.zarr \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/intersects-boundary-t \
    --images s3://xxx/ops/pheno-registered.zarr/labels/ \
    --objects s3://xxx/ops/objects-cell \
    --image-pattern '{plate}-{well}-{t}-mask'

Registration QC
==============================
Find objects in ISS image::

    scallops find-objects \
    --labels s3://xxx/ops/pheno-to-iss-registered.zarr \
    --subset A-3 \
    --label-pattern {plate}-{well} \
    --label-suffix nuclei \
    --output s3://xxx/ops/objects-nuclei-iss

Compute correlation in nuclei bounding boxes between ISS DAPI channel and the registered phenotype DAPI
channel (channel 0 of the phenotype image, the FISH DAPI)::


    scallops features \
    --features-nuclei correlation-pearson-box_0_s0 \
    --labels s3://xxx/ops/pheno-to-iss-registered.zarr \
    --objects s3://xxx/ops/objects-nuclei-iss \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/pheno-to-iss-qc \
    --images s3://xxx/ops/iss-registered-t0.zarr \
    --stack-images s3://xxx/ops/pheno-to-iss-registered.zarr \
    --image-pattern '{plate}-{well}' \
    --stack-image-pattern '{plate}-{well}' \
    --channel-rename '{"0":"ISS","s0":"PHENO"}'


Compute correlation in nuclei bounding boxes between ISS DAPI channel at t=0 and other times. This
example has 7 cycles of 5 channels each, with DAPI first, so the DAPI channels of the later cycles are
5, 10, ..., 30::

    scallops features \
    --features-nuclei correlation-pearson-box_0_5:35:5 \
    --labels s3://xxx/ops/pheno-to-iss-registered.zarr \
    --objects s3://xxx/ops/objects-nuclei-iss \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/iss-to-iss-qc \
    --images s3://xxx/ops/iss-registered-t0.zarr \
    --image-pattern '{plate}-{well}'


Compute correlation in nuclei bounding boxes between IF DAPI channel and FISH DAPI channel::

    scallops features \
    --features-nuclei correlation-pearson-box_0_4 \
    --labels s3://xxx/ops/segment.zarr \
    --objects s3://xxx/ops/objects-nuclei \
    --groupby plate well \
    --subset A-3 \
    --output s3://xxx/ops/pheno-to-pheno-qc \
    --images s3://xxx/ops/pheno-registered.zarr \
    --image-pattern '{plate}-{well}' \
    --channel-rename '{"0":"FISH","4":"IF"}'

Merge
======
Join the barcode assignments of each cell (``reads/labels``, written by the read calling step) with the
phenotype tables from the steps above: object locations (``objects-*``), features (``features-*``),
stitching-boundary flags (``intersects-boundary*``) and registration QC (``*-qc``). The barcodes CSV
adds the library annotations (for example the gene symbol) for each cell's barcodes. The result is one
table per well, indexed by cell label.

Example::

    scallops pooled-sbs merge \
    --sbs s3://xxx/ops/reads/labels \
    --output s3://xxx/ops/merge \
    --barcodes s3://xxx/barcodes/dialout-5.csv \
    --phenotype s3://xxx/ops/objects-nuclei \
    s3://xxx/ops/objects-cell \
    s3://xxx/ops/objects-cytosol \
    s3://xxx/ops/features-nuclei \
    s3://xxx/ops/features-cell \
    s3://xxx/ops/features-cytosol \
    s3://xxx/ops/intersects-boundary \
    s3://xxx/ops/intersects-boundary-t \
    s3://xxx/ops/pheno-to-iss-qc \
    s3://xxx/ops/iss-to-iss-qc \
    s3://xxx/ops/pheno-to-pheno-qc \
    --subset A-3


Rank Features
===============
Compare cells of each perturbation with non-targeting control cells. ``--reference`` is a value of the
``--perturbation`` column, which defaults to ``gene_symbol`` (from the barcodes CSV), so ``--reference NTC``
uses cells whose ``gene_symbol`` is ``NTC`` as the reference. ``--feature-filter`` selects the features to
test, and ``--label-filter`` keeps only cells that pass QC. In this example, a cell is kept if all of its
reads have the same barcode, its nuclei correlate well between ISS and phenotype images and between
phenotype rounds, and it doesn't touch a stitching boundary. Both boundary steps write a
``Cells_Location_IntersectsBoundary_Channel0`` column, so ``merge`` appends the directory name to the
second (``..._intersects-boundary-t``); because the name contains hyphens, it is quoted with
backticks, escaped here inside the shell's double quotes.

Example::

    scallops pert-map rank \
    --input s3://xxx/ops/merge/A-3.parquet \
    --reference "NTC" \
    --feature-filter "index=='Nuclei_Intensity_MedianIntensity_Channel5'" \
    --label-filter "barcode_count_0/barcode_count==1 & \
    Nuclei_Correlation_PearsonBox_ISS_PHENO>0.9 & \
    Nuclei_Correlation_PearsonBox_FISH_IF>0.9 & \
    Cells_Location_IntersectsBoundary_Channel0==False & \
    \`Cells_Location_IntersectsBoundary_Channel0_intersects-boundary-t\`==False" \
    --output s3://xxx/ops/rank-features/A-3.parquet


Volcano Plot. ``fold_change`` is the ratio of the treatment mean to the reference mean. This example
plots one feature and labels the perturbations with ``|log2FoldChange| > 1`` and ``FDR < 0.05``,
which catches both increases and decreases.
:func:`scallops.visualize.distribution.volcano_plot` provides a ready-made version of this plot.


.. code-block:: python

    import pandas as pd
    from adjustText import adjust_text
    from matplotlib import pyplot as plt
    import seaborn as sns
    import numpy as np

    rank_features_df = pd.read_parquet('s3://xxx/ops/rank-features/A-3.parquet')
    feature = 'Nuclei_Intensity_MedianIntensity_Channel5'
    fig, ax = plt.subplots()
    ax.set_title(feature)
    df = rank_features_df.query(f"feature=='{feature}'").copy()
    df["-log10FDR"] = np.minimum(10, -np.log10(df["FDR"]))
    highlight_df = df.query("abs(log2FoldChange)>1 & FDR<0.05")
    sns.scatterplot(df, x="log2FoldChange", y="-log10FDR", ax=ax)
    texts = [
        ax.text(
            x=r["log2FoldChange"],
            y=r["-log10FDR"],
            s=r["perturbation"],
        )
        for i, r in highlight_df.iterrows()
    ]
    adjust_text(
        texts,
        arrowprops=dict(arrowstyle="->", color="Grey"),
        ax=ax,
        x=highlight_df["log2FoldChange"],
        y=highlight_df["-log10FDR"],
        expand_axes=True
    );

.. _CorrectIlluminationCalculate: https://cellprofiler-manual.s3.amazonaws.com/CPmanual/CorrectIlluminationCalculate.html
.. _`(Singh et al. J Microscopy, 2014)`: https://www.ncbi.nlm.nih.gov/pmc/articles/PMC4359755/
