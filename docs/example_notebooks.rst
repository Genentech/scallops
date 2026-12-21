Tutorials and Examples
==========================

The following notebooks walk through key SCALLOPS workflows, from getting familiar with the
library's data model to running a complete end-to-end Optical Pooled Screen (OPS) analysis.

All notebooks can be run locally with a working SCALLOPS installation (see :doc:`install`).
Example data paths in the notebooks may need to be updated to reflect your local setup.

.. grid:: 1 2 2 3
   :gutter: 3

   .. grid-item-card:: OPS Analysis
      :link: notebooks/ops
      :link-type: doc
      :img-top: _static/thumbnails/ops.jpg

      A focused walkthrough of the OPS analysis steps: ISS image registration, nuclei and cell
      segmentation, spot detection and base calling, barcode assignment to cells, and phenotypic
      feature extraction, with visualization and quality-control metrics throughout.

   .. grid-item-card:: Plotting
      :link: notebooks/plotting
      :link-type: doc
      :img-top: _static/thumbnails/plotting.jpg

      SCALLOPS' built-in visualization tools: composite images, cross-talk analysis, distribution
      plots, heatmaps, histograms, and image display utilities, plus Napari-based interactive
      exploration of OPS data.

   .. grid-item-card:: Data Structures
      :link: notebooks/data_structures
      :link-type: doc
      :img-top: _static/thumbnails/data_structures.jpg

      An introduction to SCALLOPS' core data model: reading images and full experiments,
      concatenating image collections, applying functions across an experiment, and saving and
      reloading data as Zarr.

   .. grid-item-card:: End-to-End Tutorial
      :link: notebooks/End-to-End
      :link-type: doc
      :img-top: _static/thumbnails/end_to_end.jpg

      The full pipeline on the PERISCOPE dataset, from illumination correction and stitching
      through registration, segmentation, base calling, feature extraction, and merging.

   .. grid-item-card:: Barrel Distortion Estimation
      :link: notebooks/barrel_distortion_estimation
      :link-type: doc
      :img-top: _static/thumbnails/barrel_distortion.jpg

      Identifying and correcting optical barrel distortion in microscopy images: the model behind
      it and the interactive Napari workflow for estimating and applying the correction coefficient.

.. toctree::
   :hidden:

   notebooks/ops
   notebooks/plotting
   notebooks/data_structures
   notebooks/End-to-End
   notebooks/barrel_distortion_estimation
