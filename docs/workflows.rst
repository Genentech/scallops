********************
Workflow Reference
********************

SCALLOPS provides three end-to-end pipelines written in WDL_ (Workflow Description Language): stitching, OPS, and perturbation map building. These workflows are designed for scalability and reproducibility across various environments, including local machines, cloud infrastructure, and high-performance computing (HPC) clusters.

--------------------------------------------------------------------------------

Stitching Workflow
==================
**File:** ``stitch_workflow.wdl``

This workflow performs illumination correction (flatfield estimation) followed by image stitching. It takes raw microscopy images (e.g., ``.nd2``, ``.tiff``) and converts them into OME-Zarr format.

Workflow Steps
--------------

1.  **Grouping**: The workflow scans the input directories (``urls``) using the ``image_pattern``. It groups images based on the ``groupby`` parameter (default: plate, well, timepoint).
2.  **Illumination Correction**: (Optional) For each group, it calculates a flatfield image (mean or median projection). This step is parallelized across groups.
3.  **Stitching**:

    * Applies the calculated flatfield to the raw tiles.
    * Corrects for radial distortion.
    * Aligns tiles using stage positions and cross-correlation.
    * Stitches tiles into an OME-Zarr image.

Inputs
------

Minimal Configuration (Required)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These are the parameters needed to run the stitching workflow. ``image_pattern`` is optional, but
without it no metadata (plate, well, timepoint) is parsed from file names, so it is needed whenever
images are grouped by those fields.

.. list-table::
   :widths: 20 15 65
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **urls**
     - Array[String]
     - List of directories containing raw images (e.g., S3 URLs).
   * - **image_pattern**
     - String
     - Optional. Pattern with ``{field}`` placeholders used to parse metadata from file paths (e.g.,
       ``"Well{well}_Point{point}.nd2"``). Only ``groupby`` fields that appear in the pattern are used.
   * - **output_directory**
     - String
     - Base path for outputs.
   * - **docker**
     - String
     - Workflow docker image.

.. code-block:: json
   :caption: Minimal Stitching JSON

   {
      "urls": ["s3://your-bucket/experiment_data/"],
      "image_pattern": "20231010_10x_6W_SBS_c{t}/plate{plate}/Well{well}_Point{skip}_{skip}_Channel{skip}_Seq{skip}.nd2",
      "output_directory": "s3://your-bucket/experiment_data/stitch/iss/",
      "docker": "ghcr.io/genentech/scallops:<version>"
   }

.. note::

   The example input files on this page omit the workflow name prefix; Cromwell and Terra require
   it (see `Running Workflows`_).

Full Parameter Reference (Advanced)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Below are the commonly used options, including optional settings for grouping, distortion
correction, and resource allocation. See the ``input {}`` block of ``wdl/stitch_workflow.wdl`` for
all inputs.

.. list-table::
   :widths: 25 15 60
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **groupby**
     - Array[String]
     - Metadata keys to group tiles by. Default: ``["plate", "well", "t"]``.
   * - **subset**
     - Array[String]
     - Image keys (``groupby`` values joined by ``-``) to process. Values without ``*`` must
       match a key exactly; ``*`` matches any characters. With the default ``groupby``, use
       e.g. ``["A-1-*", "B-2-*"]`` to process all rounds of wells ``A-1`` and ``B-2``.
   * - **z_index**
     - String
     - Z-plane to stitch: a 0-based index, ``"max"`` for a maximum projection (the default), or
       ``"focus"`` to select the sharpest plane of each tile.
   * - **stitch_channel**
     - Int
     - The reference channel index used for calculating stitching offsets. Default: ``0``.
   * - **stitch_radial_correction_k**
     - String
     - Coefficient for radial (barrel) distortion correction: a number, ``"auto"`` (the
       default) to estimate it, or ``"none"`` to disable radial correction.
   * - **stitch_max_shift**
     - Float
     - Maximum allowed shift of a tile from its stage position, in microns.
   * - **stitch_blend**
     - String
     - Blending of overlapping regions: ``"none"`` (the default; use the tile closest to the well
       center) or ``"linear"``.
   * - **stitch_crop_y**, **stitch_crop_x**
     - Int
     - Pixels to crop from tile edges in y and x before stitching.
   * - **stitch_min_overlap_fraction**
     - Float
     - Minimum overlap fraction for two tiles to be aligned to each other. Determined automatically
       if not given.
   * - **run_illumination_correction**
     - Boolean
     - Default ``true``. Set to ``false`` if images are pre-corrected.
   * - **illumination_agg_method**
     - String
     - Method for flatfield calculation: ``"mean"`` (the default), ``"median"`` or ``"min"``.
   * - **expected_images**
     - Int
     - Expected number of images per group; the workflow fails if a group has a different number.
   * - **rename**
     - String
     - Path to a 2-column CSV mapping image IDs to new IDs.
   * - **force_stitch**
     - Boolean
     - Force re-run of stitching even if output exists.
   * - **Resources**
     - Various
     - ``stitch_cpu``, ``stitch_memory``, etc. can be set to override defaults.

Outputs
-------

The workflow generates the following directory structure in ``output_directory``:

* ``illumination_correction/``: Contains calculated flatfield images in OME-TIFF format.
* ``stitch/stitch.zarr``: The stitched images in OME-Zarr format.
* ``stitch/stitch-report/``: Tile positions, overlap evaluation tables and QC PDF reports.

--------------------------------------------------------------------------------

OPS Workflow
============
**File:** ``ops_workflow.wdl``

The Optical Pooled Screens (OPS) workflow combines phenotype imaging (IF) with in situ sequencing (ISS): it segments cells in the phenotype images, reads each cell's barcode from the ISS images, and joins the two into one table per well.

Workflow Steps
--------------

**Phase 1: Phenotype Pre-processing**
    1.  **Registration**: Aligns multiple phenotypic rounds (if applicable) to a reference timepoint (e.g., "IF").
    2.  **Segmentation**: Segments Nuclei and Cells using the registered images.
    3.  **Object Discovery**: Computes per-object tables (location, bounding box, area) for Nuclei, Cells, and Cytosol.

**Phase 2: ISS Pre-processing**
    1.  **Registration**: Registers all ISS cycles to the first cycle (t0).

**Phase 3: Integration & Analysis**
    1.  **Cross-Modality Registration**: Aligns the Phenotype images to the ISS coordinate space.
    2.  **Feature Extraction**: Calculates morphological and intensity features for Nuclei, Cells, and Cytosol.
    3.  **Sequencing Analysis**: Detects spots in ISS channels and decodes the sequence (read calling).
    4.  **Merge**: Combines phenotypic features with decoded barcodes into a single dataset.

Inputs
------

Minimal Configuration (Required)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

These are the parameters needed to run the OPS workflow.

.. important::

   ``phenotype_dapi_channel``, ``phenotype_cyto_channel`` and ``reads_labels`` must be given even
   when only the ISS or only the phenotype analysis is run.

With only these inputs, the workflow runs registration, segmentation and spot detection. Read
calling and the merged outputs also need ``barcodes`` (and usually ``barcode_column``), and
feature extraction needs at least one of ``phenotype_nuclei_features``,
``phenotype_cell_features`` or ``phenotype_cytosol_features`` (see the tables below).

.. list-table::
   :widths: 20 15 65
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **output_directory**
     - String
     - Base path for outputs.
   * - **iss_url**
     - String
     - Path to stitched ISS Zarr (Required if running ISS analysis). Read calling also needs
       ``phenotype_url``, because reads are assigned to the phenotype labels registered to ISS.
   * - **phenotype_url**
     - String
     - Path to stitched Phenotype Zarr (Required if running Phenotype analysis).
   * - **phenotype_dapi_channel**
     - Int
     - Channel index (0-based) of DAPI in the registered phenotype images, used for nuclei
       segmentation and phenotype-to-ISS registration.
   * - **phenotype_cyto_channel**
     - Array[Int]
     - Channel indices (0-based) in the registered phenotype images used for cell segmentation.
   * - **reads_labels**
     - String
     - Which segmentation label to assign reads to (e.g., ``"cell"`` or ``"nuclei"``).
   * - **docker**
     - String
     - Workflow docker image.

.. code-block:: json
   :caption: Minimal OPS JSON

   {
      "output_directory": "s3://your-bucket/experiment/ops_results/",
      "iss_url": "s3://your-bucket/experiment/stitch/iss/stitch/stitch.zarr/",
      "phenotype_url": "s3://your-bucket/experiment/stitch/pheno/stitch/stitch.zarr/",
      "phenotype_dapi_channel": 4,
      "phenotype_cyto_channel": [6],
      "reads_labels": "cell",
      "docker": "ghcr.io/genentech/scallops:<version>"
   }

Full Parameter Reference (Advanced)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Below are the commonly used options covering registration, feature extraction, spot detection,
and library configuration. See the ``input {}`` block of ``wdl/ops_workflow.wdl`` for all inputs.

**Data & Grouping**

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **iss_image_pattern**
     - String
     - Pattern of the image names in ``iss_url``. Default: ``"{plate}-{well}-{t}"``, the names written
       by the stitching workflow.
   * - **phenotype_image_pattern**
     - String
     - Pattern of the image names in ``phenotype_url``. Default: ``"{plate}-{well}-{t}"``.
   * - **groupby**
     - Array[String]
     - Fields that identify one group (normally one well). Default: ``["plate", "well"]``.
   * - **subset**
     - Array[String]
     - Groups to process, as ``groupby`` values joined by ``-`` (e.g., ``["A-1", "A-2"]``). Default:
       all groups.

**Segmentation & Registration**

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **reference_phenotype_time**
     - String
     - Phenotype round (``t`` value) that the other phenotype rounds are registered to (e.g., ``"IF"``).
   * - **phenotype_dapi_channel_before_registration**
     - Int
     - DAPI index before registration (for pheno-pheno alignment).
   * - **iss_dapi_channel**
     - Int
     - DAPI index in ISS images, used for ISS and phenotype-to-ISS registration. Default: ``0``.
   * - **nuclei_segmentation**
     - String
     - Nuclei segmentation method: ``"stardist"`` (default) or ``"cellpose"``.
   * - **cell_segmentation_method**
     - String
     - Cell segmentation method: ``"propagation"`` (default), ``"watershed"``,
       ``"watershed-intensity"`` or ``"cellpose"``.
   * - **cell_segmentation_extra_arguments**
     - String
     - Extra arguments passed to ``scallops segment cell`` (e.g., ``"--closing-radius 5"``).

**Feature Extraction**

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **phenotype_nuclei_features**
     - Array[String]
     - Features to compute for nuclei (e.g., ``["intensity_*", "sizeshape"]``). See
       :ref:`shortcuts` for the syntax.
   * - **phenotype_cell_features**
     - Array[String]
     - Features to compute for cells.
   * - **phenotype_cytosol_features**
     - Array[String]
     - Features to compute for the cytosol.
   * - **features_cell_min_area**
     - Int
     - Cells smaller than this area (in pixels) are left out of the feature tables.
   * - **features_nuclei_min_area**
     - Int
     - Nuclei smaller than this area (in pixels) are left out of the feature tables.
   * - **features_label_filter**
     - String
     - Query selecting the labels to compute features for. Default: ``"~barcode_count_0.isna()"``,
       so features are only computed for labels that were assigned a barcode. Set to ``""`` to
       compute features for all labels.

**Sequencing (ISS)**

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **barcodes**
     - String
     - Path to CSV containing the library design.
   * - **barcode_column**
     - String
     - Name of the column in ``barcodes`` that contains the barcode sequences.
   * - **iss_expected_cycles**
     - Int
     - Number of sequencing cycles expected in each ISS image.
   * - **iss_channels**
     - Array[Int]
     - Channels to use for spot detection. Default: ``[1,2,3,4]``.
   * - **reads_bases**
     - String
     - Base read in each of ``iss_channels``, in the same order. Default: ``"GTAC"``.
   * - **spot_detection_sigma_log**
     - Array[Float]
     - Sigma values (in pixels) of the Laplacian of Gaussian filter used for spot detection.
       Default: ``[1]``.

**Additional Parameters**

.. list-table::
   :widths: 30 15 55
   :header-rows: 1

   * - Parameter
     - Type
     - Description
   * - **model_dir**
     - String
     - Path containing deep learning model resources (See :doc:`FAQ <faq>` for more details.)
   * - **run_<task>**
     - Boolean
     - Set ``run_nuclei_segmentation``, ``run_cell_segmentation`` or ``run_spot_detect`` to
       ``false`` to skip that task.
   * - **force_<task>**
     - Boolean
     - Set to ``true`` to re-run a task even if output exists (e.g., ``force_segment_cell``).
   * - **Resources**
     - Various
     - ``segment_nuclei_cpu``, ``segment_nuclei_memory``, etc. can be set to override defaults.
   * - **GPU segmentation**
     - Various
     - Set ``segment_nuclei_gpu_count`` and ``segment_nuclei_gpu_type`` (or the
       ``segment_cell_`` equivalents), for example ``1`` and ``"nvidia-tesla-t4"``, to run
       segmentation on a GPU. Only ``cellpose`` and ``stardist`` use the GPU. Set
       ``gpu_docker`` to a GPU build of the image (see :doc:`install`); it is used only
       by tasks with a GPU count set, and the other tasks keep using ``docker``.
       ``zones`` must include zones that offer the GPU type. On Cromwell with the PAPI v2 backend, set ``nvidia_driver_version`` to a
       driver that supports the image's CUDA version.
   * - **batch_size**
     - Int
     - Number of groups to process in one batch.

Outputs
-------

The ``output_directory`` will contain subdirectories for every major step:

* ``pheno-registered.zarr``: Phenotype rounds registered to the reference timepoint.
* ``segment.zarr``: Nuclei, cell and cytosol labels.
* ``objects-nuclei/``, ``objects-cell/``, ``objects-cytosol/``: Object locations, bounding boxes and areas.
* ``iss-registered-t0.zarr``: ISS cycles registered to the first cycle.
* ``pheno-to-iss-registered.zarr``: Phenotype DAPI channel and segmentation labels transformed
  into ISS coordinates.
* ``features-nuclei-<index>/``, ``features-cell-<index>/``, ``features-cytosol-<index>/``: Parquet
  files containing calculated features. ``<index>`` is the 0-based position of the feature string
  in ``phenotype_<compartment>_features``; each entry runs as a separate task.
* ``spot-detect.zarr``: Detected spots and spot detection images.
* ``reads/``: Called reads and barcode assignments per cell.
* ``merge-sbs-metadata/``: Barcode assignments merged with object locations and registration QC.
* ``merge-features/``: **Final Output.** Parquet tables linking cell IDs, barcodes, and phenotypic
  features (written only when ``barcodes`` and at least one ``phenotype_*_features`` are given).

The output folder names can be changed with the ``*_suffix`` inputs.

.. seealso:: :ref:`outputs` for the contents of each output.

--------------------------------------------------------------------------------

Perturbation Map Workflow
=========================
**File:** ``pert_map_workflow.wdl``

Builds a perturbation map from per-cell features (for example the ``merge-features`` output of the OPS
workflow). The steps are: filter features, normalize, PCA, typical variation normalization (TVN), aggregate
by perturbation, compute a similarity matrix, and evaluate it (recall and enrichment).

The required inputs are ``inputs`` (one or more Zarr, h5ad or Parquet paths or glob patterns),
``output_directory``, ``tvn_reference_query`` (a query selecting the control cells, for example
``"gene_symbol=='NTC'"``) and ``docker``. Each step writes to ``output_directory``
(``filter.zarr``, ``normalize.zarr``, ``pca.zarr``, ``tvn.zarr``, ``agg.zarr``, ``sim.zarr``,
``recall.parquet`` and ``enrichment.parquet``). See ``wdl/pert_map_workflow.wdl`` for all inputs.

The recall and enrichment steps run only when their reference files are given; both inputs
default to ``[]``, which skips the step:

* ``recall_ground_truth_corum``: one or more CORUM complex files used as ground truth for recall.
* ``enrichment_sets``: one or more gene set files in GMT format used for enrichment.

.. seealso:: :ref:`pert_map_outputs` for the contents of each output.

--------------------------------------------------------------------------------

Running Workflows
=================

The workflows run on any WDL engine. Choose the engine you use:

.. tab-set::

   .. tab-item:: miniwdl (local)

      To run a workflow locally (or on any `miniwdl <https://miniwdl.readthedocs.io/>`__ backend),
      pass the WDL file and the input JSON:

      .. code-block:: bash

         miniwdl run wdl/ops_workflow.wdl -i ops_input.json

      miniwdl accepts input keys with or without the workflow name prefix.

   .. tab-item:: Cromwell / Terra

      Cromwell (including Terra) requires the workflow name prefix on input keys, so write each key
      as ``<workflow name>.<input name>``, for example ``"ops_workflow.output_directory"`` or
      ``"stitch_workflow.urls"``.

      On Terra, import the workflow and set the same inputs in the workflow configuration.

   .. tab-item:: AWS HealthOmics

      AWS HealthOmics provides a managed service for running bioinformatics workflows at scale.
      SCALLOPS workflows (WDL) are fully compatible with HealthOmics. We recommend using the
      ``miniwdl-omics-run`` tool to simplify the submission process.

      .. rubric:: Prerequisites

      1.  **S3 Buckets:** You must have S3 buckets for inputs (images) and outputs.
      2.  **IAM Role:** An IAM role with permissions to read/write to your S3 buckets and execution
          permissions for HealthOmics.
      3.  **Docker Images:** The SCALLOPS Docker image must be in Amazon ECR (Elastic Container
          Registry). You can copy ``ghcr.io/genentech/scallops:<version>`` into your ECR repository.

      .. rubric:: Step 1: Configure Input JSON

      Create a JSON file (e.g., ``ops_input.json``) defining your inputs. Below is a minimal example
      for the **OPS Workflow**.

      .. important::

         Ensure all S3 paths end with a trailing slash ``/`` if they refer to directories.

      .. code-block:: json

          {
            "iss_url": "s3://your-bucket/experiment/ISS/stitch.zarr/",
            "iss_image_pattern": "{plate}-{well}-{t}",
            "phenotype_url": "s3://your-bucket/experiment/Pheno/stitch.zarr/",
            "phenotype_image_pattern": "{plate}-{well}-{t}",

            "subset": ["A-1", "A-2"],
            "groupby": ["plate", "well"],
            "output_directory": "s3://your-output-bucket/results/experiment_name/",

            "reference_phenotype_time": "IF",
            "phenotype_dapi_channel": 4,
            "phenotype_cyto_channel": [6],

            "phenotype_nuclei_features": ["intensity_*", "sizeshape", "colocalization_*_*", "spots_1,2,3"],
            "phenotype_cell_features": ["intensity_*", "sizeshape", "colocalization_*_*", "spots_1,2,3"],
            "phenotype_cytosol_features": ["intensity_*", "sizeshape", "colocalization_*_*", "spots_1,2,3"],

            "barcodes": "s3://your-bucket/library/barcodes.csv",
            "barcode_column": "opsBarcode",
            "reads_labels": "cell",
            "iss_expected_cycles": 7,
            "reads_bases": "GTAC",

            "segment_cell_threshold_correction_factor": 1.0,
            "cell_segmentation_extra_arguments": "--closing-radius 5",

            "docker": "123456789012.dkr.ecr.us-region-1.amazonaws.com/scallops:latest"
          }

      .. rubric:: Step 2: Run with miniwdl-omics-run

      Use the ``miniwdl-omics-run`` utility to submit the workflow. This tool zips your local WDL
      files and their imports, registers them as a HealthOmics workflow, and starts the run.

      .. code-block:: bash

         miniwdl-omics-run \
           wdl/ops_workflow.wdl \
           -i ops_input.json \
           --role-arn arn:aws:iam::123456789012:role/YourHealthOmicsWorkflowRole \
           --output-uri s3://your-output-bucket/omics-logs/ \
           --name "OPS_Experiment_Run_01"

      Arguments:

      * **Workflow File**: Points to the local main WDL file (e.g., ``wdl/ops_workflow.wdl``). It will automatically bundle dependencies like ``ops_tasks.wdl``.
      * **-i**: The input JSON file you created in Step 1.
      * **--role-arn**: The AWS IAM role ARN that HealthOmics assumes to access S3 and CloudWatch.
      * **--output-uri**: The S3 prefix where HealthOmics writes the run outputs (separate from the
        workflow ``output_directory``).
      * **--name**: A custom name for the run to identify it in the AWS Console.

--------------------------------------------------------------------------------

Customizing Workflows
=====================

The SCALLOPS WDL architecture is modular. Key computational steps (such as stitching, registration, and segmentation) are defined as independent **Tasks** in files like ``ops_tasks.wdl`` and ``stitch_tasks.wdl``. This design allows you to construct your own custom workflows by importing these tasks, rather than relying solely on the pre-built end-to-end pipelines.

You can mix and match SCALLOPS tasks with your own custom tasks (e.g., for QC or specific file conversions) to create tailored analysis solutions.

Example: Building a Custom Registration Workflow
------------------------------------------------

Suppose you only need to perform image registration without the full segmentation or sequencing analysis. You can create a simple WDL file that imports the SCALLOPS tasks and calls only the registration step.

1.  **Create a new WDL file** (e.g., ``my_registration.wdl``).
2.  **Import the SCALLOPS tasks** file.
3.  **Define a workflow** that calls the specific task.

.. code-block:: text

    version 1.0

    # Import the existing SCALLOPS tasks (path relative to this file)
    import "wdl/ops_tasks.wdl" as tasks

    workflow my_custom_registration {
        input {
            String moving_image
            String fixed_image
            String output_dir
            String docker
        }

        # Call the existing SCALLOPS registration task
        call tasks.register_elastix {
            input:
                moving = [moving_image],
                fixed = fixed_image,
                groupby = ["plate", "well"],
                subset = "A-1",
                transform_output_directory = output_dir + "/transforms",
                moving_output_directory = output_dir + "/registered_images",
                # Required runtime parameters
                docker = docker,
                cpu = 4,
                memory = "16 GiB",
                disks = "local-disk 100 HDD",
                zones = "",
                preemptible = 0,
                aws_queue_arn = "",
                max_retries = 0
        }
    }

.. _WDL: https://openwdl.org/
