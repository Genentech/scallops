.. role:: images
.. role:: tables

########
SCALLOPS
########

.. raw:: html

   <figure class="hero">
     <img src="_static/hero.jpg"
          alt="Cell and nucleus segmentation outlines over a multichannel phenotype image">
     <figcaption>
       <span class="hero-name">SCALLOPS</span>
       <span class="hero-expansion"><b>Scal</b>able <b>L</b>ibrary for <b>O</b>ptical
         <b>P</b>ooled <b>S</b>creens</span>
     </figcaption>
   </figure>

.. rst-class:: lede

SCALLOPS turns the images from an Optical Pooled Screen into per-cell measurements matched to
perturbation barcodes. It is a Python package built on xarray, dask, and zarr, and runs the same
way on a laptop or across a cloud cluster.

.. container:: landing-actions

   .. button-ref:: install
      :ref-type: doc
      :color: primary

      Install SCALLOPS

   .. button-link:: https://github.com/Genentech/scallops
      :color: primary
      :outline:

      Source code on GitHub

Each stage of the analysis is a ``scallops`` command. For example, segmenting nuclei in every
well of a registered phenotype image:

.. code-block:: bash

   scallops segment nuclei \
       --images s3://my-bucket/ops/pheno-registered.zarr \
       --groupby plate well \
       --dapi-channel 4 \
       --output s3://my-bucket/ops/segment.zarr

The pipeline
------------

.. rst-class:: pipeline

#. :ref:`Illumination correction <command_line:scallops illum-corr>` ``illum-corr``
#. :ref:`Stitching <command_line:scallops stitch>` ``stitch``
#. :ref:`Registration <command_line:scallops registration>` ``registration``
#. :ref:`Segmentation <command_line:scallops segment>` ``segment``
#. :ref:`Spots and reads <command_line:scallops pooled-sbs>` ``pooled-sbs``
#. :ref:`Features <command_line:scallops features>` ``features``
#. :ref:`Perturbation map <command_line:scallops pert-map>` ``pert-map``

.. rst-class:: pipeline-legend

:images:`Writes images as OME-Zarr` :tables:`Writes tables as Parquet and AnnData` :ref:`What each step writes <outputs>`

:doc:`example_commands` runs these steps in order on a real dataset.

.. grid:: 1 1 2 2
   :gutter: 4
   :class-container: landing-columns

   .. grid-item::

      .. rubric:: Run it where your data is

      The same commands run on a laptop, on a Dask cluster, or as WDL workflows on AWS
      HealthOmics, Google Cloud Batch, and Terra. See :doc:`workflows`.

   .. grid-item::

      .. rubric:: Call it from Python

      Every step is also a documented function you can use in your own scripts. See the
      :doc:`api` and the :doc:`example notebooks <example_notebooks>`.


.. toctree::
   :maxdepth: 2
   :hidden:


   install
   command_line
   example_commands
   workflows
   example_notebooks
   faq
   release_notes
   api
