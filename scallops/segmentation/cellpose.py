"""Cellpose Segmentation Submodule.

Provides functions for nuclei and cell segmentation using the Cellpose library.


Note:
    Before using this submodule, ensure that the Cellpose library is installed.

Authors:
    - The SCALLOPS development team
"""

import inspect
import logging
import math
import os
from collections.abc import Sequence
from contextlib import redirect_stdout
from importlib.metadata import PackageNotFoundError, version
from io import StringIO
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr
from filelock import FileLock
from numpy.typing import NDArray

from scallops.segmentation.dask import segment_blocks
from scallops.segmentation.util import (
    _download_model,
    cyto_channel_summary,
)

logger = logging.getLogger("scallops")
try:
    cellpose_version = int(version("cellpose")[0])

except PackageNotFoundError:
    logger.info("Please install cellpose")


def _process_block(
    x: NDArray,
    model: Any,
    eval_kwargs: dict[str, Any],
) -> NDArray:
    """Process a block of the input image using the provided model.

    :param x: Input image block as a NumPy array.
    :param model: Model object with an `eval` method for segmentation.
    :param eval_kwargs: Keyword arguments for the model evaluation.
    :return: Labeled image block as a NumPy array of type int32.
    """

    if (x.max() - x.min()) == 0:
        return np.zeros(x.shape[-2:], dtype=np.int32)
    result = model.eval(x, **eval_kwargs)
    return result[0].astype(np.int32)


def _cellpose(
    image: xr.DataArray,
    channels: tuple[int, int],
    model: Any,
    nuclei_channel: int = 0,
    cyto_channel: None | int | Sequence[int] = None,
    diameter: float | None = None,
    chunks: None | tuple[int, int] = None,
    **kwargs: Any,
) -> NDArray | da.Array:
    """Perform segmentation using the Cellpose model on the input image.

    :param image: Input image as an `xarray.DataArray`.
    :param channels: Tuple specifying the channels to use for segmentation (e.g., (cyto, nuclei)).
    :param model: Cellpose model object.
    :param nuclei_channel: Channel index for nuclei (default is 0).
    :param cyto_channel: Channel index or sequence for cytoplasm (optional).
    :param diameter: Expected diameter of objects to detect.
    :param chunks: Chunk size for processing with Dask (optional).
    :param kwargs: Additional keyword arguments for model evaluation.
    :return: Segmentation labels.
    """
    image = image.squeeze()  # May drop t and z dimensions if present
    nuclei = image.isel(t=0, z=0, c=nuclei_channel, missing_dims="ignore").data
    cyto = None

    if cyto_channel is not None:
        cyto = cyto_channel_summary(
            image.isel(c=cyto_channel, z=0, missing_dims="ignore")
        ).data

    if isinstance(nuclei, da.Array):
        if chunks is None:
            chunks = nuclei.chunksize
        else:
            nuclei = nuclei.rechunk(chunks)

        if cyto is not None:
            cyto = cyto.rechunk(chunks)
            array = da.stack([cyto, nuclei])
        else:
            array = nuclei

    else:
        array = np.stack([cyto, nuclei]) if cyto is not None else nuclei
    depth = kwargs.pop("depth", None)
    eval_kwargs: dict[str, Any] = dict(diameter=diameter)
    if cellpose_version < 4:
        eval_kwargs["channels"] = channels
    elif cyto is not None:
        # cellpose 4 guesses the channel axis from the shape, which fails for blocks
        # with 2 or fewer columns
        eval_kwargs["channel_axis"] = 0
    eval_kwargs.update(kwargs)

    if isinstance(array, da.Array):
        if depth is None:
            depth = math.ceil(diameter) + 1 if diameter is not None else 50

        return segment_blocks(
            array,
            seg_fn=_process_block,
            depth=depth,
            spatial_dims=2,
            model=model,
            eval_kwargs=eval_kwargs,
        )

    else:
        labels = model.eval(array, **eval_kwargs)[0]

    return labels


def _create_cellpose_model(**kwargs):
    import torch

    with FileLock(".scallops-cellpose.lock"):
        if cellpose_version < 4:
            from cellpose.models import Cellpose

            if kwargs["model_type"] == "cyto3":
                _download_model(
                    Path.home() / ".cellpose" / "models", ["cyto3", "size_cyto3.npy"]
                )
            elif kwargs["model_type"] == "nuclei":
                _download_model(
                    Path.home() / ".cellpose" / "models",
                    ["nucleitorch_0", "size_nucleitorch_0.npy"],
                )
            model_cls = Cellpose
        else:
            from cellpose.models import (
                MODEL_DIR,
                MODEL_NAMES,
                CellposeModel,
            )

            # cellpose 4 ignores these with only a log message, which would change
            # results silently
            unsupported = {
                "model_type": "use pretrained_model instead",
                "channels": "select the nuclei and cyto channels with nuclei_channel "
                "and cyto_channel",
                "diam_mean": "it is not used",
                "nchan": "it is not used",
            }
            for key, hint in unsupported.items():
                if kwargs.get(key) is not None:
                    raise ValueError(
                        f"{key} is not supported with cellpose 4 or later, {hint}"
                    )
            pretrained_model = kwargs.get(
                "pretrained_model",
                inspect.signature(CellposeModel).parameters["pretrained_model"].default,
            )
            if (
                isinstance(pretrained_model, (str, Path))
                and not Path(pretrained_model).exists()
            ):
                name = str(pretrained_model)
                copy_error: Exception | None = None
                try:
                    _download_model(MODEL_DIR, name)
                except Exception as e:
                    # for example a missing file, a 403 from S3 without list access, or
                    # missing credentials; cellpose can still download its own models
                    copy_error = e
                local_model_file = MODEL_DIR / name
                if local_model_file.exists():
                    # cellpose loads only names it knows, so pass the path
                    kwargs["pretrained_model"] = str(local_model_file)
                elif name not in MODEL_NAMES:
                    # cellpose can download only its own models, and falls back to
                    # its default model for unknown names
                    model_dir = os.environ.get("SCALLOPS_MODEL_DIR")
                    raise ValueError(
                        f"pretrained_model {name} is not a file, not in {MODEL_DIR}"
                        + (f" or {model_dir}" if model_dir else "")
                        + f", and not one of {', '.join(MODEL_NAMES)}"
                    ) from copy_error
                elif copy_error is not None:
                    logger.warning(
                        f"Unable to copy {name} from SCALLOPS_MODEL_DIR ({copy_error!r}), "
                        "cellpose will download it"
                    )
            model_cls = CellposeModel
        # Split constructor arguments from eval arguments; unspecified constructor
        # arguments use the library defaults
        constructor_params = inspect.signature(model_cls).parameters
        cellpose_kwargs = dict(gpu=torch.cuda.is_available())
        for key in list(kwargs):
            if key in constructor_params:
                cellpose_kwargs[key] = kwargs.pop(key)
        with redirect_stdout(StringIO()):
            model = model_cls(**cellpose_kwargs)
        return model, kwargs


def segment_cells_cellpose(
    image: xr.DataArray,
    nuclei_channel: int = 0,
    cyto_channel: int | list[int] | None = None,
    diameter: float | None = None,
    chunks: tuple[int, int] | None = None,
    **kwargs: Any,
) -> NDArray | da.Array:
    """Segment cells using cellpose.

    :param image: Input image with dimensions (t, c, z, y, x).
    :param nuclei_channel: Index of nuclei channel (typically DAPI).
    :param cyto_channel: Index or list of indices for cyto channel(s). If not provided,
     all channels except for the nuclei channel are used.
    :param diameter: The diameter parameter for cellpose. Also used as the default
     chunk overlap (`depth`) when segmenting with chunks. With cellpose 4 or later,
     `None` segments the image at its original scale; with earlier versions, `None`
     estimates the diameter.
    :param chunks: Chunk size to perform segmentation using overlapping chunks.
    :param kwargs: Additional arguments to pass to model.eval or model constructor.
     Pass `depth` to set the chunk overlap. With cellpose 4 or later, select the model
     with `pretrained_model` (default `cpsam_v2`); `model_type`, `channels`,
     `diam_mean`, and `nchan` are not supported.
    :return: Cell labels.
    """

    if cyto_channel is None:
        cyto_channel = np.delete(np.arange(image.sizes["c"]), nuclei_channel)
    if cellpose_version < 4 and "model_type" not in kwargs:
        kwargs["model_type"] = "cyto3"

    model, kwargs = _create_cellpose_model(**kwargs)

    return _cellpose(
        image=image,
        channels=(1, 2),
        model=model,
        nuclei_channel=nuclei_channel,
        cyto_channel=cyto_channel,
        diameter=diameter,
        chunks=chunks,
        **kwargs,
    )


def segment_nuclei_cellpose(
    image: xr.DataArray,
    nuclei_channel: int = 0,
    diameter: float | None = None,
    chunks: tuple[int, int] | None = None,
    **kwargs: Any,
) -> NDArray | da.Array:
    """Segment nuclei using cellpose.

    :param image: Input image with dimensions (t, c, z, y, x).
    :param nuclei_channel: Index of nuclei channel (typically DAPI).
    :param diameter: The diameter parameter for cellpose. Also used as the default
     chunk overlap (`depth`) when segmenting with chunks. With cellpose 4 or later,
     `None` segments the image at its original scale; with earlier versions, `None`
     estimates the diameter.
    :param chunks: Chunk size to perform segmentation using overlapping chunks.
    :param kwargs: Additional arguments to pass to model.eval or model constructor.
     Pass `depth` to set the chunk overlap. With cellpose 4 or later, select the model
     with `pretrained_model` (default `cpsam_v2`); `model_type`, `channels`,
     `diam_mean`, and `nchan` are not supported.
    :return: Nuclei labels.
    """

    if cellpose_version < 4 and "model_type" not in kwargs:
        kwargs["model_type"] = "nuclei"
    model, kwargs = _create_cellpose_model(**kwargs)
    return _cellpose(
        image=image,
        channels=(0, 0),
        model=model,
        nuclei_channel=nuclei_channel,
        cyto_channel=None,
        diameter=diameter,
        chunks=chunks,
        **kwargs,
    )
