from collections.abc import Sequence

import numpy as np
import skimage
from mahotas.features import pftas as ma_pftas
from numpy.typing import NDArray
from scipy.ndimage import find_objects


def pftas(
    c: Sequence[int],
    channel_names: Sequence[str],
    unique_labels: NDArray,
    label_image: NDArray,
    intensity_image: NDArray,
    **kwargs,
) -> dict[str, NDArray]:
    """Parameter-free threshold adjacency statistics. Outputs 54 features.

    Thresholding is applied using Otsu's method. Reference:
    https://bmcbioinformatics.biomedcentral.com/articles/10.1186/1471-2105-8-110
    """

    intensity_image = intensity_image[..., c]
    intensity_image = skimage.util.img_as_ubyte(intensity_image, force_copy=True)

    objects = find_objects(label_image)
    index = 0
    values = np.zeros((len(unique_labels), 54, len(c)))
    for object_index, sl in enumerate(objects):
        if sl is None:
            continue

        intensity_image_sl = intensity_image[sl]
        label = object_index + 1
        image = label_image[sl] == label
        intensity_image_sl = intensity_image_sl * np.expand_dims(image, -1)

        for channel_index in range(len(c)):
            values[index, :, channel_index] = ma_pftas(
                intensity_image_sl[..., channel_index]
            )

        index = index + 1
    results = {}
    for i in range(54):
        for channel_index in range(len(c)):
            results[f"Texture_PFTAS_{channel_names[c[channel_index]]}_{i}"] = values[
                :, i, channel_index
            ]
    return results
