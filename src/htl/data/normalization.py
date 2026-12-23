
"""GPU-side ImageNet normalization for HAM10000."""

import torch


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

IMAGE_SIZE = 224


def normalize_batch(images, device=None, *, resolution=IMAGE_SIZE):
    """
    Convert uint8 image batches into normalized float32 tensors.

    Input:
        images: uint8 tensor of shape (B, 3, 224, 224).
                Pixel values range from 0 to 255.

    Output:
        float32 tensor normalized using ImageNet statistics.

    Normalization is performed after transferring the batch
    to the training device.
    """

    if not isinstance(images, torch.Tensor):
        raise TypeError(
            "images must be a PyTorch tensor."
        )

    if images.ndim != 4:
        raise ValueError(
            "Expected image tensor with four dimensions."
        )

    if images.shape[0] == 0:
        raise ValueError(
            "Image batch cannot be empty."
        )

    if images.shape[1:] != (
        3,
        resolution,
        resolution,
    ):
        raise ValueError(
            f"Expected image shape (B, 3, {resolution}, {resolution}), "
            f"got {tuple(images.shape)}."
        )

    if images.dtype != torch.uint8:
        raise TypeError(
            f"Expected torch.uint8, got {images.dtype}."
        )

    # Transfer to the requested device.
    if device is not None:
        images = images.to(
            device,
            non_blocking=True,
        )

    # Convert pixel values from [0, 255] to [0, 1].
    images = images.to(
        dtype=torch.float32
    ).div_(255.0)

    # ImageNet normalization parameters.
    mean = torch.tensor(
        IMAGENET_MEAN,
        device=images.device,
        dtype=images.dtype,
    ).view(1, 3, 1, 1)

    std = torch.tensor(
        IMAGENET_STD,
        device=images.device,
        dtype=images.dtype,
    ).view(1, 3, 1, 1)

    return (images - mean) / std
