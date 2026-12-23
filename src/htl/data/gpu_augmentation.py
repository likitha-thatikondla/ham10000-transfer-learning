
"""Optional GPU-side augmentation for HAM10000."""

import torch
import kornia.augmentation as K


IMAGE_SIZE = 224


class GPUTrainAugmentation(torch.nn.Module):
    """
    GPU-side alternative to CPU training augmentation.

    Input:
        Float tensor [B, 3, 224, 224], range [0, 1].

    Output:
        ImageNet-normalized float tensor.

    Do not apply this after CPU training augmentation.
    """

    def __init__(self):
        super().__init__()

        self.random_resized_crop = K.RandomResizedCrop(
            size=(IMAGE_SIZE, IMAGE_SIZE),
            scale=(0.80, 1.00),
            ratio=(0.95, 1.05),
            p=1.0,
            same_on_batch=False,
        )

        self.horizontal_flip = K.RandomHorizontalFlip(
            p=0.5,
            same_on_batch=False,
        )

        self.vertical_flip = K.RandomVerticalFlip(
            p=0.5,
            same_on_batch=False,
        )

        self.color_jitter = K.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.15,
            hue=0.0,
            p=1.0,
            same_on_batch=False,
        )

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

    def _random_right_angle_rotation(self, images):
        """
        Apply an independently sampled 0, 90, 180 or
        270 degree rotation to every image in the batch.
        """

        batch_size = images.shape[0]

        rotations = torch.randint(
            low=0,
            high=4,
            size=(batch_size,),
            device=images.device,
        )

        rotated_versions = [
            images,
            torch.rot90(images, 1, dims=(-2, -1)),
            torch.rot90(images, 2, dims=(-2, -1)),
            torch.rot90(images, 3, dims=(-2, -1)),
        ]

        output = torch.zeros_like(images)

        for rotation_index, rotated in enumerate(
            rotated_versions
        ):
            mask = (
                rotations == rotation_index
            ).view(batch_size, 1, 1, 1)

            output = torch.where(
                mask,
                rotated,
                output,
            )

        return output

    def forward(self, images):

        if not isinstance(images, torch.Tensor):
            raise TypeError(
                "Input must be a PyTorch tensor."
            )

        if images.ndim != 4 or images.shape[1:] != (
            3,
            IMAGE_SIZE,
            IMAGE_SIZE,
        ):
            raise ValueError(
                f"Expected [B, 3, 224, 224], "
                f"got {tuple(images.shape)}."
            )

        if images.shape[0] == 0:
            raise ValueError(
                "Image batch cannot be empty."
            )

        if not images.is_floating_point():
            raise TypeError(
                "Input images must be floating-point tensors."
            )

        if not torch.isfinite(images).all():
            raise ValueError(
                "Input contains non-finite values."
            )

        if images.device != self.mean.device:
            raise ValueError(
                "Move the augmentation module and images "
                "to the same device."
            )

        if images.min() < 0 or images.max() > 1:
            raise ValueError(
                "Input values must be in the range [0, 1]."
            )

        # Match the CPU transform order.
        images = self.random_resized_crop(images)

        images = self.horizontal_flip(images)

        images = self.vertical_flip(images)

        images = self._random_right_angle_rotation(images)

        images = self.color_jitter(images)

        # ImageNet normalization.
        images = (
            images - self.mean
        ) / self.std

        return images
