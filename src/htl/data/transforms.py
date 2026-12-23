
"""HAM10000 training and evaluation transforms."""

from functools import partial

from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode


IMAGE_SIZE = 224
DEFAULT_AUGMENTATION = {
    "train_only": True, "horizontal_flip": 0.5, "vertical_flip": 0.5,
    "rotations": [0, 90, 180, 270], "crop_scale": [0.8, 1.0], "crop_ratio": [0.95, 1.05],
    "brightness": 0.15, "contrast": 0.15, "saturation": 0.15, "hue": 0.0,
}
ROTATIONS = {
    0: None, 90: Image.Transpose.ROTATE_90, 180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_270,
}


def _transpose(image, rotation=None):
    return image if rotation is None else image.transpose(rotation)


def get_train_transform(resolution=IMAGE_SIZE, *, recipe=None):
    """
    Training augmentation specified in TRD §7.

    Input:
        PIL RGB image.

    Output:
        uint8 tensor with shape (3, 224, 224).
        Values range from 0 to 255.

    Normalization is performed separately on the GPU.
    """

    recipe = DEFAULT_AUGMENTATION if recipe is None else recipe
    random_90_rotation = transforms.RandomChoice([
        transforms.Lambda(partial(_transpose, rotation=ROTATIONS[angle])) for angle in recipe["rotations"]
    ])

    return transforms.Compose([
        transforms.RandomResizedCrop(
            size=resolution,
            scale=tuple(recipe["crop_scale"]),
            ratio=tuple(recipe["crop_ratio"]),
            interpolation=InterpolationMode.BILINEAR,
        ),

        transforms.RandomHorizontalFlip(p=recipe["horizontal_flip"]),

        transforms.RandomVerticalFlip(p=recipe["vertical_flip"]),

        random_90_rotation,

        transforms.ColorJitter(
            brightness=recipe["brightness"],
            contrast=recipe["contrast"],
            saturation=recipe["saturation"],
            hue=recipe["hue"],
        ),

        transforms.PILToTensor(),
    ])


def get_eval_transform():
    """
    Evaluation transform for validation and test.

    No random augmentation is applied.

    Output:
        uint8 tensor with shape (3, 224, 224).
    """

    return transforms.Compose([
        transforms.PILToTensor(),
    ])
