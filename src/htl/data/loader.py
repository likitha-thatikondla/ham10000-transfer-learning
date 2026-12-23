
"""Reproducible PyTorch DataLoaders for HAM10000."""

import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler, get_worker_info


DEFAULT_BATCH_SIZE = 64
DEFAULT_EVAL_BATCH_SIZE = 128
DEFAULT_NUM_WORKERS = 2
DEFAULT_SEED = 42

VALID_SPLITS = {
    "train",
    "validation",
    "test",
}


def require_training_split(loader, expected):
    """Reject known mismatched splits, including through dataset wrappers."""
    pending = [loader]
    seen = set()
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        split = getattr(item, "split", None)
        if split is not None and split != expected:
            raise ValueError(f"Expected {expected} data, received {split} data.")
        inner = getattr(item, "dataset", None)
        if inner is not None:
            pending.append(inner)
        pending.extend(getattr(item, "datasets", ()))


def seed_worker(worker_id):
    """Seed Python and NumPy inside each DataLoader worker."""

    worker_seed = torch.initial_seed() % (2**32)

    random.seed(worker_seed)
    np.random.seed(worker_seed)


def create_generator(seed=DEFAULT_SEED):
    """Create a reproducibly seeded PyTorch generator."""

    if seed < 0:
        raise ValueError("Seed cannot be negative.")

    generator = torch.Generator()
    generator.manual_seed(seed)

    return generator


class _EpochDataset(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        self.split = getattr(dataset, "split", None)
        self.worker_epoch = None

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, key):
        epoch, epoch_seed, index = key
        worker = get_worker_info()
        if worker is not None and self.worker_epoch != (epoch, epoch_seed):
            # Each worker's first sample resets the stream for the logical
            # epoch, even when PyTorch reuses its process and dataset.
            seed = (epoch_seed + worker.id) % (2**63)
            random.seed(seed)
            np.random.seed(seed % (2**32))
            torch.random.default_generator.manual_seed(seed)
            self.worker_epoch = (epoch, epoch_seed)
        return self.dataset[index]


class _EpochSampler(Sampler):
    def __init__(self, dataset, shuffle):
        self.dataset = dataset
        self.shuffle = shuffle
        self.epoch_seed = None
        self.epoch = None

    def __len__(self):
        return len(self.dataset)

    def __iter__(self):
        epoch_seed = self.epoch_seed
        epoch = self.epoch
        if self.shuffle:
            order = torch.randperm(len(self), generator=create_generator(epoch_seed)).tolist()
        else:
            order = range(len(self))
        return ((epoch, epoch_seed, index) for index in order)


class EpochDataLoader(DataLoader):
    """Use one generator draw per epoch, independent of worker startup."""

    epochs_started = 0

    def __iter__(self):
        self.sampler.epoch = self.epochs_started
        self.epochs_started += 1
        self.sampler.epoch_seed = torch.empty((), dtype=torch.int64).random_(
            generator=self.generator
        ).item()
        epoch_state = self.generator.get_state()
        try:
            return super().__iter__()
        finally:
            # A fresh iterator draws a worker base seed. A persistent reset
            # can skip that draw. Both paths keep the same logical RNG state.
            self.generator.set_state(epoch_state)


def create_dataloader(
    dataset,
    split,
    batch_size=None,
    num_workers=DEFAULT_NUM_WORKERS,
    seed=DEFAULT_SEED,
    pin_memory=True,
):
    """
    Create a DataLoader for one HAM10000 split.

    Training:
        Shuffling enabled.
        drop_last=True.

    Validation and test:
        Shuffling disabled.
        drop_last=False.
    """

    if split not in VALID_SPLITS:
        raise ValueError(
            f"Invalid split '{split}'. "
            f"Choose from {sorted(VALID_SPLITS)}."
        )

    if batch_size is None:
        batch_size = DEFAULT_BATCH_SIZE if split == "train" else DEFAULT_EVAL_BATCH_SIZE
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")

    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    if seed < 0:
        raise ValueError("Seed cannot be negative.")

    dataset_split = getattr(dataset, "split", None)

    if dataset_split is not None and dataset_split != split:
        raise ValueError(
            f"Dataset split is '{dataset_split}', "
            f"but loader split is '{split}'."
        )

    training = split == "train"
    return EpochDataLoader(
        _EpochDataset(dataset),
        batch_size=batch_size,
        sampler=_EpochSampler(dataset, shuffle=training),
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=create_generator(seed),
        drop_last=training,
        persistent_workers=(num_workers > 0),
    )
