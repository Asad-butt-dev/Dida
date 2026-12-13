import random

import numpy as np
import torch
from torchvision.io import read_image, ImageReadMode
from torchvision.transforms import v2
from PIL import Image
from torchvision import tv_tensors
from torch.utils.data import Dataset
import pathlib
from src import config

pipeline = v2.Compose(
    [
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


def get_image_mask_pairs(image_dir=config.IMAGE_DIR, label_dir=config.LABEL_DIR):
    pairs = []
    for image_path in sorted(image_dir.glob("*.png")):
        mask_path = label_dir / image_path.name
        if not mask_path.exists():
            raise FileNotFoundError(f"No mask for {image_path.name}")
        pairs.append((image_path, mask_path))

    return pairs


def make_folds(pairs: list, n_folds=config.N_FOLDS, seed=config.SEED):
    random_pairs = pairs.copy()
    rdm_gen = random.Random(x=seed)
    rdm_gen.shuffle(random_pairs)
    if len(pairs) % n_folds != 0:
        raise ValueError(
            f"{len(pairs)} images cannot be evenly distributed for {n_folds} folds ."
        )
    fold_size = len(pairs) // n_folds
    n_folds_list = (
        [
            random_pairs[:i] + random_pairs[i + fold_size :]
            for i in range(0, len(pairs), fold_size)
        ],
        [random_pairs[i : i + fold_size] for i in range(0, len(pairs), fold_size)],
    )
    for i in range(n_folds):
        if not set(n_folds_list[0][i]).isdisjoint(set(n_folds_list[1][i])):
            raise ValueError
    val_pairs = [element for inner_list in n_folds_list[1] for element in inner_list]
    for i in pairs:
        if val_pairs.count(i) != 1:
            raise ValueError
    n_folds_list = [
        (n_folds_list[0][i], n_folds_list[1][i]) for i in range(len(n_folds_list[1]))
    ]
    return n_folds_list


class RoofDataset(Dataset):

    def __init__(self, pairs, transform=None):
        self.pairs = pairs
        self.transform = transform
        self.pipeline = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        image_path, mask_path = self.pairs[idx]
        image = read_image(str(image_path), mode=ImageReadMode.RGB)
        mask = read_image(str(mask_path), mode=ImageReadMode.GRAY)
        mask = mask > 127
        mask = mask.to(dtype=torch.float32)
        mask = tv_tensors.Mask(mask)
        if self.transform is not None:
            image, mask = self.transform(image, mask)
        image = self.pipeline(image)
        return (image, mask)

if __name__ == "__main__":
    pairs=get_image_mask_pairs()
    print(len(pairs))
    pairs=make_folds(pairs)[0]
    print(len(pairs[0]))
    dataset=RoofDataset(pairs[0])
    data_point=dataset[0]
    print(data_point[0].shape)
    print(data_point[0].unique())