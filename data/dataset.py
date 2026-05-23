import os
import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ChangeDetectionDataset(Dataset):
    """
    Change detection dataset supporting weakly supervised learning
    """

    def __init__(self, root_dir, split="train", labeled_ratio=1.0, seed=42):
        self.root_dir = root_dir
        self.split = split
        self.labeled_ratio = labeled_ratio
        self.seed = seed

        # Load image pairs
        self.image_pairs = self._load_image_pairs()

        # Split into labeled and unlabeled (image-level splitting)
        if split == "train" and labeled_ratio < 1.0:
            n_labeled = int(len(self.image_pairs) * labeled_ratio)
            np.random.seed(seed)
            indices = np.random.permutation(len(self.image_pairs))
            self.labeled_indices = indices[:n_labeled].tolist()
            self.unlabeled_indices = indices[n_labeled:].tolist()
        else:
            self.labeled_indices = list(range(len(self.image_pairs)))
            self.unlabeled_indices = []

        self.transform = self._get_transform()

    def _load_image_pairs(self):
        """Load all image pairs from dataset directory"""
        t1_dir = os.path.join(self.root_dir, self.split, "t1")
        t2_dir = os.path.join(self.root_dir, self.split, "t2")
        mask_dir = os.path.join(self.root_dir, self.split, "mask")

        t1_files = sorted([f for f in os.listdir(t1_dir) if f.endswith(('.png', '.jpg', '.tif'))])
        t2_files = sorted([f for f in os.listdir(t2_dir) if f.endswith(('.png', '.jpg', '.tif'))])
        mask_files = sorted([f for f in os.listdir(mask_dir) if f.endswith(('.png', '.jpg', '.tif'))])

        pairs = []
        for i, t1_file in enumerate(t1_files):
            pair = {
                "t1_path": os.path.join(t1_dir, t1_file),
                "t2_path": os.path.join(t2_dir, t2_files[i]),
                "mask_path": os.path.join(mask_dir, mask_files[i]) if mask_files else None
            }
            pairs.append(pair)
        return pairs

    def _get_transform(self):
        """Data augmentation transforms"""
        if self.split == "train":
            return A.Compose([
                A.RandomCrop(512, 512),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])
        else:
            return A.Compose([
                A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ToTensorV2()
            ])

    def __len__(self):
        if self.split == "train" and self.labeled_ratio < 1.0:
            return len(self.labeled_indices) + len(self.unlabeled_indices)
        return len(self.labeled_indices)

    def __getitem__(self, idx):
        if self.split == "train" and self.labeled_ratio < 1.0:
            if idx < len(self.labeled_indices):
                actual_idx = self.labeled_indices[idx]
                has_mask = True
            else:
                actual_idx = self.unlabeled_indices[idx - len(self.labeled_indices)]
                has_mask = False
        else:
            actual_idx = idx
            has_mask = True

        pair = self.image_pairs[actual_idx]
        t1 = np.array(Image.open(pair["t1_path"]).convert("RGB"))
        t2 = np.array(Image.open(pair["t2_path"]).convert("RGB"))

        if has_mask and pair["mask_path"] and os.path.exists(pair["mask_path"]):
            mask = np.array(Image.open(pair["mask_path"]).convert("L"))
            mask = (mask > 128).astype(np.float32)
        else:
            mask = np.zeros((t1.shape[0], t1.shape[1]), dtype=np.float32)

        transformed = self.transform(image=t1, image2=t2, mask=mask)

        return {
            "t1": transformed["image"],
            "t2": transformed["image2"],
            "mask": transformed["mask"].unsqueeze(0),
            "has_mask": has_mask
        }


def create_dataloaders(config, seed, labeled_ratio):
    """
    Create dataloaders for training, validation, and testing
    """
    dataset_root = config["data"]["second_root"]

    train_dataset = ChangeDetectionDataset(
        dataset_root, split="train", labeled_ratio=labeled_ratio, seed=seed
    )
    val_dataset = ChangeDetectionDataset(
        dataset_root, split="val", labeled_ratio=1.0, seed=seed
    )
    test_dataset = ChangeDetectionDataset(
        dataset_root, split="test", labeled_ratio=1.0, seed=seed
    )

    train_loader = DataLoader(
        train_dataset, batch_size=config["training"]["batch_size"],
        shuffle=True, num_workers=config["data"]["num_workers"], pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=config["training"]["batch_size"],
        shuffle=False, num_workers=config["data"]["num_workers"], pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=config["training"]["batch_size"],
        shuffle=False, num_workers=config["data"]["num_workers"], pin_memory=True
    )

    return train_loader, val_loader, test_loader