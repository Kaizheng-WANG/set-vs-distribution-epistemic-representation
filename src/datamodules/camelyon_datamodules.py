# STL
import os
import random
import typing
from operator import itemgetter
import json
from pathlib import Path
from typing import Union, Callable, Optional, Sequence
import multiprocessing as mp
import colorsys

# Common
import PIL.Image
import matplotlib.colors
from matplotlib.image import thumbnail
from tqdm import tqdm
from PIL import Image
import numpy as np

# Torch
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import Dataset, Sampler, DataLoader

# Lightning
import pytorch_lightning as pl
from pytorch_lightning import LightningDataModule
from pytorch_lightning.utilities.cli import DATAMODULE_REGISTRY

# Own
from .datasets.camelyon import (
    Camelyon16,
    Camelyon17,
    Camelyon17WholeSlide,
    Camelyon17LabelNoise,
    BalanceDatasetWrapper,
)

import warnings
from pytorch_lightning.utilities.rank_zero import LightningDeprecationWarning

# train_transform and test_transform raise Deprecation Warnings in lightning... -.- Stupid getters and setters
warnings.simplefilter(
    "ignore",
    category=LightningDeprecationWarning,
    lineno=0,
    append=False,
)
warnings.simplefilter("ignore", category=UserWarning, lineno=0, append=False)


class DiscreteRotationTransform:
    """Rotate by one of the given angles."""

    # c.f. https://pytorch.org/vision/stable/transforms.html

    def __init__(self, angles: Union[Sequence[int], Sequence[float]]):
        self.angles = angles

    def __call__(self, x):
        angle = random.choice(self.angles)
        return torchvision.transforms.functional.rotate(x, angle)


# Set up torchvision transforms according to Tellez et al., 2019
tv_base_transforms = [T.ToTensor(), T.Normalize(*Camelyon17.MEAN_STD)]

tv_basic_transforms = [
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    DiscreteRotationTransform(angles=[-90, 0, 90]),
]

tv_morphology_transforms = [
    T.RandomAffine(degrees=0, scale=(1.0, 1.2)),
    T.GaussianBlur(kernel_size=(5, 5), sigma=(1e-9, 0.1)),
]

tv_hsv_light_transfroms = [
    T.ColorJitter(brightness=0.2, contrast=0.3, saturation=0.1, hue=0.1),
]

tv_hsv_strong_transforms = [
    T.ColorJitter(brightness=0.2, contrast=0.3, saturation=1.0, hue=1.0),
]

tv_train = T.Compose(
    [
        T.RandomCrop(size=224),
        *tv_basic_transforms,
        *tv_morphology_transforms,
        *tv_hsv_light_transfroms,
        *tv_base_transforms,
    ]
)
tv_val = T.Compose([T.CenterCrop(size=224)] + tv_base_transforms)


class CamelyonDataModule(LightningDataModule):
    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int,
        num_workers: int,
        split_setup: list,
        sampling_factor: Union[str, float],
        transformlib: str,
        train_transforms: torchvision.transforms,
        val_transforms: torchvision.transforms,
        test_transforms: torchvision.transforms,
        shuffle_train: bool,
        balance_train: bool,
        val_subset: float,
        balance_val: bool,
        balance_test: bool,
    ):
        super().__init__()

        self.path = Path(path)
        self.batch_size = batch_size
        self.num_workers = num_workers

        self.split_setup = split_setup
        self.sampling_factor = sampling_factor

        self.transformlib = transformlib
        self.train_transforms = train_transforms
        self.val_transforms = val_transforms
        self.test_transforms = test_transforms

        self.shuffle = shuffle_train
        self.balance_train = balance_train
        self.balance_val = balance_val
        self.balance_test = balance_test

        if 0.0 < val_subset <= 1.0:
            self.val_subset = val_subset
        else:
            raise RuntimeError("Invalid value for val_subset")

    # When doing distributed training, Datamodules have two optional arguments for
    # granular control over download/prepare/splitting data:

    # OPTIONAL, called only on 1 GPU/machine
    def prepare_data(self):
        pass

    # OPTIONAL, called for every GPU/machine (assigning state is OK)
    def setup(self, stage=None):
        pass  # Needs to be defined in subclasses

    # return the dataloader for each split
    def train_dataloader(self):

        if self.balance_train:
            camelyon_train = BalanceDatasetWrapper(self.camelyon_train, self.sampling_factor)
        else:
            camelyon_train = self.camelyon_train

        camelyon_train = DataLoader(
            camelyon_train,
            batch_size=self.batch_size,
            shuffle=self.shuffle,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        return camelyon_train

    def val_dataloader(self):

        if self.balance_val:
            camelyon_val = BalanceDatasetWrapper(self.camelyon_val, self.sampling_factor)
        else:
            camelyon_val = self.camelyon_val

        camelyon_val = DataLoader(
            camelyon_val,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )
        return camelyon_val

    def test_dataloader(self):

        if self.balance_test:
            camelyon_test = BalanceDatasetWrapper(self.camelyon_test, self.sampling_factor)
            camelyon_ood = BalanceDatasetWrapper(self.camelyon_ood, self.sampling_factor)
        else:
            camelyon_test = self.camelyon_test
            camelyon_ood = self.camelyon_ood

        camelyon_test = DataLoader(
            camelyon_test,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

        camelyon_ood = DataLoader(
            camelyon_ood,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

        return camelyon_test, camelyon_ood


class Camelyon16DataModule(CamelyonDataModule):
    def __init__(
        self,
        path: Union[str, Path],
        path_Cam17: Union[str, Path],
        batch_size: int,
        num_workers: int,
        tumor_threshold: float,
        split_setup: list,
        sampling_factor: Union[str, float],
        transformlib: str,
        train_transforms: torchvision.transforms,
        val_transforms: torchvision.transforms,
        test_transforms: torchvision.transforms,
        shuffle_train: bool,
        balance_train: bool,
        val_subset: float,
        balance_val: bool,
        balance_test: bool,
    ):
        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=split_setup,
            sampling_factor=sampling_factor,
            transformlib=transformlib,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            shuffle_train=shuffle_train,
            balance_train=balance_train,
            val_subset=val_subset,
            balance_val=balance_val,
            balance_test=balance_test,
        )
        self.tumor_threshold = tumor_threshold
        self.path_Cam17 = path_Cam17

    # OPTIONAL, called for every GPU/machine (assigning state is OK)
    def setup(self, stage=None):
        # transforms
        if stage in (None, "fit"):
            print("Generating Camelyon16 train dataset")
            self.camelyon_train = Camelyon16(
                self.path,
                name="train",
                split="train",
                transformlib=self.transformlib,
                transforms=self.train_transforms,
                split_setup=self.split_setup,
                tumor_threshold=self.tumor_threshold,
            )
            # print("Test slide names: ", self.camelyon_train.get_id_test_slidenames())

        if stage in (None, "fit", "validate", "predict"):
            print("Generating Camelyon16 validation dataset")
            self.camelyon_val = Camelyon16(
                self.path,
                name="val",
                split="val",
                transformlib=self.transformlib,
                transforms=self.val_transforms,
                split_setup=self.split_setup,
                tumor_threshold=self.tumor_threshold,
            )
            # print("Test slide names: ", self.camelyon_val.get_id_test_slidenames())
            if 0.0 < self.val_subset < 1.0:
                # Fix random_state to always use the same subset between experiments
                self.camelyon_val = self.camelyon_val.generate_subset(frac=self.val_subset, random_state=42)

        if stage in ["test", "predict"]:
            print("Generating Camelyon16 test dataset")
            self.camelyon_test = Camelyon16(
                self.path,
                name="test",
                split="test",
                transformlib=self.transformlib,
                transforms=self.test_transforms,
                split_setup=self.split_setup,
                tumor_threshold=0.0,
            )
            print("Generating Camelyon17 OOD dataset")
            self.camelyon_ood = Camelyon17(
                self.path_Cam17,
                name="test_ood",
                split="all",
                centers=[0, 1, 4],
                transformlib=self.transformlib,
                transforms=self.test_transforms,
                split_setup=self.split_setup,
                tumor_threshold=0.0,
            )


class Camelyon17DataModule(CamelyonDataModule):
    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int,
        num_workers: int,
        tumor_threshold: float,
        id_centers: list,
        ood_centers: list,
        split_setup: list,
        sampling_factor: Union[str, float],
        transformlib: str,
        train_transforms: torchvision.transforms,
        val_transforms: torchvision.transforms,
        test_transforms: torchvision.transforms,
        shuffle_train: bool,
        balance_train: bool,
        val_subset: float,
        balance_val: bool,
        balance_test: bool,
    ):
        __centers = [0, 1, 2, 3, 4]
        self.id_centers = id_centers
        if ood_centers is None:
            self.ood_centers = [center for center in __centers if center not in self.id_centers]
        else:
            self.ood_centers = ood_centers

        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=split_setup,
            sampling_factor=sampling_factor,
            transformlib=transformlib,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            shuffle_train=shuffle_train,
            balance_train=balance_train,
            val_subset=val_subset,
            balance_val=balance_val,
            balance_test=balance_test,
        )
        self.tumor_threshold = tumor_threshold

    # OPTIONAL, called for every GPU/machine (assigning state is OK)
    def setup(self, stage=None):
        # transforms
        if stage in (None, "fit"):
            print("Generating Camelyon17 train dataset")
            self.camelyon_train = Camelyon17(
                self.path,
                name="train",
                split="train",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.train_transforms,
                split_setup=self.split_setup,
                tumor_threshold=self.tumor_threshold,
            )
            # print("Test slide names: ", self.camelyon_train.get_id_test_slidenames())

        if stage in (None, "fit", "validate", "predict"):
            print("Generating Camelyon17 validation dataset")
            self.camelyon_val = Camelyon17(
                self.path,
                name="val",
                split="val",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.val_transforms,
                split_setup=self.split_setup,
                tumor_threshold=self.tumor_threshold,
            )
            # print("Test slide names: ", self.camelyon_val.get_id_test_slidenames())
            if 0.0 < self.val_subset < 1.0:
                # Fix random_state to always use the same subset between experiments
                self.camelyon_val = self.camelyon_val.generate_subset(frac=self.val_subset, random_state=42)

        if stage in ["test", "predict"]:
            print("Generating Camelyon17 test dataset")
            self.camelyon_test = Camelyon17(
                self.path,
                name="test",
                split="test",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.test_transforms,
                split_setup=self.split_setup,
                tumor_threshold=0.0,
            )
            print("Generating Camelyon17 OOD dataset")
            self.camelyon_ood = Camelyon17(
                self.path,
                name="test_ood",
                split="all",
                centers=self.ood_centers,
                transformlib=self.transformlib,
                transforms=self.test_transforms,
                split_setup=self.split_setup,
                tumor_threshold=0.0,
            )


@DATAMODULE_REGISTRY
class Camelyon16BaseDataModule(Camelyon16DataModule):
    def __init__(
        self,
        path: Union[str, Path],
        path_Cam17: Union[str, Path],
        batch_size: int,
        num_workers: int,
        tumor_threshold: float = 0.25,
        sampling_factor=None,
        val_subset=1.0,
        transformlib="torchvision",
    ):

        split_setup = (0.7, 0.1, 0.2)
        if transformlib == "torchvision":
            train_transforms = tv_train
            val_transforms = tv_val
            test_transforms = tv_val
        else:
            raise RuntimeError("Provided unknown transformlib")

        super().__init__(
            path,
            path_Cam17,
            batch_size,
            num_workers,
            tumor_threshold,
            split_setup,
            sampling_factor,
            transformlib,
            train_transforms,
            val_transforms,
            test_transforms,
            shuffle_train=True,
            balance_train=True,
            val_subset=val_subset,
            balance_val=False,
            balance_test=False,
        )


@DATAMODULE_REGISTRY
class Camelyon17BaseDataModule(Camelyon17DataModule):
    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int,
        num_workers: int,
        tumor_threshold: float = 0.25,
        id_centers: list = [0, 1, 2, 3],
        ood_centers: Union[int, list] = None,
        sampling_factor=None,
        val_subset=1.0,
        transformlib="torchvision",
        augmentations="crop",
    ):
        if type(ood_centers) == int:
            ood_centers = [ood_centers]
        split_setup = (0.6, 0.2, 0.2)
        if transformlib == "torchvision":
            if augmentations == "crop":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        # *tv_basic_transforms,
                        # *tv_morphology_transforms,
                        # *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            elif augmentations == "flip":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        *tv_basic_transforms,
                        # *tv_morphology_transforms,
                        # *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            elif augmentations == "strong":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        *tv_basic_transforms,
                        *tv_morphology_transforms,
                        *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            else:
                raise RuntimeError("Augmentations must be in [crop, flip, strong]")
            train_transforms = tv_train
            val_transforms = tv_val
            test_transforms = tv_val
        else:
            raise RuntimeError("Provided unknown transformlib")

        super(Camelyon17BaseDataModule, self).__init__(
            path,
            batch_size,
            num_workers,
            tumor_threshold,
            id_centers,
            ood_centers,
            split_setup,
            sampling_factor,
            transformlib,
            train_transforms,
            val_transforms,
            test_transforms,
            shuffle_train=True,
            balance_train=True,
            val_subset=val_subset,
            balance_val=False,
            balance_test=False,
        )


@DATAMODULE_REGISTRY
class Camelyon17WholeSlideDataModule(CamelyonDataModule):
    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int,
        num_workers: int,
        id_centers: list,
        transformlib="torchvision",
        augmentations="crop",
        path_Cam17: str = None,
        tumor_threshold: float = 0.0,
        sampling_factor: Union[str, float, int] = None,
        val_subset: float = 1.0,
        ood_centers: list = None,
    ):
        __centers = [0, 1, 2, 3, 4]
        self.id_centers = id_centers
        self.ood_centers = [center for center in __centers if center not in self.id_centers]

        if transformlib == "torchvision":
            if augmentations == "crop":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        # *tv_basic_transforms,
                        # *tv_morphology_transforms,
                        # *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            elif augmentations == "flip":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        *tv_basic_transforms,
                        # *tv_morphology_transforms,
                        # *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            elif augmentations == "strong":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        *tv_basic_transforms,
                        *tv_morphology_transforms,
                        *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            else:
                raise RuntimeError("Augmentations must be in [crop, flip, strong]")
            train_transforms = tv_train
            val_transforms = tv_val
            test_transforms = tv_val
        else:
            raise RuntimeError("Provided unknown transformlib")

        super().__init__(
            path=path,
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=[0.0, 0.0, 1.0],
            sampling_factor=None,
            transformlib=transformlib,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_transforms=test_transforms,
            shuffle_train=False,
            balance_train=False,
            val_subset=1.0,
            balance_val=False,
            balance_test=False,
        )

    # OPTIONAL, called for every GPU/machine (assigning state is OK)
    def setup(self, stage=None):
        # transforms
        if stage in ("fit", "validate"):
            raise RuntimeError("WholeSlideModule does not have a fit and validate split")

        if stage in [None, "test", "predict"]:
            print("Generating Camelyon17 Whole Slide test dataset")
            self.camelyon_test = Camelyon17WholeSlide(
                self.path,
                name="whole_id",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.test_transforms,
            )

            print("Generating Camelyon17 Whole Slide OOD dataset")
            self.camelyon_ood = Camelyon17WholeSlide(
                self.path,
                name="whole_ood",
                centers=self.ood_centers,
                transformlib=self.transformlib,
                transforms=self.test_transforms,
            )


@DATAMODULE_REGISTRY
class Camelyon17LabelNoiseDataModule(Camelyon17DataModule):
    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int,
        num_workers: int,
        tumor_threshold: float = 0.00,
        id_centers: list = [0, 1, 2, 3],
        ood_centers: Union[int, list] = None,
        sampling_factor=None,
        val_subset=1.0,
        transformlib="torchvision",
        augmentations="crop",
        edge_label_flip=None,
        uniform_label_flip=0.0,
    ):
        if type(ood_centers) == int:
            ood_centers = [ood_centers]
        split_setup = (0.6, 0.2, 0.2)
        if transformlib == "torchvision":
            if augmentations == "crop":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        # *tv_basic_transforms,
                        # *tv_morphology_transforms,
                        # *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            elif augmentations == "flip":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        *tv_basic_transforms,
                        # *tv_morphology_transforms,
                        # *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            elif augmentations == "strong":
                tv_train = T.Compose(
                    [
                        T.RandomCrop(size=224),
                        *tv_basic_transforms,
                        *tv_morphology_transforms,
                        *tv_hsv_light_transfroms,
                        *tv_base_transforms,
                    ]
                )
            else:
                raise RuntimeError("Augmentations must be in [crop, flip, strong]")
            train_transforms = tv_train
            val_transforms = tv_val
            test_transforms = tv_val
        else:
            raise RuntimeError("Provided unknown transformlib")

        self.edge_label_flip = edge_label_flip
        self.uniform_label_flip = uniform_label_flip

        super(Camelyon17LabelNoiseDataModule, self).__init__(
            path,
            batch_size,
            num_workers,
            tumor_threshold,
            id_centers,
            ood_centers,
            split_setup,
            sampling_factor,
            transformlib,
            train_transforms,
            val_transforms,
            test_transforms,
            shuffle_train=True,
            balance_train=True,
            val_subset=val_subset,
            balance_val=False,
            balance_test=False,
        )

    def setup(self, stage=None):
        # transforms
        if stage in (None, "fit"):
            print("Generating Camelyon17 train dataset")
            self.camelyon_train = Camelyon17LabelNoise(
                self.path,
                name="train",
                split="train",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.train_transforms,
                split_setup=self.split_setup,
                tumor_threshold=self.tumor_threshold,
                edge_label_flip=self.edge_label_flip,
                uniform_label_flip=self.uniform_label_flip,
            )
            # print("Test slide names: ", self.camelyon_train.get_id_test_slidenames())

        if stage in (None, "fit", "validate", "predict"):
            print("Generating Camelyon17 validation dataset")
            self.camelyon_val = Camelyon17LabelNoise(
                self.path,
                name="val",
                split="val",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.val_transforms,
                split_setup=self.split_setup,
                tumor_threshold=self.tumor_threshold,
            )
            # print("Test slide names: ", self.camelyon_val.get_id_test_slidenames())
            if 0.0 < self.val_subset < 1.0:
                # Fix random_state to always use the same subset between experiments
                self.camelyon_val = self.camelyon_val.generate_subset(frac=self.val_subset, random_state=42)

        if stage in ["test", "predict"]:
            print("Generating Camelyon17 test dataset")
            self.camelyon_test = Camelyon17LabelNoise(
                self.path,
                name="test",
                split="test",
                centers=self.id_centers,
                transformlib=self.transformlib,
                transforms=self.test_transforms,
                split_setup=self.split_setup,
                tumor_threshold=0.0,
            )
            print("Generating Camelyon17 OOD dataset")
            self.camelyon_ood = Camelyon17LabelNoise(
                self.path,
                name="test_ood",
                split="all",
                centers=self.ood_centers,
                transformlib=self.transformlib,
                transforms=self.test_transforms,
                split_setup=self.split_setup,
                tumor_threshold=0.0,
            )


################################
from pathlib import Path
from typing import Union, Optional
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms as T
import types
import collections.abc

if not hasattr(torch, "_six"):
    torch._six = types.SimpleNamespace()
    torch._six.string_classes = (str,)
    torch._six.int_classes = int
    torch._six.file_classes = ()
    torch._six.container_abcs = collections.abc

class ImageFolderWithGetlabel(datasets.ImageFolder):
    def getlabel(self, idx: int) -> int:
        return int(self.targets[idx])

    def getImage(self, idx: int):
        path, _ = self.samples[idx]
        from PIL import Image
        return Image.open(path)

def build_transforms(augmentations: str = "crop", image_size: int = 224):
    if augmentations == "crop":
        train_tf = T.Compose([
            T.RandomResizedCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
    elif augmentations == "flip":
        train_tf = T.Compose([
            T.RandomResizedCrop(image_size),
            T.RandomHorizontalFlip(),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
    elif augmentations == "strong":
        train_tf = T.Compose([
            T.RandomResizedCrop(image_size),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            T.RandomRotation(15),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])
    else:
        raise RuntimeError("augmentations must be in [crop, flip, strong]")

    eval_tf = T.Compose([
        T.Resize(int(image_size*1.14)),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
    ])
    return train_tf, eval_tf

@DATAMODULE_REGISTRY
class FolderClassificationDataModule(CamelyonDataModule):
    def __init__(
        self,
        path: Union[str, Path],
        train_dir: Union[str, Path],
        val_dir: Union[str, Path],
        test_dir: Union[str, Path],
        ood_dir: Union[str, Path],
        batch_size: int,
        num_workers: int,
        augmentations: str = "crop",
        image_size: int = 224,
        sampling_factor: Optional[Union[str, float]] = None,
        val_subset: float = 1.0,
        balance_train: bool = True,
        balance_val: bool = False,
        balance_test: bool = False,
        shuffle_train: bool = True,
        ## dumy input 
        tumor_threshold: float = None,
    ):
        ##### DEBUG
        self.tumor_threshold = tumor_threshold  
        if path is not None:
            path = Path(path)
            train_dir = train_dir or path / "train"
            val_dir   = val_dir   or path / "val"
            test_dir  = test_dir  or path / "test"
            ood_dir   = ood_dir   or path / "ood"

        self.train_dir = Path(train_dir) if train_dir else None
        self.val_dir   = Path(val_dir) if val_dir else None
        self.test_dir  = Path(test_dir) if test_dir else None
        self.ood_dir   = Path(ood_dir) if ood_dir else None

        train_tf, eval_tf = build_transforms(augmentations, image_size)

        super().__init__(
            path=".",                             
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=(0.6, 0.2, 0.2),        
            sampling_factor=sampling_factor,
            transformlib="torchvision",
            train_transforms=train_tf,
            val_transforms=eval_tf,
            test_transforms=eval_tf,
            shuffle_train=shuffle_train,
            balance_train=balance_train,
            val_subset=val_subset,
            balance_val=balance_val,
            balance_test=balance_test,
        )

    def setup(self, stage: Optional[str] = None):
        if stage in (None, "fit"):
            self.camelyon_train = ImageFolderWithGetlabel(
                self.train_dir, transform=self.train_transforms
            )

        if stage in (None, "fit", "validate", "predict"):
            val_set = ImageFolderWithGetlabel(
                self.val_dir, transform=self.val_transforms
            )
            if 0.0 < self.val_subset < 1.0:
                import numpy as np, torch
                N = len(val_set)
                idx = torch.tensor(np.random.RandomState(42).permutation(N)[: int(N*self.val_subset)])
                from torch.utils.data import Subset
                val_set = Subset(val_set, idx.tolist())
            self.camelyon_val = val_set

        if stage in ("test", "predict"):
            self.camelyon_test = ImageFolderWithGetlabel(
                self.test_dir, transform=self.test_transforms
            )
            self.camelyon_ood = ImageFolderWithGetlabel(
                self.ood_dir, transform=self.test_transforms
            )


from pathlib import Path
from typing import Optional, Union
import torch
import numpy as np
from torch.utils.data import random_split, Dataset
from torchvision.datasets import CIFAR10, FashionMNIST, SVHN
import torchvision.transforms as T
from src.datamodules.camelyon_datamodules import CamelyonDataModule, DATAMODULE_REGISTRY

from src.datamodules.load_test_data import load_cifar_corruption 

@DATAMODULE_REGISTRY
class CIFAR10DataModule(CamelyonDataModule):
    # --- NEW: Custom Dataset for corrupted CIFAR ---
    from PIL import Image
    class CIFAR10CDataset(Dataset):
        """
        CIFAR-10-C dataset wrapper compatible with torchvision transforms.

        Expects:
            images: numpy array [N, H, W, C] in float32 range [0,1]
            labels: one-hot or class indices
        """

        def __init__(self, images, labels, transform=None):
            self.images = images
            self.labels = labels
            self.transform = transform

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            img = self.images[idx]
            label = self.labels[idx]

            # ---------- label handling ----------
            # one-hot → class index
            if isinstance(label, np.ndarray) and label.ndim == 1:
                label = int(label.argmax())
            else:
                label = int(label)

            # ---------- image conversion ----------
            # float32 [0,1] → uint8 [0,255] → PIL
            img = (img * 255.0).clip(0, 255).astype(np.uint8)
            img = Image.fromarray(img)

            # ---------- transforms ----------
            if self.transform:
                img = self.transform(img)
            else:
                # fallback tensor conversion
                img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0

            return img, label


    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int = 64,
        num_workers: int = 8,
        augmentations: str = "crop",
        ood_dataset_name: str = None,
        image_size: int = 224,
        val_subset: float = 0.1,
        balance_train: bool = False,
        balance_val: bool = False,
        balance_test: bool = False,
        shuffle_train: bool = True,
        cifar_c_root: Optional[str] = None,          # NEW
        **kwargs,
    ):
        kwargs.pop("tumor_threshold", None)
        kwargs.pop("split_setup", None)

        self.ood_dataset_name = ood_dataset_name
        self.val_subset = val_subset
        self.path = Path(path)
        self.image_size = image_size
        self.cifar_c_root = cifar_c_root or "/staging/leuven/stg_00155/ood_datasets/CIFAR10_C/"   # NEW

        if augmentations == "crop":
            train_tf = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])
        elif augmentations == "flip":
            train_tf = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])
        elif augmentations == "strong":
            train_tf = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                T.RandomRotation(15),
                T.ToTensor(),
                T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
            ])
        else:
            raise RuntimeError("augmentations must be in [crop, flip, strong]")

        eval_tf = T.Compose([
            T.Resize(int(image_size * 1.14)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
        ])

        super().__init__(
            path=str(self.path),
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=(0.8, 0.1, 0.1),
            sampling_factor=None,
            transformlib="torchvision",
            train_transforms=train_tf,
            val_transforms=eval_tf,
            test_transforms=eval_tf,
            shuffle_train=shuffle_train,
            balance_train=balance_train,
            val_subset=val_subset,
            balance_val=balance_val,
            balance_test=balance_test,
        )

    def setup(self, stage: Optional[str] = None):
        # Train / Val
        if stage in (None, "fit", "validate", "predict"):
            full_train = CIFAR10(root=self.path, train=True, download=True,
                                 transform=self.train_transforms)
            if 0.0 < self.val_subset < 1.0:
                val_len = int(len(full_train) * self.val_subset)
                train_len = len(full_train) - val_len
                self.camelyon_train, self.camelyon_val = random_split(
                    full_train, [train_len, val_len],
                    generator=torch.Generator().manual_seed(42)
                )
            else:
                self.camelyon_train = full_train
                self.camelyon_val = None

        # Test & OOD
        if stage in ("test", "predict"):
            self.camelyon_test = CIFAR10(
                root=self.path, train=False, download=True,
                transform=self.test_transforms
            )

            if self.ood_dataset_name is not None:
                ood_name = self.ood_dataset_name.lower()

                if ood_name == "fmnist":
                    eval_tf_fmnist = T.Compose([
                        T.Lambda(lambda img: img.convert("RGB")),  #
                        T.Resize(int(self.image_size * 1.14)),
                        T.CenterCrop(self.image_size),
                        T.ToTensor(),
                        T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225]),
                    ])

                    self.camelyon_ood = FashionMNIST(
                        root=self.path,
                        train=False,
                        download=True,
                        transform=eval_tf_fmnist
                    )

                elif ood_name == "svhn":
                    self.camelyon_ood = SVHN(
                        root=self.path,
                        split="test",
                        download=True,
                        transform=self.test_transforms
                    )

                # --- NEW: CIFAR-10-C corrupted ---
                elif ood_name.startswith("cifar_c_"):
                    parts = ood_name.split('_')
                    if len(parts) != 4:
                        raise ValueError(f"Expected 'cifar_c_<corrupt>_<severity>', got {ood_name}")
                    corrupt_no = int(parts[2])
                    severity = int(parts[3])

                    # Load data – note: your function has a typo 'serverity_level'
                    x, y = load_cifar_corruption(
                        corrupt_no=corrupt_no,
                        serverity_level=severity,
                        show_corruption=False
                    )

                    self.camelyon_ood = self.CIFAR10CDataset(
                        images=x,
                        labels=y,
                        transform=self.test_transforms
                    )
                elif ood_name == 'cifar':
                    self.camelyon_ood = CIFAR10(
                        root=self.path, train=False, download=True,
                        transform=self.test_transforms
                    )
                else:
                    raise ValueError(f"Unsupported ood_dataset_name: {self.ood_dataset_name}")


from pathlib import Path
from typing import Optional, Union
import torch
import numpy as np
from torch.utils.data import random_split, Dataset
from torchvision.datasets import CIFAR10, FashionMNIST, SVHN
import torchvision.transforms as T
from src.datamodules.camelyon_datamodules import CamelyonDataModule, DATAMODULE_REGISTRY

from src.datamodules.load_test_data import load_cifar_corruption


# =============================================================================
# FashionMNIST DataModule  (OOD: SVHN, CIFAR10, CIFAR10-C)
# =============================================================================

@DATAMODULE_REGISTRY
class FMNISTDataModule(CamelyonDataModule):
    """
    Training dataset : FashionMNIST
    OOD datasets     : svhn | cifar | cifar_c_<corrupt_no>_<severity>
    """

    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int = 64,
        num_workers: int = 8,
        augmentations: str = "crop",
        ood_dataset_name: str = None,
        image_size: int = 224,
        val_subset: float = 0.1,
        balance_train: bool = False,
        balance_val: bool = False,
        balance_test: bool = False,
        shuffle_train: bool = True,
        cifar_c_root: Optional[str] = None,
        **kwargs,
    ):
        kwargs.pop("tumor_threshold", None)
        kwargs.pop("split_setup", None)

        self.ood_dataset_name = ood_dataset_name
        self.val_subset = val_subset
        self.path = Path(path)
        self.image_size = image_size
        self.cifar_c_root = cifar_c_root or "/staging/leuven/stg_00155/ood_datasets/CIFAR10_C/"

        # FashionMNIST is grayscale → convert to RGB so pretrained backbones work
        def _to_rgb(img):
            return img.convert("RGB")

        if augmentations == "crop":
            train_tf = T.Compose([
                T.Lambda(_to_rgb),
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        elif augmentations == "flip":
            train_tf = T.Compose([
                T.Lambda(_to_rgb),
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        elif augmentations == "strong":
            train_tf = T.Compose([
                T.Lambda(_to_rgb),
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                T.RandomRotation(15),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            raise RuntimeError("augmentations must be in [crop, flip, strong]")

        # Eval transform for FashionMNIST (grayscale → RGB)
        self._eval_tf_fmnist = T.Compose([
            T.Lambda(_to_rgb),
            T.Resize(int(image_size * 1.14)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        # Generic eval transform for RGB OOD datasets (SVHN, CIFAR10)
        self._eval_tf_rgb = T.Compose([
            T.Resize(int(image_size * 1.14)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        super().__init__(
            path=str(self.path),
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=(0.8, 0.1, 0.1),
            sampling_factor=None,
            transformlib="torchvision",
            train_transforms=train_tf,
            val_transforms=self._eval_tf_fmnist,
            test_transforms=self._eval_tf_fmnist,
            shuffle_train=shuffle_train,
            balance_train=balance_train,
            val_subset=val_subset,
            balance_val=balance_val,
            balance_test=balance_test,
        )

    def setup(self, stage: Optional[str] = None):
        # ── Train / Val ───────────────────────────────────────────────────────
        if stage in (None, "fit", "validate", "predict"):
            full_train = FashionMNIST(
                root=self.path, train=True, download=True,
                transform=self.train_transforms,
            )
            if 0.0 < self.val_subset < 1.0:
                val_len = int(len(full_train) * self.val_subset)
                train_len = len(full_train) - val_len
                self.camelyon_train, self.camelyon_val = random_split(
                    full_train, [train_len, val_len],
                    generator=torch.Generator().manual_seed(42),
                )
            else:
                self.camelyon_train = full_train
                self.camelyon_val = None

        # ── Test & OOD ────────────────────────────────────────────────────────
        if stage in ("test", "predict"):
            # In-distribution test set: FashionMNIST
            self.camelyon_test = FashionMNIST(
                root=self.path, train=False, download=True,
                transform=self._eval_tf_fmnist,
            )

            if self.ood_dataset_name is not None:
                ood_name = self.ood_dataset_name.lower()

                if ood_name == "svhn":
                    self.camelyon_ood = SVHN(
                        root=self.path,
                        split="test",
                        download=True,
                        transform=self._eval_tf_rgb,
                    )
                elif ood_name == "fmnist":
                    self.camelyon_ood = FashionMNIST(
                root=self.path, train=False, download=True,
                transform=self._eval_tf_fmnist,
            )
            
                elif ood_name == "cifar":
                    self.camelyon_ood = CIFAR10(
                        root=self.path, train=False, download=True,
                        transform=self._eval_tf_rgb,
                    )

                elif ood_name.startswith("cifar_c_"):
                    parts = ood_name.split("_")
                    if len(parts) != 4:
                        raise ValueError(
                            f"Expected 'cifar_c_<corrupt_no>_<severity>', got {ood_name}"
                        )
                    corrupt_no = int(parts[2])
                    severity = int(parts[3])

                    x, y = load_cifar_corruption(
                        corrupt_no=corrupt_no,
                        serverity_level=severity,
                        show_corruption=False,
                    )

                    # Reuse CIFAR10CDataset defined in the CIFAR10 datamodule
                    from src.datamodules.cifar10_datamodule import CIFAR10DataModule
                    self.camelyon_ood = CIFAR10DataModule.CIFAR10CDataset(
                        images=x,
                        labels=y,
                        transform=self._eval_tf_rgb,
                    )

                else:
                    raise ValueError(
                        f"Unsupported ood_dataset_name for FMNISTDataModule: {self.ood_dataset_name}"
                    )


# =============================================================================
# SVHN DataModule  (OOD: CIFAR10, FashionMNIST, CIFAR10-C)
# =============================================================================

@DATAMODULE_REGISTRY
class SVHNDataModule(CamelyonDataModule):
    """
    Training dataset : SVHN
    OOD datasets     : cifar | fmnist | cifar_c_<corrupt_no>_<severity>
    """

    def __init__(
        self,
        path: Union[str, Path],
        batch_size: int = 64,
        num_workers: int = 8,
        augmentations: str = "crop",
        ood_dataset_name: str = None,
        image_size: int = 224,
        val_subset: float = 0.1,
        balance_train: bool = False,
        balance_val: bool = False,
        balance_test: bool = False,
        shuffle_train: bool = True,
        cifar_c_root: Optional[str] = None,
        **kwargs,
    ):
        kwargs.pop("tumor_threshold", None)
        kwargs.pop("split_setup", None)

        self.ood_dataset_name = ood_dataset_name
        self.val_subset = val_subset
        self.path = Path(path)
        self.image_size = image_size
        self.cifar_c_root = cifar_c_root or "/staging/leuven/stg_00155/ood_datasets/CIFAR10_C/"

        if augmentations == "crop":
            train_tf = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        elif augmentations == "flip":
            train_tf = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.RandomHorizontalFlip(),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        elif augmentations == "strong":
            train_tf = T.Compose([
                T.Resize(256),
                T.RandomResizedCrop(image_size),
                T.RandomHorizontalFlip(),
                T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
                T.RandomRotation(15),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        else:
            raise RuntimeError("augmentations must be in [crop, flip, strong]")

        eval_tf = T.Compose([
            T.Resize(int(image_size * 1.14)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        super().__init__(
            path=str(self.path),
            batch_size=batch_size,
            num_workers=num_workers,
            split_setup=(0.8, 0.1, 0.1),
            sampling_factor=None,
            transformlib="torchvision",
            train_transforms=train_tf,
            val_transforms=eval_tf,
            test_transforms=eval_tf,
            shuffle_train=shuffle_train,
            balance_train=balance_train,
            val_subset=val_subset,
            balance_val=balance_val,
            balance_test=balance_test,
        )

    def setup(self, stage: Optional[str] = None):
        # ── Train / Val ───────────────────────────────────────────────────────
        if stage in (None, "fit", "validate", "predict"):
            # SVHN uses split="train"/"test" instead of train=True/False
            full_train = SVHN(
                root=self.path, split="train", download=True,
                transform=self.train_transforms,
            )
            if 0.0 < self.val_subset < 1.0:
                val_len = int(len(full_train) * self.val_subset)
                train_len = len(full_train) - val_len
                self.camelyon_train, self.camelyon_val = random_split(
                    full_train, [train_len, val_len],
                    generator=torch.Generator().manual_seed(42),
                )
            else:
                self.camelyon_train = full_train
                self.camelyon_val = None

        # ── Test & OOD ────────────────────────────────────────────────────────
        if stage in ("test", "predict"):
            # In-distribution test set: SVHN
            self.camelyon_test = SVHN(
                root=self.path, split="test", download=True,
                transform=self.test_transforms,
            )

            if self.ood_dataset_name is not None:
                ood_name = self.ood_dataset_name.lower()

                if ood_name == "cifar":
                    self.camelyon_ood = CIFAR10(
                        root=self.path, train=False, download=True,
                        transform=self.test_transforms,
                    )
                elif ood_name == "svhn":
                    self.camelyon_ood = SVHN(
                root=self.path, split="test", download=True,
                transform=self.test_transforms,
            ) 
                elif ood_name == "fmnist":
                    eval_tf_fmnist = T.Compose([
                        T.Lambda(lambda img: img.convert("RGB")),
                        T.Resize(int(self.image_size * 1.14)),
                        T.CenterCrop(self.image_size),
                        T.ToTensor(),
                        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    ])
                    self.camelyon_ood = FashionMNIST(
                        root=self.path,
                        train=False,
                        download=True,
                        transform=eval_tf_fmnist,
                    )

                elif ood_name.startswith("cifar_c_"):
                    parts = ood_name.split("_")
                    if len(parts) != 4:
                        raise ValueError(
                            f"Expected 'cifar_c_<corrupt_no>_<severity>', got {ood_name}"
                        )
                    corrupt_no = int(parts[2])
                    severity = int(parts[3])

                    x, y = load_cifar_corruption(
                        corrupt_no=corrupt_no,
                        serverity_level=severity,
                        show_corruption=False,
                    )

                    from src.datamodules.cifar10_datamodule import CIFAR10DataModule
                    self.camelyon_ood = CIFAR10DataModule.CIFAR10CDataset(
                        images=x,
                        labels=y,
                        transform=self.test_transforms,
                    )

                else:
                    raise ValueError(
                        f"Unsupported ood_dataset_name for SVHNDataModule: {self.ood_dataset_name}"
                    )
