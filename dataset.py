import os
import glob

import cv2
import torch
import numpy as np

from torch.utils.data import Dataset, DataLoader

import albumentations as A
from albumentations.pytorch import ToTensorV2


from config import (
    ROOT_DIR,
    DATASET_CONFIG,
    AUG_CONFIG,
    DEVICE_CONFIG
)

from utils.curve_utils import read_curve_csv


class CompositeDataset(Dataset):

    def __init__(
            self,
            file_ids,
            root_dir,
            normalizer,
            transform=None,
            held_out_shape=None
    ):

        self.file_ids = file_ids
        self.root_dir = root_dir
        self.normalizer = normalizer
        self.transform = transform

        self.held_out_shape = held_out_shape


        self.shape_to_idx = {
            s: i
            for i, s in enumerate(
                DATASET_CONFIG["SHAPES"]
            )
        }


        self.unknown_idx = len(
            DATASET_CONFIG["SHAPES"]
        )



    def __len__(self):

        return len(self.file_ids)



    def __getitem__(self, idx):

        shape, fid = self.file_ids[idx]


        img_path = os.path.join(
            self.root_dir,
            "O-C-out",
            shape,
            f"{shape}-O",
            f"{fid}.png"
        )


        mask_path = os.path.join(
            self.root_dir,
            "mask",
            shape,
            f"{fid}.png"
        )


        curve_path = os.path.join(
            self.root_dir,
            "O-C-out",
            shape,
            f"{shape}-SS",
            f"{fid}.csv"
        )



        image = cv2.imread(
            img_path,
            cv2.IMREAD_GRAYSCALE
        )


        if image is None:
            raise FileNotFoundError(img_path)



        mask_src = cv2.imread(
            mask_path,
            cv2.IMREAD_COLOR
        )


        if mask_src is None:
            raise FileNotFoundError(mask_path)



        image = cv2.resize(
            image,
            (
                DATASET_CONFIG["IMG_SIZE"],
                DATASET_CONFIG["IMG_SIZE"]
            )
        )


        image = (
            image.astype(np.float32)
            /
            255.0
        )


        image = image[..., None]



        mask = np.zeros(
            mask_src.shape[:2],
            dtype=np.float32
        )


        crack_region = (
            (mask_src[:, :, 2] > 150)
            &
            (mask_src[:, :, 0] < 100)
            &
            (mask_src[:, :, 1] < 100)
        )


        mask[crack_region] = 1.0


        mask = cv2.resize(
            mask,
            (
                DATASET_CONFIG["IMG_SIZE"],
                DATASET_CONFIG["IMG_SIZE"]
            ),
            interpolation=cv2.INTER_NEAREST
        )


        mask = mask[..., None]



        strain, stress = read_curve_csv(
            curve_path
        )


        curve_raw = np.concatenate(
            [
                strain,
                stress
            ]
        ).astype(np.float32)



        curve_norm = self.normalizer.normalize(
            curve_raw
        )



        if self.transform:

            augmented = self.transform(
                image=image,
                mask=mask
            )

            image = augmented["image"]
            mask = augmented["mask"]


        else:

            image = torch.from_numpy(
                image
            ).float()

            mask = torch.from_numpy(
                mask
            ).float()



        if image.ndim == 2:

            image = image.unsqueeze(0)


        elif image.ndim == 3:

            image = image.permute(
                2,
                0,
                1
            )



        if mask.ndim == 2:

            mask = mask.unsqueeze(0)


        elif mask.ndim == 3:

            mask = mask.permute(
                2,
                0,
                1
            )



        shape_id = (
            self.unknown_idx
            if shape == self.held_out_shape
            else self.shape_to_idx[shape]
        )


        return (

            image,

            mask,

            torch.from_numpy(
                curve_norm
            ).float(),

            torch.tensor(
                shape_id,
                dtype=torch.long
            ),

            torch.from_numpy(
                curve_raw
            ).float(),

            fid,

            shape

        )



def get_all_file_ids(root_dir):

    files = []


    for shape in DATASET_CONFIG["SHAPES"]:

        img_dir = os.path.join(
            root_dir,
            "O-C-out",
            shape,
            f"{shape}-O"
        )


        for img in glob.glob(
            os.path.join(
                img_dir,
                "*.png"
            )
        ):

            fid = os.path.splitext(
                os.path.basename(img)
            )[0]


            mask = os.path.join(
                root_dir,
                "mask",
                shape,
                f"{fid}.png"
            )


            curve = os.path.join(
                root_dir,
                "O-C-out",
                shape,
                f"{shape}-SS",
                f"{fid}.csv"
            )


            if (
                os.path.exists(mask)
                and
                os.path.exists(curve)
            ):

                files.append(
                    (
                        shape,
                        fid
                    )
                )


    return sorted(files)



def split_loso(
        all_files,
        held_out_shape,
        val_ratio,
        seed
):

    test_files = [
        x
        for x in all_files
        if x[0] == held_out_shape
    ]


    train_val = [
        x
        for x in all_files
        if x[0] != held_out_shape
    ]


    from sklearn.model_selection import train_test_split


    labels = [
        x[0]
        for x in train_val
    ]


    train_files, val_files = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state=seed,
        stratify=labels
    )


    return (
        train_files,
        val_files,
        test_files
    )



def build_transforms():


    if AUG_CONFIG["ENABLE"]:

        train_transform = A.Compose(
            [
                A.HorizontalFlip(
                    p=AUG_CONFIG["H_FLIP"]
                ),

                A.VerticalFlip(
                    p=AUG_CONFIG["V_FLIP"]
                ),

                A.RandomRotate90(
                    p=AUG_CONFIG["ROTATE"]
                ),

                ToTensorV2()
            ]
        )


    else:

        train_transform = A.Compose(
            [
                ToTensorV2()
            ]
        )


    eval_transform = A.Compose(
        [
            ToTensorV2()
        ]
    )


    return (
        train_transform,
        eval_transform
    )



def create_dataloaders(
        train_files,
        val_files,
        test_files,
        normalizer,
        held_out_shape
):

    train_transform, eval_transform = build_transforms()



    train_dataset = CompositeDataset(
        train_files,
        ROOT_DIR,
        normalizer,
        train_transform,
        held_out_shape
    )


    val_dataset = CompositeDataset(
        val_files,
        ROOT_DIR,
        normalizer,
        eval_transform,
        held_out_shape
    )


    test_dataset = CompositeDataset(
        test_files,
        ROOT_DIR,
        normalizer,
        eval_transform,
        held_out_shape
    )



    pin_memory = (
        DEVICE_CONFIG["DEVICE"]
        ==
        "cuda"
    )



    train_loader = DataLoader(
        train_dataset,
        batch_size=DATASET_CONFIG["BATCH_SIZE"],
        shuffle=True,
        num_workers=DATASET_CONFIG["NUM_WORKERS"],
        pin_memory=pin_memory,
        drop_last=True
    )


    val_loader = DataLoader(
        val_dataset,
        batch_size=DATASET_CONFIG["BATCH_SIZE"],
        shuffle=False,
        num_workers=DATASET_CONFIG["NUM_WORKERS"],
        pin_memory=pin_memory
    )


    test_loader = DataLoader(
        test_dataset,
        batch_size=DATASET_CONFIG["BATCH_SIZE"],
        shuffle=False,
        num_workers=DATASET_CONFIG["NUM_WORKERS"],
        pin_memory=pin_memory
    )


    return (
        train_loader,
        val_loader,
        test_loader
    )