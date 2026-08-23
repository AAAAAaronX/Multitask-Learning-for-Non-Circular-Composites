import os
import json
import torch
import pandas as pd

from tqdm import tqdm


from config import (
    ROOT_DIR,
    OUTPUT_ROOT,
    LOSO_CONFIG,
    TRAIN_CONFIG,
    DEVICE_CONFIG,
    MODEL_CONFIG
)


from dataset import (
    get_all_file_ids,
    split_loso,
    create_dataloaders
)


from utils.normalizer import GlobalCurveNormalizer
from utils.seed import set_seed


from models.bridge_ynet import BridgeYNet


from train import train_one_epoch
from validate import validate



class EarlyStopping:

    def __init__(
            self,
            patience,
            path
    ):

        self.patience = patience

        self.path = path

        self.best = None

        self.counter = 0

        self.early_stop = False



    def __call__(
            self,
            val_loss,
            model
    ):

        score = -val_loss


        if (
            self.best is None
            or score > self.best
        ):

            self.best = score

            self.counter = 0


            torch.save(
                model.state_dict(),
                self.path
            )


        else:

            self.counter += 1


            if self.counter >= self.patience:

                self.early_stop = True




def run_single_loso(
        held_out_shape
):


    set_seed(
        LOSO_CONFIG["SEED"]
    )


    all_files = get_all_file_ids(
        ROOT_DIR
    )


    train_files, val_files, test_files = split_loso(
        all_files,
        held_out_shape,
        LOSO_CONFIG["VAL_RATIO"],
        LOSO_CONFIG["SEED"]
    )



    split_dir = os.path.join(
        OUTPUT_ROOT,
        f"held_out_{held_out_shape}"
    )


    os.makedirs(
        split_dir,
        exist_ok=True
    )



    pd.DataFrame(
        train_files,
        columns=[
            "Shape",
            "ID"
        ]
    ).to_csv(
        os.path.join(
            split_dir,
            "train_files.csv"
        ),
        index=False
    )


    pd.DataFrame(
        val_files,
        columns=[
            "Shape",
            "ID"
        ]
    ).to_csv(
        os.path.join(
            split_dir,
            "val_files.csv"
        ),
        index=False
    )


    pd.DataFrame(
        test_files,
        columns=[
            "Shape",
            "ID"
        ]
    ).to_csv(
        os.path.join(
            split_dir,
            "test_files.csv"
        ),
        index=False
    )



    normalizer = GlobalCurveNormalizer()

    normalizer.fit(
        train_files,
        ROOT_DIR
    )


    normalizer.save(
        os.path.join(
            split_dir,
            "normalizer.json"
        )
    )



    train_loader, val_loader, test_loader = create_dataloaders(
        train_files,
        val_files,
        test_files,
        normalizer,
        held_out_shape
    )



    model = BridgeYNet().to(
        DEVICE_CONFIG["DEVICE"]
    )



    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=TRAIN_CONFIG["LR"],
        weight_decay=TRAIN_CONFIG["WEIGHT_DECAY"]
    )



    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5
    )



    checkpoint = os.path.join(
        split_dir,
        "best_model.pth"
    )



    early_stop = EarlyStopping(
        TRAIN_CONFIG["PATIENCE"],
        checkpoint
    )



    history = []



    for epoch in range(
        TRAIN_CONFIG["EPOCHS"]
    ):


        train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            DEVICE_CONFIG["DEVICE"]
        )


        val_metrics = validate(
            model,
            val_loader,
            DEVICE_CONFIG["DEVICE"]
        )


        scheduler.step(
            val_metrics["Loss"]
        )


        record = {

            "epoch": epoch + 1,

            **{
                f"train_{k}": v
                for k, v in train_metrics.items()
            },

            **{
                f"val_{k}": v
                for k, v in val_metrics.items()
            }

        }


        history.append(
            record
        )


        print(
            f"[{held_out_shape}] "
            f"Epoch {epoch+1}: "
            f"train={train_metrics['loss']:.5f}, "
            f"val={val_metrics['Loss']:.5f}"
        )


        early_stop(
            val_metrics["Loss"],
            model
        )


        if early_stop.early_stop:

            break



    pd.DataFrame(
        history
    ).to_csv(
        os.path.join(
            split_dir,
            "history.csv"
        ),
        index=False
    )



    return {

        "held_out_shape":
            held_out_shape,

        "checkpoint":
            checkpoint,

        "test_loader":
            test_loader,

        "normalizer":
            normalizer,

        "model":
            model

    }





def run_loso():

    os.makedirs(
        OUTPUT_ROOT,
        exist_ok=True
    )


    results = []


    for shape in LOSO_CONFIG["RUN_SHAPES"]:


        result = run_single_loso(
            shape
        )


        results.append(
            result
        )


        del result["model"]


        torch.cuda.empty_cache()



    return results