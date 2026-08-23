import torch
import numpy as np

from tqdm import tqdm

from losses import multitask_loss
from metrics import calc_seg_metrics

from config import LOSS_CONFIG



@torch.no_grad()
def validate(
        model,
        loader,
        device
):

    model.eval()


    total_loss = 0.0

    dice_scores = []

    iou_scores = []

    f1_scores = []


    steps = 0



    for (
        images,
        masks,
        curves,
        _,
        *_

    ) in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):


        images = images.to(device)

        masks = masks.to(device)

        curves = curves.to(device)



        pred_masks, pred_curves = model(
            images
        )


        losses = multitask_loss(
            pred_masks,
            masks,
            pred_curves,
            curves,
            LOSS_CONFIG["LAMBDA_SEG"],
            LOSS_CONFIG["LAMBDA_REG"]
        )


        total_loss += losses["loss"].item()



        pred_binary = (
            torch.sigmoid(pred_masks)
            .cpu()
            .numpy()
            > 0.5
        ).astype(
            np.float32
        )


        gt_binary = (
            masks
            .cpu()
            .numpy()
        )


        for i in range(
            len(pred_binary)
        ):

            metric = calc_seg_metrics(
                pred_binary[i],
                gt_binary[i]
            )


            dice_scores.append(
                metric["Dice"]
            )

            iou_scores.append(
                metric["IoU"]
            )

            f1_scores.append(
                metric["F1"]
            )



        steps += 1



    return {

        "Loss":
            total_loss / max(steps, 1),

        "Dice":
            float(
                np.mean(dice_scores)
            ),

        "IoU":
            float(
                np.mean(iou_scores)
            ),

        "F1":
            float(
                np.mean(f1_scores)
            )

    }