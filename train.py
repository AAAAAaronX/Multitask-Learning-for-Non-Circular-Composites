import torch
from tqdm import tqdm

from losses import multitask_loss
from config import LOSS_CONFIG



def train_one_epoch(
        model,
        loader,
        optimizer,
        device
):

    model.train()


    total_loss = 0.0
    total_seg = 0.0
    total_reg = 0.0


    steps = 0


    for (
        images,
        masks,
        curves,
        _,
        *_

    ) in tqdm(
        loader,
        desc="Training",
        leave=False
    ):


        images = images.to(device)

        masks = masks.to(device)

        curves = curves.to(device)



        optimizer.zero_grad(
            set_to_none=True
        )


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


        loss = losses["loss"]


        loss.backward()


        optimizer.step()



        total_loss += loss.item()

        total_seg += losses["seg"].item()

        total_reg += losses["reg"].item()


        steps += 1



    return {

        "loss":
            total_loss / max(steps, 1),

        "seg":
            total_seg / max(steps, 1),

        "reg":
            total_reg / max(steps, 1)

    }