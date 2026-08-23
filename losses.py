import torch
import torch.nn as nn


class DiceLoss(nn.Module):

    def __init__(
            self,
            smooth=1.0
    ):

        super().__init__()

        self.smooth = smooth


    def forward(
            self,
            pred_logits,
            target
    ):

        pred = torch.sigmoid(
            pred_logits
        )


        intersection = (
            pred * target
        ).sum(
            dim=(2, 3)
        )


        union = (
            pred.sum(dim=(2, 3))
            +
            target.sum(dim=(2, 3))
        )


        dice = (
            2.0 * intersection
            +
            self.smooth
        ) / (
            union
            +
            self.smooth
        )


        return 1.0 - dice.mean()



def segmentation_loss(
        pred_mask,
        target_mask
):

    bce = nn.BCEWithLogitsLoss()

    dice = DiceLoss()


    loss_bce = bce(
        pred_mask,
        target_mask
    )


    loss_dice = dice(
        pred_mask,
        target_mask
    )


    return (
        0.5 * loss_bce
        +
        0.5 * loss_dice
    )



def regression_loss(
        pred_curve,
        target_curve
):

    mse = nn.MSELoss()

    return mse(
        pred_curve,
        target_curve
    )



def multitask_loss(
        pred_mask,
        gt_mask,
        pred_curve,
        gt_curve,
        lambda_seg,
        lambda_reg
):

    loss_seg = segmentation_loss(
        pred_mask,
        gt_mask
    )


    loss_reg = regression_loss(
        pred_curve,
        gt_curve
    )


    total = (
        lambda_seg * loss_seg
        +
        lambda_reg * loss_reg
    )


    return {
        "loss": total,
        "seg": loss_seg,
        "reg": loss_reg
    }