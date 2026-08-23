import numpy as np

from sklearn.metrics import (
    r2_score,
    mean_absolute_error
)


def safe_r2(
        y_true,
        y_pred
):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)


    if (
        len(y_true) < 2
        or np.var(y_true) < 1e-12
    ):

        return np.nan


    return float(
        r2_score(
            y_true,
            y_pred
        )
    )



def calc_seg_metrics(
        pred_binary,
        target_binary,
        eps=1e-6
):

    pred = pred_binary.reshape(-1)
    target = target_binary.reshape(-1)


    intersection = np.sum(
        pred * target
    )


    union = (
        np.sum(pred)
        +
        np.sum(target)
        -
        intersection
    )


    dice = (
        2.0 * intersection + eps
    ) / (
        np.sum(pred)
        +
        np.sum(target)
        +
        eps
    )


    iou = (
        intersection + eps
    ) / (
        union + eps
    )


    tp = intersection

    fp = (
        np.sum(pred)
        -
        tp
    )

    fn = (
        np.sum(target)
        -
        tp
    )


    precision = (
        tp + eps
    ) / (
        tp + fp + eps
    )


    recall = (
        tp + eps
    ) / (
        tp + fn + eps
    )


    f1 = (
        2 *
        precision *
        recall
    ) / (
        precision
        +
        recall
        +
        eps
    )


    return {

        "Dice": float(dice),

        "IoU": float(iou),

        "Precision": float(precision),

        "Recall": float(recall),

        "F1": float(f1)

    }



def initial_stiffness(
        strain,
        stress,
        points=5
):

    x = np.asarray(
        strain[:points]
    )

    y = np.asarray(
        stress[:points]
    )


    if (
        len(x) < 2
        or np.ptp(x) < 1e-12
    ):

        return np.nan


    return float(
        np.polyfit(
            x,
            y,
            1
        )[0]
    )



def toughness(
        strain,
        stress
):

    order = np.argsort(
        strain
    )


    x = np.asarray(
        strain
    )[order]


    y = np.asarray(
        stress
    )[order]


    x_unique, idx = np.unique(
        x,
        return_index=True
    )


    y_unique = y[idx]


    if len(x_unique) < 2:

        return np.nan


    return float(
        np.trapz(
            y_unique,
            x_unique
        )
    )



def mechanical_metrics(
        gt_strain,
        gt_stress,
        pred_strain,
        pred_stress
):

    return {

        "R2_Stress":

            safe_r2(
                gt_stress,
                pred_stress
            ),


        "MAE_Stress":

            float(
                mean_absolute_error(
                    gt_stress,
                    pred_stress
                )
            ),


        "MAE_Strain":

            float(
                mean_absolute_error(
                    gt_strain,
                    pred_strain
                )
            ),


        "GT_Stiffness":

            initial_stiffness(
                gt_strain,
                gt_stress
            ),


        "Pred_Stiffness":

            initial_stiffness(
                pred_strain,
                pred_stress
            ),


        "GT_Toughness":

            toughness(
                gt_strain,
                gt_stress
            ),


        "Pred_Toughness":

            toughness(
                pred_strain,
                pred_stress
            )

    }