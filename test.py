import os

import torch
import pandas as pd
import numpy as np

from tqdm import tqdm


from metrics import (
    calc_seg_metrics,
    mechanical_metrics
)


from config import (
    DEVICE_CONFIG,
    DATASET_CONFIG
)



@torch.no_grad()
def test_model(
        model,
        loader,
        normalizer,
        save_dir,
        held_out_shape
):

    model.eval()


    os.makedirs(
        save_dir,
        exist_ok=True
    )


    results = []



    for (
        images,
        masks,
        _,
        _,
        curves_raw,
        ids,
        shapes

    ) in tqdm(
        loader,
        desc="Testing"
    ):


        images = images.to(
            DEVICE_CONFIG["DEVICE"]
        )


        pred_masks, pred_curves = model(
            images
        )


        pred_masks = (
            torch.sigmoid(
                pred_masks
            )
            .cpu()
            .numpy()
        )


        pred_curves = (
            pred_curves
            .cpu()
            .numpy()
        )



        curves_raw = (
            curves_raw
            .numpy()
        )



        for i in range(
            len(images)
        ):


            fid = str(
                ids[i]
            )


            shape = str(
                shapes[i]
            )



            gt_curve = curves_raw[i]


            pred_curve = (
                normalizer
                .denormalize(
                    pred_curves[i]
                )
            )



            n = DATASET_CONFIG["NUM_POINTS"]


            gt_strain = gt_curve[:n]

            gt_stress = gt_curve[n:]



            pred_strain = pred_curve[:n]

            pred_stress = pred_curve[n:]



            pred_mask = (
                pred_masks[i]
                .squeeze()
                >
                0.5
            ).astype(
                np.float32
            )


            gt_mask = (
                masks[i]
                .numpy()
                .squeeze()
            )



            seg_metrics = calc_seg_metrics(
                pred_mask,
                gt_mask
            )



            mech_metrics = mechanical_metrics(
                gt_strain,
                gt_stress,
                pred_strain,
                pred_stress
            )



            row = {


                "HeldOutShape":

                    held_out_shape,


                "Shape":

                    shape,


                "ID":

                    fid,


                **{
                    f"Seg_{k}": v

                    for k, v in seg_metrics.items()

                },


                **mech_metrics

            }


            results.append(
                row
            )



    df = pd.DataFrame(
        results
    )


    df.to_csv(
        os.path.join(
            save_dir,
            "test_results.csv"
        ),
        index=False
    )


    summary = (
        df
        .select_dtypes(
            include=[np.number]
        )
        .mean()
        .to_dict()
    )


    summary["HeldOutShape"] = held_out_shape

    summary["Samples"] = len(df)



    pd.DataFrame(
        [summary]
    ).to_csv(
        os.path.join(
            save_dir,
            "test_summary.csv"
        ),
        index=False
    )


    return summary