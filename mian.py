import os
import torch
import pandas as pd


from config import (
    OUTPUT_ROOT,
    DEVICE_CONFIG,
    LOSO_CONFIG
)


from loso import run_single_loso


from test import test_model



def main():


    os.makedirs(
        OUTPUT_ROOT,
        exist_ok=True
    )


    print(
        f"Device: {DEVICE_CONFIG['DEVICE']}"
    )


    print(
        f"Output: {OUTPUT_ROOT}"
    )



    all_results = []



    for held_out_shape in LOSO_CONFIG["RUN_SHAPES"]:


        print(
            "\n"
            + "=" * 60
        )

        print(
            f"LOSO test shape: {held_out_shape}"
        )

        print(
            "=" * 60
        )



        experiment = run_single_loso(
            held_out_shape
        )



        result_dir = os.path.join(
            OUTPUT_ROOT,
            f"held_out_{held_out_shape}",
            "test_results"
        )



        summary = test_model(
            experiment["model"],
            experiment["test_loader"],
            experiment["normalizer"],
            result_dir,
            held_out_shape
        )



        all_results.append(
            summary
        )



        del experiment["model"]

        torch.cuda.empty_cache()



    final_results = pd.DataFrame(
        all_results
    )



    final_results.to_csv(
        os.path.join(
            OUTPUT_ROOT,
            "LOSO_summary.csv"
        ),
        index=False
    )


    print(
        "\nLOSO evaluation completed."
    )



if __name__ == "__main__":

    main()