import json
import numpy as np
import torch

from tqdm import tqdm

from utils.curve_utils import read_curve_csv
from config import DATASET_CONFIG


class GlobalCurveNormalizer:

    """
    Train-only min-max normalization.

    The statistics must be fitted only on the training split
    to prevent information leakage.
    """

    def __init__(self):

        self.stats = {}

        self.eps = 1e-8


    def fit(
            self,
            file_ids,
            root_dir
    ):

        strains = []
        stresses = []


        for shape, fid in tqdm(
                file_ids,
                desc="Fitting curve normalizer"
        ):

            path = (
                root_dir
                + "/O-C-out/"
                + shape
                + "/"
                + shape
                + "-SS/"
                + fid
                + ".csv"
            )


            strain, stress = read_curve_csv(path)

            strains.append(strain)
            stresses.append(stress)


        strain_all = np.concatenate(strains)
        stress_all = np.concatenate(stresses)


        self.stats = {

            "strain_min":
                float(np.min(strain_all)),

            "strain_max":
                float(np.max(strain_all)),

            "stress_min":
                float(np.min(stress_all)),

            "stress_max":
                float(np.max(stress_all))

        }


        return self



    def normalize(self, curve):

        n = DATASET_CONFIG["NUM_POINTS"]


        strain = curve[:n]
        stress = curve[n:]


        strain_n = (
            strain - self.stats["strain_min"]
        ) / (
            self.stats["strain_max"]
            -
            self.stats["strain_min"]
            +
            self.eps
        )


        stress_n = (
            stress - self.stats["stress_min"]
        ) / (
            self.stats["stress_max"]
            -
            self.stats["stress_min"]
            +
            self.eps
        )


        return np.concatenate(
            [
                strain_n,
                stress_n
            ]
        ).astype(np.float32)



    def denormalize(self, curve):

        tensor_input = torch.is_tensor(curve)


        if tensor_input:

            curve = (
                curve.detach()
                .cpu()
                .numpy()
            )


        n = DATASET_CONFIG["NUM_POINTS"]


        strain_n = curve[..., :n]
        stress_n = curve[..., n:]


        strain = (
            strain_n *
            (
                self.stats["strain_max"]
                -
                self.stats["strain_min"]
            )
            +
            self.stats["strain_min"]
        )


        stress = (
            stress_n *
            (
                self.stats["stress_max"]
                -
                self.stats["stress_min"]
            )
            +
            self.stats["stress_min"]
        )


        output = np.concatenate(
            [
                strain,
                stress
            ],
            axis=-1
        )


        if tensor_input:
            return torch.from_numpy(output)


        return output



    def save(self, path):

        with open(
            path,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                self.stats,
                f,
                indent=4
            )