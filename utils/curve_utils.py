import os
import json
import numpy as np
import pandas as pd

from tqdm import tqdm

from config import DATASET_CONFIG


def _clean_curve(strain, stress):
    strain = np.asarray(strain, dtype=np.float64)
    stress = np.asarray(stress, dtype=np.float64)

    valid = np.isfinite(strain) & np.isfinite(stress)

    strain = strain[valid]
    stress = stress[valid]

    if len(strain) < 6:
        raise ValueError("Too few valid curve points.")

    keep = np.ones(len(strain), dtype=bool)
    keep[1:] = np.abs(np.diff(strain)) > 1e-12

    strain = strain[keep]
    stress = stress[keep]

    if len(strain) < 6:
        raise ValueError("Too few unique strain points.")

    return strain, stress


def truncate_complete_curve(
        strain,
        stress,
        start_index=30,
        stress_threshold=5.0
):
    """
    Retain the complete loading curve until the first post-peak
    stress drop below the threshold.
    """

    strain, stress = _clean_curve(strain, stress)

    start_index = min(
        start_index,
        len(stress) - 1
    )

    candidates = np.where(
        stress[start_index:] < stress_threshold
    )[0]

    if len(candidates) > 0:
        end = start_index + candidates[0] + 1
        strain = strain[:end]
        stress = stress[:end]

    return strain, stress


def resample_curve(
        strain,
        stress,
        n_points=50
):
    """
    Arc-length based curve resampling.
    """

    strain, stress = truncate_complete_curve(
        strain,
        stress
    )

    strain_scale = max(
        np.ptp(strain),
        1e-12
    )

    stress_scale = max(
        np.ptp(stress),
        1e-12
    )

    ds = np.sqrt(
        (np.diff(strain) / strain_scale) ** 2 +
        (np.diff(stress) / stress_scale) ** 2
    )

    s = np.concatenate(
        [
            [0.0],
            np.cumsum(ds)
        ]
    )

    if s[-1] <= 1e-12:

        strain_rs = np.full(
            n_points,
            strain[0],
            dtype=np.float32
        )

        stress_rs = np.full(
            n_points,
            stress[0],
            dtype=np.float32
        )

    else:

        s /= s[-1]

        target = np.linspace(
            0,
            1,
            n_points
        )

        strain_rs = np.interp(
            target,
            s,
            strain
        )

        stress_rs = np.interp(
            target,
            s,
            stress
        )

    return (
        strain_rs.astype(np.float32),
        stress_rs.astype(np.float32)
    )


def read_curve_csv(csv_path):

    df = pd.read_csv(csv_path)

    if df.shape[1] < 3:
        raise ValueError(
            f"Invalid curve file: {csv_path}"
        )

    strain = pd.to_numeric(
        df.iloc[:, 1],
        errors="coerce"
    ).to_numpy()

    stress = pd.to_numeric(
        df.iloc[:, 2],
        errors="coerce"
    ).to_numpy()

    return resample_curve(
        strain,
        stress,
        DATASET_CONFIG["NUM_POINTS"]
    )


def build_curve_path(
        root_dir,
        shape,
        fid
):

    return os.path.join(
        root_dir,
        "O-C-out",
        shape,
        f"{shape}-SS",
        f"{fid}.csv"
    )