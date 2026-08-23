import torch
import time


ROOT_DIR = "/openbayes/home"

OUTPUT_ROOT = f"./experiments/{time.strftime('%Y%m%d_%H%M%S')}"


DATASET_CONFIG = {
    "IMG_SIZE": 256,
    "NUM_POINTS": 50,
    "BATCH_SIZE": 16,
    "NUM_WORKERS": 4,
    "SHAPES": [
        "circle",
        "ellipse",
        "kidney",
        "square",
        "triangle"
    ]
}


LOSO_CONFIG = {
    "RUN_SHAPES": [
        "circle",
        "ellipse",
        "kidney",
        "square",
        "triangle"
    ],
    "VAL_RATIO": 0.10,
    "SEED": 42
}


MODEL_CONFIG = {
    "BACKBONE": "resnet34",
    "PRETRAINED": True,
    "BRIDGE_TYPE": "SAP",
    "BRIDGE_DIM": 32,
    "CURVE_OUTPUT_DIM": 100
}


TRAIN_CONFIG = {
    "EPOCHS": 100,
    "LR": 1e-4,
    "WEIGHT_DECAY": 1e-4,
    "PATIENCE": 10,
    "OPTIMIZER": "AdamW",
    "SCHEDULER": "ReduceLROnPlateau"
}


LOSS_CONFIG = {
    "LAMBDA_SEG": 1.0,
    "LAMBDA_REG": 10.0
}



DEVICE_CONFIG = {
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu"
}


SEED_CONFIG = {
    "SEED": 42
}


OUTPUT_CONFIG = {
    "SAVE_MODEL": True,
    "SAVE_FIGURE": True,
    "SAVE_PREDICTION": True
}