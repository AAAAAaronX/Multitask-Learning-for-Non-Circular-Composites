import os

import matplotlib.pyplot as plt



def plot_training_history(
        history,
        save_path
):

    os.makedirs(
        os.path.dirname(save_path),
        exist_ok=True
    )


    fig, axes = plt.subplots(
        1,
        3,
        figsize=(15, 4)
    )


    axes[0].plot(
        history["train_loss"],
        label="Train"
    )

    axes[0].plot(
        history["val_loss"],
        label="Validation"
    )

    axes[0].set_title(
        "Loss"
    )

    axes[0].legend()



    if "val_dice" in history:

        axes[1].plot(
            history["val_dice"]
        )

        axes[1].set_title(
            "Validation Dice"
        )



    if "val_iou" in history:

        axes[2].plot(
            history["val_iou"]
        )

        axes[2].set_title(
            "Validation IoU"
        )



    for ax in axes:

        ax.grid(
            alpha=0.3
        )


    plt.tight_layout()


    plt.savefig(
        save_path,
        dpi=300
    )


    plt.close()