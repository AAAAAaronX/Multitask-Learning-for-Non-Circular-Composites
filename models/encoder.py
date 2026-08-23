import torch
import torch.nn as nn
import torchvision.models as models


from config import MODEL_CONFIG



def build_resnet34_encoder():

    if MODEL_CONFIG["PRETRAINED"]:

        try:

            if hasattr(
                models,
                "ResNet34_Weights"
            ):

                resnet = models.resnet34(
                    weights=models.ResNet34_Weights.DEFAULT
                )

            else:

                resnet = models.resnet34(
                    pretrained=True
                )


        except Exception:

            resnet = models.resnet34(
                weights=None
            )


    else:

        resnet = models.resnet34(
            weights=None
        )



    first_conv = nn.Conv2d(
        1,
        64,
        kernel_size=7,
        stride=2,
        padding=3,
        bias=False
    )


    with torch.no_grad():

        first_conv.weight.copy_(
            resnet.conv1.weight.sum(
                dim=1,
                keepdim=True
            )
        )



    encoder = nn.ModuleDict({

        "enc0": nn.Sequential(
            first_conv,
            resnet.bn1,
            resnet.relu
        ),


        "pool": resnet.maxpool,


        "enc1": resnet.layer1,

        "enc2": resnet.layer2,

        "enc3": resnet.layer3,

        "enc4": resnet.layer4

    })


    return encoder