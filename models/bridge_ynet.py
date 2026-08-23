import torch
import torch.nn as nn


from models.encoder import build_resnet34_encoder
from models.attention import AttentionBlock
from models.bridge import (
    SpatialAttentionPooling,
    GlobalAverageBridge,
    GlobalMaxBridge
)


from config import MODEL_CONFIG


class DoubleConv(nn.Module):

    def __init__(
            self,
            in_ch,
            out_ch
    ):

        super().__init__()


        self.block = nn.Sequential(

            nn.Conv2d(
                in_ch,
                out_ch,
                3,
                padding=1
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.Conv2d(
                out_ch,
                out_ch,
                3,
                padding=1
            ),

            nn.BatchNorm2d(
                out_ch
            ),

            nn.ReLU(
                inplace=True
            )
        )


    def forward(self,x):

        return self.block(x)



class BridgeYNet(nn.Module):

    def __init__(self):

        super().__init__()


        self.encoder = build_resnet34_encoder()



        self.up1 = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        self.att1 = AttentionBlock(
            512,
            256,
            128
        )

        self.conv1 = DoubleConv(
            512 + 256,
            256
        )



        self.up2 = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        self.att2 = AttentionBlock(
            256,
            128,
            64
        )

        self.conv2 = DoubleConv(
            256 + 128,
            128
        )



        self.up3 = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        self.att3 = AttentionBlock(
            128,
            64,
            32
        )

        self.conv3 = DoubleConv(
            128 + 64,
            64
        )



        self.up4 = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )

        self.att4 = AttentionBlock(
            64,
            64,
            32
        )

        self.conv4 = DoubleConv(
            64 + 64,
            32
        )



        self.up5 = nn.Upsample(
            scale_factor=2,
            mode="bilinear",
            align_corners=False
        )


        self.mask_head = nn.Conv2d(
            32,
            1,
            kernel_size=1
        )



        self.encoder_pool = SpatialAttentionPooling(
            512
        )



        bridge_type = MODEL_CONFIG["BRIDGE_TYPE"]


        if bridge_type == "SAP":

            self.bridge = SpatialAttentionPooling(
                32
            )


        elif bridge_type == "GAP":

            self.bridge = GlobalAverageBridge()


        elif bridge_type == "GMP":

            self.bridge = GlobalMaxBridge()


        elif bridge_type == "NONE":

            self.bridge = None


        else:

            raise ValueError(
                f"Unknown bridge type: {bridge_type}"
            )



        bridge_dim = (
            MODEL_CONFIG["BRIDGE_DIM"]
            if self.bridge is not None
            else 0
        )


        input_dim = 512 + bridge_dim



        self.reg_head = nn.Sequential(

            nn.Flatten(),

            nn.Linear(
                input_dim,
                256
            ),

            nn.BatchNorm1d(
                256
            ),

            nn.ReLU(
                inplace=True
            ),

            nn.Dropout(
                0.3
            ),


            nn.Linear(
                256,
                128
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.Linear(
                128,
                MODEL_CONFIG["CURVE_OUTPUT_DIM"]
            ),

            nn.Sigmoid()

        )



    def forward(self,x):


        x0 = self.encoder["enc0"](x)


        x1 = self.encoder["enc1"](
            self.encoder["pool"](x0)
        )


        x2 = self.encoder["enc2"](x1)

        x3 = self.encoder["enc3"](x2)

        x4 = self.encoder["enc4"](x3)



        u1 = self.up1(x4)

        d1 = self.conv1(
            torch.cat(
                [
                    u1,
                    self.att1(
                        u1,
                        x3
                    )
                ],
                dim=1
            )
        )



        u2 = self.up2(d1)

        d2 = self.conv2(
            torch.cat(
                [
                    u2,
                    self.att2(
                        u2,
                        x2
                    )
                ],
                dim=1
            )
        )



        u3 = self.up3(d2)

        d3 = self.conv3(
            torch.cat(
                [
                    u3,
                    self.att3(
                        u3,
                        x1
                    )
                ],
                dim=1
            )
        )



        u4 = self.up4(d3)

        d4 = self.conv4(
            torch.cat(
                [
                    u4,
                    self.att4(
                        u4,
                        x0
                    )
                ],
                dim=1
            )
        )



        mask_logits = self.mask_head(
            self.up5(d4)
        )



        features = [
            self.encoder_pool(x4)
        ]



        if self.bridge is not None:

            features.append(
                self.bridge(d4)
            )



        curve = self.reg_head(
            torch.cat(
                features,
                dim=1
            )
        )


        return (
            mask_logits,
            curve
        )