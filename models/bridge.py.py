import torch
import torch.nn as nn



class SpatialAttentionPooling(nn.Module):

    def __init__(
            self,
            in_channels
    ):

        super().__init__()


        self.att_conv = nn.Conv2d(
            in_channels,
            1,
            kernel_size=1
        )


    def forward(
            self,
            x
    ):

        b, c, h, w = x.shape


        attention = self.att_conv(
            x
        )


        attention = torch.softmax(
            attention.reshape(
                b,
                1,
                -1
            ),
            dim=-1
        )


        attention = attention.reshape(
            b,
            1,
            h,
            w
        )


        out = torch.sum(
            x * attention,
            dim=(2, 3),
            keepdim=True
        )


        return out



class GlobalAverageBridge(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.AdaptiveAvgPool2d(
            1
        )


    def forward(
            self,
            x
    ):

        return self.pool(x)



class GlobalMaxBridge(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.AdaptiveMaxPool2d(
            1
        )


    def forward(
            self,
            x
    ):

        return self.pool(x)



class AvgMaxBridge(nn.Module):

    def __init__(
            self,
            channels,
            out_dim
    ):

        super().__init__()


        self.avg = nn.AdaptiveAvgPool2d(
            1
        )

        self.max = nn.AdaptiveMaxPool2d(
            1
        )


        self.reduce = nn.Sequential(

            nn.Conv2d(
                channels * 2,
                out_dim,
                kernel_size=1,
                bias=False
            ),

            nn.BatchNorm2d(
                out_dim
            ),

            nn.ReLU(
                inplace=True
            )
        )


    def forward(
            self,
            x
    ):

        feat = torch.cat(
            [
                self.avg(x),
                self.max(x)
            ],
            dim=1
        )


        return self.reduce(
            feat
        )



class DirectMaskEncoder(nn.Module):

    def __init__(
            self,
            out_dim=32
    ):

        super().__init__()


        self.encoder = nn.Sequential(

            nn.Conv2d(
                1,
                8,
                kernel_size=5,
                stride=2,
                padding=2
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.Conv2d(
                8,
                16,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.Conv2d(
                16,
                out_dim,
                kernel_size=3,
                stride=2,
                padding=1
            ),

            nn.ReLU(
                inplace=True
            ),


            nn.AdaptiveAvgPool2d(
                1
            )

        )


    def forward(
            self,
            mask_prob
    ):

        return self.encoder(
            mask_prob
        )