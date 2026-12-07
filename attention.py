import torch
from typing import override

# defines the spectral attention block in the DBDA network
# follows exactly from the math specified in the week 11
# attached reading
class SpectralAttentionBlock(torch.nn.Module):
    def __init__(
        self,
        square_shape: int,
        in_channels : int
    ):
        super(SpectralAttentionBlock, self).__init__()
        self.in_channels : int = in_channels
        self.square_shape: int = square_shape

        self.softmax: torch.nn.Softmax   = torch.nn.Softmax(dim = -1)
        self.alpha  : torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1))

    @override
    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]

        x_flat           = x.view(batch_size, self.in_channels, -1)
        x_flat_transpose = x_flat.transpose(1, 2)

        attention           = torch.bmm(x_flat, x_flat_transpose)
        attention           = self.softmax(attention)
        attention_transpose = attention.transpose(1, 2)

        spectral_attention = torch.bmm(attention_transpose, x_flat)
        spectral_attention = spectral_attention.reshape(
            batch_size,
            self.in_channels,
            1,
            self.square_shape,
            self.square_shape
        )

        spectral_attention_final = self.alpha * spectral_attention + x

        return spectral_attention_final

# defines the spatial attention block in the DBDA network
# follows exactly from the math specified in the week 11
# attached reading
class SpatialAttentionBlock(torch.nn.Module):
    def __init__(
        self,
        square_shape: int,
        in_channels : int
    ):
        super(SpatialAttentionBlock, self).__init__()
        self.square_shape: int = square_shape
        self.in_channels : int = in_channels

        out_channels = in_channels

        self.convB: torch.nn.Conv2d = torch.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size = 3,
            stride      = 1,
            padding     = 1,
            bias        = True
        )
        self.convC: torch.nn.Conv2d = torch.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size = 3,
            stride      = 1,
            padding     = 1,
            bias        = True
        )
        self.convD: torch.nn.Conv2d = torch.nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size = 3,
            stride      = 1,
            padding     = 1,
            bias        = True
        )

        self.softmax: torch.nn.Softmax   = torch.nn.Softmax(dim = -1)
        self.beta   : torch.nn.Parameter = torch.nn.Parameter(torch.zeros(1))

    @override
    def forward(self, x: torch.Tensor):
        batch_size = x.shape[0]
        square_size = self.square_shape * self.square_shape

        x_b = self.convB(x)
        x_c = self.convC(x)
        x_d = self.convD(x)
        
        x_b = x_b.reshape(batch_size, self.in_channels, square_size)
        x_c = x_c.reshape(batch_size, self.in_channels, square_size)
        x_d = x_d.reshape(batch_size, self.in_channels, square_size)

        x_b_transpose = x_b.transpose(1,2)

        attention           = torch.bmm(x_b_transpose, x_c)
        attention           = self.softmax(attention)
        attention_transpose = attention.transpose(1,2)

        spatial_attention = torch.bmm(x_d, attention_transpose)
        spatial_attention = spatial_attention.reshape(
            batch_size,
            self.in_channels,
            self.square_shape,
            self.square_shape
        )

        final_spatial_attention = self.beta * spatial_attention + x

        return final_spatial_attention
