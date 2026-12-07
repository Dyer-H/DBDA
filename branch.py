import torch
import dense
import attention
from typing import override

dropout_value = 0.5

def calculate_depth(
    depth_in: int,
    padding : int,
    kernel  : int,
    stride  : int
):
    depth = depth_in + 2 * padding - kernel
    depth = depth // stride
    return depth + 1

class SpectralBranch(torch.nn.Module):
    def __init__(
        self,
        out_channels : int,
        kernel_number: int,
        input_size   : tuple[int, int, int],
        kernel_size  : tuple[int, int, int],
        stride       : tuple[int, int, int] = (2, 1, 1)
    ):
        super(SpectralBranch, self).__init__()
        resulting_depth = calculate_depth(
            input_size[0],
            0,
            kernel_size[0],
            stride[0]
        )        
        self.conv1: torch.nn.Conv3d = torch.nn.Conv3d(
            in_channels  = 1,
            out_channels = out_channels,
            kernel_size  = kernel_size,
            stride       = stride
        )
        self.conv2: torch.nn.Conv3d = torch.nn.Conv3d(
            in_channels  = out_channels + kernel_number * 3,
            out_channels = out_channels + kernel_number * 3,
            kernel_size  = (resulting_depth, 1, 1),
            stride = 1
        )
        self.dense_block: torch.nn.Module = dense.DenseBlock(
            out_channels,
            (7, 1, 1),
            kernel_number,
            (3, 0, 0)
        ) 
        self.channel_attention: torch.nn.Module = attention.SpectralAttentionBlock(
            input_size[1],
            out_channels + kernel_number * 3
        )
        self.bn1: torch.nn.BatchNorm3d = torch.nn.BatchNorm3d(out_channels + kernel_number * 3)
        self.bn2: torch.nn.BatchNorm3d = torch.nn.BatchNorm3d(out_channels + kernel_number * 3)

        self.mish: torch.nn.Mish = torch.nn.Mish()

        self.dropout: torch.nn.Dropout3d = torch.nn.Dropout3d(dropout_value)

        self.pool: torch.nn.AdaptiveAvgPool3d = torch.nn.AdaptiveAvgPool3d((1, 1, 1))

    @override
    def forward(self, x: torch.Tensor):
        out = self.conv1(x)
        out = self.dense_block(out)
        out = self.bn1(out)
        out = self.mish(out)
        out = self.conv2(out)
        out = self.channel_attention(out)
        out = self.bn2(out)
        out = self.mish(out)
        out = self.dropout(out)
        out = self.pool(out)

        return out

class SpatialBranch(torch.nn.Module):
    def __init__(
        self,
        out_channels : int,
        kernel_number: int,
        input_size   : tuple[int, int, int],
        kernel_size  : tuple[int, int, int],
    ):
        super(SpatialBranch, self).__init__()
        self.conv1: torch.nn.Conv3d = torch.nn.Conv3d(
            in_channels  = 1,
            out_channels = out_channels,
            kernel_size  = kernel_size,
        )
        self.dense_block: torch.nn.Module = dense.DenseBlock(
            out_channels,
            (1, 3, 3),
            kernel_number,
            (0, 1, 1)
        )
        self.spatial_attention: torch.nn.Module = attention.SpatialAttentionBlock(
            input_size[1],
            out_channels + kernel_number * 3 
        )
        self.batch_norm: torch.nn.BatchNorm2d = torch.nn.BatchNorm2d(out_channels + kernel_number * 3)

        self.mish: torch.nn.Mish = torch.nn.Mish()

        self.dropout: torch.nn.Dropout2d = torch.nn.Dropout2d(dropout_value)

        self.pool: torch.nn.AdaptiveAvgPool2d = torch.nn.AdaptiveAvgPool2d((1,1))

    @override
    def forward(self, x: torch.Tensor):
        out = self.conv1(x)
        out = self.dense_block(out)
        out = out.squeeze(dim = 2)
        out = self.spatial_attention(out)
        out = self.batch_norm(out)
        out = self.mish(out)
        out = self.dropout(out)
        out = self.pool(out)

        return out
