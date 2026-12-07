import torch
from typing import override

# NOTE: (BN, C, D, H, W)
# NOTE: padding should be (3, 0, 0) for Spectral Block
# NOTE: padding should be (0, 1, 1) for Spatial Block

# Defines the dense blocks in the DBDA network that come before 
# both attention blocks. Block will always be 3 3D convolutions 
# because there is no deviation in the dense blocks in both 
# branches aside from the parameters specified below
class DenseBlock(torch.nn.Module):
    def __init__(
        self,
        in_channels  : int,
        kernel_size  : tuple[int, int, int],
        kernel_number: int,
        padding      : tuple[int, int, int]
    ):
        super(DenseBlock, self).__init__()
        self.bn1: torch.nn.BatchNorm3d = torch.nn.BatchNorm3d(in_channels)
        self.bn2: torch.nn.BatchNorm3d = torch.nn.BatchNorm3d(in_channels + kernel_number)
        self.bn3: torch.nn.BatchNorm3d = torch.nn.BatchNorm3d(in_channels + kernel_number * 2)

        self.mish: torch.nn.Mish = torch.nn.Mish()

        self.conv1: torch.nn.Conv3d = torch.nn.Conv3d(
           in_channels  = in_channels, 
           out_channels = kernel_number,
           kernel_size  = kernel_size,
           stride       = 1,
           padding      = padding
        )
        self.conv2: torch.nn.Conv3d = torch.nn.Conv3d(
           in_channels  = in_channels + kernel_number, 
           out_channels = kernel_number,
           kernel_size  = kernel_size,
           stride       = 1,
           padding      = padding
        )
        self.conv3: torch.nn.Conv3d = torch.nn.Conv3d(
           in_channels  = in_channels + kernel_number * 2, 
           out_channels = kernel_number,
           kernel_size  = kernel_size,
           stride       = 1,
           padding      = padding
        )
    
    @override
    def forward(self, x: torch.Tensor):
        out1 = self.bn1(x)
        out1 = self.mish(out1)
        out1 = self.conv1(out1)
        out1 = torch.cat([x, out1], dim = 1)

        out2 = self.bn2(out1)
        out2 = self.mish(out2)
        out2 = self.conv2(out2)
        out2 = torch.cat([out1, out2], dim = 1)

        out3 = self.bn3(out2)
        out3 = self.mish(out3)
        out3 = self.conv3(out3)
        out3 = torch.cat([out2, out3], dim = 1)

        return out3
