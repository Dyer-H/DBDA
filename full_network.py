import torch
import branch
from typing import override

class DBDA(torch.nn.Module):
    def __init__(
        self,
        num_classes: int,
        input_size: tuple[int, int, int]
    ):
        super(DBDA, self).__init__()
        self.spectral_branch: torch.nn.Module = branch.SpectralBranch(
            24,
            12,
            input_size,
            (11, 1, 1)
        )
        self.spatial_branch: torch.nn.Module = branch.SpatialBranch(
            24, 
            12,
            input_size,
            (input_size[0], 1, 1)
        )
        self.fc : torch.nn.Linear = torch.nn.LazyLinear(num_classes)
    
    @override
    def forward(self, hp_data: torch.Tensor, metadata: torch.Tensor):
        out_spectral = self.spectral_branch(hp_data)
        out_spatial = self.spatial_branch(hp_data)

        out_spectral = out_spectral.squeeze(dim = 2)
        out_spectral = out_spectral.squeeze(dim = 2)
        out_spectral = out_spectral.squeeze(dim = 2)

        out_spatial = out_spatial.squeeze(dim = 2)
        out_spatial = out_spatial.squeeze(dim = 2)

        out_linear = torch.cat([out_spectral, out_spatial, metadata], dim = 1)

        final_out = self.fc(out_linear)

        return final_out
