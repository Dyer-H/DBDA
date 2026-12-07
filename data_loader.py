import torch
import random
from typing import override

# same class type as last homework
# read explanation there
class HyperspectralDataSet(torch.utils.data.Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    def __init__(
        self,
        hyperspectral_tensor: torch.Tensor,
        meta_data_tensor    : torch.Tensor,
        labels_tensor       : torch.Tensor
    ):
        self.ht : torch.Tensor = hyperspectral_tensor
        self.mdt: torch.Tensor = meta_data_tensor
        self.lt : torch.Tensor = labels_tensor

    def __len__(self):
        return len(self.lt)

    @override
    def __getitem__(self, index: int):
            hyperspectral_tensor = self.ht[index]
            metadata_tensor      = self.mdt[index]
            label_tensor         = self.lt[index]

            # randomly rotate spatial dimensions
            k = random.randint(0, 3)
            hyperspectral_tensor_random_rotate = torch.rot90(hyperspectral_tensor, k=k, dims=(-2, -1))

            return hyperspectral_tensor_random_rotate, metadata_tensor, label_tensor
