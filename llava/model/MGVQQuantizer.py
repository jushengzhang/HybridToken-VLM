import os
import types
import torch
from argparse import Namespace
from torch import nn
from .MGVQ.efficientvit.model_zoo import MGVQ_HF


class MGVQQuantizer(nn.Module):
    def __init__(
        self,
        vq_model: str = "mgvq-f16c32",
        vq_ckpt: str = "./llava/model/MGVQ/checkpoints/mgvq_f16c32_g8.pt",
        codebook_size: int = 16384,
        codebook_dim:  int = 32,
        codebook_groups: int = 8,
        groups_to_use: int = 8,
        ds_rate: int = 16,            # down-sample ratio in MGVQ
    ):
        super().__init__()
        self.groups_to_use = groups_to_use
        self.ds_rate       = ds_rate

        hv_args = Namespace(
            vq_model=vq_model,
            vq_ckpt=vq_ckpt,
            codebook_size=codebook_size,
            codebook_dim=codebook_dim,
            codebook_groups=codebook_groups,
            groups_to_use=groups_to_use,
            ds_rate=ds_rate,
        )

        self.model: MGVQ_HF = MGVQ_HF(hv_args)
        ckpt = torch.load(vq_ckpt, map_location="cpu")
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.eval().requires_grad_(False)

        self.register_buffer(
            "codes_seen", torch.empty(0, codebook_groups, dtype=torch.long),
            persistent=False
        )

    @staticmethod
    def _assert_valid_range(x: torch.Tensor) -> bool:
        minv = float(x.min())
        maxv = float(x.max())
        in_neg1_pos1 = (minv >= -1.0001) and (maxv <= 1.0001)
        in_0_1       = (minv >= -0.0001) and (maxv <= 1.0001)
        if not (in_neg1_pos1 or in_0_1):
            raise ValueError(
                f"[MGVQQuantizer] Input tensor value range "
                f"must be within [-1,1] or [0,1], but got [{minv:.3f}, {maxv:.3f}]"
            )
        print(f"[MGVQQuantizer] Input tensor value range [{minv:.3f}, {maxv:.3f}]")
        return True


    def imagenet_denorm(self, x):
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=x.device, dtype=x.dtype)
        std  = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=x.device, dtype=x.dtype)
        mean = mean.view(1, 3, 1, 1)
        std  = std.view(1, 3, 1, 1)
        return x * std + mean            # [0,1]
    

    def forward(self, x: torch.Tensor):
        x = self.imagenet_denorm(x)      
        x = x * 2.0 - 1.0       
        
        B, C, H, W = x.shape
        dev, dtype = x.device, x.dtype

        quant, codebook_usage, _ = self.model.encode(x)
        quant = quant.permute(0, 2, 3, 1).view(B, 1, -1)
        codebook_usage = codebook_usage[3]                            

        return quant.contiguous().to(device=dev, dtype=dtype)