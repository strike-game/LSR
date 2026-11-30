import torch
import torch.nn as nn

from .layers import RMSNorm, MLP


class SelectiveLRU(nn.Module):
    """Data-dependent LRU/SSM substitute: h_t = alpha_t*h_{t-1} + (1-alpha_t)*(B_t*x_t)."""

    def __init__(self, d_model: int):
        super().__init__()
        self.in_proj = nn.Linear(d_model, d_model)
        self.alpha_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_proj = self.in_proj(x)
        alpha = torch.sigmoid(self.alpha_proj(x))
        b, length, d = x_proj.shape
        h = x.new_zeros((b, d))
        outputs = []
        for t in range(length):
            h = alpha[:, t] * h + (1.0 - alpha[:, t]) * x_proj[:, t]
            outputs.append(h)
        y = torch.stack(outputs, dim=1)
        return self.out_proj(y)


class MambaBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.ssm = SelectiveLRU(d_model)
        self.norm2 = RMSNorm(d_model)
        self.mlp = MLP(d_model, d_ff, dropout)

    def forward(self, x: torch.Tensor):
        x = x + self.ssm(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x
