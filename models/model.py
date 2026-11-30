import torch
import torch.nn as nn

from .layers import RMSNorm
from .transformer import TransformerBlock
from .mamba import MambaBlock
from .lsr import LSRBlock


class DecoderModel(nn.Module):
    def __init__(self, vocab_size: int, d_model: int = 128, n_layers: int = 4,
                 n_heads: int = 4, d_ff: int = 256, dropout: float = 0.1,
                 block_type: str = "transformer", memory_slots: int = 256,
                 k_read: int = 8, k_write: int = 2, init_gate_bias: float = -4.0):
        super().__init__()
        self.block_type = block_type
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(16384, d_model)
        self.drop = nn.Dropout(dropout)

        blocks = []
        for _ in range(n_layers):
            if block_type == "transformer":
                blocks.append(TransformerBlock(d_model, n_heads, d_ff, dropout))
            elif block_type == "mamba":
                blocks.append(MambaBlock(d_model, n_heads, d_ff, dropout))
            elif block_type == "lsr":
                blocks.append(LSRBlock(d_model, n_heads, d_ff, memory_slots,
                                        k_read, k_write, init_gate_bias, dropout))
            else:
                raise ValueError(f"Unknown block type: {block_type}")
        self.blocks = nn.ModuleList(blocks)
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.apply(self._init_weights)
        for block in self.blocks:
            if isinstance(block, LSRBlock):
                block.gate.bias.data.fill_(init_gate_bias)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None,
                return_diagnostics: bool = False):
        b, length = input_ids.shape
        positions = torch.arange(length, device=input_ids.device).unsqueeze(0)
        x = self.drop(self.tok_emb(input_ids) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        logits = self.lm_head(x[:, -1])
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
        if return_diagnostics:
            gates = [b.last_gate_mean for b in self.blocks
                     if hasattr(b, "last_gate_mean") and b.last_gate_mean is not None]
            diagnostics = {
                "gate_mean": torch.stack(gates).mean().item() if gates else None,
            }
            return logits, loss, diagnostics
        return logits, loss


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
