import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import RMSNorm, MLP


def straight_through_topk(values: torch.Tensor, k: int):
    top_values, indices = torch.topk(values, k=min(k, values.shape[-1]), dim=-1)
    hard = F.one_hot(indices, num_classes=values.shape[-1]).to(values.dtype)
    soft = torch.softmax(top_values, dim=-1).unsqueeze(-1)
    hard_weights = hard.max(dim=-2).values if False else hard
    # Dense top-k weights give a straight-through gradient: forward is hard,
    # backward also receives gradients through the soft top-k scores.
    dense_soft = torch.zeros_like(values)
    dense_soft.scatter_add_(-1, indices, torch.softmax(top_values, dim=-1))
    dense_hard = torch.zeros_like(values)
    dense_hard.scatter_(-1, indices, 1.0)
    ste = dense_hard + dense_soft - dense_soft.detach()
    return indices, ste


class SparseAssociativeMemory(nn.Module):
    def __init__(self, d_model: int, memory_slots: int, k_read: int, k_write: int,
                 decay: float = 0.99):
        super().__init__()
        self.K = memory_slots
        self.k_read = k_read
        self.k_write = k_write
        self.decay = decay
        self.memory = nn.Parameter(torch.randn(memory_slots, d_model) / (d_model ** 0.5))
        self.write_phi = nn.Linear(d_model, d_model)
        self.salience = nn.Linear(d_model, 1)
        self.query = nn.Linear(d_model, d_model)
        self.slot_priority = nn.Parameter(torch.zeros(memory_slots))

    def forward(self, fast: torch.Tensor):
        b, length, d = fast.shape
        mem = self.memory.unsqueeze(0).expand(b, -1, -1)
        outputs = []
        saliences = []
        read_hits = []

        for t in range(length):
            h = fast[:, t]
            s = torch.sigmoid(self.salience(h)).squeeze(-1)
            saliences.append(s)

            q = F.normalize(self.query(h), dim=-1)
            m = F.normalize(mem, dim=-1)
            scores = torch.bmm(q.unsqueeze(1), m.transpose(1, 2)).squeeze(1)
            read_indices, read_mask = straight_through_topk(scores, self.k_read)
            read_weights = read_mask.gather(1, read_indices)
            read_weights = read_weights / (read_weights.sum(dim=-1, keepdim=True) + 1e-6)
            read_slots = torch.gather(mem, 1, read_indices.unsqueeze(-1).expand(-1, -1, d))
            slow = torch.sum(read_slots * read_weights.unsqueeze(-1), dim=1)
            outputs.append(slow)

            # Anti-thrashing: prefer low-priority slots when salience exceeds zero.
            anti_thrash = self.slot_priority.unsqueeze(0).expand(b, -1)
            write_scores = s.unsqueeze(-1) - anti_thrash
            write_indices, write_mask = straight_through_topk(write_scores, self.k_write)
            write_weights = s.unsqueeze(-1) * write_mask.gather(1, write_indices)
            write_weights = write_weights / (write_weights.sum(dim=-1, keepdim=True) + 1e-6)
            with torch.no_grad():
                self.slot_priority.mul_(self.decay)
                updates = s.new_zeros(self.slot_priority.shape)
                updates.scatter_add_(0, write_indices.reshape(-1),
                                     s.repeat_interleave(self.k_write))
                self.slot_priority.add_(updates)
            write_value = self.write_phi(h)
            selected = torch.gather(mem, 1, write_indices.unsqueeze(-1).expand(-1, -1, d))
            updates = write_weights.unsqueeze(-1) * write_value.unsqueeze(1)
            selected_update = (1.0 - 0.05 * s.unsqueeze(-1).unsqueeze(-1)) * selected + \
                              0.05 * s.unsqueeze(-1).unsqueeze(-1) * updates
            mem = mem.scatter(1, write_indices.unsqueeze(-1).expand(-1, -1, d),
                              selected_update)

        return torch.stack(outputs, dim=1), torch.stack(saliences, dim=1), mem


class LSRBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, memory_slots: int,
                 k_read: int, k_write: int, init_gate_bias: float = -4.0,
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.norm2 = RMSNorm(d_model)
        self.fast = nn.Sequential(nn.Linear(d_model, d_model),
                                  nn.SiLU(),
                                  nn.Linear(d_model, d_model))
        self.alpha = nn.Linear(d_model, d_model)
        self.memory = SparseAssociativeMemory(d_model, memory_slots, k_read, k_write)
        self.gate = nn.Linear(2 * d_model, d_model)
        self.gate.bias.data.fill_(init_gate_bias)
        self.mlp = MLP(d_model, d_ff, dropout)

        # Diagnostics exposed to DecoderModel.
        self.last_gate_mean = None

    def forward(self, x: torch.Tensor):
        x_norm = self.norm1(x)
        x_proj = self.fast(x_norm)
        alpha = torch.sigmoid(self.alpha(x_norm))
        b, length, d = x_proj.shape
        h = x.new_zeros((b, d))
        fast_outputs = []
        for t in range(length):
            h = alpha[:, t] * h + (1.0 - alpha[:, t]) * x_proj[:, t]
            fast_outputs.append(h)
        fast = torch.stack(fast_outputs, dim=1)

        slow, salience, _ = self.memory(fast)
        gate = torch.sigmoid(self.gate(torch.cat([fast, slow], dim=-1)))
        y = gate * fast + (1.0 - gate) * slow
        self.last_gate_mean = gate.mean()
        x = x + y
        x = x + self.mlp(self.norm2(x))
        return x
