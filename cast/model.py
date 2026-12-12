from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class GRN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)
        self.gate = nn.Linear(hidden_dim, output_dim)
        self.skip = nn.Linear(input_dim, output_dim) if input_dim != output_dim else nn.Identity()
        self.norm = nn.LayerNorm(output_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        residual = self.skip(x)
        x = F.elu(self.layer1(x))
        content = self.layer2(x)
        gate = torch.sigmoid(self.gate(x))
        return self.norm(self.dropout(content * gate) + residual)


class GLU(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, output_dim * 2)

    def forward(self, x):
        content, gate = self.fc(x).chunk(2, dim=-1)
        return content * torch.sigmoid(gate)


class VSN(nn.Module):
    def __init__(self, input_dim, output_dim, dropout=0.1):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(input_dim, output_dim), nn.Dropout(dropout), GLU(output_dim, output_dim))
        self.transform = nn.Linear(input_dim, output_dim)
        self.skip = nn.Linear(input_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim)

    def forward(self, x):
        return self.norm(self.gate(x) * self.transform(x) + self.skip(x))


class StrongGRNPredictor(nn.Module):
    def __init__(self, input_dim, num_quantiles=3):
        super().__init__()
        self.vsn = VSN(input_dim, 1024, dropout=0.2)
        self.grn1 = GRN(1024, 512, 512, dropout=0.3)
        self.grn2 = GRN(512, 256, 256, dropout=0.2)
        self.grn3 = GRN(256, 128, 128, dropout=0.1)
        self.head = nn.Sequential(
            nn.Linear(128, 64), nn.LeakyReLU(0.1),
            nn.Linear(64, 32), nn.LeakyReLU(0.1),
            nn.Linear(32, num_quantiles),
        )

    def forward(self, x):
        return self.head(self.grn3(self.grn2(self.grn1(self.vsn(x)))))


def quantile_confidence(low, median, high):
    """Compute confidence for scalar or batched quantile predictions."""
    width = np.maximum(high - low, 1e-6)
    return 1.0 / (1.0 + width / (median + 1e-6))


def load_regressor(path, hidden_size, device, dtype=torch.bfloat16):
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=False)
    required = {"state", "mean", "std"}
    if not isinstance(checkpoint, dict) or not required.issubset(checkpoint):
        raise ValueError(f"Checkpoint {path} lacks required keys: {sorted(required)}")
    model = StrongGRNPredictor(hidden_size, num_quantiles=3)
    model.load_state_dict(checkpoint["state"])
    model.to(device=device, dtype=dtype).eval()
    return model, checkpoint["mean"].to(device=device, dtype=dtype), checkpoint["std"].to(device=device, dtype=dtype), float(checkpoint.get("best_threshold", 0.5))

