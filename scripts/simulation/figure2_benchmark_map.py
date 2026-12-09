"""Neural readout of the additional Fig. 2 coordinate from eligible pairs."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from CytoBridge.utils.utils import set_seed


class SharedCoordinateMap(nn.Module):
    def __init__(self, activation="ReLU", depth=3):
        super().__init__()
        self.register_buffer("center", torch.zeros(2))
        self.register_buffer("scale", torch.ones(2))
        self.register_buffer("Z_scale", torch.ones(()))
        layers = []
        for level in range(depth):
            layers.extend([nn.Linear(2 if level == 0 else 48, 48), getattr(nn, activation)()])
        layers.extend([nn.Linear(48, 1), nn.Softplus()])
        self.head = nn.Sequential(*layers)

    def forward(self, xy):
        z = self.head((xy - self.center) / self.scale) * self.Z_scale
        return torch.cat([xy, z], dim=1)


class FrozenFigure2Map:
    supports_training = False

    def __init__(self, path, device):
        saved = torch.load(path, map_location=device, weights_only=True)
        self.model = SharedCoordinateMap(saved["activation"], saved["depth"]).to(device)
        state = saved["weights"].copy()
        if "x4_scale" in state:
            state["Z_scale"] = state.pop("x4_scale")
        self.model.load_state_dict(state)
        self.model.eval().requires_grad_(False)

    def T(self, xy):
        return self.model(xy)

    def energy_Secondary(self, x, v, alpha=1.0):
        if alpha == 0:
            return torch.zeros_like(v[:, :1], dtype=torch.float64)
        values = (x - self.model.center) / self.model.scale
        direction = v / self.model.scale
        for layer in self.model.head:
            if isinstance(layer, nn.Linear):
                values, direction = layer(values), F.linear(direction, layer.weight)
            elif isinstance(layer, nn.ReLU):
                direction = direction * (values > 0)
                values = layer(values)
            elif isinstance(layer, nn.Softplus):
                derivative = torch.where(values > layer.threshold, 1.0, values.sigmoid())
                direction = direction * derivative
                values = layer(values)
            else:
                raise TypeError(f"Unsupported layer in the Fig. 2 map: {type(layer).__name__}")
        induced = direction * self.model.Z_scale
        return alpha * (v.double().square().sum(1, keepdim=True) + induced.double().square())


def fit_map(data, available, seed, path, smoke=False):
    """Filter both assays before training and preserve global row IDs in the split."""
    raw_primary, raw_secondary, all_times = data
    rows = np.flatnonzero(np.isin(all_times, sorted(available)))
    times = all_times[rows]
    primary = torch.as_tensor(raw_primary[rows])
    secondary_coordinate = torch.as_tensor(raw_secondary[rows, 2])
    rng = np.random.default_rng(seed)
    splits = [[], [], []]
    for time in np.unique(times):
        order = rng.permutation(np.flatnonzero(times == time))
        n = len(order) // 5
        for group, chunk in zip(splits, (order[2*n:], order[:n], order[n:2*n])):
            group.extend(chunk)
    train, validation, test = [np.asarray(split, dtype=int) for split in splits]
    np.savez_compressed(
        path.parent / "map_split.npz",
        train=rows[train],
        validation=rows[validation],
        test=rows[test],
    )

    set_seed(seed)
    model = SharedCoordinateMap()
    with torch.no_grad():
        model.center.copy_(primary[train].mean(0))
        model.scale.copy_(primary[train].std(0).clamp_min(1e-6))
        model.Z_scale.copy_(secondary_coordinate[train].max().clamp_min(1e-6))
    optimizer = torch.optim.Adam(model.parameters(), lr=.004)
    generator = torch.Generator().manual_seed(seed)
    validation_groups = [validation[times[validation] == t] for t in sorted(available)]
    best_score = float("inf")
    best_epoch = 0
    for epoch in range(1 if smoke else 450):
        ordered = torch.as_tensor(train)[torch.randperm(len(train), generator=generator)]
        for batch in ordered.split(256):
            optimizer.zero_grad()
            residual = (model(primary[batch])[:, 2] - secondary_coordinate[batch]) / model.Z_scale
            residual.square().mean().backward()
            optimizer.step()
        with torch.no_grad():
            errors = [
                (model(primary[group])[:, 2] - secondary_coordinate[group]).square().mean()
                for group in validation_groups
            ]
            value = float(torch.stack(errors).mean())
        if not np.isfinite(value):
            raise FloatingPointError("Non-finite map validation loss")
        if value < best_score * (1 - 1e-4):
            best_score = value
            best_epoch = epoch
            best = deepcopy(model.state_dict())
        if epoch - best_epoch >= 65:
            break
    torch.save(dict(activation="ReLU", depth=3, weights=best), path)
