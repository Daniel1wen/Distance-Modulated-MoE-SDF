"""ReLU networks for the coordinate SDF and the tangent-plane experts."""

import torch
from torch import nn


def relu_mlp(input_dim, width, depth, output_dim):
    layers = [nn.Linear(input_dim, width), nn.ReLU()]
    for _ in range(depth - 1):
        layers.extend((nn.Linear(width, width), nn.ReLU()))
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


class UniformTangentPlaneMoE(nn.Module):
    """Tangent-plane experts with a shared residual and fixed 1/K weights."""

    def __init__(self, anchors, normals, width, depth):
        super().__init__()
        self.register_buffer("anchors", anchors)
        self.register_buffer("normals", normals)
        self.residual = relu_mlp(9, width, depth, 1)

    def expert_values(self, offsets):
        plane_distances = (offsets * self.normals).sum(dim=-1)
        context = torch.cat(
            (offsets, self.anchors.expand_as(offsets), self.normals.expand_as(offsets)),
            dim=-1,
        )
        return plane_distances + self.residual(context).squeeze(-1)

    def forward(self, xyz):
        offsets = xyz[:, None, :] - self.anchors
        return self.expert_values(offsets).mean(dim=-1, keepdim=True)


class TangentPlaneMoE(UniformTangentPlaneMoE):
    def __init__(self, anchors, normals, width, depth, query_width, key_dim, temperature,
                 distance_modulation=False, distance_kernel="gaussian"):
        super().__init__(anchors, normals, width, depth)
        self.query = relu_mlp(3, query_width, 1, key_dim)
        self.keys = nn.Parameter(torch.empty(len(anchors), key_dim))
        nn.init.normal_(self.keys, std=key_dim**-0.5)
        self.temperature = temperature
        if distance_kernel not in ("gaussian", "rational"):
            raise ValueError(f"Unknown distance kernel: {distance_kernel}")
        self.distance_kernel = distance_kernel
        self.beta = nn.Parameter(torch.zeros(())) if distance_modulation else None

    def attention_weights(self, xyz, offsets):
        logits = (self.query(xyz) @ self.keys.T) / self.temperature
        if self.beta is not None:
            scaled_distance_sq = nn.functional.softplus(self.beta) * offsets.square().sum(dim=-1)
            penalty = scaled_distance_sq.log1p() if self.distance_kernel == "rational" else scaled_distance_sq
            logits = logits - penalty
        return logits.softmax(dim=-1)

    def forward(self, xyz):
        offsets = xyz[:, None, :] - self.anchors
        expert_predictions = self.expert_values(offsets)
        weights = self.attention_weights(xyz, offsets)
        return (weights * expert_predictions).sum(dim=-1, keepdim=True)
