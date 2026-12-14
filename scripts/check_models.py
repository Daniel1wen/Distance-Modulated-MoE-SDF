"""Check architecture and gate equations without fitting a model."""

import torch
from src.experiment import METHODS, PARAMETERS, network


@torch.inference_mode()
def main():
    gen = torch.Generator().manual_seed(2026)
    xyz = torch.randn(7, 3, generator=gen)
    anchors = torch.randn(16, 3, generator=gen)
    normals = torch.nn.functional.normalize(torch.randn(16, 3, generator=gen))
    offsets = xyz[:, None] - anchors
    for method in METHODS:
        torch.manual_seed(41)
        model = network(method, anchors, normals).eval()
        out = model(xyz)
        assert out.shape == (7, 1) and torch.isfinite(out).all()
        if method != "A":
            weights = model.attention_weights(xyz, offsets)
            expected = (model.query(xyz) @ model.keys.T).exp()
            if method in ("C1", "C2"):
                z = torch.nn.functional.softplus(model.beta) * offsets.square().sum(-1)
                expected *= (-z).exp() if method == "C1" else (1 + z).reciprocal()
            expected /= expected.sum(1, keepdim=True)
            torch.testing.assert_close(weights, expected, rtol=1e-5, atol=1e-7)
            torch.testing.assert_close(out, (weights * model.expert_values(offsets)).sum(1, keepdim=True))
        print(f"{method}: {PARAMETERS[method]:,} parameters, forward check passed")


if __name__ == "__main__":
    main()
