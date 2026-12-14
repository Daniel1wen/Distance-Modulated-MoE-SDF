"""Reproduce the selected comparison. Training requires an explicit train command."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"A": "coordinate-mlp", "B": "tangent-plane-moe",
           "C1": "distance-modulated-moe", "C2": "rational-distance-modulated-moe"}
PARAMETERS = {"A": 50177, "B": 50173, "C1": 50174, "C2": 50174}
SEED = 41


def network(method, anchors=None, normals=None):
    from .models import TangentPlaneMoE, relu_mlp

    if method == "A":
        model = relu_mlp(3, 128, 4, 1)
    else:
        if method not in METHODS or anchors.shape != (16, 3) or normals.shape != (16, 3):
            raise ValueError("The report uses 16 oriented anchors.")
        model = TangentPlaneMoE(anchors, normals, 126, 4, 36, 12, 1.0,
                                distance_modulation=method in ("C1", "C2"),
                                distance_kernel="rational" if method == "C2" else "gaussian")
    if sum(p.numel() for p in model.parameters()) != PARAMETERS[method]:
        raise ValueError("Unexpected model size")
    return model


def run_one(item, method, work, device):
    import numpy as np
    import torch
    from .prepare import sample_anchors
    from .train import fit, predict
    from .evaluate import save_csv

    key = item["object_id"]
    path = work / "runs" / key / method
    if path.exists():
        raise FileExistsError(f"Choose a different --work directory to repeat {path}.")
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    source = work / "samples" / (key + ".npz")
    with np.load(source, allow_pickle=False) as sample:
        tensors = [torch.from_numpy(sample[k]).to(device)
                   for k in ("train_xyz", "train_sdf", "val_xyz", "val_sdf")]
        layout = []
        if method != "A":
            a, n, _ = sample_anchors(sample["vertices"], sample["faces"], 16, 2026)
            layout = [torch.from_numpy(a), torch.from_numpy(n)]
        model = network(method, *layout).to(device)
        settings = SimpleNamespace(seed=SEED, lr=0.001, batch_size=1024, steps=20000, eval_every=1000)
        history, step, loss, _ = fit(model, *tensors, settings)
        prediction = predict(model, torch.from_numpy(sample["test_xyz"]).to(device)).cpu().numpy()
    validation = {"best_step": step, "val_mse": loss}
    if method in ("C1", "C2"):
        validation["distance_lambda"] = torch.nn.functional.softplus(model.beta).item()
    metrics = dict(object_id=key, implementation=METHODS[method],
                   samples_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                   settings=dict(**vars(settings), device=device), validation=validation)
    path.mkdir(parents=True)
    save_csv(path / "history.csv", history)
    (path / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    np.savez_compressed(path / "predictions.npz", test_sdf=prediction)
    torch.save(dict(model=model.cpu().state_dict(), implementation=METHODS[method],
                    step=step), path / "checkpoint.pt")


def load_model(path, method, device):
    import torch
    ck = torch.load(path, weights_only=True, map_location="cpu")
    if ck["implementation"] != METHODS[method]:
        raise ValueError(f"Wrong model in {path}")
    state = ck["model"]
    model = network(method, state.get("anchors"), state.get("normals"))
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def select(query):
    entries = json.loads((ROOT / "data/objects.json").read_text())
    if query == "all":
        return entries
    matches = [x for x in entries if query in (x["object_id"], x["object_id"][:8])]
    if len(matches) != 1:
        raise ValueError("Choose an object ID from data/objects.json or 'all'.")
    return matches


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "prepare", "train", "evaluate", "render"])
    p.add_argument("--object", default="all", help="A full ID, the eight-character bowl ID, or all")
    p.add_argument("--method", choices=["all", *METHODS], default="all", help="For train only")
    p.add_argument("--device", choices=["cpu", "cuda", "recorded"], default="recorded")
    p.add_argument("--raw", type=Path, default=ROOT / "data/raw")
    p.add_argument("--work", type=Path, default=ROOT / "work")
    args = p.parse_args()
    if args.method != "all" and args.action != "train":
        p.error("--method applies only to train")
    records = select(args.object)
    work = args.work.resolve()
    if work == ROOT or any(d == work or d in work.parents for d in
                           (ROOT / "results", ROOT / "figures", ROOT / "data", ROOT / "report")):
        p.error("Choose a work directory outside the published data, results and report.")
    if args.action == "evaluate":
        from .evaluate import export
        export(records, work, work / "evaluation")
        return
    for item in records:
        key = item["object_id"]
        device = item["device"] if args.device == "recorded" else args.device
        print(item["category"], key, device, flush=True)
        if args.action == "prepare":
            from .prepare import generate
            generate(item, args.raw, work)
        elif args.action == "train":
            from .prepare import check_samples
            check_samples(item, work / "samples" / (key + ".npz"))
            for method in (METHODS if args.method == "all" else [args.method]):
                run_one(item, method, work, device)
        elif args.action == "render":
            from .render import render
            render(item, work, device)


if __name__ == "__main__":
    main()
