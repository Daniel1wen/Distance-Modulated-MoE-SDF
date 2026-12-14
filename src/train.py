"""Seeded Adam optimization and validation checkpoint selection for one shape."""

import time
from copy import deepcopy

import numpy as np
import torch
from torch import nn

EVAL_BATCH = 4096


@torch.inference_mode()
def predict(model, points):
    return torch.cat([model(batch).squeeze(-1) for batch in points.split(EVAL_BATCH)])


def draw_batch_ids(size, batch_size, generator, pools=None):
    if pools is None:
        return torch.randint(size, (batch_size,), generator=generator)
    return torch.cat([
        indices[torch.randint(len(indices), (quota,), generator=generator)]
        for indices, quota in pools if quota > 0
    ])


def fit(model, train_xyz, train_sdf, val_xyz, val_sdf, args, pools=None):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.steps, eta_min=args.lr * 0.1
    )
    sampling = torch.Generator().manual_seed(args.seed + 1)
    history = []
    best_mse = float("inf")
    best_step = 0
    sum_mse = 0.0
    report_steps = 0
    if train_xyz.is_cuda:
        torch.cuda.synchronize(train_xyz.device)
    start = time.perf_counter()

    for step in range(1, args.steps + 1):
        # Draw on CPU so both devices see the same batches for a given seed.
        batch_ids = draw_batch_ids(len(train_xyz), args.batch_size, sampling, pools).to(train_xyz.device)
        prediction = model(train_xyz[batch_ids]).squeeze(-1)
        mse = nn.functional.mse_loss(prediction, train_sdf[batch_ids])
        optimizer.zero_grad()
        mse.backward()
        optimizer.step()
        scheduler.step()
        sum_mse += mse.item()
        report_steps += 1

        if step == 1 or step % args.eval_every == 0 or step == args.steps:
            model.eval()
            val_mse = nn.functional.mse_loss(predict(model, val_xyz), val_sdf).item()
            model.train()
            if not np.isfinite(val_mse):
                raise ValueError(f"Validation MSE is nonfinite at training step {step}")
            history.append(
                {"step": step, "train_mse": sum_mse / report_steps, "val_mse": val_mse}
            )
            sum_mse, report_steps = 0.0, 0
            if val_mse < best_mse:
                best_mse, best_step = val_mse, step
                best_weights = deepcopy(model.state_dict())
            print(
                f"step {step:5d}/{args.steps}  "
                f"train MSE {history[-1]['train_mse']:.7g}  val MSE {val_mse:.7g}",
                flush=True,
            )

    if train_xyz.is_cuda:
        torch.cuda.synchronize(train_xyz.device)
    duration = time.perf_counter() - start
    model.load_state_dict(best_weights)
    model.eval()
    return history, best_step, best_mse, duration
