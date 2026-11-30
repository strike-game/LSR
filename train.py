import argparse
import copy
import csv
import json
import os
import random
import time

import numpy as np
import torch
import yaml

from models.model import DecoderModel, count_parameters
from tasks.needle import NeedleDataset


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_config(base, overrides):
    result = copy.deepcopy(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = value
    return result


def evaluate(model, dataset, batch_size, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            indices = list(range(start, min(start + batch_size, len(dataset))))
            ids, labels = dataset.batch(indices, device)
            logits, _ = model(ids)
            correct += (logits.argmax(dim=-1) == labels).sum().item()
            total += labels.numel()
    return correct / max(total, 1)


def throughput(model, dataset, batch_size, device):
    model.eval()
    ids, _ = dataset.batch(list(range(min(batch_size, len(dataset)))), device)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(3):
            model(ids)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(time.perf_counter() - start, 1e-9)
    return ids.numel() * 3 / elapsed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/needle_512.yaml")
    parser.add_argument("--model", choices=["transformer", "mamba", "lsr"], default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]
    task_cfg = cfg["task"]
    if args.model:
        model_cfg["block_type"] = args.model
    if args.steps:
        train_cfg["steps"] = args.steps
    if args.seed:
        train_cfg["seed"] = args.seed

    set_seed(train_cfg["seed"])
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device)

    train_dataset = NeedleDataset(
        length=task_cfg["context_length"], num_samples=train_cfg["train_samples"],
        seed=train_cfg["seed"], num_needles=task_cfg.get("num_needles", 1),
        vocab_size=task_cfg["vocab_size"], num_values=task_cfg["num_values"])
    val_dataset = NeedleDataset(
        length=task_cfg["context_length"], num_samples=train_cfg["val_samples"],
        seed=train_cfg["seed"] + 1000, num_needles=task_cfg.get("num_needles", 1),
        vocab_size=task_cfg["vocab_size"], num_values=task_cfg["num_values"])

    model = DecoderModel(
        vocab_size=task_cfg["vocab_size"],
        d_model=model_cfg["d_model"], n_layers=model_cfg["n_layers"],
        n_heads=model_cfg["n_heads"], d_ff=model_cfg["d_ff"],
        dropout=model_cfg["dropout"], block_type=model_cfg["block_type"],
        memory_slots=model_cfg["memory_slots"], k_read=model_cfg["k_read"],
        k_write=model_cfg["k_write"], init_gate_bias=model_cfg["init_gate_bias"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["lr"],
                                  weight_decay=train_cfg["weight_decay"])

    run_dir = args.output or os.path.join("runs",
        f"{model_cfg['block_type']}_L{task_cfg['context_length']}_seed{train_cfg['seed']}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    batch_size = train_cfg["batch_size"]
    log_path = os.path.join(run_dir, "train.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["step", "loss", "train_accuracy", "val_accuracy",
                                "gate_mean", "tokens_per_sec"])

    model.train()
    best_val = 0.0
    for step in range(1, train_cfg["steps"] + 1):
        indices = np.random.randint(0, len(train_dataset), size=batch_size)
        ids, labels = train_dataset.batch(indices, device)
        optimizer.zero_grad(set_to_none=True)
        logits, loss, diagnostics = model(ids, labels, return_diagnostics=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % train_cfg["log_every"] == 0 or step == 1:
            train_acc = (logits.argmax(dim=-1) == labels).float().mean().item()
            val_acc = evaluate(model, val_dataset, batch_size, device)
            gate_mean = diagnostics["gate_mean"]
            best_val = max(best_val, val_acc)
            tokens_sec = throughput(model, val_dataset, batch_size, device)
            with open(log_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([step, loss.item(), train_acc, val_acc,
                                        gate_mean if gate_mean is not None else "",
                                        tokens_sec])
            print(f"step={step} loss={loss.item():.4f} train_acc={train_acc:.3f} "
                  f"val_acc={val_acc:.3f} gate={gate_mean}", flush=True)
            model.train()

    checkpoint = os.path.join(run_dir, "model.pt")
    torch.save({"model": model.state_dict(),
                "config": cfg,
                "parameters": count_parameters(model),
                "best_val_accuracy": best_val}, checkpoint)
    print(json.dumps({"run_dir": run_dir, "checkpoint": checkpoint,
                      "parameters": count_parameters(model),
                      "best_val_accuracy": best_val}))


if __name__ == "__main__":
    main()
