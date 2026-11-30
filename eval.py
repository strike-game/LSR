import argparse
import csv
import glob
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import yaml

from models.model import DecoderModel, count_parameters
from tasks.needle import NeedleDataset


def load_run(run_dir):
    checkpoint = torch.load(os.path.join(run_dir, "model.pt"),
                            map_location="cpu", weights_only=False)
    cfg = checkpoint["config"]
    mc = cfg["model"]
    tc = cfg["task"]
    model = DecoderModel(
        vocab_size=tc["vocab_size"], d_model=mc["d_model"],
        n_layers=mc["n_layers"], n_heads=mc["n_heads"], d_ff=mc["d_ff"],
        dropout=mc["dropout"], block_type=mc["block_type"],
        memory_slots=mc["memory_slots"], k_read=mc["k_read"],
        k_write=mc["k_write"], init_gate_bias=mc["init_gate_bias"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, cfg, checkpoint["parameters"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", default=["runs/*"])
    parser.add_argument("--output", default="runs/results.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    dirs = []
    for pattern in args.runs:
        dirs.extend(sorted(glob.glob(pattern)))
    dirs = [d for d in dirs if os.path.isfile(os.path.join(d, "model.pt"))]
    if not dirs:
        raise SystemExit("No run directories with model.pt found")

    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device)
    rows = []
    heatmap = {}
    for run_dir in dirs:
        model, cfg, parameters = load_run(run_dir)
        model.to(device)
        tc = cfg["task"]
        tc = dict(tc)
        dataset = NeedleDataset(
            length=tc["context_length"], num_samples=500, seed=9999,
            num_needles=tc.get("num_needles", 1),
            vocab_size=tc["vocab_size"], num_values=tc["num_values"])
        correct = 0
        depth_correct = {depth: 0 for depth in [0.0, 0.25, 0.5, 0.75, 1.0]}
        depth_total = {depth: 0 for depth in depth_correct}
        with torch.no_grad():
            for start in range(0, len(dataset), args.batch_size):
                indices = list(range(start, min(start + args.batch_size, len(dataset))))
                ids, labels = dataset.batch(indices, device)
                logits, _ = model(ids)
                predictions = logits.argmax(dim=-1)
                correct += (predictions == labels).sum().item()
                for offset, sample_index in enumerate(indices):
                    depth = round(dataset.depths[sample_index].item(), 2)
                    depth_correct[depth] += int(predictions[offset] == labels[offset])
                    depth_total[depth] += 1
        accuracy = correct / len(dataset)

        ids, _ = dataset.batch(list(range(min(args.batch_size, len(dataset)))), device)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.no_grad():
            for _ in range(5):
                model(ids)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = max(time.perf_counter() - start, 1e-9)
        tokens_sec = ids.numel() * 5 / elapsed

        gpu_memory = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0.0
        model_name = cfg["model"]["block_type"]
        for depth in depth_correct:
            depth_accuracy = depth_correct[depth] / max(depth_total[depth], 1)
            row = [model_name, tc["context_length"], depth,
                   depth_accuracy, parameters, tokens_sec, gpu_memory]
            rows.append(row)
        heatmap.setdefault(model_name, {})["accuracy"] = accuracy
        print(row)

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "context_length", "needle_depth",
                         "accuracy", "params", "tokens_per_sec", "gpu_memory_mb"])
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(heatmap)
    values = [heatmap[n]["accuracy"] for n in names]
    ax.bar(names, values)
    ax.set_ylim(0, 1)
    ax.set_ylabel("accuracy")
    ax.set_title("Synthetic needle accuracy")
    fig.tight_layout()
    fig.savefig(os.path.join(os.path.dirname(args.output) or ".", "needle_accuracy.png"), dpi=160)


if __name__ == "__main__":
    main()
