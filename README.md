# Latent State Routing mini demo

This repository contains a small reproducible comparison of a causal Transformer,
a selective-LRU state-space substitute ("Mamba"), and Latent State Routing (LSR).
LSR combines a data-dependent recurrent fast path with a fixed-size sparse
associative memory and a per-token fusion gate.

## Setup

Python 3.10-3.12 is recommended.

```bash
python3.12 -m pip install --break-system-packages -r requirements.txt
```

CPU and CUDA are supported. No CUDA backend is required for smoke tests.

## Run a tiny overfit test

```bash
python3.12 train.py --config configs/needle_64.yaml --model transformer --steps 300
python3.12 train.py --config configs/needle_64.yaml --model mamba --steps 300
python3.12 train.py --config configs/needle_64.yaml --model lsr --steps 300
```

## Long-context experiments

```bash
python3.12 train.py --config configs/needle_512.yaml --model transformer
python3.12 train.py --config configs/needle_512.yaml --model mamba
python3.12 train.py --config configs/needle_512.yaml --model lsr

python3.12 train.py --config configs/needle_2048.yaml --model transformer
python3.12 train.py --config configs/needle_2048.yaml --model mamba
python3.12 train.py --config configs/needle_2048.yaml --model lsr
```

Checkpoints and CSV logs are written under `runs/<model>_L<context>_seed<seed>/`.

Evaluate checkpoints:

```bash
python3.12 eval.py --runs "runs/*" --output runs/results.csv
```

The evaluator writes `runs/results.csv` and `runs/needle_accuracy.png`.

## Architecture notes

- `models/transformer.py`: learned-position causal decoder-only Transformer.
- `models/mamba.py`: minimal selective-LRU SSM substitute. It is recurrent,
  vectorized, O(length), and clearly documented as a substitute rather than a
  vendor Mamba implementation.
- `models/lsr.py`: selective fast recurrence, fixed learnable memory bank,
  straight-through top-k reads/writes, and fast/slow gate.
- Memory writes use salience and slot-priority scoring. The priority is decayed
  and slot writes receive priority penalties to discourage repeated selection.
- Gate bias starts at `sigmoid(init_gate_bias)`, for example 0.018 at -4.

## Limitations

This is a retrieval sanity benchmark, not a claim from pretrained language-model
training. The synthetic task uses a final-token classification head. Running
long contexts on CPU is intentionally slow. Parameter counts and runtime metrics
should be interpreted together.
