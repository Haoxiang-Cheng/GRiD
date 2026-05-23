# GRiD: Graph-based Rule Diffusion for Knowledge Graph Completion

This repository contains the implementation of GRiD, a framework for generating graph-like logical rules with a discrete diffusion model and applying them to knowledge graph completion.

## Project Structure

```text
codes/
├── main.py                 # Training and final combined KGC evaluation
├── data.py                 # Dataset loading and rule grounding utilities
├── rule.py                 # Chain-rule sampling and graph-like rule construction
├── prediction.py           # Combined chain/graph KGC prediction
├── evaluator_new.py        # Graph-like rule scoring with sparse matrices
├── metagraph_diffusion.py  # Conditional discrete diffusion model
├── RL.py                   # SL pre-training and RL fine-tuning loop
├── utils.py                # CLI, YAML config, logging, and shared helpers
├── requirements.txt
├── dataset/
└── yamls/
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

Run with the dataset-specific YAML config:

```bash
python main.py --dataset family
```

Use an explicit config file:

```bash
python main.py --config yamls/wn-18rr.yaml
```

Override config values from the command line:

```bash
python main.py --dataset kinship --anchor_num 500 --graph_num 50 --alpha 0.1 --pred_num 5000
```

Configuration priority is:

1. Command-line arguments
2. `--config` file, or `yamls/{dataset}.yaml`
3. Built-in defaults

Set `--pred_num 0` to evaluate the full test set. `--alpha` must be between `0` and `1`, because the release path only keeps the combined score:

```text
S = (1 - alpha) * S_chain + alpha * S_graph
```

`quality_threshold` supports two practical forms: values below `1` are treated as a confidence threshold, while values greater than or equal to `1` are treated as a minimum support threshold.

## Datasets

Each dataset directory contains:

- `entities.txt`
- `relations.txt`
- `train.txt`
- `valid.txt`
- `test.txt`
- `facts.txt`
- `facts.txt.inv`

## Output

Each run creates a timestamped directory under `output/` with the run log and final combined KGC metrics:

- `MRR`
- `Hits@1`
- `Hits@10`

The release code intentionally omits chain-only, graph-only, per-relation, and plus-metric experiment branches.

## Citation

If you use this code in your research, please cite the GRiD paper.
