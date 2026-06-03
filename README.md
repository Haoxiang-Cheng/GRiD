# Generating Graph-Like Logical Rules for Knowledge Graph Reasoning via Diffusion Models

This repository contains the reproducibility code for **GRiD**, a framework for generating graph-like logical rules with diffusion models and applying them to knowledge graph completion (KGC).

GRiD addresses a limitation of traditional rule-based KG reasoning: most rule mining methods focus on chain-like rules, while many KG relations require graph-like rule bodies with branches, cycles, or overlapping constraints. GRiD reformulates graph-like rule discovery as a conditional discrete diffusion process over rule-body adjacency matrices, then optimizes generated rules with reinforcement learning rewards derived from rule-quality metrics.

## Motivation

![GRiD introduction](docs/images/introduction.png)

Existing chain-like rules are interpretable and efficient, but they can be ambiguous when multiple relational constraints must be enforced jointly. Graph-like rules provide more expressive reasoning patterns, but direct mining suffers from exponential search-space growth and non-differentiable rule-quality objectives. GRiD uses diffusion-based generation to explore graph-like rule structures and RL fine-tuning to align generation with symbolic rule quality.

## Method

![GRiD method](docs/images/method.png)

GRiD contains two training phases:

1. **SL pre-training** samples graph-like rule structures from the KG meta-graph, represents rule bodies as adjacency matrices, and trains a Graph Transformer denoising network to reconstruct clean structures from corrupted categorical states.
2. **RL fine-tuning** treats iterative denoising as a stochastic policy. Generated rules are decoded, grounded on the KG, scored with rule-quality metrics such as coverage, confidence, and PCA-confidence, and used as rewards for policy-gradient optimization.

After training, GRiD generates graph-like rules by reverse diffusion from sampled noise. Final KGC inference combines chain-like and graph-like rule scores.


## Repository Structure

```text
|-- main.py                 # End-to-end training and final combined KGC evaluation
|-- data.py                 # Dataset loading and rule grounding utilities
|-- rule.py                 # Chain-rule sampling and graph-like rule construction
|-- prediction.py           # Combined chain/graph KGC prediction
|-- evaluator.py            # Graph-like rule scoring with sparse matrices
|-- metagraph_diffusion.py  # Conditional discrete diffusion model
|-- RL.py                   # SL pre-training and RL fine-tuning loop
|-- utils.py                # CLI, YAML config, logging, and shared helpers
|-- requirements.txt
|-- dataset/                # Benchmark datasets
|-- yamls/                  # Reproduction configs
`-- docs/images/            # README figures
```

## Requirements

- Python 3.12
- PyTorch 2.10.0+cu126

## Installation

Install the dependencies using:

```bash
pip install -r requirements.txt
```



## Reproducing Results

All experiment parameters are stored in `yamls/`. To reproduce a dataset result, run `main.py` with the corresponding YAML file:

| Dataset | Config | Command |
| --- | --- | --- |
| Family | `yamls/family.yaml` | `python main.py --config yamls/family.yaml` |
| Kinship | `yamls/kinship.yaml` | `python main.py --config yamls/kinship.yaml` |
| UMLS | `yamls/umls.yaml` | `python main.py --config yamls/umls.yaml` |
| WN-18RR | `yamls/wn-18rr.yaml` | `python main.py --config yamls/wn-18rr.yaml` |
| FB15K-237 | `yamls/fb15k-237.yaml` | `python main.py --config yamls/fb15k-237.yaml` |
| YAGO3-10 | `yamls/YAGO3-10.yaml` | `python main.py --config yamls/YAGO3-10.yaml` |

Each YAML file contains the dataset name and the parameters for training, rule learning, diffusion, prediction, evaluation, and system settings. Command-line arguments can still override YAML values when needed, for example:

```bash
python main.py --config yamls/wn-18rr.yaml --pred_num 0
```

Useful reproduction notes:

- If `num_runs` is not set in the YAML, the code runs five seeds by default: `42`, `1024`, `123`, `456`, and `789`.
- `pred_num: 5000` evaluates a sampled subset of test queries; use `pred_num: 0` for full test-set evaluation.
- `alpha` controls the final fusion between chain-like and graph-like rules and must be in `(0, 1)`.
- `rule_prediction_percentage` keeps the top fraction of chain rules and graph metagraphs per relation, ranked by `confidence + coverage`.
- Outputs are written to a timestamped folder under `output/`, including `log.txt` with per-run metrics and final mean/variance/std statistics.

## Datasets

Each dataset directory under `dataset/` contains:


* entities.txt: a collection of entities in the KG
* relations.txt: a collection of relations in the KG
* facts.txt: a collection of facts in the KG 
* facts.txt.inv: a collection of facts containing inverse triples
* train.txt: the model is trained to fit the triples in this data set
* valid.txt: create a blank file if no validation data is available
* test.txt: the learned rules are evaluated on this data set for KG completion task


## Citation

If you find this repository useful, please cite:

```bibtex
@inproceedings{cheng2026grid,
  title     = {Generating Graph-Like Logical Rules for Knowledge Graph Reasoning via Diffusion Models},
  author    = {Haoxiang Cheng, Yunfei Wang, Chao Chen, Kewei Cheng, Zhipeng Lin, Haoxuan Li, Changjun Fan and Shixuan Liu},
  booktitle = {Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD '26)},
  year      = {2026},
  url       = {https://doi.org/10.1145/3770855.3817814}
}
```
