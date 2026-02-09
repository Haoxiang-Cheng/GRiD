# GRiD: Graph-based Rule Diffusion for Knowledge Graph Completion

This repository contains the source code for the GRiD framework, a novel approach for Knowledge Graph Completion (KGC) that combines rule learning with graph-based metagraph diffusion.

## Project Structure

```
codes/
├── main.py                 # Main entry point for training and evaluation
├── data.py                 # Dataset loading and processing
├── rule.py                 # Rule manager for chain-like rule extraction
├── prediction.py           # KGC prediction and evaluation
├── evaluator_new.py        # Metagraph evaluator using fixed-point iteration
├── metagraph_diffusion.py  # Diffusion model for metagraph generation
├── RL.py                   # Reinforcement learning trainer
├── adaptive_fusion.py      # Adaptive fusion strategies for combining predictions
├── utils.py                # Utility functions and configuration
├── requirements.txt        # Python dependencies
├── dataset/                # Knowledge graph datasets
│   ├── family/
│   ├── fb15k-237/
│   ├── kinship/
│   ├── umls/
│   ├── wn-18rr/
│   └── YAGO3-10/
└── yamls/                  # Configuration files for each dataset
    ├── family.yaml
    ├── fb15k-237.yaml
    ├── kinship.yaml
    ├── umls.yaml
    ├── wn-18rr.yaml
    └── YAGO3-10.yaml
```

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Basic Training and Evaluation

```bash
python main.py --dataset family
```

### With Custom Configuration

```bash
python main.py --dataset wn-18rr --max_len 3 --anchor_num 2000 --graph_num 100
```

### Key Arguments

- `--dataset`: Dataset name (family, wn-18rr, fb15k-237, umls, kinship, YAGO3-10)
- `--max_len`: Maximum rule length (default: 3)
- `--anchor_num`: Number of anchor samples for rule mining (default: 500)
- `--graph_num`: Number of metagraphs to generate per relation (default: 50)
- `--quality_threshold`: Minimum quality threshold for rules/metagraphs (default: 0.05)
- `--sup_epochs`: Supervised pretraining epochs (default: 2)
- `--rl_epochs`: Reinforcement learning epochs (default: 5)
- `--device`: GPU device id (default: 0)

## Datasets

Each dataset folder contains:
- `entities.txt`: List of entities
- `relations.txt`: List of relations
- `train.txt`: Training triples
- `valid.txt`: Validation triples
- `test.txt`: Test triples
- `facts.txt`: Background knowledge facts
- `facts.txt.inv`: Facts with inverse relations

## Output

Results are saved to the `output/` directory, including:
- Training logs
- Per-relation analysis
- MRR comparison plots
- Metagraph visualizations

## Citation

If you use this code in your research, please cite our paper.

## License

This project is released for academic research purposes.
