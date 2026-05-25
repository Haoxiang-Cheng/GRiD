import argparse
import csv
import logging
import os
import random
import sys
from collections import defaultdict
from datetime import datetime
from itertools import chain
from typing import Dict, List

import numpy as np
import yaml


def _flatten_config(config: Dict) -> Dict:
    if not isinstance(config, dict):
        return {}

    flat = {}
    section_keys = {
        "training",
        "rule_learning",
        "diffusion",
        "prediction",
        "evaluation",
        "system",
    }
    for key, value in config.items():
        if key in section_keys and isinstance(value, dict):
            flat.update(value)
        else:
            flat[key] = value
    return flat


def _load_yaml_config(path: str) -> Dict:
    if not path or not os.path.exists(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return _flatten_config(yaml.safe_load(f) or {})


def _resolve_config_path(path: str) -> str:
    if not path:
        return None
    if os.path.exists(path):
        return path
    if not os.path.isabs(path):
        repo_relative_path = os.path.join(os.path.dirname(__file__), path)
        if os.path.exists(repo_relative_path):
            return repo_relative_path
    raise FileNotFoundError(f"Config file not found: {path}")


def _cli_has_option(option: str) -> bool:
    return any(arg == option or arg.startswith(f"{option}=") for arg in sys.argv[1:])


def origize_by_size(metagraphs: List[Dict]) -> Dict[int, List[Dict]]:
    size_dict = defaultdict(list)
    for mg in metagraphs:
        try:
            size = mg["adjacency_matrix"].shape[0]
            size_dict[size].append(mg)
        except (KeyError, AttributeError):
            continue
    return size_dict


def get_logger(log_dir):
    logger = logging.getLogger()
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    logger.propagate = False
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s: [ %(message)s ]", "%m/%d/%Y %I-%M-%S %p")
    console = logging.StreamHandler()
    console.setFormatter(fmt)
    logger.addHandler(console)
    logfile = logging.FileHandler(log_dir, "w", encoding="utf-8")
    logfile.setFormatter(fmt)
    logger.addHandler(logfile)
    return logger


def parse_triple(triples, head_mode=True):
    if head_mode:
        if len(triples) == 1:
            h, r, t = triples[0].split()
        elif type(triples) == list:
            h, r, t = triples
        else:
            h, r, t = triples.split("\t")
    else:
        t, r, h = triples
    return h, r, t


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)


def set_configure():
    default_run_seeds = [42, 1024, 123, 456, 789]

    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=None)
    pre_parser.add_argument("--dataset", type=str, default="wn-18rr")
    pre_args, _ = pre_parser.parse_known_args()

    config_path = _resolve_config_path(pre_args.config)
    yaml_config = _load_yaml_config(config_path) if config_path else {}

    def cfg(key, default):
        return yaml_config.get(key, default)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=config_path)
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["family", "wn-18rr", "fb15k-237", "umls", "YAGO3-10", "kinship"],
        default=cfg("dataset", pre_args.dataset),
    )
    parser.add_argument("--data_dir", type=str, default=cfg("data_dir", "dataset"))

    parser.add_argument("-l", "--max_len", type=int, default=cfg("max_len", 3))
    parser.add_argument("-a", "--anchor_num", type=int, default=cfg("anchor_num", 500))
    parser.add_argument("--score_id", type=int, default=cfg("score_id", 3))
    parser.add_argument("--rank_id", type=str, default=cfg("rank_id", "1,2"))
    parser.add_argument("--graph_num", type=int, default=cfg("graph_num", 50))

    parser.add_argument("--num_nodes", type=int, default=cfg("num_nodes", 5))
    parser.add_argument("--hidden_dim", type=int, default=cfg("hidden_dim", 128))
    parser.add_argument("--time_steps", type=int, default=cfg("time_steps", 500))
    parser.add_argument("--batch_size", type=int, default=cfg("batch_size", 16))
    parser.add_argument("--epochs", type=int, default=cfg("epochs", 20))
    parser.add_argument(
        "--generated_density_threshold",
        type=float,
        default=cfg("generated_density_threshold", 0.0),
    )

    parser.add_argument("--sup_epochs", type=int, default=cfg("sup_epochs", 2))
    parser.add_argument("--lr", type=float, default=cfg("lr", 1e-3))
    parser.add_argument("--rl_lr", type=float, default=cfg("rl_lr", 1e-5))
    parser.add_argument("--rl_epochs", type=int, default=cfg("rl_epochs", 5))
    parser.add_argument("--rl_rules_per_relation", type=int, default=cfg("rl_rules_per_relation", 20))
    parser.add_argument("--patience", type=int, default=cfg("patience", 10))
    parser.add_argument("--rule_min_support", type=float, default=cfg("rule_min_support", 2.0))
    parser.add_argument("--target_ratio", type=float, default=cfg("target_ratio", 1.0))
    parser.add_argument("--sample_timesteps", type=int, default=cfg("sample_timesteps", 50))

    parser.add_argument("--pred_num", type=int, default=cfg("pred_num", 100))
    parser.add_argument(
        "--rule_prediction_percentage",
        type=float,
        default=cfg("rule_prediction_percentage", 1.0),
    )
    parser.add_argument("--alpha", type=float, default=cfg("alpha", 0.1))

    parser.add_argument("-d", "--device", type=str, default=cfg("device", "0"))
    parser.add_argument("--path", type=str, default=cfg("path", "./output"))
    parser.add_argument("--seed", type=int, default=cfg("seed", default_run_seeds[0]))
    parser.add_argument(
        "--num_runs",
        type=int,
        default=cfg("num_runs", len(default_run_seeds)),
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=cfg("model_path", "meta_graph_diffusion_model.pth"),
    )
    args = parser.parse_args()

    if not 0.0 < float(args.alpha) < 1.0:
        raise ValueError("alpha must be between 0 and 1 for combined prediction")
    if int(args.pred_num) < 0:
        raise ValueError("pred_num must be non-negative; use 0 for full evaluation")
    if not 0.0 < float(args.rule_prediction_percentage) <= 1.0:
        raise ValueError("rule_prediction_percentage must be in (0, 1]")
    if int(args.num_runs) < 1:
        raise ValueError("num_runs must be at least 1")
    if int(args.rl_rules_per_relation) < 1:
        raise ValueError("rl_rules_per_relation must be at least 1")
    if int(args.sample_timesteps) < 1:
        raise ValueError("sample_timesteps must be at least 1")

    seed_is_explicit = "seed" in yaml_config or _cli_has_option("--seed")
    n_runs = int(args.num_runs)
    if seed_is_explicit:
        args.run_seeds = [int(args.seed) + run_idx for run_idx in range(n_runs)]
    elif n_runs <= len(default_run_seeds):
        args.run_seeds = default_run_seeds[:n_runs]
    else:
        extra_count = n_runs - len(default_run_seeds)
        extra_seeds = [
            default_run_seeds[-1] + offset for offset in range(1, extra_count + 1)
        ]
        args.run_seeds = default_run_seeds + extra_seeds

    args.config = config_path
    device = str(args.device)
    args.device = device if device.startswith("cuda:") else f"cuda:{device}"
    args.path = os.path.join(args.path, datetime.now().strftime("%Y-%m-%d %H-%M-%S.%f"))
    os.makedirs(args.path, exist_ok=True)
    args.logger = get_logger(os.path.join(args.path, "log.txt"))
    set_seed(args.run_seeds[0])
    for key, value in sorted(vars(args).items()):
        if key != "logger":
            args.logger.info(f"  {key}: {value}")

    args.merge_samples = 30
    args.min_loss_delta = 0.001
    args.progressive = False
    args.ring_insert_between = False
    args.ring_insert_prob = 0.5
    args.rl_advantage_clip = 5.0
    args.rule_inv = False
    args.skip_train = False

    return args


def load_txt(input_dir, merge_list=False):
    with open(input_dir, "r", encoding="UTF-8") as f:
        ans = [line for line in csv.reader(f, delimiter="\t") if len(line)]
    if merge_list:
        ans = list(chain.from_iterable(ans))
    return ans
