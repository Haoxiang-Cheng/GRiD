
import os
import sys
import argparse
import logging
import random
from datetime import datetime
import numpy as np
import torch
import csv
from itertools import chain
from collections import defaultdict
import matplotlib.pyplot as plt
from typing import Any, Dict, List, Tuple, Optional
import json

def get_configs():
    # General Config
    parser = argparse.ArgumentParser()

    # Dataset Configuration
    # parser.add_argument("--dataset", type=str, default='family', 
    #                    choices=['family', 'wn-18rr', 'fb15k-237', 'umls', 'YAGO3-10', 'kinship'])

    parser.add_argument("--dataset", type=str, default='wn-18rr', 
                        choices=['family', 'wn-18rr', 'fb15k-237', 'umls', 'YAGO3-10', 'kinship'])
    
    parser.add_argument("--data_dir", type=str, default='dataset')

    # Rule Learning Parameters
    parser.add_argument("-l", "--max_len", type=int, default = 3)
    parser.add_argument("-a", "--anchor_num", type=int, default =500)
    parser.add_argument('--score_id', type=int, default=3)  # 0: support, 1:conf, 2:cover, 3:pca-conf
    parser.add_argument('--rank_id', type=str, default='1,2')  # rule ranking strategy
    parser.add_argument("--ring_insert_between",default = False, action='store_true')
    parser.add_argument("--ring_insert_prob", type = float, default = 0.5)
    parser.add_argument("--graph_num", type=int, default=50)


    # Diffusion Model Parameters
    parser.add_argument("--merge_samples", type=int, default=30)
    parser.add_argument("--num_nodes", type=int, default=5)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument("--time_steps", type=int, default=500)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.3)  # quality threshold for metagraphs

    #Supervised Learning Parameters
    parser.add_argument("--sup_epochs", type=int, default=2)  # supervised pre-training epochs
    parser.add_argument("--lr", type=float, default=1e-3)

    # Reinforcement Learning Parameters
    parser.add_argument("--rl_lr", type=float, default=0.00001)
    parser.add_argument("--rl_epochs", type=int, default = 5)  # RL training epochs
    parser.add_argument("--rl_iterations", type=int, default= 200)  # number of RL iterations
    parser.add_argument("--patience", type=int, default=10)  # early stopping patience
    parser.add_argument("--min_loss_delta", type=float, default=0.001)  # minimum loss change
    parser.add_argument("--quality_threshold", type=float, default=0.05)  # metagraph and chain quality threshold
    parser.add_argument("--target_ratio", type=float, default=1.0)  # metagraph to rule ratio
    parser.add_argument("--rl_advantage_clip", type=float, default=5.0)  # max relations per RL iteration

    # RL Reward/Evaluation Control
    parser.add_argument(
        "--rl_reward_source", type=str, default="metagraph",
        choices=["metagraph", "kgc_metagraph", "kgc_combined", "kgc_rules"],
        help="Select RL reward source: metagraph=directly use aggregated score of batch metagraphs; kgc_*=use corresponding KGC evaluation results as reward"
    )
    parser.add_argument(
        "--rl_reward_agg", type=str, default="mean",
        choices=["mean", "sum", "max", "median"],
        help="Aggregation method for single metagraph score when getting reward from metagraph"
    )
    parser.add_argument("--rl_reward_scale", type=float, default=1.0,
                        help="Reward scaling coefficient: reward = scale * aggregate_score")
    parser.add_argument("--rl_reward_clip_min", type=float, default=None,
                        help="If set, clip reward at lower bound")
    parser.add_argument("--rl_reward_clip_max", type=float, default=None,
                        help="If set, clip reward at upper bound")

    
    # Prediction Parameters
    parser.add_argument("--pred_num", type=int, default=100)
    parser.add_argument("--combined_topk", type=int, default = 20)  
    
    # System Configuration
    parser.add_argument('-d', '--device', type=str, default='0')
    parser.add_argument("--path", type=str, default='./output')
    parser.add_argument('--seed', type=int, default=3407)
    parser.add_argument("--model_path", type=str, default="meta_graph_diffusion_model.pth")
    parser.add_argument('-rl', '--rule_inv', default=False, action='store_true')
    parser.add_argument('--use_gpu_eval' , default = False, action='store_true')
    parser.add_argument('--use_gpu_pred' , default = False, action='store_true')

    # Evaluation Configuration
    parser.add_argument('--skip_train', dest='skip_train', action='store_true', 
                       help='skip training and only run evaluation')
    parser.add_argument('--progressive', dest='progressive', action='store_true', 
                       help='enable progressive evaluation')
    parser.set_defaults(progressive=False)
    
    
    args = parser.parse_args()
    args.device  = f"cuda:{args.device}"
    return args


def origize_by_size(metagraphs: List[Dict]) -> Dict[int, List[Dict]]:
    """Group metagraph list by adjacency matrix size."""
    size_dict = defaultdict(list)
    for mg in metagraphs:
        try:
            size = mg['adjacency_matrix'].shape[0]
            size_dict[size].append(mg)
        except (KeyError, AttributeError):
            continue
    return size_dict

def _to_jsonable(obj):
    """Convert objects to JSON-serializable form as much as possible, for saving metagraphs.
    - numpy arrays/scalars -> lists/basic types
    - torch tensors -> lists
    - other non-serializable objects -> string fallback
    """
    try:
        import numpy as _np
        import torch as _torch
    except Exception:
        _np = None
        _torch = None

    # numpy scalars
    if _np is not None and isinstance(obj, (_np.integer, _np.int_, _np.intc, _np.intp, _np.int8, _np.int16, _np.int32, _np.int64)):
        return int(obj)
    if _np is not None and isinstance(obj, (_np.floating, _np.float_, _np.float16, _np.float32, _np.float64)):
        return float(obj)
    if _np is not None and isinstance(obj, _np.ndarray):
        try:
            return obj.tolist()
        except Exception:
            return str(obj)

    # torch tensors
    if _torch is not None and isinstance(obj, _torch.Tensor):
        try:
            return obj.detach().cpu().tolist()
        except Exception:
            return str(obj)

    # Built-in containers - recursive processing
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_jsonable(x) for x in obj]

    # Basic types - return directly
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    # Other unknown types - fallback to string
    return str(obj)

def save_metagraphs(final_metagraphs: dict, dataset_name: str, base_dir: str = "metagraph"):
    """Save final metagraphs to disk, directory structure:
    base_dir/{dataset}/metagraphs_generated.jsonl
    base_dir/{dataset}/metagraphs_merged.jsonl

    Requirements:
    - Group metagraphs by mg['origin'] (if missing, default to 'generated')
    - Convert adjacency_matrix to list for JSON serialization
    - Input grouped by size, but output flattened to JSONL, one metagraph per line
    """
    ds = str(dataset_name or "unknown").replace(" ", "_").replace("/", "_")
    out_dir = os.path.join(base_dir, ds)
    os.makedirs(out_dir, exist_ok=True)
    time_now = datetime.now().strftime("%m%d_%H%M")
    gen_path = os.path.join(out_dir, f"metagraphs_generated_{time_now}.jsonl")
    merged_path = os.path.join(out_dir, f"metagraphs_merged_{time_now}.jsonl")

    n_gen = 0
    n_merged = 0

    # Use append mode for accumulating multiple experiments
    with open(gen_path, 'a', encoding='utf-8') as fg, open(merged_path, 'a', encoding='utf-8') as fm:
        # Traverse structure grouped by size
        for size_k, lst in (final_metagraphs or {}).items():
            for mg in (lst or []):
                # Deep copy and clean to serializable objects
                try:
                    mg_out = {
                        'size': int(getattr(mg.get('adjacency_matrix'), 'shape', [size_k, size_k])[0]) if isinstance(mg, dict) else int(size_k),
                        'origin': str(mg.get('origin', 'generated')),
                        'explains': mg.get('explains', mg.get('rel_head')),
                        'anchor': _to_jsonable(mg.get('anchor')),
                        'rel_to_idx': _to_jsonable(mg.get('rel_to_idx', {})),
                        'scores': _to_jsonable(mg.get('scores', {
                            'support': mg.get('support', 0),
                            'confidence': mg.get('confidence', 0.0),
                            'coverage': mg.get('coverage', 0.0),
                            'pca_confidence': mg.get('pca_confidence', 0.0),
                            'quality_score': mg.get('quality_score', 0.0),
                        })),
                        'adjacency_matrix': _to_jsonable(mg.get('adjacency_matrix')),
                    }
                except Exception:
                    # Worst case - degrade to string
                    mg_out = {'origin': str(mg.get('origin', 'generated')), 'raw': str(mg)}

                line = json.dumps(mg_out, ensure_ascii=False)
                if mg_out.get('origin') == 'merged':
                    fm.write(line + "\n")
                    n_merged += 1
                else:
                    fg.write(line + "\n")
                    n_gen += 1

    # Write a summary for quick viewing
    summary = {
        'dataset': ds,
        'timestamp': datetime.now().isoformat(timespec='seconds'),
        'counts': {'generated': n_gen, 'merged': n_merged},
        'paths': {'generated': gen_path, 'merged': merged_path}
    }
    with open(os.path.join(out_dir, f'summary_{time_now}.json'), 'w', encoding='utf-8') as fsum:
        json.dump(summary, fsum, ensure_ascii=False, indent=2)
    try:
        print(f"Saved metagraphs to {out_dir}: generated={n_gen}, merged={n_merged}")
    except Exception:
        pass


def plot_training_progress(metrics_history, dataset_name: str = None, save_dir="output", rl_start_index: int = None):
    """Plot RL training progress and save per-dataset file with timestamp.

    Args:
      metrics_history: list in rl_trainer.metrics_history format
      dataset_name: Optional dataset name, if None try to get from environment variable or use 'unknown'
      save_dir: Output root directory (subdirectory will be created by dataset_name)
    """
    if not metrics_history:
        return

    # Try to get friendly name from passed dataset_name
    ds_name = dataset_name or "unknown"
    # sanitize name
    ds_name = str(ds_name).replace(" ", "_").replace("/", "_")

    # Build output path with timestamp
    timestamp = datetime.now().strftime("%m%d_%H%M")
    out_dir = os.path.join(save_dir, ds_name)
    os.makedirs(out_dir, exist_ok=True)
    save_path = os.path.join(out_dir, f"training_{ds_name}_{timestamp}.png")

    # Prepare data
    iterations = [item[0] for item in metrics_history]
    mrr_values = [item[1][0] for item in metrics_history]
    hit1_values = [item[1][1] for item in metrics_history]
    hit10_values = [item[1][2] for item in metrics_history]
    # Safe access to prevent errors when extended metrics don't exist
    mrr_p_values = [item[1][3] if len(item[1]) > 3 else 0.0 for item in metrics_history]
    hit1_p_values = [item[1][4] if len(item[1]) > 4 else 0.0 for item in metrics_history]
    hit10_p_values = [item[1][5] if len(item[1]) > 5 else 0.0 for item in metrics_history]

    # Create subplots
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    fig.suptitle(f'Training on {ds_name}', fontsize=16, fontweight='bold')

    metrics = [
        (mrr_values, 'MRR', axes[0, 0]),
        (hit1_values, 'Hits@1', axes[0, 1]),
        (hit10_values, 'Hits@10', axes[0, 2]),
        (mrr_p_values, 'MRR Plus', axes[1, 0]),
        (hit1_p_values, 'Hits@1 Plus', axes[1, 1]),
        (hit10_p_values, 'Hits@10 Plus', axes[1, 2])
    ]

    for values, metric_name, ax in metrics:
        ax.plot(range(len(values)), values, 'b-o', linewidth=2, markersize=6)
        ax.set_title(metric_name, fontsize=12, fontweight='bold')
        ax.set_xlabel('Training Stage', fontsize=10)
        ax.set_ylabel('Score', fontsize=10)
        ax.grid(True, alpha=0.3)

        # If RL start index provided, draw a vertical line annotation
        if isinstance(rl_start_index, int) and rl_start_index is not None and rl_start_index >= 0:
            ax.axvline(x=rl_start_index, color='orange', linestyle='--', linewidth=2, label='RL Start')

        # Control x-axis tick display density: show no more than 10 labels
        n_iters = len(iterations)
        if n_iters <= 10:
            step = 1
        else:
            step = max(1, n_iters // 10)

        # Build ticks/labels to display
        tick_positions = list(range(0, n_iters, step))
        if tick_positions[-1] != n_iters - 1:
            tick_positions.append(n_iters - 1)

        # Labels: if iterations elements are parseable numbers or strings, show concise version
        labels = []
        for pos in tick_positions:
            it = iterations[pos]
            # If in format like 'Iteration_1' or 'Iteration 1', try to extract number
            lab = str(it)
            try:
                # Get the last integer part (if exists)
                num = int(lab.split('_')[-1]) if ('_' in lab) else int(lab)
                labels.append(str(num))
            except Exception:
                # Fallback to original string, truncate if too long
                lab_s = lab if len(lab) <= 12 else lab[:12] + '...'
                labels.append(lab_s)

        ax.set_xticks(tick_positions)
        ax.set_xticklabels(labels, rotation=45, fontsize=8)

        # Annotate best point (maximum across all values)
        if len(values) > 0:
            max_idx = int(np.argmax(values))
            max_value = values[max_idx]
            # Only annotate when point is visible (ensure x-tick contains or is near that point)
            ax.annotate(f'Best: {max_value:.4f}',
                        xy=(max_idx, max_value),
                        xytext=(max_idx, max_value + 0.01),
                        arrowprops=dict(arrowstyle='->', color='red'),
                        fontsize=9, color='red', weight='bold')

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()

    if hasattr(print, "__call__"):
        print(f"Training progress plot saved to {save_path}")


def _plot_loss_curve(loss_history, dataset_name: str = None, save_dir: str = "output", rl_start_index: int = None):
    """Plot loss history curve and save as pdf."""
    try:
        if not loss_history:
            return None
        ds_name = dataset_name or "unknown"
        ds_name = str(ds_name).replace(" ", "_").replace("/", "_")
        timestamp = datetime.now().strftime("%m%d_%H%M")
        out_dir = os.path.join(save_dir, ds_name)
        os.makedirs(out_dir, exist_ok=True)
        save_path = os.path.join(out_dir, f"loss_{ds_name}_{timestamp}.pdf")

        import numpy as _np
        xs = list(range(len(loss_history)))
        ys = [float(x) for x in loss_history]

        plt.figure(figsize=(10, 4))
        plt.plot(xs, ys, '-o', color='tab:blue')
        plt.title(f'Loss History - {ds_name}')
        plt.xlabel('Iteration')
        plt.ylabel('Loss')
        plt.grid(True, alpha=0.3)

        if isinstance(rl_start_index, int) and rl_start_index is not None and rl_start_index >= 0:
            plt.axvline(x=rl_start_index, color='orange', linestyle='--', linewidth=2, label='RL Start')
            plt.legend()

        plt.tight_layout()
        plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        try:
            print(f"Loss plot saved to {save_path}")
        except Exception:
            pass
        return save_path
    except Exception:
        return None


def export_metagraphs_as_readable_rules(final_metagraphs: dict, dataset_name: str, idx2rel: dict, base_dir: str = "metagraph") -> str:
    """Export final metagraphs to readable rule format (dict with five fields), write to JSONL.

    Output fields:
    - explains: explained relation name
    - origins: metagraph origin (merge | generate | degenerate | unknown)
    - Adj: locally remapped relation ids within this rule (0..K-1), others as -1
    - rel_id_dict: {local_rel_id(int): KG relation name(str)}
    - Score: {support, confidence, coverage, pca-confidence}

    Returns: path of written JSONL file
    """
    ds = str(dataset_name or "unknown").replace(" ", "_").replace("/", "_")
    out_dir = os.path.join(base_dir, ds)
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%m%d_%H%M")
    out_path = os.path.join(out_dir, f"readable_rules_{ts}.jsonl")

    # Fallback mapping
    idx2rel = idx2rel or {}

    def _origin_norm(origin_val: str) -> str:
        ov = (origin_val or '').lower()
        if ov.startswith('merge') or ov == 'merged':
            return 'merge'
        if ov.startswith('gen') or ov == 'generated':
            return 'generate'
        if ov.startswith('degen') or ov == 'degenerated':
            return 'degenerate'
        return 'unknown'

    def _remap_adj_to_local_ids(A_np):
        # Extract used global rel ids and do local 0..K-1 remapping
        import numpy as _np
        A = _np.asarray(A_np)
        used = sorted({int(x) for x in A.ravel().tolist() if int(x) >= 0})
        old2new = {rid: i for i, rid in enumerate(used)}
        if len(used) == 0:
            return A.tolist(), {}
        B = _np.full_like(A, fill_value=-1)
        for i in range(A.shape[0]):
            for j in range(A.shape[1]):
                v = int(A[i, j])
                if v >= 0:
                    B[i, j] = int(old2new.get(v, -1))
        rel_id_dict = {int(new_id): str(idx2rel.get(int(old_id), str(int(old_id)))) for old_id, new_id in old2new.items()}
        return B.tolist(), rel_id_dict

    written = 0
    with open(out_path, 'a', encoding='utf-8') as f:
        # Support {size:[mg,...]} or {rel:[mg,...]}
        if final_metagraphs and isinstance(next(iter(final_metagraphs.keys())), int):
            mg_iter = []
            for _, lst in (final_metagraphs or {}).items():
                mg_iter.extend(lst or [])
        else:
            mg_iter = []
            for _, lst in (final_metagraphs or {}).items():
                mg_iter.extend(lst or [])

        for mg in (mg_iter or []):
            A = mg.get('adjacency_matrix')
            explains = mg.get('explains') or mg.get('rel_head')
            if A is None or explains is None:
                continue
            try:
                Adj, rel_id_dict = _remap_adj_to_local_ids(A)
            except Exception:
                # Degrade to direct pass-through
                try:
                    Adj = (A.tolist() if hasattr(A, 'tolist') else list(A))
                except Exception:
                    Adj = A
                rel_id_dict = {}

            rec = {
                'explains': explains,
                'origins': _origin_norm(mg.get('origin')),
                'anchor': _to_jsonable(mg.get('anchor')),
                'Adj': Adj,
                'rel_id_dict': rel_id_dict,
                'Score': {
                    'support': float(mg.get('support', 0.0) or 0.0),
                    'confidence': float(mg.get('confidence', mg.get('conf', 0.0)) or 0.0),
                    'coverage': float(mg.get('coverage', mg.get('cov', 0.0)) or 0.0),
                    'pca-confidence': float(mg.get('pca_confidence', 0.0) or 0.0)
                }
            }
            try:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
            except Exception:
                continue

    try:
        print(f"Exported {written} readable rules to {out_path}")
    except Exception:
        pass
    return out_path


def get_logger(log_dir):
    logger = logging.getLogger()
    logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter('%(asctime)s: [ %(message)s ]', '%m/%d/%Y %I-%M-%S %p')
    console = logging.StreamHandler()
    console.setFormatter(fmt); logger.addHandler(console)
    logfile = logging.FileHandler(log_dir, 'w')
    logfile.setFormatter(fmt); logger.addHandler(logfile)
    return logger

def parse_triple(triples, head_mode=True):
    # [h,r,t] format can be read directly
    # ["h,r,t"] format needs conversion
    if head_mode:
        if len(triples)==1 :
            h, r, t = triples[0].split()
        elif type(triples) == list:
            h, r, t = triples
        else:
            h, r, t = triples.split("\t")
    else:
        t, r, h = triples
    return h, r, t

def _env_flag(name: str, default: bool = False) -> bool:
    v = os.getenv(name, None)
    if v is None:
        return default
    v = str(v).strip().lower()
    return v in ("1", "true", "yes", "y", "on")

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.deterministic = True
    torch.cuda.manual_seed_all(seed)
    torch.manual_seed(seed)

def set_configure():
    args = get_configs()
    args.path = os.path.join(args.path, datetime.now().strftime("%Y-%m-%d %H-%M-%S.%f"))
    os.makedirs(args.path)
    args.logger = get_logger(os.path.join(args.path,'log.txt'))
    set_seed(args.seed)
    if not hasattr(args, "use_gpu_eval"):
        args.use_gpu_eval = _env_flag("DIFFKG_USE_GPU_EVAL", default=False)
    if not hasattr(args, "use_gpu_pred"):
        args.use_gpu_pred = _env_flag("DIFFKG_USE_GPU_PRED", default=False)
    for k, v in sorted(vars(args).items()):
        args.logger.info(f"  {k}: {v}")
    return args

def load_txt(input_dir, merge_list=False):
    ans = [line for line in csv.reader(open(input_dir, 'r', encoding='UTF-8'), delimiter='\t') if len(line)]
    if merge_list:
        ans = list(chain.from_iterable(ans))
    return ans

