from collections import defaultdict
import gc
import os
import time

import numpy as np
import torch
from tqdm import tqdm

from data import Dataset
from evaluator import MetaGraphEvaluator
from metagraph_diffusion import MetagraphDiffusion
from prediction import Prediction
from RL import ReinforcementLearningTrainer
from rule import RuleManager
from utils import set_configure, set_seed


def _group_metagraphs_by_relation(metagraphs):
    grouped = defaultdict(list)
    for _, items in (metagraphs or {}).items():
        for mg in items:
            rel = mg.get("explains") or mg.get("rel_head")
            if rel:
                grouped[rel].append(mg)
    return grouped


def evaluate_final(rule_manager, predictor, metagraphs_by_rel, logger, args):
    logger.info("Final KGC evaluation: combined chain-like and graph-like rules")
    mrr, hit1, hit10, num_eval = predictor.KGC_combined(
        rule_manager.rules,
        metagraphs_by_rel,
        alpha=args.alpha,
        pred_num=args.pred_num,
        rule_prediction_percentage=args.rule_prediction_percentage,
        eval=False,
        log_results=False,
    )
    logger.info(
        f"KGC Results - MRR {mrr:.4f}\t Hits@1 {hit1:.4f}\t "
        f"Hits@10 {hit10:.4f}\t Samples {num_eval}"
    )
    return {"mrr": mrr, "h1": hit1, "h10": hit10, "num_eval": num_eval}


def main():
    args = set_configure()
    metrics_storage = {
        "sl_time": [],
        "rl_time": [],
        "gen_time": [],
        "sampling_time": [],
        "total_time": [],
        "peak_memory": [],
        "combined_mrr": [],
        "combined_h1": [],
        "combined_h10": [],
    }

    n_runs = int(args.num_runs)
    run_seeds = args.run_seeds

    for run_idx in range(n_runs):
        args.logger.info(f"\n{'=' * 50}")
        args.logger.info(f"STARTING EXPERIMENT RUN {run_idx + 1}/{n_runs}")
        args.logger.info(f"{'=' * 50}\n")

        current_seed = run_seeds[run_idx]
        args.logger.info(f"Using seed: {current_seed}")
        set_seed(current_seed)
        program_start_time = time.time()

        data = Dataset(os.path.join(args.data_dir, args.dataset) + os.sep, args.logger)
        rule_manager = RuleManager(args, data)
        predictor = Prediction(args, data)
        heads = rule_manager.heads

        device = None
        if torch.cuda.is_available():
            device = torch.device(args.device)
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device=device)

        sampling_start_time = time.time()
        total_rules = 0
        filtered_rules = 0
        skipped_relations = 0

        for rel in tqdm(heads, desc="Sampling and loading rules"):
            if "inv_" not in rel:
                path_dict, _ = data.sample(rel, args.max_len, args.anchor_num, show_progress=False)
                if not path_dict:
                    skipped_relations += 1
                    continue
                num_filter, num_total = rule_manager.load_examples(rel, path_dict)
                total_rules += num_total
                filtered_rules += num_filter
            else:
                rule_manager.transform_inverse_rules(rel)
            predictor.switch_rel(rel)

        sampling_time = time.time() - sampling_start_time

        if total_rules:
            filter_ratio = round(filtered_rules / total_rules, 4) * 100
            args.logger.info(
                f"Dataset {args.dataset}: filtered {filtered_rules}/{total_rules} rules "
                f"({filter_ratio}%), {total_rules - filtered_rules} rules left."
            )
            if skipped_relations:
                args.logger.info(f"Skipped {skipped_relations} relations with no sampled paths.")
        else:
            args.logger.info(f"No candidate rules were sampled for dataset {args.dataset}.")

        evaluator = MetaGraphEvaluator(data)
        diffusion = MetagraphDiffusion(
            rdict=data.rdict,
            max_timesteps=args.time_steps,
            sample_timesteps=args.sample_timesteps,
            lr=args.lr,
            logger=args.logger,
            device=args.device,
        )

        initial_metagraphs = rule_manager.merge_rules_to_metagraphs(graph_num=args.graph_num)
        rl_trainer = ReinforcementLearningTrainer(
            diffusion, evaluator, predictor, args.logger, args, data
        )
        rl_trainer.train(initial_metagraphs, rule_manager)
        final_metagraphs = rl_trainer.generate_final_metagraphs(rule_manager.rules)
        final_metagraphs_by_rel = _group_metagraphs_by_relation(final_metagraphs)

        final_metrics = evaluate_final(
            rule_manager,
            predictor,
            final_metagraphs_by_rel,
            args.logger,
            args,
        )

        total_program_time = time.time() - program_start_time

        metrics_storage["sl_time"].append(diffusion.avg_sl_time)
        metrics_storage["rl_time"].append(rl_trainer.avg_rl_time)
        gen_time = (
            diffusion.total_gen_time / diffusion.total_gen_count * 100
            if diffusion.total_gen_count > 0
            else 0.0
        )
        metrics_storage["gen_time"].append(gen_time)
        metrics_storage["sampling_time"].append(sampling_time)
        metrics_storage["total_time"].append(total_program_time)

        peak_mem = 0.0
        if torch.cuda.is_available() and device is not None:
            peak_mem = torch.cuda.max_memory_allocated(device=device) / (1024 * 1024)
        metrics_storage["peak_memory"].append(peak_mem)

        metrics_storage["combined_mrr"].append(final_metrics["mrr"])
        metrics_storage["combined_h1"].append(final_metrics["h1"])
        metrics_storage["combined_h10"].append(final_metrics["h10"])

        args.logger.info("=" * 30)
        args.logger.info(f"Run {run_idx + 1} Statistics Summary")
        args.logger.info("=" * 30)
        args.logger.info(f"1. SL Average Time per Epoch: {diffusion.avg_sl_time:.4f}s")
        args.logger.info(f"2. RL Average Time per Epoch: {rl_trainer.avg_rl_time:.4f}s")
        args.logger.info(f"3. Generation Time per 100 Rules: {gen_time:.4f}s")
        args.logger.info(f"4. Sampling Time: {sampling_time:.4f}s")
        args.logger.info(f"5. Total Program Runtime: {total_program_time:.4f}s")
        args.logger.info(f"6. Peak GPU Memory Usage: {peak_mem:.2f} MB")
        args.logger.info("=" * 30)

        del (
            data,
            rule_manager,
            predictor,
            evaluator,
            diffusion,
            rl_trainer,
            initial_metagraphs,
            final_metagraphs,
        )
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    args.logger.info(f"\n{'=' * 50}")
    args.logger.info(f"FINAL STATISTICS OVER {n_runs} RUNS")
    args.logger.info(f"{'=' * 50}\n")

    def log_stat(name, values):
        args.logger.info(
            f"{name}: Mean = {np.mean(values):.4f}, "
            f"Variance = {np.var(values):.4f}, Std = {np.std(values):.4f}"
        )

    log_stat("SL Time", metrics_storage["sl_time"])
    log_stat("RL Time", metrics_storage["rl_time"])
    log_stat("Generation Time (per 100)", metrics_storage["gen_time"])
    log_stat("Sampling Time", metrics_storage["sampling_time"])
    log_stat("Total Runtime", metrics_storage["total_time"])
    log_stat("Peak GPU Memory (MB)", metrics_storage["peak_memory"])
    args.logger.info("-" * 30)
    args.logger.info("KGC Metrics")
    log_stat("MRR", metrics_storage["combined_mrr"])
    log_stat("Hits@1", metrics_storage["combined_h1"])
    log_stat("Hits@10", metrics_storage["combined_h10"])


if __name__ == "__main__":
    main()
