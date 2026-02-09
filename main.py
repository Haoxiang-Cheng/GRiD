from rule import RuleManager
from data import Dataset
from prediction import Prediction
from evaluator_new import MetaGraphEvaluator
from metagraph_diffusion import MetagraphDiffusion
from utils import set_configure, set_seed
from collections import defaultdict
import numpy as np
import matplotlib.pyplot as plt
from RL import ReinforcementLearningTrainer
import pandas as pd
import os
import time
import torch

def main():
    # Parse args once
    args = set_configure()
    
    # Metrics storage
    metrics_storage = {
        'sl_time': [], 'rl_time': [], 'gen_time': [], 'sampling_time': [], 'total_time': [], 'peak_memory': [],
        'chain_mrr': [], 'chain_h1': [], 'chain_h10': [],
        'graph_mrr': [], 'graph_h1': [], 'graph_h10': [],
        'combined_mrr': [], 'combined_h1': [], 'combined_h10': []
    }
    
    n_runs = 1
    
    for run_idx in range(n_runs):
        args.logger.info(f"\n{'='*50}")
        args.logger.info(f"STARTING EXPERIMENT RUN {run_idx + 1}/{n_runs}")
        args.logger.info(f"{'='*50}\n")
        
        # Set seed
        current_seed = args.seed + run_idx
        set_seed(current_seed)
        
        program_start_time = time.time()
        
        data = Dataset(f'dataset/{args.dataset}/', args.logger)
        rule_manager = RuleManager(args, data)
        predictor = Prediction(args, data)
        best_metrics_eval = defaultdict(list)
        best_rules_eval = defaultdict(list)
        heads = rule_manager.heads
        
        if torch.cuda.is_available():
            device = torch.device(args.device)
            torch.cuda.set_device(device)
            torch.cuda.reset_peak_memory_stats(device=device)

        sampling_start_time = time.time()
        total = 0; fliter = 0
        for i, rel in enumerate(heads):
            best_metrics_eval[rel] = (0,0,0,0,0,0,0)
            best_rules_eval[rel] = []
            if 'inv_' not in rel:
                path_dict, _ = data.sample(rel, args.max_len, args.anchor_num)
                if len(path_dict) == 0:
                    args.logger.info(f'For {rel}, no path found. Skip this relation.')
                    continue
                num_filter, num_total = rule_manager.load_examples(rel, path_dict)
                total += num_total ; fliter += num_filter
            else:
                rule_manager.transform_inverse_rules(rel)
            predictor.switch_rel(rel)
        sampling_end_time = time.time()
        sampling_time = sampling_end_time - sampling_start_time
            
        args.logger.info(f"Overall, For dataset {args.dataset}, {round(fliter/total,4)*100}% rules filtered, {total-fliter} rules left.")
        for head in heads:
            args.logger.info(f"For {head}, Rule Number: {len(rule_manager.rules[head])}")

        # Initialize evaluator and diffusion model
        evaluator = MetaGraphEvaluator(data)
        diffusion = MetagraphDiffusion(rdict=data.rdict,
                                        max_timesteps=args.time_steps,
                                        lr=args.lr,
                                        logger = args.logger,
                                        device=args.device)
        # Training phase
        initial_metagraphs = rule_manager.merge_rules_to_metagraphs(graph_num = args.graph_num)
        rl_trainer = ReinforcementLearningTrainer(diffusion, evaluator, predictor, args.logger, args, data)
        rl_trainer.train(initial_metagraphs, rule_manager)
        final_metagraphs = rl_trainer.generate_final_metagraphs(rule_manager.rules)
        
        # Reorganize metagraphs by relation for evaluation
        final_metagraphs_by_rel = defaultdict(list)
        for size, mgs in final_metagraphs.items():
            for mg in mgs:
                if 'explains' in mg:
                    final_metagraphs_by_rel[mg['explains']].append(mg)
                elif 'rel_head' in mg:
                    final_metagraphs_by_rel[mg['rel_head']].append(mg)
                    
        global_stats = evaluate_and_plot(rl_trainer, rule_manager, predictor, final_metagraphs_by_rel, args.logger,args.dataset, current_seed)

        program_end_time = time.time()
        total_program_time = program_end_time - program_start_time
        
        # Collect Metrics
        metrics_storage['sl_time'].append(diffusion.avg_sl_time)
        metrics_storage['rl_time'].append(rl_trainer.avg_rl_time)
        
        gen_time = (diffusion.total_gen_time / diffusion.total_gen_count) * 100 if diffusion.total_gen_count > 0 else 0
        metrics_storage['gen_time'].append(gen_time)
        
        metrics_storage['sampling_time'].append(sampling_time)
        metrics_storage['total_time'].append(total_program_time)
        
        peak_mem = 0
        if torch.cuda.is_available():
            peak_mem = torch.cuda.max_memory_allocated(device=device) / (1024 * 1024)
        metrics_storage['peak_memory'].append(peak_mem)
        
        # KGC Metrics (Raw)
        for method in ['chain', 'graph', 'combined']:
            metrics_storage[f'{method}_mrr'].append(global_stats[method]['mrr'])
            metrics_storage[f'{method}_h1'].append(global_stats[method]['h1'])
            metrics_storage[f'{method}_h10'].append(global_stats[method]['h10'])
        
        # Final Statistics Summary for this run
        args.logger.info("="*30)
        args.logger.info(f"Run {run_idx+1} Statistics Summary")
        args.logger.info("="*30)
        args.logger.info(f"1. SL Average Time per Epoch: {diffusion.avg_sl_time:.4f}s")
        args.logger.info(f"2. RL Average Time per Epoch: {rl_trainer.avg_rl_time:.4f}s")
        args.logger.info(f"3. Generation Time per 100 Rules: {gen_time:.4f}s")
        args.logger.info(f"4. Sampling Time: {sampling_time:.4f}s")
        args.logger.info(f"5. Total Program Runtime: {total_program_time:.4f}s")
        args.logger.info(f"6. Peak GPU Memory Usage: {peak_mem:.2f} MB")
        args.logger.info("="*30)
        
        # Clean up
        del data, rule_manager, predictor, evaluator, diffusion, rl_trainer, initial_metagraphs, final_metagraphs
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Calculate Statistics
    args.logger.info(f"\n{'='*50}")
    args.logger.info(f"FINAL STATISTICS OVER {n_runs} RUNS")
    args.logger.info(f"{'='*50}\n")
    
    def log_stat(name, values):
        mean = np.mean(values)
        var = np.var(values)
        std = np.std(values)
        args.logger.info(f"{name}: Mean = {mean:.4f}, Variance = {var:.4f}, Std = {std:.4f}")
        
    log_stat("SL Time", metrics_storage['sl_time'])
    log_stat("RL Time", metrics_storage['rl_time'])
    log_stat("Generation Time (per 100)", metrics_storage['gen_time'])
    log_stat("Sampling Time", metrics_storage['sampling_time'])
    log_stat("Total Runtime", metrics_storage['total_time'])
    log_stat("Peak GPU Memory (MB)", metrics_storage['peak_memory'])
    
    args.logger.info("-" * 30)
    args.logger.info("KGC Metrics (Raw)")
    for method in ['chain', 'graph', 'combined']:
        log_stat(f"{method.capitalize()} MRR", metrics_storage[f'{method}_mrr'])
        log_stat(f"{method.capitalize()} Hits@1", metrics_storage[f'{method}_h1'])
        log_stat(f"{method.capitalize()} Hits@10", metrics_storage[f'{method}_h10'])


def save_relation_analysis(output_dir, rel, metrics_chain, metrics_graph, metrics_combined, chain_rules, graph_rules):
    """
    Record detailed analysis results for a single relation to file.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Handle illegal characters in filename
    safe_rel = rel.replace('/', '_').replace('\\', '_')
    filename = os.path.join(output_dir, f"{safe_rel}_analysis.txt")
    
    with open(filename, "w", encoding='utf-8') as f:
        f.write(f"Analysis for Relation: {rel}\n")
        f.write("="*60 + "\n\n")
        
        # 1. Evaluation Results
        f.write("1. Evaluation Results (MRR / Hits@1 / Hits@10)\n")
        f.write("-" * 40 + "\n")
        
        def fmt_metrics(m):
            if not m: return "N/A"
            # m is (mrr, hit1, hit10, mrr_p, hit1_p, hit10_p, num_eval)
            base_str = f"MRR: {m[0]:.4f} | Hits@1: {m[1]:.4f} | Hits@10: {m[2]:.4f}"
            if len(m) > 6:
                base_str += f" | Num_Eval: {m[-1]}"
            return base_str

        f.write(f"Chain-Rule: {fmt_metrics(metrics_chain)}\n")
        f.write(f"Graph-Rule: {fmt_metrics(metrics_graph)}\n")
        f.write(f"Combined:   {fmt_metrics(metrics_combined)}\n")
        
        # Check if Graph/Combined is better
        c_mrr = metrics_chain[0] if metrics_chain else 0
        cb_mrr = metrics_combined[0] if metrics_combined else 0
        
        if cb_mrr > c_mrr:
            f.write("\n[CONCLUSION]: Combined model OUTPERFORMS Chain-only model.\n")
        elif cb_mrr < c_mrr:
            f.write("\n[CONCLUSION]: Combined model UNDERPERFORMS Chain-only model.\n")
        else:
            f.write("\n[CONCLUSION]: Combined model performs EQUALLY to Chain-only model.\n")
            
        f.write("\n")
        
        # 2. Top 10 Chain Rules
        f.write(f"2. Top 10 Chain-like Rules (Total: {len(chain_rules)})\n")
        f.write("-" * 40 + "\n")
        
        # Try to sort by confidence
        try:
            # Assuming rule is a dict with 'conf' or object with 'conf' attribute
            sorted_chain = sorted(chain_rules, key=lambda x: x['conf'] if isinstance(x, dict) else getattr(x, 'conf', 0), reverse=True)
        except:
            sorted_chain = chain_rules
            
        for i, r in enumerate(sorted_chain[:10]):
            f.write(f"Rank {i+1}: {r}\n")
        f.write("\n")

        # 3. Top 10 Graph Rules
        f.write(f"3. Top 10 Graph-like Rules (Total: {len(graph_rules)})\n")
        f.write("-" * 40 + "\n")
        
        def get_mg_score(mg):
            # Try to get PCA confidence or Confidence
            if 'scores' in mg and isinstance(mg['scores'], dict):
                return mg['scores'].get('pca_confidence', mg['scores'].get('confidence', 0))
            if 'score' in mg and isinstance(mg['score'], (list, tuple)) and len(mg['score']) >= 2:
                return mg['score'][1] # Confidence
            return 0

        try:
            sorted_graph = sorted(graph_rules, key=get_mg_score, reverse=True)
        except:
            sorted_graph = graph_rules

        for i, mg in enumerate(sorted_graph[:10]):
            score = get_mg_score(mg)
            f.write(f"Rank {i+1} (Score: {score:.4f}):\n")
            
            # Output Rel_to_Idx mapping
            f.write(f"  Rel_to_Idx: {mg.get('rel_to_idx', 'N/A')}\n")
            
            # Output adjacency matrix
            adj = mg.get('adjacency_matrix')
            if adj is not None:
                f.write(f"  Adjacency Matrix:\n{adj}\n")
            else:
                f.write("  Adjacency Matrix: None\n")
            
            # Output Anchor information
            anchor = mg.get('anchors')
            if anchor is not None:
                f.write(f"  Anchor: {anchor}\n")
            else:
                f.write("  Anchor: None\n")
                
            f.write("-" * 20 + "\n")


def evaluate_and_plot(rl_trainer, rule_manager, predictor, final_metagraphs, logger ,dataset_name, seed):
    """Final evaluation: rules / metagraphs / combined"""
    # plot_training_progress(rl_trainer.metrics_history, dataset_name=dataset_name, save_dir="output", rl_start_index=getattr(rl_trainer, '_rl_start_index', None))

    # Commenting out global evaluation to avoid OOM on large datasets like YAGO3-10
    logger.info("Final evaluation:")
    logger.info("1) Rules Only")
    try:
        predictor.KGC(rule_manager.rules, eval=False, pred_num=100)
    except Exception as e:
        logger.warning(f"Failed to evaluate rules only: {e}")
    
    logger.info("2) Metagraphs Only")
    try:
        predictor.KGC_metagraph(final_metagraphs, eval=False, pred_num=100)
    except Exception as e:
        logger.warning(f"Failed to evaluate metagraphs only: {e}")

    logger.info("3) Combined (Rules + Metagraphs)")
    try:    
        predictor.KGC_combined(rule_manager.rules, final_metagraphs, alpha=0.3, eval=False, pred_num=100)
    except Exception as e:
        logger.warning(f"Failed to evaluate combined (rules + metagraphs): {e}")

    per_relation_chain = {}
    per_relation_graph = {}
    per_relation_combined ={}
    
    # Accumulators for global weighted average
    global_stats = {
        'chain': {'mrr': 0, 'h1': 0, 'h10': 0, 'mrr_p': 0, 'h1_p': 0, 'h10_p': 0, 'total_eval': 0},
        'graph': {'mrr': 0, 'h1': 0, 'h10': 0, 'mrr_p': 0, 'h1_p': 0, 'h10_p': 0, 'total_eval': 0},
        'combined': {'mrr': 0, 'h1': 0, 'h10': 0, 'mrr_p': 0, 'h1_p': 0, 'h10_p': 0, 'total_eval': 0}
    }

    ################################ per relation evaluation ################################
    for rel in rule_manager.heads:
        logger.info(f"Evaluating relation: {rel}")
        logger.info("***********************************************************")
        
        # 1. Chain
        set_seed(seed)
        metrics_chain = predictor.KGC({rel: rule_manager.rules[rel]}, eval=False, pred_num=5000)
        per_relation_chain[rel] = metrics_chain
        # metrics_chain: (mrr, h1, h10, mrr_p, h1_p, h10_p, rule_cnt, num_eval) -> 8 values
        if len(metrics_chain) >= 7:
             num = metrics_chain[-1]
             global_stats['chain']['total_eval'] += num
             global_stats['chain']['mrr'] += metrics_chain[0] * num
             global_stats['chain']['h1'] += metrics_chain[1] * num
             global_stats['chain']['h10'] += metrics_chain[2] * num
             global_stats['chain']['mrr_p'] += metrics_chain[3] * num
             global_stats['chain']['h1_p'] += metrics_chain[4] * num
             global_stats['chain']['h10_p'] += metrics_chain[5] * num

        # 2. Graph
        set_seed(seed)
        # Ensure we pass the list of metagraphs for the specific relation
        # final_metagraphs is now expected to be by_rel
        rel_mgs = final_metagraphs.get(rel, [])
        metrics_graph = predictor.KGC_metagraph({rel: rel_mgs}, eval=False, pred_num=5000)
        per_relation_graph[rel] = metrics_graph
        if len(metrics_graph) >= 7:
             num = metrics_graph[-1]
             global_stats['graph']['total_eval'] += num
             global_stats['graph']['mrr'] += metrics_graph[0] * num
             global_stats['graph']['h1'] += metrics_graph[1] * num
             global_stats['graph']['h10'] += metrics_graph[2] * num
             global_stats['graph']['mrr_p'] += metrics_graph[3] * num
             global_stats['graph']['h1_p'] += metrics_graph[4] * num
             global_stats['graph']['h10_p'] += metrics_graph[5] * num
        
        # 3. Combined
        set_seed(seed)
        metrics_combined = predictor.KGC_combined({rel: rule_manager.rules[rel]}, {rel: rel_mgs}, alpha=0.5, eval=False, pred_num=5000)
        per_relation_combined[rel] = metrics_combined
        if len(metrics_combined) >= 7:
             num = metrics_combined[-1]
             global_stats['combined']['total_eval'] += num
             global_stats['combined']['mrr'] += metrics_combined[0] * num
             global_stats['combined']['h1'] += metrics_combined[1] * num
             global_stats['combined']['h10'] += metrics_combined[2] * num
             global_stats['combined']['mrr_p'] += metrics_combined[3] * num
             global_stats['combined']['h1_p'] += metrics_combined[4] * num
             global_stats['combined']['h10_p'] += metrics_combined[5] * num
        
        # Save detailed analysis for this relation
        save_relation_analysis(
            rl_trainer.args.path, 
            rel, 
            metrics_chain, 
            metrics_graph, 
            metrics_combined, 
            rule_manager.rules[rel], 
            rel_mgs
        )
        
        # Explicit GC to prevent OOM
        import gc
        gc.collect()

    # Calculate and Log Global Weighted Averages
    logger.info("===========================================================")
    logger.info("Global Weighted Average Results (Computed from Per-Relation)")
    logger.info("===========================================================")
    
    final_results = {}

    for method in ['chain', 'graph', 'combined']:
        stats = global_stats[method]
        total = stats['total_eval']
        if total > 0:
            mrr = stats['mrr'] / total
            h1 = stats['h1'] / total
            h10 = stats['h10'] / total
            mrr_p = stats['mrr_p'] / total
            h1_p = stats['h1_p'] / total
            h10_p = stats['h10_p'] / total
            
            logger.info(f"Method: {method.upper()} (Total Samples: {total})")
            logger.info(f"  Raw: MRR {mrr:.4f}\t Hits@1 {h1:.4f}\t Hits@10 {h10:.4f}")
            logger.info(f"  Plus: MRR {mrr_p:.4f}\t Hits@1 {h1_p:.4f}\t Hits@10 {h10_p:.4f}")
            
            final_results[method] = {
                'mrr': mrr, 'h1': h1, 'h10': h10,
                'mrr_p': mrr_p, 'h1_p': h1_p, 'h10_p': h10_p
            }
        else:
            logger.info(f"Method: {method.upper()} - No samples evaluated.")
            final_results[method] = {
                'mrr': 0.0, 'h1': 0.0, 'h10': 0.0,
                'mrr_p': 0.0, 'h1_p': 0.0, 'h10_p': 0.0
            }

    # print("per_relation_chain",per_relation_chain)
    # print("per_relation_graph",per_relation_graph)
    # print("per_relation_combined",per_relation_combined)
    
    analyze_and_visualize_results(
        per_relation_chain, 
        per_relation_graph, 
        per_relation_combined, 
        dataset_name=dataset_name,
        output_dir=rl_trainer.args.path
    )
    
    return final_results


def analyze_and_visualize_results(per_relation_chain, per_relation_graph, per_relation_combined, dataset_name, output_dir="output"):
    """
    Write evaluation results of each relation to Excel and plot MRR comparison bar chart.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # 1. Organize data into DataFrame
    data = []
    relations = sorted(list(per_relation_chain.keys()))

    for rel in relations:
        # Assume metrics is a tuple or list, typically in format (MRR, Hits@1, Hits@3, Hits@10, ...)
        # If metrics is a dict, modify value retrieval based on actual keys
        chain_metrics = per_relation_chain.get(rel, [0]*5)
        graph_metrics = per_relation_graph.get(rel, [0]*5)
        combined_metrics = per_relation_combined.get(rel, [0]*5)

        # Extract MRR (assumed to be 0th element) and Hits@1 (assumed to be 1st element)
        # If your metrics structure is different, adjust indices here
        chain_mrr = chain_metrics[0] if chain_metrics else 0
        graph_mrr = graph_metrics[0] if graph_metrics else 0
        combined_mrr = combined_metrics[0] if combined_metrics else 0

        data.append({
            "Relation": rel,
            "Chain_MRR": chain_mrr,
            "Graph_MRR": graph_mrr,
            "Combined_MRR": combined_mrr,
            # Can add more metrics as needed, e.g., Hits@1
            "Chain_Hits@1": chain_metrics[1] if chain_metrics else 0,
            "Graph_Hits@1": graph_metrics[1] if graph_metrics else 0,
            "Combined_Hits@1": combined_metrics[1] if combined_metrics else 0,
            "Chain_Hits@10": chain_metrics[2] if chain_metrics else 0,
            "Graph_Hits@10": graph_metrics[2] if graph_metrics else 0,
            "Combined_Hits@10": combined_metrics[2] if combined_metrics else 0
        })

    df = pd.DataFrame(data)

    # 2. Write to Excel
    excel_path = os.path.join(output_dir, f"{dataset_name}_per_relation_results.xlsx")
    try:
        df.to_excel(excel_path, index=False)
        print(f"Results saved to {excel_path}")
    except Exception as e:
        print(f"Failed to save Excel: {e}")
    
    epsilon = 1e-6
    df_plot = df[
        (df["Chain_MRR"] > epsilon) | 
        (df["Graph_MRR"] > epsilon) | 
        (df["Combined_MRR"] > epsilon)
    ].copy()


    # 3. Plot MRR comparison bar chart
    if df.empty:
        print("No data to plot.")
        return

    plt.figure(figsize=(15, 8))
    
    x = np.arange(len(df_plot["Relation"]))
    width = 0.25

    plt.bar(x - width, df_plot["Chain_MRR"], width, label='Chain (Rules)', color='skyblue')
    plt.bar(x, df_plot["Graph_MRR"], width, label='Graph (Metagraphs)', color='lightgreen')
    plt.bar(x + width, df_plot["Combined_MRR"], width, label='Combined', color='salmon')

    plt.xlabel('Relations')
    plt.ylabel('MRR')
    plt.title(f'MRR Comparison per Relation ({dataset_name})')
    plt.xticks(x, df_plot["Relation"], rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()

    plot_path = os.path.join(output_dir, f"{dataset_name}_mrr_comparison.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"Plot saved to {plot_path}")


if __name__ == "__main__":
    main()
    
   