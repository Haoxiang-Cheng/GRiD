import torch
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict
from tqdm import tqdm
import time
import copy
import os
import hashlib
import random
import json
from typing import List, Dict, Any
from metagraph_diffusion import has_community_structure

from utils import _plot_loss_curve, origize_by_size 


class ReinforcementLearningTrainer:
    """
    Reinforcement learning trainer for training diffusion model via 'supervised pretraining + RL fine-tuning' two-stage paradigm.
    """
    
    def __init__(self, diffusion, evaluator, predictor, logger=None, args=None, data=None):
        self.diffusion = diffusion
        self.evaluator = evaluator
        self.predictor = predictor
        self.logger = logger
        self.args = args
        self.data = data
        self.rule_manager = None  # Assigned at training entry
        self.training_metagraphs = None

        #SL 
        self.sup_epochs = args.sup_epochs
        self.sup_eval_every = int(getattr(args, 'supervised_eval_every', 1))
        self.eval_pred_num = int(getattr(args, 'pred_num_eval', 50))
        
        # RL exploration and update hyperparameters
        self.rl_epochs = args.rl_epochs
        self.quality_threshold = args.quality_threshold
        self.rl_max_heads_per_iter = int(getattr(args, 'rl_max_heads_per_iter', 20))
        self.rl_max_gen_per_iter = int(getattr(args, 'rl_max_gen_per_iter', 600))
        self.rl_use_reward_baseline = bool(getattr(args, 'rl_use_reward_baseline', True))
        self.rl_baseline_ema_beta = float(getattr(args, 'rl_baseline_ema_beta', 0.9))
        self.rl_advantage_standardize = bool(getattr(args, 'rl_advantage_standardize', True))
        self.rl_advantage_clip = args.rl_advantage_clip 
        
        # Recording and caching
        self.metrics_history = []
        self.best_metrics = (0, 0, 0, 0, 0, 0)
        self.loss_history = []
        self.metagraph_eval_cache = {}
        self._reward_baseline = None
        self._rl_start_index = None
        self._iter_idx = 0
        
        self.avg_rl_time = 0.0

    def _aggregate_scores(self, vals, mode="mean"):
        if not vals:
            return 0.0
        arr = np.array(list(vals), dtype=float)
        if mode == "sum":
            return float(np.sum(arr))
        if mode == "max":
            return float(np.max(arr))
        if mode == "median":
            return float(np.median(arr))
        return float(np.mean(arr))

    def compute_rl_reward(self, generated_metagraphs):
        """Calculate reward for each graph based on generated metagraph list, return reward list and summary value."""
        if not generated_metagraphs:
            return [], 0.0

        rewards: List[float] = []
        # Reward source fixed to metagraph's own quality score
        for mg in generated_metagraphs:
            support, confidence, coverage, pca_conf = mg['score']
            A = mg.get('adjacency_matrix')
            # 1. Functional Reward
            functional_reward = 0.0
            if support > 0:
                smooth_support = np.log1p(support)
                # Use epsilon to avoid zero product
                functional_reward = (smooth_support * (confidence + 1e-6) * (coverage + 1e-6) * (pca_conf + 1e-6)) ** (1/4)

            # 2. Structural Reward/Penalty
            structure_penalty = 0.0
            # Use existing community detection function for penalty
            if has_community_structure(A): # Assuming already imported from metagraph_diffusion.py
                structure_penalty = -0.2 # Give clear negative feedback

            # Simple connectivity reward (can implement a more complex version)
            connectivity_reward = 0.1 if (A >= 0).sum() > (A.shape[0] - 1) else 0.0
            quality_score = 0.8 * functional_reward + 0.2 * (structure_penalty + connectivity_reward)
            rewards.append(quality_score)

        summary = self._aggregate_scores(rewards, "mean") if rewards else 0.0
        return rewards, summary
    
    def generate_and_evaluate_metagraphs(self, rel: str, num_samples: int) -> List[Dict]:
        """Generate and evaluate metagraphs for specified relation, return high-quality metagraph list."""
        try:
            # 1. Generate metagraphs from Diffusion model
            initial_generated_metagraphs, initial_trajectories = self.diffusion.generate_for_relation(
                head_rel_name=rel,
                num_samples=num_samples, 
                quality_threshold=self.quality_threshold
            )
            
            # 2. Evaluate each metagraph and filter
            kept_metagraphs = []
            kept_trajectories = []
            for i, metagraph in enumerate(initial_generated_metagraphs):
                A = metagraph.get('adjacency_matrix')
                if A is None:
                    continue

                # Calculate a stable hash key for caching using metagraph structure
                try:
                    a_bytes = np.asarray(A).tobytes()
                    rel_to_idx_bytes = str(sorted(metagraph.get('rel_to_idx', {}).items())).encode('utf-8')
                    key_src = (str(rel).encode('utf-8'), a_bytes, rel_to_idx_bytes)
                    key = hashlib.sha1(b'|'.join(key_src)).hexdigest()
                except Exception:
                    continue # Skip if cannot generate key

                # If result in cache, reuse directly
                if key in self.metagraph_eval_cache:
                    support, confidence, coverage, pca_conf = self.metagraph_eval_cache[key]
                else:
                    try:
                        support, confidence, coverage, pca_conf = self.evaluator.evaluate_metagraph(
                            metagraph['adjacency_matrix'], rel, metagraph.get('rel_to_idx', {})
                        )
                        self.metagraph_eval_cache[key] = (support, confidence, coverage, pca_conf)
                    except Exception as e:
                        if self.logger:
                            self.logger.warning(f"Failed to evaluate metagraph for rel '{rel}': {e}. Skipping.")
                        continue
                
                # Only metagraphs with support are considered valid
                # if support == 0:
                #     continue

                metagraph['score'] = (support, confidence, coverage, pca_conf)
                kept_metagraphs.append(metagraph)
                kept_trajectories.append(initial_trajectories[i])

            return kept_metagraphs, kept_trajectories
            
        except Exception as e:
            if self.logger:
                self.logger.warning(f"An error occurred in generate_and_evaluate_metagraphs for rel '{rel}': {e}")
            return []

    def rl_fine_tuning(self, training_metagraphs: Dict[int, List[Dict]]):
        """
        Execute reinforcement learning fine-tuning phase.
        """
        if self.logger:
            self.logger.info(f"--- Stage 2: Reinforcement Learning Fine-tuning for {self.rl_epochs} iterations ---")
        self._rl_start_index = len(self.metrics_history)
        self.metrics_history.append(('RL_Start', self.best_metrics))

        total_rl_time = 0.0

        for iteration in range(self.rl_epochs):
            iter_start_time = time.time()
            self._iter_idx = iteration
            if self.logger:
                self.logger.info(f"RL Iteration {iteration + 1}/{self.rl_epochs}")

            # 1. Select a batch of relations for exploration
            head_pool = list(getattr(self.data, 'heads', [])) or list(training_metagraphs.keys())
            sample_num = min(len(head_pool)//2+1 , self.rl_max_heads_per_iter)
            head_selected = random.sample(head_pool, min(len(head_pool), sample_num))
            
            batch_generated = []
            batch_trajectories = []

            for head in tqdm(head_selected, desc=f"Iter {iteration+1}: Generating for {len(head_selected)} relations"):
                # Generate 20 candidates per relation
                new_mgs, new_trajs = self.generate_and_evaluate_metagraphs(rel=head, num_samples=30)
                if new_mgs:
                    batch_generated.extend(new_mgs)
                    batch_trajectories.extend(new_trajs)

                if len(batch_generated) >= self.rl_max_gen_per_iter:
                    batch_generated = batch_generated[:self.rl_max_gen_per_iter]
                    batch_trajectories = batch_trajectories[:self.rl_max_gen_per_iter]
                    if self.logger:
                        self.logger.info(f"Reached generation limit ({self.rl_max_gen_per_iter}), stopping for this iteration.")
                    break
            
            # 3. Calculate rewards
            rewards, reward_summary = self.compute_rl_reward(batch_generated)

            # 4. Policy Update
            loss_val = 0.0
            if rewards:
                loss_val = self.update_diffusion_with_reward(rewards,batch_trajectories)
            self.loss_history.append(loss_val)

            # 5. Add high-quality generation results to training set
            num_added = 0
            generated_by_size = origize_by_size(batch_generated)
            for size, mgs in generated_by_size.items():
                high_quality_mgs = [mg for mg in mgs if mg.get('scores', {}).get('support', 0) > 0]
                if size not in training_metagraphs:
                    training_metagraphs[size] = []
                training_metagraphs[size].extend(high_quality_mgs)
                num_added += len(high_quality_mgs)

            # 6. Evaluate and record current performance
            current_metrics = self.evaluate_current_performance(training_metagraphs)
            self.metrics_history.append((f'RL_Iter_{iteration + 1}', current_metrics))
            if current_metrics[0] > self.best_metrics[0]:
                self.best_metrics = current_metrics

            iter_end_time = time.time()
            iter_duration = iter_end_time - iter_start_time
            total_rl_time += iter_duration

            if self.logger:
                self.logger.info(f"Iter {iteration+1}: Added {num_added} MG | Avg Reward {reward_summary:.4f} | "
                                 f"Policy Loss {loss_val:.4f} | MRR {current_metrics[0]:.4f} | Best MRR {self.best_metrics[0]:.4f} | Time {iter_duration:.4f}s")

        if self.rl_epochs > 0:
            avg_rl_time = total_rl_time / self.rl_epochs
            self.avg_rl_time = avg_rl_time
            if self.logger:
                self.logger.info(f"Average RL time per epoch: {avg_rl_time:.4f}s")

        if self.logger:
            self.logger.info(f"RL training finished. Best Metagraph MRR achieved: {self.best_metrics[0]:.4f}")
        self.logger.info("RL Loss History: " + ", ".join([f"{loss:.4f}" for loss in self.loss_history]))
        return training_metagraphs

    def update_diffusion_with_reward(self, rewards: List[float], trajectories: List[Dict[str, torch.Tensor]]) -> float:
        """Call diffusion model's policy update method and return loss value."""
        if not rewards:
            return 0.0

        effective_rewards = np.array(rewards, dtype=np.float32)
        
        # Use baseline to reduce reward variance
        if self.rl_use_reward_baseline:
            reward_mean = np.mean(effective_rewards)
            if self._reward_baseline is None:
                self._reward_baseline = reward_mean
            advantages = effective_rewards - self._reward_baseline
            # Update baseline
            self._reward_baseline = self.rl_baseline_ema_beta * self._reward_baseline + (1.0 - self.rl_baseline_ema_beta) * reward_mean
            effective_rewards = advantages

        # Standardize advantages
        if self.rl_advantage_standardize:
            mean = np.mean(effective_rewards)
            std = np.std(effective_rewards)
            effective_rewards = (effective_rewards - mean) / (std + 1e-8)

        # Clip advantages
        if self.rl_advantage_clip is not None and self.rl_advantage_clip > 0:
            clip_val = float(self.rl_advantage_clip)
            effective_rewards = np.clip(effective_rewards, -clip_val, clip_val)

        try:
            entropy_coef = float(getattr(self.args, 'rl_entropy_coef', 0.0))
            loss_val = self.diffusion.apply_policy_update(
                rewards=effective_rewards.tolist(), 
                trajectories=trajectories,
                entropy_coef=entropy_coef
            )
            return loss_val if loss_val is not None else 0.0
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to apply policy update to diffusion model: {e}")
            return 0.0

    def evaluate_current_performance(self, metagraphs):
        """Evaluate current metagraph set's performance on KGC task."""
        try:
            mrr, hit1, hit10, mrr_p, hit1_p, hit10_p, _ = self.predictor.KGC_metagraph(
                metagraphs, eval=True, pred_num=self.eval_pred_num
            )
            return (mrr, hit1, hit10, mrr_p, hit1_p, hit10_p)
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Metagraph evaluation failed during training: {e}")
            return (0, 0, 0, 0, 0, 0)

    def plot_loss_history(self, dataset_name: str = None, save_dir: str = "output"):
        """Plot and save loss history during RL training."""
        try:
            if not self.loss_history:
                return None
            path = _plot_loss_curve(
                self.loss_history, 
                dataset_name=dataset_name, 
                save_dir=save_dir, 
                rl_start_index=self._rl_start_index
            )
            if self.logger:
                self.logger.info(f"RL loss curve saved to {path}")
            return path
        except Exception as e:
            if self.logger:
                self.logger.warning(f"Failed to plot loss history: {e}")
            return None
    
    def generate_final_metagraphs(self, rules):
        """
        After training, generate final metagraph set for all relations.
        First merge metagraphs accumulated during training, then generate new ones as needed to reach target count.
        """
        if self.logger:
            self.logger.info("Starting final metagraph generation...")

        final_by_size = defaultdict(list)
        existing_keys = set()

        def _mg_key(rel, A, rel_to_idx):
            try:
                a_bytes = np.asarray(A).tobytes()
                rti_bytes = str(sorted((rel_to_idx or {}).items())).encode('utf-8')
                return hashlib.sha1(b'|'.join([str(rel).encode('utf-8'), a_bytes, rti_bytes])).hexdigest()
            except Exception as e :
                if self.logger: 
                    self.logger.error(f"Failed to generate key for mg: {e}")
                return None

        # 1. Merge all metagraphs accumulated during training
        training_count = 0
        if self.training_metagraphs:
            for size, mgs in self.training_metagraphs.items():
                for mg in mgs:
                    rel = mg.get('explains')
                    A = mg.get('adjacency_matrix')
                    if rel is None or A is None:
                        continue
                    key = _mg_key(rel, A, mg.get('rel_to_idx'))
                    if key and key not in existing_keys:
                        final_by_size[size].append(mg)
                        existing_keys.add(key)
                        training_count += 1
        if self.logger:
            self.logger.info(f"Merged {training_count} unique metagraphs from the training process.")

        # 2. Generate new metagraphs for each relation as needed
        rules_per_rel = {rel: len(bodies) for rel, bodies in rules.items()}
        total_generated = 0
        for rel, rule_count in rules_per_rel.items():
            if rule_count == 0:
                continue
            
            # Generate at most 20 per relation
            num_to_generate = 20
            if self.logger:
                self.logger.info(f"Generating up to {num_to_generate} new metagraphs for relation '{rel}'...")
            
            # Use generate_and_evaluate_metagraphs for generation and evaluation
            # Increase request count appropriately to compensate for filtered ones
            new_mgs,_ = self.generate_and_evaluate_metagraphs(rel, num_samples=int(num_to_generate * 1.5))
            
            collected_count = 0
            if new_mgs is None: continue
            for mg  in new_mgs:
                if collected_count >= num_to_generate:
                    break
                key = _mg_key(rel, mg['adjacency_matrix'], mg.get('rel_to_idx'))
                if key and key not in existing_keys:
                    size = mg['adjacency_matrix'].shape[0]
                    final_by_size[size].append(mg)
                    existing_keys.add(key)
                    collected_count += 1
            
            total_generated += collected_count
            if self.logger:
                self.logger.info(f"Collected {collected_count} new unique metagraphs for relation '{rel}'.")

        total_final = sum(len(v) for v in final_by_size.values())
        if self.logger:
            self.logger.info(f"Final generation complete. Total metagraphs: {total_final} "
                             f"(merged: {training_count}, newly generated: {total_generated}).")
            size_stats = {k: len(v) for k, v in final_by_size.items()}
            self.logger.info(f"Final metagraph size distribution: {size_stats}")

        return final_by_size

    def train(self, initial_metagraphs, rule_manager=None):
        """
        Execute two-stage training: first supervised learning, then reinforcement learning.
        """
        self.logger.info("Starting two-stage training for diffusion model...")

        training_metagraphs = copy.deepcopy(initial_metagraphs)
        self.rule_manager = rule_manager

        # Evaluate initial performance
        initial_metrics = self.evaluate_current_performance(training_metagraphs)
        self.metrics_history.append(('Initial', initial_metrics))
        self.best_metrics = initial_metrics

        # --- Phase 1: Supervised Pretraining ---
        self.logger.info(f"--- Stage 1: Supervised Pre-training for {self.sup_epochs} epochs ---")
        supervise_loss = self.diffusion.supervised_training(
                    scored_metagraphs=training_metagraphs,  
                    epochs=self.sup_epochs 
                )
        self.metrics_history.append(('Supervised', supervise_loss))

        # --- Phase 2: Reinforcement Learning Fine-tuning ---
        self.training_metagraphs = self.rl_fine_tuning(training_metagraphs)

        # Save training curve plot
        output_dir = os.path.join("Output/RL/", self.args.dataset)
        self.plot_loss_history(self.args.dataset, output_dir)

