import torch
import numpy as np
from collections import defaultdict
from tqdm import tqdm
import time
import copy
import hashlib
import random
from typing import List, Dict, Any

from utils import origize_by_size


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
        self.rl_rules_per_relation = int(getattr(args, 'rl_rules_per_relation', 20))
        self.generated_density_threshold = args.generated_density_threshold
        self.rl_max_heads_per_epoch = int(getattr(args, 'rl_max_heads_per_epoch', 20))
        self.rl_max_gen_per_epoch = int(getattr(args, 'rl_max_gen_per_epoch', 600))
        self.rl_use_reward_baseline = bool(getattr(args, 'rl_use_reward_baseline', True))
        self.rl_baseline_ema_beta = float(getattr(args, 'rl_baseline_ema_beta', 0.9))
        self.rl_advantage_standardize = bool(getattr(args, 'rl_advantage_standardize', True))
        self.rl_advantage_clip = args.rl_advantage_clip 
        
        # Recording and caching
        self.metrics_history = []
        self.loss_history = []
        self.metagraph_eval_cache = {}
        self.eval_dedup_stats = defaultdict(int)
        self._reward_baseline = None
        self._rl_start_index = None
        self._epoch_idx = 0
        
        self.avg_rl_time = 0.0

    def compute_rl_reward(self, generated_metagraphs):
   
        if not generated_metagraphs:
            return [], 0.0

        rewards: List[float] = []
        for mg in generated_metagraphs:
            support, confidence, coverage, pca_conf = mg['score']
            if support > 0:
                reward = (max(coverage, 0.0) * max(confidence, 0.0) * max(pca_conf, 0.0)) ** (1 / 3)
            else:
                reward = 0.0
            rewards.append(float(reward))

        summary = float(np.mean(rewards)) if rewards else 0.0
        return rewards, summary

    def _mg_key(self, rel, A, rel_to_idx):
        try:
            a_bytes = np.asarray(A).tobytes()
            rti_bytes = str(sorted((rel_to_idx or {}).items())).encode('utf-8')
            return hashlib.sha1(
                b'|'.join([str(rel).encode('utf-8'), a_bytes, rti_bytes])
            ).hexdigest()
        except Exception as e:
            if self.logger:
                self.logger.error(f"Failed to generate key for mg: {e}")
            return None

    def _evaluate_unique_metagraphs(self, rel: str, metagraphs: List[Dict]) -> Dict[str, int]:
        stats = {
            'generated': len(metagraphs),
            'unique': 0,
            'duplicates': 0,
            'cache_hits': 0,
            'evaluated': 0,
            'failed': 0,
            'invalid_key': 0,
        }

        key_to_indices = defaultdict(list)
        key_to_metagraph = {}
        for idx, metagraph in enumerate(metagraphs):
            A = metagraph.get('adjacency_matrix')
            if A is None:
                stats['invalid_key'] += 1
                continue

            key = self._mg_key(rel, A, metagraph.get('rel_to_idx'))
            if key is None:
                stats['invalid_key'] += 1
                continue

            key_to_indices[key].append(idx)
            key_to_metagraph.setdefault(key, metagraph)

        stats['unique'] = len(key_to_indices)
        stats['duplicates'] = max(0, stats['generated'] - stats['invalid_key'] - stats['unique'])

        for key, indices in key_to_indices.items():
            if key in self.metagraph_eval_cache:
                score = self.metagraph_eval_cache[key]
                stats['cache_hits'] += 1
            else:
                metagraph = key_to_metagraph[key]
                try:
                    score = self.evaluator.evaluate_metagraph(
                        metagraph['adjacency_matrix'],
                        rel,
                        metagraph.get('rel_to_idx', {}),
                        anchor=metagraph.get('anchors')
                    )
                    self.metagraph_eval_cache[key] = score
                    stats['evaluated'] += 1
                except Exception as e:
                    stats['failed'] += len(indices)
                    if self.logger:
                        self.logger.warning(f"Failed to evaluate metagraph for rel '{rel}': {e}. Skipping.")
                    continue

            for idx in indices:
                metagraphs[idx]['score'] = score

        return stats
    
    def generate_and_evaluate_metagraphs(self, rel: str, num_samples: int) -> List[Dict]:

        try:
            # 1. Generate metagraphs from Diffusion model
            initial_generated_metagraphs, initial_trajectories = self.diffusion.generate_for_relation(
                head_rel_name=rel,
                num_samples=num_samples, 
                density_threshold=self.generated_density_threshold
            )
            
            eval_stats = self._evaluate_unique_metagraphs(rel, initial_generated_metagraphs)
            for key, value in eval_stats.items():
                self.eval_dedup_stats[key] += value
            if self.logger and eval_stats['duplicates']:
                self.logger.debug(
                    f"Relation {rel}: generated {eval_stats['generated']} MG, "
                    f"unique {eval_stats['unique']}, duplicates {eval_stats['duplicates']}, "
                    f"cache hits {eval_stats['cache_hits']}, evaluated {eval_stats['evaluated']}"
                )

            kept_metagraphs = []
            kept_trajectories = []
            for i, metagraph in enumerate(initial_generated_metagraphs):
                if 'score' not in metagraph:
                    continue
                kept_metagraphs.append(metagraph)
                kept_trajectories.append(initial_trajectories[i])

            return kept_metagraphs, kept_trajectories
            
        except Exception as e:
            if self.logger:
                self.logger.warning(f"An error occurred in generate_and_evaluate_metagraphs for rel '{rel}': {e}")
            return [], []

    def rl_fine_tuning(self, training_metagraphs: Dict[int, List[Dict]]):

        if self.logger:
            self.logger.info(f"--- Stage 2: Reinforcement Learning Fine-tuning for {self.rl_epochs} epochs ---")
        self._rl_start_index = len(self.metrics_history)
        self.metrics_history.append(('RL_Start', None))

        total_rl_time = 0.0

        for epoch in range(self.rl_epochs):
            iter_start_time = time.time()
            self._epoch_idx = epoch
            epoch_dedup_start = dict(self.eval_dedup_stats)
            if self.logger:
                self.logger.info(f"RL Epoch {epoch + 1}/{self.rl_epochs}")

            head_pool = list(getattr(self.data, 'heads', [])) or list(training_metagraphs.keys())
            sample_num = min(len(head_pool)//2+1 , self.rl_max_heads_per_epoch)
            head_selected = random.sample(head_pool, min(len(head_pool), sample_num))
            
            batch_generated = []
            batch_trajectories = []

            for head in tqdm(head_selected, desc=f"Epoch {epoch+1}: Generating for {len(head_selected)} relations"):
                new_mgs, new_trajs = self.generate_and_evaluate_metagraphs(
                    rel=head,
                    num_samples=self.rl_rules_per_relation
                )
                if new_mgs:
                    batch_generated.extend(new_mgs)
                    batch_trajectories.extend(new_trajs)

                if len(batch_generated) >= self.rl_max_gen_per_epoch:
                    batch_generated = batch_generated[:self.rl_max_gen_per_epoch]
                    batch_trajectories = batch_trajectories[:self.rl_max_gen_per_epoch]
                    if self.logger:
                        self.logger.info(f"Reached generation limit ({self.rl_max_gen_per_epoch}), stopping for this epoch.")
                    break
            
            rewards, avg_reward = self.compute_rl_reward(batch_generated)

            loss_val = 0.0
            if rewards:
                loss_val = self.update_diffusion_with_reward(rewards,batch_trajectories)
            self.loss_history.append(loss_val)

            num_added = 0
            generated_by_size = origize_by_size(batch_generated)
            for size, mgs in generated_by_size.items():
                high_quality_mgs = [mg for mg in mgs if mg.get('score', (0,))[0] > 0]
                if size not in training_metagraphs:
                    training_metagraphs[size] = []
                training_metagraphs[size].extend(high_quality_mgs)
                num_added += len(high_quality_mgs)

            self.metrics_history.append((f'RL_Epoch_{epoch + 1}', {
                'added_metagraphs': num_added,
                'avg_reward': avg_reward,
                'policy_loss': loss_val,
            }))

            iter_end_time = time.time()
            iter_duration = iter_end_time - iter_start_time
            total_rl_time += iter_duration

            if self.logger:
                self.logger.info(
                    f"Epoch {epoch+1}: Added {num_added} MG | "
                    f"Time {iter_duration:.4f}s"
                )
                epoch_dedup = {
                    key: self.eval_dedup_stats.get(key, 0) - epoch_dedup_start.get(key, 0)
                    for key in ('generated', 'unique', 'duplicates', 'cache_hits', 'evaluated', 'failed', 'invalid_key')
                }
                self.logger.info(
                    f"Epoch {epoch+1} metagraph dedup stats: "
                    f"generated {epoch_dedup['generated']}, unique {epoch_dedup['unique']}, "
                    f"duplicates {epoch_dedup['duplicates']}, cache hits {epoch_dedup['cache_hits']}, "
                    f"evaluated {epoch_dedup['evaluated']}, failed {epoch_dedup['failed']}, "
                    f"invalid keys {epoch_dedup['invalid_key']}"
                )

        if self.rl_epochs > 0:
            avg_rl_time = total_rl_time / self.rl_epochs
            self.avg_rl_time = avg_rl_time
            if self.logger:
                self.logger.info(f"Average RL time per epoch: {avg_rl_time:.4f}s")

        if self.logger:
            self.logger.info("RL training finished.")
            self.logger.debug("RL Loss History: " + ", ".join([f"{loss:.4f}" for loss in self.loss_history]))
        return training_metagraphs

    def update_diffusion_with_reward(self, rewards: List[float], trajectories: List[Dict[str, torch.Tensor]]) -> float:
        if not rewards:
            return 0.0

        effective_rewards = np.array(rewards, dtype=np.float32)
        
        if self.rl_use_reward_baseline:
            reward_mean = np.mean(effective_rewards)
            if self._reward_baseline is None:
                self._reward_baseline = reward_mean
            advantages = effective_rewards - self._reward_baseline
            self._reward_baseline = self.rl_baseline_ema_beta * self._reward_baseline + (1.0 - self.rl_baseline_ema_beta) * reward_mean
            effective_rewards = advantages

        if self.rl_advantage_standardize:
            mean = np.mean(effective_rewards)
            std = np.std(effective_rewards)
            effective_rewards = (effective_rewards - mean) / (std + 1e-8)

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

    def generate_final_metagraphs(self, rules):

        if self.logger:
            self.logger.info("Starting final metagraph generation...")

        final_by_size = defaultdict(list)
        existing_keys = set()

        training_count = 0
        if self.training_metagraphs:
            for size, mgs in self.training_metagraphs.items():
                for mg in mgs:
                    rel = mg.get('explains')
                    A = mg.get('adjacency_matrix')
                    if rel is None or A is None:
                        continue
                    key = self._mg_key(rel, A, mg.get('rel_to_idx'))
                    if key and key not in existing_keys:
                        final_by_size[size].append(mg)
                        existing_keys.add(key)
                        training_count += 1
        if self.logger:
            self.logger.info(f"Merged {training_count} unique metagraphs from the training process.")

        rules_per_rel = {rel: len(bodies) for rel, bodies in rules.items()}
        total_generated = 0
        total_candidates = 0
        total_existing_filtered = 0
        total_duplicate_filtered = 0
        total_eval_cache_hits = 0
        total_unique_evaluated = 0
        active_rules = [(rel, rule_count) for rel, rule_count in rules_per_rel.items() if rule_count > 0]
        for rel, rule_count in tqdm(active_rules, desc="Final metagraph generation"):
            num_to_generate = 20

            candidate_mgs, _ = self.diffusion.generate_for_relation(
                head_rel_name=rel,
                num_samples=int(num_to_generate * 1.5),
                density_threshold=self.generated_density_threshold
            )

            selected_mgs = []
            selected_keys = set()
            total_candidates += len(candidate_mgs or [])
            if candidate_mgs is None:
                continue
            for mg in candidate_mgs:
                if len(selected_mgs) >= num_to_generate:
                    break
                key = self._mg_key(rel, mg.get('adjacency_matrix'), mg.get('rel_to_idx'))
                if key is None:
                    continue
                if key in existing_keys:
                    total_existing_filtered += 1
                    continue
                if key in selected_keys:
                    total_duplicate_filtered += 1
                    continue
                selected_keys.add(key)
                selected_mgs.append(mg)

            eval_stats = self._evaluate_unique_metagraphs(rel, selected_mgs)
            total_eval_cache_hits += eval_stats['cache_hits']
            total_unique_evaluated += eval_stats['evaluated']

            collected_count = 0
            for mg in selected_mgs:
                if 'score' not in mg:
                    continue
                key = self._mg_key(rel, mg['adjacency_matrix'], mg.get('rel_to_idx'))
                if key and key not in existing_keys:
                    size = mg['adjacency_matrix'].shape[0]
                    final_by_size[size].append(mg)
                    existing_keys.add(key)
                    collected_count += 1

            total_generated += collected_count

        total_final = sum(len(v) for v in final_by_size.values())
        if self.logger:
            self.logger.info(f"Final generation complete. Total metagraphs: {total_final} "
                             f"(merged: {training_count}, newly generated: {total_generated} "
                             f"from {len(active_rules)} relations).")
            size_stats = {k: len(v) for k, v in final_by_size.items()}
            self.logger.info(f"Final metagraph size distribution: {size_stats}")
            self.logger.info(
                f"Final generation dedup stats: candidates {total_candidates}, "
                f"existing filtered {total_existing_filtered}, "
                f"duplicates filtered {total_duplicate_filtered}, "
                f"eval cache hits {total_eval_cache_hits}, unique evaluated {total_unique_evaluated}"
            )

        return final_by_size

    def train(self, initial_metagraphs, rule_manager=None):

        self.logger.info("Starting two-stage training for diffusion model...")

        training_metagraphs = copy.deepcopy(initial_metagraphs)
        self.rule_manager = rule_manager


        self.logger.info(f"--- Stage 1: Supervised Pre-training for {self.sup_epochs} epochs ---")
        supervise_loss = self.diffusion.supervised_training(
                    scored_metagraphs=training_metagraphs,  
                    epochs=self.sup_epochs 
                )
        self.metrics_history.append(('Supervised', supervise_loss))

        self.training_metagraphs = self.rl_fine_tuning(training_metagraphs)

