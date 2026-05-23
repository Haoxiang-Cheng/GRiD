import math
import random
import logging
import time
from collections import defaultdict
from typing import Dict, List, Any, Tuple, Optional

import torch.nn.functional as F
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim




def has_community_structure(adj: np.ndarray,
                            comp_thresh: int = 1,
                            giant_min_ratio: float = 0.6,
                            disconnected_edge_max_ratio: float = 0.25) -> bool:
    """
    Lightweight community structure detection based on adjacency matrix.
    Convention: adj[i,j] >= 0 means edge exists, -1 means no edge.
    Returns: True means has community structure, should filter; False means acceptable.
    """
    try:
        A = np.asarray(adj)
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            return False
        k = int(A.shape[0])
        if k <= 1:
            return False
        B = (A >= 0).astype(np.uint8)
        edges = int(B.sum())
        if edges == 0:
            return False
            
        U = ((B + B.T) > 0).astype(np.uint8)
        visited = np.zeros(k, dtype=bool)
        comp_sizes = []
        comp_edge_counts = []
        for s in range(k):
            if visited[s]:
                continue
            stack = [s]
            nodes = []
            visited[s] = True
            while stack:
                u = stack.pop()
                nodes.append(u)
                nbrs = np.nonzero(U[u])[0]
                for v in nbrs:
                    if not visited[v]:
                        visited[v] = True
                        stack.append(v)
            comp_sizes.append(len(nodes))
            sub = B[np.ix_(nodes, nodes)]
            comp_edge_counts.append(int(sub.sum()))

        weak_components = int(len(comp_sizes))
        if weak_components <= comp_thresh:
            return False

        giant_nodes = max(comp_sizes) if comp_sizes else 0
        giant_ratio = float(giant_nodes / k)
        giant_edges = max(comp_edge_counts) if comp_edge_counts else 0
        disconnected_edges = max(0, edges - giant_edges)
        disconnected_edge_ratio = float(disconnected_edges / edges)

        if (giant_ratio < float(giant_min_ratio)) or (disconnected_edge_ratio > float(disconnected_edge_max_ratio)):
            return True
        return False
    except Exception:
        return False

class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim, max_steps=1000):
        super().__init__()
        self.dim = dim
        self.max_steps = max_steps

    def forward(self, t: torch.Tensor):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(0, half, dtype=torch.float32, device=t.device) / (half - 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

class DiffusionBackbone(nn.Module):
    """
    Conditional diffusion backbone (Graph Transformer + discrete edge type prediction).
    This is a pure model, no intermediate state saved.
    """
    def __init__(self,
                 max_size: int,
                 num_head_rel: int,
                 num_edge_types: int,
                 time_dim: int = 64,
                 hidden: int = 128,
                 rel_emb_dim: int = 64,
                 n_layers: int = 3,
                 n_heads: int = 4,
                 node_dim: int = 128,
                 ff_dim: int = 256,
                 dropout: float = 0.1):
        super().__init__()
        self.max_size = max_size
        self.num_edge_types = num_edge_types
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.rel_emb = nn.Embedding(num_head_rel, rel_emb_dim)
        
        cond_dim = time_dim + rel_emb_dim
        self.cond_dim = cond_dim

        self.pos_emb = nn.Embedding(max_size, node_dim)
        self.input_proj = nn.Linear(1, node_dim)
        
        self.film_gamma = nn.Linear(cond_dim, node_dim)
        self.film_beta = nn.Linear(cond_dim, node_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=node_dim, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, activation='gelu', batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        edge_in = node_dim * 2 + cond_dim
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_in, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.num_edge_types)
        )

        self.quality_head = nn.Sequential(
            nn.Linear(node_dim + cond_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1)
        )

    def forward(self, x_noisy_presence, t, head_rel_ids):
        B, _, S, _ = x_noisy_presence.shape
        device = x_noisy_presence.device

        t_emb = self.time_emb(t)
        r_emb = self.rel_emb(head_rel_ids)
        cond = torch.cat([t_emb, r_emb], dim=-1)

        idx = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
        h = self.pos_emb(idx)

        node_input = x_noisy_presence.squeeze(1).sum(dim=-1, keepdim=True) # [B, S, 1]
        h = h + self.input_proj(node_input) # Fuse input noise into h
        
        gamma = self.film_gamma(cond).unsqueeze(1)
        beta = self.film_beta(cond).unsqueeze(1)
        h = h * (1 + gamma) + beta

        h = self.encoder(h)

        hi = h.unsqueeze(2).expand(B, S, S, h.size(-1))
        hj = h.unsqueeze(1).expand(B, S, S, h.size(-1))
        cond_pair = cond.unsqueeze(1).unsqueeze(1).expand(B, S, S, cond.size(-1))
        pair_feat = torch.cat([hi, hj, cond_pair], dim=-1)
        edge_logits = self.edge_mlp(pair_feat)

        g = h.mean(dim=1)
        q_in = torch.cat([g, cond], dim=-1)
        quality_pred = self.quality_head(q_in)
        
        return {"edge_logits": edge_logits, "quality_pred": quality_pred}

class MetagraphDiffusion:
    """
    Conditional diffusion model for generating metagraphs.
    - Supervised training: supervised_training
    - Reinforcement learning: apply_policy_update
    - Conditional generation: generate_for_relation
    """
    def __init__(self,
                 rdict=None,
                 max_timesteps: int = 200,
                 lr: float = 1e-3,
                 logger: Optional[logging.Logger] = None,
                 device: str = "cpu"):

        self.rdict = rdict
        self.rel2id = rdict.rel2idx
        self.id2rel = rdict.idx2rel
        self.device = device
        self.num_head_rel = max(len(self.rel2id), 1)
        self.num_timesteps = max_timesteps
        self._init_betas_adaptive()
        self.num_edge_types = max(len(self.rel2id) + 1, 2)

        self.model: Optional[DiffusionBackbone] = None
        self.optimizer: Optional[optim.Optimizer] = None

        self.max_size = 0
        self.sample_timesteps = min(50, self.num_timesteps)
        self.gen_batch_size = 16
        
        self.avg_sl_time = 0.0
        self.total_gen_time = 0.0
        self.total_gen_count = 0
        
        self._rl_trajectories: List[Dict[str, torch.Tensor]] = []
        self.quality_weight = 1.0
        self.lr = lr

        self.logger = logger
        
    def _init_betas_adaptive(self):
        T = self.num_timesteps
        s = 0.008
        steps = torch.arange(T + 1, dtype=torch.float32, device=self.device)
        f = torch.cos(((steps / T + s) / (1 + s)) * math.pi / 2) ** 2
        betas = 1 - f[1:] / f[:-1]
        betas = torch.clip(betas, 0.0001, 0.999)
        self.betas = torch.clamp(betas, 1e-5, 0.3)
        self.alphas = 1.0 - self.betas
        self.alpha_hats = torch.cumprod(self.alphas, dim=0)

    # ---------------- Data Preparation ----------------
    def _coerce_input_format(self, metagraphs_data):
        if isinstance(metagraphs_data, dict):
            return metagraphs_data
        elif isinstance(metagraphs_data, list):
            out = defaultdict(list)
            for mg in metagraphs_data:
                A = mg.get('adjacency_matrix')
                if A is not None:
                    out[np.asarray(A).shape[0]].append(mg)
            return out
        raise ValueError("Unsupported metagraph input format.")

    def _extract_training_tensors(self, scored_metagraphs_by_size: Dict[int, List[Dict[str, Any]]]):
        self.max_size = max(scored_metagraphs_by_size.keys()) if scored_metagraphs_by_size else 1

        x0_cats, quals, sizes, head_rel_ids = [], [], [], []
        
        for size, lst in scored_metagraphs_by_size.items():
            for mg in lst:
                A = mg.get("adjacency_matrix")
                head_rel_name = mg.get("explains")
                if A is None or head_rel_name is None or head_rel_name not in self.rel2id:
                    continue
                
                head_id = self.rel2id[head_rel_name]
                A = np.asarray(A)
                if A.shape[0] != size: continue

                x0 = np.full((self.max_size, self.max_size), -1, dtype=np.int64) # -1 for padding
                sub = np.where(A >= 0, A + 1, 0).astype(np.int64) # 0 for no-edge, 1+ for rels
                x0[:size, :size] = sub
                x0_cats.append(x0)

                if "score" in mg and isinstance(mg["score"], (list, tuple)) and len(mg["score"]) >= 3:
                    quality = float(mg["score"][1]) + float(mg["score"][2])
                else:
                    score_dict = mg.get("scores", mg)
                    quality = score_dict.get("confidence", 0.0) + score_dict.get("coverage", 0.0)
                quals.append(quality)
                sizes.append(size)
                head_rel_ids.append(head_id)

        if not x0_cats:
            return None

        x0_cats = torch.tensor(np.stack(x0_cats, 0), dtype=torch.long, device=self.device)
        quals = torch.tensor(quals, dtype=torch.float32, device=self.device)
        head_rel_ids = torch.tensor(head_rel_ids, dtype=torch.long, device=self.device)

        q_min, q_max = quals.min(), quals.max()
        quals_norm = (quals - q_min) / (q_max - q_min).clamp(min=1e-8)

        max_rel_id = int(x0_cats[x0_cats != -1].max()) - 1
        self.num_edge_types = max(max_rel_id + 2, 2)

        return x0_cats, quals_norm, head_rel_ids

    def _init_model_if_needed(self):
        if self.model is None:
            self.logger.info(f"Initializing DiffusionBackbone with max_size={self.max_size}, num_edge_types={self.num_edge_types}")
            self.model = DiffusionBackbone(
                max_size=self.max_size,
                num_head_rel=self.num_head_rel,
                num_edge_types=self.num_edge_types
            ).to(self.device)
            self.optimizer = optim.Adam(self.model.parameters(), lr=self.lr)

    # ---------------- Diffusion and RL Core ----------------
    def _q_sample_discrete(self, x0_cat: torch.Tensor, t: torch.Tensor):
        B, S, _ = x0_cat.shape
        keep_prob = self.alpha_hats[t].view(B, 1, 1)
        M = torch.bernoulli(keep_prob.expand(B, S, S)).to(dtype=torch.bool)
        rand = torch.randint(0, self.num_edge_types, (B, S, S), device=x0_cat.device)
        xt = torch.where(M, x0_cat, rand)
        return xt

        
    def apply_policy_update(self, rewards: List[float], trajectories: List[Dict[str, torch.Tensor]], entropy_coef: float = 0.0, grad_clip: float = 5.0) -> Optional[float]:
        if self.model is None or self.optimizer is None: return None
        count = min(len(trajectories), len(rewards))
        if count == 0: return None

        logprobs = torch.stack([trajectories[i]["logprob"] for i in range(count)]).to(self.device)
        entropies = torch.stack([trajectories[i]["entropy"] for i in range(count)]).to(self.device)
        reward_tensor = torch.tensor(rewards[:count], dtype=logprobs.dtype, device=self.device)

        loss = -(reward_tensor * logprobs).mean() - float(entropy_coef) * entropies.mean()

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), grad_clip)
        self.optimizer.step()

        return float(loss.detach().cpu().item())

    # ---------------- Training and Generation ----------------
    def supervised_training(self, scored_metagraphs, epochs: int = 1, batch_size: int = 32):
        data_dict = self._coerce_input_format(scored_metagraphs)
        tensors = self._extract_training_tensors(data_dict)
        if tensors is None:
            self.logger.warning("No valid training data extracted, skipping supervised training.")
            return
        x0_cats_all, quals, head_rel_ids = tensors
        self._init_model_if_needed()

        N = x0_cats_all.shape[0]
        epoch_loss = []
        
        total_sl_time = 0.0
        
        for ep in range(epochs):
            epoch_start_time = time.time()
            perm = torch.randperm(N, device=self.device)
            self.model.train()
            batch_loss = []
            for i in range(0, N, batch_size):
                idx = perm[i:i + batch_size]
                batch_q, batch_head, batch_x0_cat = quals[idx], head_rel_ids[idx], x0_cats_all[idx]
                B = batch_x0_cat.shape[0]
                
                t = torch.randint(0, self.num_timesteps, (B,), device=self.device)
                x_t_cat = self._q_sample_discrete(batch_x0_cat, t)
                
                # Ignore padding area (-1) during noise and loss calculation
                x_t_cat[batch_x0_cat == -1] = 0 
                
                x_t_presence = (x_t_cat != 0).float().unsqueeze(1)
                model_out = self.model(x_t_presence, t, batch_head)
                
                # Reconstruction Loss (Cross-Entropy)
                ce_loss = F.cross_entropy(
                    model_out["edge_logits"].permute(0, 3, 1, 2),
                    batch_x0_cat,
                    ignore_index=-1 # Ignore padding
                )
                
                # Quality Prediction Loss
                quality_loss = F.mse_loss(model_out["quality_pred"].view(-1), batch_q)
                
                loss = ce_loss + self.quality_weight * quality_loss

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                self.optimizer.step()
                batch_loss.append(float(loss.detach().cpu().item()))

            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time
            total_sl_time += epoch_duration
            
            average_batch_loss = np.mean(batch_loss) if batch_loss else 0
            self.logger.info(f"Epoch {ep+1}/{epochs}, Loss: {average_batch_loss:.4f}, Time: {epoch_duration:.4f}s")
            epoch_loss.append(average_batch_loss)

        if epochs > 0:
            avg_sl_time = total_sl_time / epochs
            self.avg_sl_time = avg_sl_time
            self.logger.info(f"Average SL time per epoch: {avg_sl_time:.4f}s")

        return epoch_loss
    def _p_sample_loop(self, B: int, head_ids_tensor: torch.Tensor, ks: List[int]):
        """The core reverse diffusion sampling loop."""
        S = self.max_size
        x_cat = torch.randint(0, self.num_edge_types, (B, S, S), device=self.device)
        
        logprob_acc = torch.zeros(B, device=self.device)
        entropy_acc = torch.zeros(B, device=self.device)

        steps = np.linspace(self.num_timesteps - 1, 0, self.sample_timesteps, dtype=int)
        for t_step in steps:
            t = torch.full((B,), t_step, dtype=torch.long, device=self.device)
            presence = (x_cat != 0).float().unsqueeze(1)
            model_out = self.model(presence, t, head_ids_tensor)
            
            probs = F.softmax(model_out["edge_logits"], dim=-1)
            dist = torch.distributions.Categorical(probs=probs)
            sampled = dist.sample()
            
            active_mask = torch.zeros_like(sampled, dtype=torch.bool)
            for bi, k in enumerate(ks): active_mask[bi, :k, :k] = True
            
            logprob_acc += (dist.log_prob(sampled) * active_mask).sum(dim=(1, 2))
            entropy_acc += (dist.entropy() * active_mask).sum(dim=(1, 2))
            x_cat = sampled
        
        return x_cat, logprob_acc, entropy_acc

    def _package_metagraph(self, A_k: np.ndarray, head_rel_name: str) -> Optional[Dict]:
        """Converts a sampled adjacency matrix into a metagraph dictionary."""
        k = A_k.shape[0]
        quality_est = float((A_k >= 0).sum() / (k * k + 1e-6))
        if has_community_structure(A_k):
            return None

        node_rel_ids = sorted(list(set(int(x) for x in A_k.flatten() if x >= 0)))
        relations_names = [self.id2rel.get(rid) for rid in node_rel_ids]
        if any(name is None for name in relations_names): return None
        
        rel_to_idx = {name: i for i, name in enumerate(relations_names)}
        id_map = {orig_id: new_id for new_id, orig_id in enumerate(node_rel_ids)}
        
        A_new = np.full((k, k), -1, dtype=np.int32)
        for i in range(k):
            for j in range(k):
                if A_k[i, j] >= 0:
                    A_new[i, j] = id_map[A_k[i, j]]

        return {
            'type': 'generated', 'relations': relations_names, 'rel_to_idx': rel_to_idx,
            'adjacency_matrix': A_new, 'explains': head_rel_name, 'rel_head': head_rel_name,
            'scores': {}, 'quality_est': quality_est
        }

    def generate_for_relation(self, head_rel_name: str, num_samples: int = 10, quality_threshold: float = 0.0) -> List[Dict[str, Any]]:
        start_time = time.time()
        if self.model is None or head_rel_name not in self.rel2id:
            return []

        head_id = self.rel2id[head_rel_name]
        self.model.eval()
        results: List[Dict[str, Any]] = []
        
        remaining = int(num_samples)
        trajectories: List[Dict[str, torch.Tensor]] = [] 
        while remaining > 0:
            B = min(self.gen_batch_size, remaining)
            ks = [random.randint(2, self.max_size) for _ in range(B)]
            head_ids_tensor = torch.full((B,), head_id, dtype=torch.long, device=self.device)
            
            x_cat, logprob_acc, entropy_acc = self._p_sample_loop(B, head_ids_tensor, ks)

            for bi in range(B):
                k = ks[bi]
                A_k = (x_cat[bi, :k, :k] - 1).cpu().numpy()
                
                mg = self._package_metagraph(A_k, head_rel_name)
                if mg and mg['quality_est'] >= quality_threshold:
                    results.append(mg)
                    trajectories.append({"logprob": logprob_acc[bi], "entropy": entropy_acc[bi]})
            remaining -= B
        
        end_time = time.time()
        duration = end_time - start_time
        self.total_gen_time += duration
        self.total_gen_count += len(results)
        
        if self.logger:
            self.logger.debug(f"Generation for {head_rel_name} took {duration:.4f}s")
        
        return results, trajectories
