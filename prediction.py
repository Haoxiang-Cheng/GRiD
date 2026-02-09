import os
from tqdm import tqdm
import random
from itertools import chain
from collections import defaultdict
import numpy as np
from scipy import sparse
from utils import parse_triple
from scipy.sparse import csr_matrix, identity
import torch 
from typing import Dict, List, Any, Tuple, Optional 
import hashlib
from functools import lru_cache
import gc 

   
class ADJDataset:
    def __init__(self, fact_rdf, test_rdf, ent2idx, idx2rel, score_id=3, use_buffer=True, rule_inv=False):
        self.ent2idx = ent2idx
        self.e_num = len(ent2idx)
        self.idx2rel = idx2rel
        if self.e_num > 50000:
            self.use_buffer = False
        else: 
            self.use_buffer = use_buffer

        self.score_id = score_id
        self.idx2rel_noinv = {k//2:v for k,v in idx2rel.items() if "inv_" not in v}
        self.rule_inv = rule_inv
        self.test_ents = set([i[0] for i in test_rdf])
        
        tmp_matrices = {r:sparse.dok_matrix((self.e_num, self.e_num), dtype=bool) for r in self.idx2rel.values()}
        print ('Init Matrix')
        for rdf in fact_rdf:
            h, r, t = parse_triple(rdf)
            tmp_matrices[r][self.ent2idx[h], self.ent2idx[t]] = 1
            if 'inv_' not in r:
                tmp_matrices['inv_'+r][self.ent2idx[t], self.ent2idx[h]] = 1
        self.matrices = {r:tmp_matrices[r].tocsr() for r in tmp_matrices.keys()}
        
        del tmp_matrices
        gc.collect()
        
        self.buffer = defaultdict(dict)
        self._rels_with_rules = []

    def __len__(self):
        return len(self._rels_with_rules)
    
    @staticmethod
    def collate_fn(data):
        return [i[0] for i in data], [i[1] for i in data]
    
    def update_rule(self, rules):
        self.rules = rules or {}
        self._rels_with_rules = list(self.rules.keys())

    def __getitem__(self, idx):
        rel = self._rels_with_rules[idx]
        return self.rel2adj(rel)
        
    def rel2adj(self, rel):
        path_count = sparse.csr_matrix((self.e_num, self.e_num), dtype=np.float32)
        if rel not in self.rules:
             return (rel, path_count.tocsr())
        for body, conf in self.rules[rel].items():
            if body in self.buffer[rel] and self.use_buffer:
                body_adj = self.buffer[rel][body]
            else:
                body_adj = identity(self.e_num, format='csr', dtype=bool)
                for i in body:
                    # a.replace('inv_inv_', '') is for old rule format
                    Mi = self.matrices[i]
                    body_adj = body_adj.dot(Mi)

                if self.use_buffer:
                    self.buffer[rel][body] = body_adj
            path_count += body_adj.astype(np.float32) * conf[self.score_id]

        return (rel, path_count.tocsr())

class Prediction:
    def __init__(self, args, dataset, branch_mode: str = 'and'):
        for key, val in vars(args).items():
            setattr(self, key, val)
        for key in ['fact_rdf', 'train_rdf', 'valid_rdf', 'test_rdf', 'ent2idx', 'rdict']:
            setattr(self, key, vars(dataset)[key])
        
        self.e_num = len(self.ent2idx)
        self.branch_mode = branch_mode # 'and' or 'or' for metagraph joins
        
        self.adj_dataset = ADJDataset(self.fact_rdf+self.train_rdf, self.test_rdf,
                                      self.ent2idx, self.rdict.idx2rel, score_id=self.score_id, rule_inv=args.rule_inv)
        self.adj_dataset_eval = ADJDataset(self.fact_rdf+self.train_rdf, self.valid_rdf,
                                           self.ent2idx, self.rdict.idx2rel, use_buffer=True, score_id=self.score_id)
        self.truth = defaultdict(list)
        for rdf in self.fact_rdf+self.train_rdf+self.valid_rdf+self.test_rdf:
            h, r, t = parse_triple(rdf)
            self.truth[(h, r)].append(dataset.ent2idx[t])
            if 'inv_' not in r:
                self.truth[(t, 'inv_'+r)].append(dataset.ent2idx[h])
        
        self._mg_pred_cache = {}
        self._hashlib = hashlib

    def _analyze_and_fuse_scores(self, rs, ms, alpha, rname):
        """
        Analyze and fuse scores, return processed independent matrices for comparison evaluation.
        
        Key fix: return original chain score when alpha=0, return original graph score when alpha=1
        This ensures boundary conditions are consistent with independent evaluation.
        
        Returns: (combined, rs_proc, ms_proc, cosine, category)
        """
        from scipy.sparse.linalg import norm as sparse_norm

        # 1. Edge case: one side missing
        if rs is None or rs.nnz == 0:
            ms_out = ms.copy() if ms is not None else None
            # Return original graph score when alpha=1 (without normalization)
            return ms_out, None, ms_out, 0.0, 'graph_only'
            
        if ms is None or ms.nnz == 0:
            rs_out = rs.copy()
            # Return original chain score when alpha=0 (without normalization)
            return rs_out, rs_out, None, 0.0, 'chain_only'

        # 2. Boundary alpha values: return original scores to ensure consistency with independent evaluation
        if alpha == 0.0:
            # Pure chain, no processing
            return rs.copy(), rs.copy(), ms.copy(), 0.0, 'pure_chain'
        
        if alpha == 1.0:
            # Pure graph, no processing
            return ms.copy(), rs.copy(), ms.copy(), 0.0, 'pure_graph'

        # 3. Similarity calculation (only computed during mixing)
        dot_prod = rs.multiply(ms).sum()
        norm_r = sparse_norm(rs)
        norm_m = sparse_norm(ms)
        cosine = dot_prod / (norm_r * norm_m + 1e-9)
        
        category = 'mid'
        if cosine > 0.85: category = 'high'
        elif cosine < 0.2: category = 'low'

        # 4. Normalization - only in mixing mode
        # Use min-max normalization to [0,1], avoid Sigmoid's nonlinear distortion
        def normalize_minmax(mat):
            mat_cp = mat.astype(np.float64).copy()
            if mat_cp.nnz > 0:
                min_val = mat_cp.data.min()
                max_val = mat_cp.data.max()
                if max_val > min_val:
                    mat_cp.data = (mat_cp.data - min_val) / (max_val - min_val)
                else:
                    mat_cp.data = np.ones_like(mat_cp.data)
            return mat_cp

        rs_norm = normalize_minmax(rs)
        ms_norm = normalize_minmax(ms)

        # 5. Convex combination fusion
        combined = (1.0 - alpha) * rs_norm + alpha * ms_norm

        return combined, rs_norm, ms_norm, cosine, category
    
    def _mg_cache_key(self, mg):
        A = mg.get('adjacency_matrix')
        rel = mg.get('explains')
        try:
            A_np = np.asarray(A); a_bytes = A_np.tobytes()
        except Exception:
            a_bytes = str(A).encode('utf-8')
        
        return self._hashlib.sha1(b'|'.join([
            str(rel).encode('utf-8'),
            self._hashlib.sha1(a_bytes).digest(),
            str(self.branch_mode).encode('utf-8')
        ])).hexdigest()

    # ---------- Metagraph processing using Fixed-Point Iteration ----------

    def _mg_parse_adj(self, A: np.ndarray) -> Tuple[List[List[Tuple[int, int]]], np.ndarray, List[List[Tuple[int, int]]]]:
        """Parses adjacency matrix A into edge lists and indegrees."""
        k = A.shape[0]
        A_bin = (A != -1)
        indeg = A_bin.sum(axis=0).astype(int).ravel()
        
        edges_by_u = [[] for _ in range(k)]  # out-edges: (rid, v)
        in_edges_by_v = [[] for _ in range(k)] # in-edges: (u, rid)

        for u in range(k):
            vs = np.flatnonzero(A_bin[u]).tolist()
            for v in vs:
                try:
                    rid = int(A[u, v])
                except (ValueError, TypeError):
                    continue
                if rid < 0:
                    continue
                edges_by_u[u].append((rid, v))
                in_edges_by_v[v].append((u, rid))
        return edges_by_u, indeg, in_edges_by_v
    
    def _mg_find_anchors(self, A: np.ndarray) -> Optional[Tuple[int, int]]:
        """
        Finds start and end nodes from the metagraph adjacency matrix.
        Heuristics are aligned with the evaluator's anchor detection.
        """
        try:
            k = A.shape[0]
            if k == 0: return None
            edges_by_u, indeg, _ = self._mg_parse_adj(A)

            @lru_cache(maxsize=None)
            def dfs(u: int, stack: tuple = ()):
                st = set(stack)
                if not edges_by_u[u]: return 0, -1
                best_len, best_v = -10**9, -1
                for _, v_node in edges_by_u[u]:
                    if v_node in st: continue
                    l, _ = dfs(v_node, tuple(list(stack) + [u]))
                    cand = 1 + l
                    if cand > best_len:
                        best_len, best_v = cand, v_node
                if best_len < 0: return 0, -1
                return best_len, best_v
            
            # Build best successor dict to trace main path
            best_succ, dist = {}, {}
            for u in range(k):
                l, v = dfs(u)
                dist[u] = int(max(l, 0))
                best_succ[u] = int(v) if v is not None else -1

            starts = [i for i in range(k) if indeg[i] == 0] or list(range(k))
            
            # Sort candidates by longest path, then smallest index
            starts.sort(key=lambda u: (-dist.get(u, 0), u))
            start_node = starts[0]

            # Trace path to find the end node
            end_node = start_node
            path_trace = {start_node}
            curr = start_node
            while best_succ.get(curr, -1) != -1:
                curr = best_succ[curr]
                if curr in path_trace: break # Cycle detected
                path_trace.add(curr)
                end_node = curr
            
            if start_node == end_node and k > 1: return None
            return start_node, end_node
        except Exception:
            return None

    def _compute_metagraph_matrix(self, mg: Dict,
                                  csr_mats_by_name: Dict[str, csr_matrix],
                                  idx2rel: Dict[int, str]) -> csr_matrix:
        """
        Computes the prediction matrix for a single metagraph using fixed-point iteration.
        This correctly handles cycles and branches.
        """
        A = mg.get('adjacency_matrix')
        if not isinstance(A, np.ndarray):
            A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] == 0:
            return csr_matrix((self.e_num, self.e_num), dtype=bool)

        k = A.shape[0]
        anchors = self._mg_find_anchors(A)
        if anchors is None:
            return csr_matrix((self.e_num, self.e_num), dtype=bool)
        
        start_node, end_node = anchors
        _, _, in_edges_by_v = self._mg_parse_adj(A)

        # State initialization
        node_states: Dict[int, csr_matrix] = {}
        node_states[start_node] = identity(self.e_num, dtype=bool, format='csr')

        # Iterative propagation for k rounds to ensure convergence
        for _ in range(k):
            next_node_states = {u: mat.copy() for u, mat in node_states.items()}
            updated_in_round = False
            
            for v_idx in range(k):
                if v_idx == start_node: continue
                
                in_edges = in_edges_by_v[v_idx]
                if not in_edges: continue

                incoming_mats = []
                for u_idx, rel_id in in_edges:
                    if u_idx in node_states:
                        pred_mat = node_states[u_idx]
                        rel_name = idx2rel.get(rel_id)
                        if rel_name and rel_name in csr_mats_by_name:
                            rel_mat = csr_mats_by_name[rel_name]
                            path_mat = pred_mat.dot(rel_mat)
                            if path_mat.nnz > 0:
                                incoming_mats.append(path_mat)
                
                if not incoming_mats: continue

                # Aggregate incoming paths based on branch mode
                if self.branch_mode == 'and':
                    aggregated_mat = incoming_mats[0]
                    for mat in incoming_mats[1:]:
                        aggregated_mat = aggregated_mat.multiply(mat)
                else: # 'or'
                    aggregated_mat = incoming_mats[0]
                    for mat in incoming_mats[1:]:
                        aggregated_mat = aggregated_mat + mat
                
                # Accumulate results over iterations
                old_mat = next_node_states.get(v_idx)
                new_mat = (old_mat + aggregated_mat) if old_mat is not None else aggregated_mat
                
                if old_mat is None or old_mat.nnz != new_mat.nnz:
                    next_node_states[v_idx] = new_mat
                    updated_in_round = True

            node_states = next_node_states
            if not updated_in_round:
                break
        
        final_matrix = node_states.get(end_node, csr_matrix((self.e_num, self.e_num), dtype=bool))
        return final_matrix

    def KGC(self, rules, pred_num=None, rel=None, eval=False):
        adj_dataset = self.adj_dataset if not eval else self.adj_dataset_eval
        target_rdf = self.test_rdf if not eval else self.valid_rdf
        adj_dataset.update_rule(rules)
        
        rel_list = list(rules.keys()) if rel is None else [rel]
        scores = {}
        for rname in tqdm(rel_list, desc="Building chain-rule scores"):
            r, mat = adj_dataset.rel2adj(rname)
            scores[r] = mat

        if rel is None:
            test_rdf = random.sample(target_rdf, min(pred_num, len(target_rdf))) if pred_num else target_rdf
            if len(rel_list) == 1: rel = rel_list[0]
            if self.rule_inv:
                test_rdf = test_rdf + [[k,'inv_'+j,i] for i,j,k in test_rdf]
        else:
            self.logger.info(f"Loaded {len(rules.get(rel,[]))} rules for {rel}")
            test_rdf = [i for i in target_rdf if i[1] == rel.replace('inv_','')]
            if pred_num:
                 test_rdf = random.sample(test_rdf, min(pred_num, len(test_rdf)))
            if 'inv_' in rel:
                test_rdf = [[k,'inv_'+j,i] for i,j,k in test_rdf]

        hit_1, hit_10, mrr = defaultdict(list), defaultdict(list), defaultdict(list)
        hit_1_p, hit_10_p, mrr_p = defaultdict(list), defaultdict(list), defaultdict(list)

        for i, rdf in tqdm(enumerate(test_rdf), desc="Evaluating chain-rules"):
            (q_h, q_r, q_t) = parse_triple(rdf)
            if q_r not in scores or scores[q_r].nnz == 0:
                continue
            
            score = np.array(scores[q_r][self.ent2idx[q_h]].todense()).squeeze()
            filter_ents = list(set(self.truth[(q_h, q_r)])-set([self.ent2idx[q_t]]))
            score[filter_ents] = -np.inf
            
            rank_ = np.sum(score>score[self.ent2idx[q_t]]).item() + 1
            # rank_ = np.sum(score>score[0, self.ent2idx[q_t]]).item() + 1
            pred_ranks = np.argsort(score)[::-1]
            rank = (pred_ranks == self.ent2idx[q_t]).nonzero()[0].item() + 1
            # self.logger.info(f"Count {i}: {q_h}\t{q_r}\t{q_t}\t{rank}")
            mrr[q_r].append(1.0/rank)
            hit_1[q_r].append(1 if rank<=1 else 0)
            hit_10[q_r].append(1 if rank<=10 else 0)
            mrr_p[q_r].append(1.0/rank_)
            hit_1_p[q_r].append(1 if rank_<=1 else 0)
            hit_10_p[q_r].append(1 if rank_<=10 else 0)

        mrr_ = np.mean(list(chain.from_iterable(mrr.values()))) if mrr else 0.0
        hit_1_ = np.mean(list(chain.from_iterable(hit_1.values()))) if hit_1 else 0.0
        hit_10_ = np.mean(list(chain.from_iterable(hit_10.values()))) if hit_10 else 0.0
 
        if eval: 
            self.logger.info(f"Evaluation Chain-like Rules Results - MRR {mrr_:.4f}\t Hits@1 {hit_1_:.4f}\t Hits@10 {hit_10_:.4f}")
        else:
            self.logger.info(f"Chain-like Rules Results - MRR {mrr_:.4f}\t Hits@1 {hit_1_:.4f}\t Hits@10 {hit_10_:.4f}")
        
        
        mrr_p_ = np.mean(list(chain.from_iterable(mrr_p.values()))) if mrr_p else 0.0
        hit_1_p_ = np.mean(list(chain.from_iterable(hit_1_p.values()))) if hit_1_p else 0.0
        hit_10_p_ = np.mean(list(chain.from_iterable(hit_10_p.values()))) if hit_10_p else 0.0

        if eval: 
            self.logger.info(f"Evaluation Chain-like Rules Results Plus - MRR {mrr_p_:.4f}\t Hits@1 {hit_1_p_:.4f}\t Hits@10 {hit_10_p_:.4f}")
        else:
            self.logger.info(f"Chain-like Rules Results Plus - MRR {mrr_p_:.4f}\t Hits@1 {hit_1_p_:.4f}\t Hits@10 {hit_10_p_:.4f}")
        
        num_eval = len(list(chain.from_iterable(mrr.values())))
        rule_cnt = len(rules.get(rel, [])) if rel else 0
        return mrr_, hit_1_, hit_10_, mrr_p_, hit_1_p_, hit_10_p_, rule_cnt, num_eval
   
    def KGC_metagraph(self, metagraphs, pred_num=None, rel=None, eval=False):
        adj_dataset = self.adj_dataset if not eval else self.adj_dataset_eval
        target_rdf = self.test_rdf if not eval else self.valid_rdf

        csr_mats_by_name = {r: M.tocsr() for r, M in adj_dataset.matrices.items()}
        idx2rel = self.rdict.idx2rel

        if metagraphs and isinstance(next(iter(metagraphs.keys())), int):
            mg_by_rel = defaultdict(list)
            for _, lst in metagraphs.items():
                for mg in lst:
                    if 'explains' in mg: mg_by_rel[mg['explains']].append(mg)
        else:
            mg_by_rel = defaultdict(list, metagraphs or {})

        rel_list = list(mg_by_rel.keys()) if rel is None else [rel.replace('inv_', '')]
        scores = {}

        for r in tqdm(rel_list, desc="Building metagraph scores"):
            mats, weights = [], []
            for mg in mg_by_rel.get(r, []):
                key = self._mg_cache_key(mg)
                Pm = self._mg_pred_cache.get(key)
                if Pm is None:
                    Pm = self._compute_metagraph_matrix(mg, csr_mats_by_name, idx2rel)
                    self._mg_pred_cache[key] = Pm
                
                if Pm.nnz > 0:
                    w = float(mg["score"][self.score_id])
                    mats.append(Pm)
                    weights.append(w)
            
            if mats:
                acc = mats[0].astype(np.float32) * weights[0]
                for Pm, w in zip(mats[1:], weights[1:]):
                    acc += Pm.astype(np.float32) * w
                scores[r] = acc.tocsr()
            else:
                scores[r] = csr_matrix((self.e_num, self.e_num), dtype=np.float32)

        if rel is None:
            test_rdf = random.sample(target_rdf, min(pred_num, len(target_rdf))) if pred_num else target_rdf
            if self.rule_inv:
                test_rdf = test_rdf + [[k,'inv_'+j,i] for i,j,k in test_rdf]
        else:
            self.logger.info(f"Loaded {len(mg_by_rel.get(rel, []))} metagraphs for {rel}")
            test_rdf = [i for i in target_rdf if i[1] == rel.replace('inv_','')]
            if pred_num:
                 test_rdf = random.sample(test_rdf, min(pred_num, len(test_rdf)))
            if 'inv_' in rel:
                test_rdf = [[k,'inv_'+j,i] for i,j,k in test_rdf]

        hit_1, hit_10, mrr = defaultdict(list), defaultdict(list), defaultdict(list)
        hit_1_p, hit_10_p, mrr_p = defaultdict(list), defaultdict(list), defaultdict(list)

        for _, rdf in tqdm(enumerate(test_rdf), desc="Evaluating metagraphs"):
            (q_h, q_r, q_t) = parse_triple(rdf)
            if q_r not in scores or scores[q_r].nnz == 0:
                continue

            score = np.array(scores[q_r][self.ent2idx[q_h]].todense()).squeeze()
            filter_ents = list(set(self.truth[(q_h, q_r)]) - set([self.ent2idx[q_t]]))
            score[filter_ents] = -np.inf
            
            pred_ranks = np.argsort(score)[::-1]
            rank_ = np.sum(score>score[self.ent2idx[q_t]]).item() + 1
            rank = (pred_ranks == self.ent2idx[q_t]).nonzero()[0]
            if rank.size == 0: continue
            rank = rank.item() + 1
            
            mrr[q_r].append(1.0/rank)
            hit_1[q_r].append(1 if rank<=1 else 0)
            hit_10[q_r].append(1 if rank<=10 else 0)
            mrr_p[q_r].append(1.0/rank_)
            hit_1_p[q_r].append(1 if rank_<=1 else 0)
            hit_10_p[q_r].append(1 if rank_<=10 else 0)

        mrr_ = np.mean(list(chain.from_iterable(mrr.values()))) if mrr else 0.0
        hit_1_ = np.mean(list(chain.from_iterable(hit_1.values()))) if hit_1 else 0.0
        hit_10_ = np.mean(list(chain.from_iterable(hit_10.values()))) if hit_10 else 0.0
        if eval: 
            self.logger.info(f"Evaluation Results - MRR {mrr_:.4f}\t Hits@1 {hit_1_:.4f}\t Hits@10 {hit_10_:.4f}")
        else:
            self.logger.info(f"Metagraph Results - MRR {mrr_:.4f}\t Hits@1 {hit_1_:.4f}\t Hits@10 {hit_10_:.4f}")
        
        mrr_p_ = np.mean(list(chain.from_iterable(mrr_p.values()))) if mrr_p else 0.0
        hit_1_p_ = np.mean(list(chain.from_iterable(hit_1_p.values()))) if hit_1_p else 0.0
        hit_10_p_ = np.mean(list(chain.from_iterable(hit_10_p.values()))) if hit_10_p else 0.0

        if eval: 
            self.logger.info(f"Evaluation Results Plus - MRR {mrr_p_:.4f}\t Hits@1 {hit_1_p_:.4f}\t Hits@10 {hit_10_p_:.4f}")
        else:
            self.logger.info(f"Metagraph Results Plus - MRR {mrr_p_:.4f}\t Hits@1 {hit_1_p_:.4f}\t Hits@10 {hit_10_p_:.4f}")
        used_cnt = sum(len(v) for v in mg_by_rel.values()) if rel is None else len(mg_by_rel.get(rel.replace('inv_', ''), []))
        
        num_eval = len(list(chain.from_iterable(mrr.values())))
        return mrr_, hit_1_, hit_10_,mrr_p_, hit_1_p_, hit_10_p_, used_cnt, num_eval

    
    def KGC_combined(self, rules, metagraphs, alpha=0.3, pred_num=None, rel=None, eval=False):
        # --- 1. Data preparation (keep original logic) ---
        adj_dataset = self.adj_dataset if not eval else self.adj_dataset_eval
        target_rdf = self.test_rdf if not eval else self.valid_rdf
        idx2rel = self.rdict.idx2rel
        csr_mats_by_name = {r: M.tocsr() for r, M in adj_dataset.matrices.items()}
        rel_iter = list(rules.keys()) if rel is None else [rel.replace('inv_', '')]

        # --- 2. Build original score matrices ---
        rule_scores = {}
        adj_dataset.update_rule(rules)
        for rname in rel_iter:
            if rname in rules:
                _, mat = adj_dataset.rel2adj(rname)
                if mat.nnz > 0: rule_scores[rname] = mat

        mg_scores = {}
        if metagraphs and isinstance(next(iter(metagraphs.keys())), int):
            mg_by_rel = defaultdict(list)
            for _, lst in metagraphs.items():
                for mg in lst:
                    if 'explains' in mg: mg_by_rel[mg['explains']].append(mg)
        else:
            mg_by_rel = defaultdict(list, metagraphs or {})

        for rname in tqdm(rel_iter, desc="Computing Graph Scores"):
            if rname not in mg_by_rel: continue
            mats, weights = [], []
            for mg in mg_by_rel.get(rname, []):
                key = self._mg_cache_key(mg)
                Pm = self._mg_pred_cache.get(key)
                if Pm is None:
                    Pm = self._compute_metagraph_matrix(mg, csr_mats_by_name, idx2rel)
                    self._mg_pred_cache[key] = Pm
                if Pm.nnz > 0:
                    mats.append(Pm)
                    weights.append(float(mg["score"][self.score_id]))
            
            if mats:
                acc = mats[0].astype(np.float32) * weights[0]
                for Pm, w in zip(mats[1:], weights[1:]):
                    acc += Pm.astype(np.float32) * w
                if acc.nnz > 0: mg_scores[rname] = acc.tocsr()

        # --- 3. Fusion and metadata recording ---
        # matrix_pack stores: {rel: (combined, rs_proc, ms_proc)}
        matrix_pack = {} 
        rel_meta_info = {} # {rel: {'cosine': float, 'cat': str}}
        
        all_active_rels = set(rule_scores.keys()) | set(mg_scores.keys())
        self.logger.info(f"Starting Fusion & Analysis (Alpha={alpha})...")

        for rname in tqdm(all_active_rels, desc="Fusing"):
            rs = rule_scores.get(rname)
            ms = mg_scores.get(rname)
            
            # Call helper function for fusion (ensure _analyze_and_fuse_scores is added to the class)
            comb, rs_p, ms_p, cosine, cat = self._analyze_and_fuse_scores(rs, ms, alpha, rname)
            
            matrix_pack[rname] = (comb, rs_p, ms_p)
            rel_meta_info[rname] = {'cosine': cosine, 'cat': cat}

        # --- 4. Three-way synchronized evaluation (Evaluation Loop) ---
        if rel is None:
            test_rdf = random.sample(target_rdf, min(pred_num, len(target_rdf))) if pred_num else target_rdf
            if self.rule_inv: test_rdf = test_rdf + [[k, 'inv_' + j, i] for i, j, k in test_rdf]
        else:
            test_rdf = [i for i in target_rdf if i[1] == rel.replace('inv_', '')]
            if pred_num: test_rdf = random.sample(test_rdf, min(pred_num, len(test_rdf)))
            if 'inv_' in rel: test_rdf = [[k, 'inv_' + j, i] for i, j, k in test_rdf]

        # Statistics container: for generating log report
        per_rel_stats = defaultdict(lambda: {'mrr_c': [], 'mrr_r': [], 'mrr_m': []})
        
        # Global metrics container: for function return (Standard)
        global_res = {'mrr': [], 'h1': [], 'h10': []}
        # Global metrics container: for function return (Plus)
        global_res_p = {'mrr': [], 'h1': [], 'h10': []}

        # --- Internal function: strictly replicate original KGC logic ---
        def _get_ranks(mat, h_i, t_i, f_ents):
            """
            Returns (rank_std, rank_plus)
            If cannot predict, returns (None, None)
            """
            if mat is None: return None, None
            row = mat[h_i]
            if row.nnz == 0: return None, None
            
            # 1. Get scores and filter
            # Use todense() to convert to numpy array
            s_arr = np.array(row.todense()).squeeze()
            s_arr[f_ents] = -np.inf
            
            target_score = s_arr[t_i]

            # 2. Calculate Plus Rank (logic: count of strictly greater + 1)
            # Corresponds to original code: rank_ = np.sum(score > score[self.ent2idx[q_t]]).item() + 1
            rank_plus = np.sum(s_arr > target_score).item() + 1
            
            # 3. Calculate Standard Rank (logic: argsort sorting)
            # Corresponds to original code: 
            # pred_ranks = np.argsort(score)[::-1]
            # rank = (pred_ranks == self.ent2idx[q_t]).nonzero()[0].item() + 1
            pred_ranks = np.argsort(s_arr)[::-1]
            rank_indices = (pred_ranks == t_i).nonzero()[0]
            
            if rank_indices.size == 0:
                return None, None
            
            rank_std = rank_indices.item() + 1
            
            return rank_std, rank_plus

        # --- Loop evaluation ---
        for rdf in tqdm(test_rdf, desc="Evaluating 3-Way"):
            h, r, t = parse_triple(rdf)
            if r not in matrix_pack: continue
            
            comb_mat, rs_mat, ms_mat = matrix_pack[r]
            h_idx, t_idx = self.ent2idx[h], self.ent2idx[t]
            filter_ents = list(set(self.truth[(h, r)]) - set([t_idx]))

            # 1. Calculate Combined Rank (get both Std and Plus)
            rank_c, rank_c_p = _get_ranks(comb_mat, h_idx, t_idx, filter_ents)
            if rank_c is None: continue 

            # 2. Calculate Chain Rank (for comparison only, Std is sufficient)
            rank_r, _ = _get_ranks(rs_mat, h_idx, t_idx, filter_ents)
            
            # 3. Calculate Graph Rank (for comparison only, Std is sufficient)
            rank_m, _ = _get_ranks(ms_mat, h_idx, t_idx, filter_ents)

            # --- Record data for log report (based on Standard MRR only) ---
            per_rel_stats[r]['mrr_c'].append(1.0 / rank_c)
            per_rel_stats[r]['mrr_r'].append(1.0 / rank_r if rank_r else 0.0)
            per_rel_stats[r]['mrr_m'].append(1.0 / rank_m if rank_m else 0.0)

            # --- Record global metrics (Combined) ---
            # Standard
            global_res['mrr'].append(1.0 / rank_c)
            global_res['h1'].append(1 if rank_c <= 1 else 0)
            global_res['h10'].append(1 if rank_c <= 10 else 0)
            
            # Plus
            global_res_p['mrr'].append(1.0 / rank_c_p)
            global_res_p['h1'].append(1 if rank_c_p <= 1 else 0)
            global_res_p['h10'].append(1 if rank_c_p <= 10 else 0)

        # --- 5. Complementarity analysis and log writing ---
        analysis_log_path = os.path.join(self.path, "complementary_analysis.txt")
        complementary_count = 0
        total_rels = len(per_rel_stats)
        
        with open(analysis_log_path, "w", encoding="utf-8") as f:
            f.write(f"=== Complementary Analysis Report ===\n")
            f.write(f"Alpha: {alpha}\n")
            f.write(f"Total Relations Evaluated: {total_rels}\n\n")
            f.write(f"{'RELATION':<35} | {'MRR_Comb':<8} | {'MRR_Rule':<8} | {'MRR_Graph':<8} | {'Cosine':<8} | {'Status'}\n")
            f.write("-" * 110 + "\n")

            for r, stats in per_rel_stats.items():
                mean_c = np.mean(stats['mrr_c']) if stats['mrr_c'] else 0.0
                mean_r = np.mean(stats['mrr_r']) if stats['mrr_r'] else 0.0
                mean_m = np.mean(stats['mrr_m']) if stats['mrr_m'] else 0.0
                
                cosine = rel_meta_info.get(r, {}).get('cosine', 0.0)
                
                # Complementarity condition: Combined outperforms both
                is_complementary = (mean_c > mean_r) and (mean_c > mean_m)
                status = "COMPLEMENTARY" if is_complementary else "   -"
                
                if is_complementary:
                    complementary_count += 1
                    f.write(f"{r:<35} | {mean_c:.4f}   | {mean_r:.4f}   | {mean_m:.4f}   | {cosine:.4f}   | {status}\n")
                    f.write(f"   -> Gains: +{mean_c - mean_r:.4f} (vs Rule), +{mean_c - mean_m:.4f} (vs Graph)\n")
                    f.write("-" * 50 + "\n")
            
            f.write(f"\nSummary: Found {complementary_count} complementary relations out of {total_rels}.\n")

        self.logger.info(f"Complementary analysis saved to {analysis_log_path}")

        # --- 6. Calculate final averages and return (complete Plus metrics calculation) ---
        def safe_mean(l): return np.mean(l) if l else 0.0
        
        mrr_val = safe_mean(global_res['mrr'])
        hit1_val = safe_mean(global_res['h1'])
        hit10_val = safe_mean(global_res['h10'])
        
        mrr_p_val = safe_mean(global_res_p['mrr'])
        hit1_p_val = safe_mean(global_res_p['h1'])
        hit10_p_val = safe_mean(global_res_p['h10'])

        log_prefix = "Evaluation" if eval else "Combined"
        self.logger.info(f"{log_prefix} Results - MRR {mrr_val:.4f}\t Hits@1 {hit1_val:.4f}\t Hits@10 {hit10_val:.4f}")
        self.logger.info(f"{log_prefix} Results+ - MRR {mrr_p_val:.4f}\t Hits@1 {hit1_p_val:.4f}\t Hits@10 {hit10_p_val:.4f}")

        # Return complete 6 metrics + num_eval
        num_eval = len(global_res['mrr'])
        return mrr_val, hit1_val, hit10_val, mrr_p_val, hit1_p_val, hit10_p_val, num_eval
    
    def switch_rel(self, rel):
        try:
            del self.adj_dataset_eval.buffer[rel]
        except: pass

    def KGC_unified(self, rules, metagraphs, alpha=0.3, pred_num=None, rel=None, eval=False, 
                   mode='intersection', fallback_rank='worst'):
        """
        Unified evaluation method: ensure Chain, Graph, Combined use exactly the same test samples.
        
        Args:
            mode: 'intersection' - only evaluate samples both methods can predict (strict fair comparison)
                  'union' - evaluate samples either method can predict (give worst rank e_num if cannot predict)
                  'chain_base' - use Chain-predictable samples as baseline
                  'graph_base' - use Graph-predictable samples as baseline
            fallback_rank: 'worst' - give worst rank (e_num) when cannot predict
                          'random' - give random rank (between 1 and e_num) when cannot predict
        
        Returns:
            dict: {
                'chain': (mrr, h1, h10, mrr_p, h1_p, h10_p, num_eval),
                'graph': (mrr, h1, h10, mrr_p, h1_p, h10_p, num_eval),
                'combined': (mrr, h1, h10, mrr_p, h1_p, h10_p, num_eval),
                'sample_stats': {...}
            }
        """
        # --- 1. Data preparation ---
        adj_dataset = self.adj_dataset if not eval else self.adj_dataset_eval
        target_rdf = self.test_rdf if not eval else self.valid_rdf
        idx2rel = self.rdict.idx2rel
        csr_mats_by_name = {r: M.tocsr() for r, M in adj_dataset.matrices.items()}
        rel_iter = list(rules.keys()) if rel is None else [rel.replace('inv_', '')]

        # --- 2. Build Chain score matrix ---
        rule_scores = {}
        adj_dataset.update_rule(rules)
        for rname in tqdm(rel_iter, desc="Building Chain scores"):
            if rname in rules:
                _, mat = adj_dataset.rel2adj(rname)
                if mat.nnz > 0: 
                    rule_scores[rname] = mat

        # --- 3. Build Graph score matrix ---
        mg_scores = {}
        if metagraphs and isinstance(next(iter(metagraphs.keys())), int):
            mg_by_rel = defaultdict(list)
            for _, lst in metagraphs.items():
                for mg in lst:
                    if 'explains' in mg: 
                        mg_by_rel[mg['explains']].append(mg)
        else:
            mg_by_rel = defaultdict(list, metagraphs or {})

        for rname in tqdm(rel_iter, desc="Building Graph scores"):
            if rname not in mg_by_rel: 
                continue
            mats, weights = [], []
            for mg in mg_by_rel.get(rname, []):
                key = self._mg_cache_key(mg)
                Pm = self._mg_pred_cache.get(key)
                if Pm is None:
                    Pm = self._compute_metagraph_matrix(mg, csr_mats_by_name, idx2rel)
                    self._mg_pred_cache[key] = Pm
                if Pm.nnz > 0:
                    mats.append(Pm)
                    weights.append(float(mg["score"][self.score_id]))
            
            if mats:
                acc = mats[0].astype(np.float32) * weights[0]
                for Pm, w in zip(mats[1:], weights[1:]):
                    acc += Pm.astype(np.float32) * w
                if acc.nnz > 0: 
                    mg_scores[rname] = acc.tocsr()

        # --- 4. Build Combined fusion matrix ---
        combined_scores = {}
        all_rels = set(rule_scores.keys()) | set(mg_scores.keys())
        
        for rname in tqdm(all_rels, desc="Fusing scores"):
            rs = rule_scores.get(rname)
            ms = mg_scores.get(rname)
            comb, _, _, _, _ = self._analyze_and_fuse_scores(rs, ms, alpha, rname)
            if comb is not None and comb.nnz > 0:
                combined_scores[rname] = comb

        # --- 5. Prepare test samples ---
        if rel is None:
            test_rdf = random.sample(target_rdf, min(pred_num, len(target_rdf))) if pred_num else target_rdf
            if self.rule_inv:
                test_rdf = test_rdf + [[k, 'inv_' + j, i] for i, j, k in test_rdf]
        else:
            test_rdf = [i for i in target_rdf if i[1] == rel.replace('inv_', '')]
            if pred_num:
                test_rdf = random.sample(test_rdf, min(pred_num, len(test_rdf)))
            if 'inv_' in rel:
                test_rdf = [[k, 'inv_' + j, i] for i, j, k in test_rdf]

        # --- 6. Unified evaluation function ---
        def _compute_rank(mat, h_idx, t_idx, filter_ents):
            """Calculate ranking, Returns (rank_std, rank_plus) or (None, None)"""
            if mat is None:
                return None, None
            row = mat[h_idx]
            if row.nnz == 0:
                return None, None
            
            s_arr = np.array(row.todense()).squeeze()
            s_arr[filter_ents] = -np.inf
            target_score = s_arr[t_idx]
            
            # Plus rank
            rank_plus = np.sum(s_arr > target_score).item() + 1
            
            # Standard rank
            pred_ranks = np.argsort(s_arr)[::-1]
            rank_indices = (pred_ranks == t_idx).nonzero()[0]
            if rank_indices.size == 0:
                return None, None
            rank_std = rank_indices.item() + 1
            
            return rank_std, rank_plus

        # --- 7. Three-way unified evaluation loop ---
        # Results container
        chain_res = {'mrr': [], 'h1': [], 'h10': [], 'mrr_p': [], 'h1_p': [], 'h10_p': []}
        graph_res = {'mrr': [], 'h1': [], 'h10': [], 'mrr_p': [], 'h1_p': [], 'h10_p': []}
        comb_res = {'mrr': [], 'h1': [], 'h10': [], 'mrr_p': [], 'h1_p': [], 'h10_p': []}
        
        # Statistics
        stats = {
            'total_samples': len(test_rdf),
            'chain_only': 0,      # Only Chain can predict
            'graph_only': 0,      # Only Graph can predict
            'both': 0,            # Both can predict
            'neither': 0,         # Neither can predict
            'evaluated': 0        # Actual evaluated samples
        }
        
        # Complementarity analysis
        complementary_stats = {
            'chain_better': 0,    # Chain outperforms Graph
            'graph_better': 0,    # Graph outperforms Chain
            'combined_best': 0,   # Combined is best
            'tie': 0              # Tie
        }

        worst_rank = self.e_num  # Worst rank (for fallback)
        
        def get_fallback_rank():
            """Get fallback rank: return worst rank or random rank based on fallback_rank parameter"""
            if fallback_rank == 'random':
                return random.randint(1, self.e_num)
            else:  # 'worst'
                return worst_rank

        for rdf in tqdm(test_rdf, desc=f"Unified Eval ({mode})"):
            h, r, t = parse_triple(rdf)
            h_idx, t_idx = self.ent2idx[h], self.ent2idx[t]
            filter_ents = list(set(self.truth[(h, r)]) - set([t_idx]))

            # Get score matrices for three methods
            chain_mat = rule_scores.get(r)
            graph_mat = mg_scores.get(r)
            comb_mat = combined_scores.get(r)

            # Calculate rankings
            rank_chain, rank_chain_p = _compute_rank(chain_mat, h_idx, t_idx, filter_ents)
            rank_graph, rank_graph_p = _compute_rank(graph_mat, h_idx, t_idx, filter_ents)
            rank_comb, rank_comb_p = _compute_rank(comb_mat, h_idx, t_idx, filter_ents)

            # Classify samples
            chain_can = rank_chain is not None
            graph_can = rank_graph is not None

            if chain_can and graph_can:
                stats['both'] += 1
            elif chain_can and not graph_can:
                stats['chain_only'] += 1
            elif not chain_can and graph_can:
                stats['graph_only'] += 1
            else:
                stats['neither'] += 1

            # --- Decide whether to evaluate based on mode ---
            should_eval = False
            
            if mode == 'intersection':
                # Only evaluate samples both methods can predict
                should_eval = chain_can and graph_can
            elif mode == 'union':
                # Evaluate samples either method can predict
                should_eval = chain_can or graph_can
            elif mode == 'chain_base':
                # Use Chain-predictable samples as baseline
                should_eval = chain_can
            elif mode == 'graph_base':
                # Use Graph-predictable samples as baseline
                should_eval = graph_can

            if not should_eval:
                continue

            stats['evaluated'] += 1

            # --- Handle missing predictions: ensure all methods evaluate on same sample set ---
            # union mode: evaluate if either method can predict, give fallback rank otherwise
            # graph_base mode: use Graph as baseline, give fallback rank when Chain cannot predict
            # chain_base mode: use Chain as baseline, give fallback rank when Graph cannot predict
            if mode == 'union':
                if rank_chain is None:
                    fb_rank = get_fallback_rank()
                    rank_chain, rank_chain_p = fb_rank, fb_rank
                if rank_graph is None:
                    fb_rank = get_fallback_rank()
                    rank_graph, rank_graph_p = fb_rank, fb_rank
                if rank_comb is None:
                    fb_rank = get_fallback_rank()
                    rank_comb, rank_comb_p = fb_rank, fb_rank
            elif mode == 'graph_base':
                # Use Graph as baseline, give fallback rank when Chain cannot predict
                if rank_chain is None:
                    fb_rank = get_fallback_rank()
                    rank_chain, rank_chain_p = fb_rank, fb_rank
                if rank_comb is None:
                    fb_rank = get_fallback_rank()
                    rank_comb, rank_comb_p = fb_rank, fb_rank
            elif mode == 'chain_base':
                # Use Chain as baseline, give fallback rank when Graph cannot predict
                if rank_graph is None:
                    fb_rank = get_fallback_rank()
                    rank_graph, rank_graph_p = fb_rank, fb_rank
                if rank_comb is None:
                    fb_rank = get_fallback_rank()
                    rank_comb, rank_comb_p = fb_rank, fb_rank

            # --- Record Chain result (rank_chain is definitely not None now) ---
            if rank_chain is not None:
                chain_res['mrr'].append(1.0 / rank_chain)
                chain_res['h1'].append(1 if rank_chain <= 1 else 0)
                chain_res['h10'].append(1 if rank_chain <= 10 else 0)
                chain_res['mrr_p'].append(1.0 / rank_chain_p)
                chain_res['h1_p'].append(1 if rank_chain_p <= 1 else 0)
                chain_res['h10_p'].append(1 if rank_chain_p <= 10 else 0)

            # --- Record Graph result ---
            if rank_graph is not None:
                graph_res['mrr'].append(1.0 / rank_graph)
                graph_res['h1'].append(1 if rank_graph <= 1 else 0)
                graph_res['h10'].append(1 if rank_graph <= 10 else 0)
                graph_res['mrr_p'].append(1.0 / rank_graph_p)
                graph_res['h1_p'].append(1 if rank_graph_p <= 1 else 0)
                graph_res['h10_p'].append(1 if rank_graph_p <= 10 else 0)

            # --- Record Combined result ---
            if rank_comb is not None:
                comb_res['mrr'].append(1.0 / rank_comb)
                comb_res['h1'].append(1 if rank_comb <= 1 else 0)
                comb_res['h10'].append(1 if rank_comb <= 10 else 0)
                comb_res['mrr_p'].append(1.0 / rank_comb_p)
                comb_res['h1_p'].append(1 if rank_comb_p <= 1 else 0)
                comb_res['h10_p'].append(1 if rank_comb_p <= 10 else 0)

            # --- Complementarity statistics (only when both can predict) ---
            if chain_can and graph_can and rank_comb is not None:
                if rank_chain < rank_graph:
                    complementary_stats['chain_better'] += 1
                elif rank_graph < rank_chain:
                    complementary_stats['graph_better'] += 1
                else:
                    complementary_stats['tie'] += 1
                
                if rank_comb < rank_chain and rank_comb < rank_graph:
                    complementary_stats['combined_best'] += 1

        # --- 8. Calculate final metrics ---
        def safe_mean(lst):
            return np.mean(lst) if lst else 0.0

        def pack_results(res_dict):
            return (
                safe_mean(res_dict['mrr']),
                safe_mean(res_dict['h1']),
                safe_mean(res_dict['h10']),
                safe_mean(res_dict['mrr_p']),
                safe_mean(res_dict['h1_p']),
                safe_mean(res_dict['h10_p']),
                len(res_dict['mrr'])
            )

        chain_metrics = pack_results(chain_res)
        graph_metrics = pack_results(graph_res)
        comb_metrics = pack_results(comb_res)

        # --- 9. Log output ---
        self.logger.info(f"\n{'='*60}")
        self.logger.info(f"Unified Evaluation Results (mode={mode}, alpha={alpha}, fallback={fallback_rank})")
        self.logger.info(f"{'='*60}")
        self.logger.info(f"Sample Statistics:")
        self.logger.info(f"  Total samples: {stats['total_samples']}")
        self.logger.info(f"  Both can predict: {stats['both']}")
        self.logger.info(f"  Chain only: {stats['chain_only']}")
        self.logger.info(f"  Graph only: {stats['graph_only']}")
        self.logger.info(f"  Neither: {stats['neither']}")
        self.logger.info(f"  Actually evaluated: {stats['evaluated']}")
        self.logger.info(f"")
        self.logger.info(f"Performance (on {stats['evaluated']} samples):")
        self.logger.info(f"  Chain:    MRR={chain_metrics[0]:.4f}  H@1={chain_metrics[1]:.4f}  H@10={chain_metrics[2]:.4f}")
        self.logger.info(f"  Graph:    MRR={graph_metrics[0]:.4f}  H@1={graph_metrics[1]:.4f}  H@10={graph_metrics[2]:.4f}")
        self.logger.info(f"  Combined: MRR={comb_metrics[0]:.4f}  H@1={comb_metrics[1]:.4f}  H@10={comb_metrics[2]:.4f}")
        self.logger.info(f"")
        self.logger.info(f"Complementary Analysis (on {stats['both']} samples where both predict):")
        self.logger.info(f"  Chain better: {complementary_stats['chain_better']}")
        self.logger.info(f"  Graph better: {complementary_stats['graph_better']}")
        self.logger.info(f"  Tie: {complementary_stats['tie']}")
        self.logger.info(f"  Combined best (beats both): {complementary_stats['combined_best']}")
        self.logger.info(f"{'='*60}\n")

        # --- 10. Save detailed analysis ---
        analysis_path = os.path.join(self.path, f"unified_eval_{mode}.txt")
        with open(analysis_path, "w", encoding="utf-8") as f:
            f.write(f"Unified Evaluation Report\n")
            f.write(f"Mode: {mode}\n")
            f.write(f"Alpha: {alpha}\n")
            f.write(f"{'='*60}\n\n")
            
            f.write(f"Sample Distribution:\n")
            f.write(f"  Total: {stats['total_samples']}\n")
            f.write(f"  Both predict: {stats['both']} ({100*stats['both']/stats['total_samples']:.1f}%)\n")
            f.write(f"  Chain only: {stats['chain_only']} ({100*stats['chain_only']/stats['total_samples']:.1f}%)\n")
            f.write(f"  Graph only: {stats['graph_only']} ({100*stats['graph_only']/stats['total_samples']:.1f}%)\n")
            f.write(f"  Neither: {stats['neither']} ({100*stats['neither']/stats['total_samples']:.1f}%)\n")
            f.write(f"  Evaluated: {stats['evaluated']}\n\n")
            
            f.write(f"Performance Comparison:\n")
            f.write(f"{'Method':<12} | {'MRR':<8} | {'H@1':<8} | {'H@10':<8} | {'Samples':<8}\n")
            f.write(f"{'-'*55}\n")
            f.write(f"{'Chain':<12} | {chain_metrics[0]:.4f}   | {chain_metrics[1]:.4f}   | {chain_metrics[2]:.4f}   | {chain_metrics[6]:<8}\n")
            f.write(f"{'Graph':<12} | {graph_metrics[0]:.4f}   | {graph_metrics[1]:.4f}   | {graph_metrics[2]:.4f}   | {graph_metrics[6]:<8}\n")
            f.write(f"{'Combined':<12} | {comb_metrics[0]:.4f}   | {comb_metrics[1]:.4f}   | {comb_metrics[2]:.4f}   | {comb_metrics[6]:<8}\n\n")
            
            f.write(f"Complementary Analysis:\n")
            if stats['both'] > 0:
                f.write(f"  Chain better than Graph: {complementary_stats['chain_better']} ({100*complementary_stats['chain_better']/stats['both']:.1f}%)\n")
                f.write(f"  Graph better than Chain: {complementary_stats['graph_better']} ({100*complementary_stats['graph_better']/stats['both']:.1f}%)\n")
                f.write(f"  Combined beats both: {complementary_stats['combined_best']} ({100*complementary_stats['combined_best']/stats['both']:.1f}%)\n")

        self.logger.info(f"Analysis saved to {analysis_path}")

        return {
            'chain': chain_metrics,
            'graph': graph_metrics,
            'combined': comb_metrics,
            'sample_stats': stats,
            'complementary_stats': complementary_stats
        }