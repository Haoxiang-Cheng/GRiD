import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from scipy.sparse import csr_matrix, identity
from functools import lru_cache

class MetaGraphEvaluator:

    def __init__(self, dataset):
        self.data = dataset
        self.N: int = int(dataset.N)
        
        self.rel2idx: Dict[str, int] = dict(getattr(dataset.rdict, 'rel2idx', {}))
        
        self.last_body_matrix: Optional[csr_matrix] = None
        self.last_score_matrix: Optional[csr_matrix] = None
        
        self.last_anchor: Optional[Tuple[int, int]] = None
        self._identity = identity(self.N, dtype=np.float32, format='csr')
        self._empty_matrix = csr_matrix((self.N, self.N), dtype=np.float32)
        self._adj_parse_cache = {}
        self._anchor_cache = {}
        self._rel_matrix_by_id_cache = {}
        self._metagraph_score_cache = {}
        self._score_cache_limit = 20000
        self.eval_cache_hits = 0
        self.eval_cache_misses = 0

    @staticmethod
    def _adj_cache_key(A_rel: np.ndarray):
        if not isinstance(A_rel, np.ndarray):
            A_rel = np.asarray(A_rel)
        return A_rel.shape, A_rel.dtype.str, A_rel.tobytes()

    def _score_cache_key(self, target_rel, anchor, A_rel: np.ndarray):
        return (target_rel, anchor, self._adj_cache_key(A_rel))

    # ------------------------ KG Matrix Retrieval ------------------------
    def _get_rel_matrix(self, rel_id: int) -> csr_matrix:
        cached = self._rel_matrix_by_id_cache.get(rel_id)
        if cached is not None:
            return cached

        rel_name = self.data.rdict.idx2rel.get(rel_id)
        if rel_name is None:
            return self._empty_matrix

        if hasattr(self.data, '_get_rel_matrix'):
            mat = self.data._get_rel_matrix(rel_name)
            self._rel_matrix_by_id_cache[rel_id] = mat
            return mat
        
        if hasattr(self.data, 'matrix_cache') and rel_name in self.data.matrix_cache:
            mat = self.data.matrix_cache[rel_name]
            self._rel_matrix_by_id_cache[rel_id] = mat
            return mat
            
        pairs = self.data.graph_r2ht.get(rel_name, [])
        if not pairs:
            mat = csr_matrix((self.N, self.N), dtype=np.float32)
            if hasattr(self.data, 'matrix_cache'):
                self.data.matrix_cache[rel_name] = mat
            self._rel_matrix_by_id_cache[rel_id] = mat
            return mat
            
        pairs_arr = np.array(pairs)
        heads = pairs_arr[:, 0]
        tails = pairs_arr[:, 1]
        data = np.ones(len(heads), dtype=np.float32)
        mat = csr_matrix((data, (heads, tails)), shape=(self.N, self.N))
        if hasattr(self.data, 'matrix_cache'):
            self.data.matrix_cache[rel_name] = mat
        self._rel_matrix_by_id_cache[rel_id] = mat
        
        return mat

    # ------------------------ Metrics Utilities------------------------
    @staticmethod
    def _metrics_from_body_and_head(M_b: csr_matrix, M_h: csr_matrix) -> Tuple[int, float, float, float]:
        if M_b is None or M_h is None or M_b.nnz == 0 or M_h.nnz == 0:
            return 0, 0.0, 0.0, 0.0
        M_and = M_b.multiply(M_h)
        support = int(M_and.nnz)
        if support == 0:
            return 0, 0.0, 0.0, 0.0

        nb = int(M_b.nnz)
        confidence = float(support / nb) if nb > 0 else 0.0

        nh = int(M_h.nnz)
        head_coverage = float(support / nh) if nh > 0 else 0.0

        body_has_rows = np.diff(M_b.indptr) > 0
        and_has_rows = np.diff(M_and.indptr) > 0
        valid_body = int(np.count_nonzero(body_has_rows))
        valid_pca = int(np.count_nonzero(body_has_rows & and_has_rows))
        pca_conf = float(valid_pca / valid_body) if valid_body > 0 else 0.0

        return support, confidence, head_coverage, pca_conf

    def _linear_body_relations(self, A_rel: np.ndarray, anchor: Tuple[int, int]) -> Optional[Tuple[str, ...]]:
        k = A_rel.shape[0]
        if anchor != (0, k - 1):
            return None

        rel_ids = []
        for i in range(k - 1):
            rel_id = int(A_rel[i, i + 1])
            if rel_id < 0:
                return None
            rel_ids.append(rel_id)

        expected_edges = k - 1
        if int(np.count_nonzero(A_rel != -1)) != expected_edges:
            return None

        relations = []
        for rel_id in rel_ids:
            rel_name = self.data.rdict.idx2rel.get(rel_id)
            if rel_name is None:
                return None
            relations.append(rel_name)
        return tuple(relations)

    def _evaluate_linear_chain(self, A_rel: np.ndarray, target_rel: str, anchor: Tuple[int, int], M_h: csr_matrix):
        relations = self._linear_body_relations(A_rel, anchor)
        if relations is None:
            return None

        if hasattr(self.data, '_get_body_matrix'):
            M_b = self.data._get_body_matrix(relations)
        else:
            M_b = self._identity
            for rel_name in relations:
                rel_id = self.rel2idx.get(rel_name)
                if rel_id is None:
                    return 0, 0.0, 0.0, 0.0
                M_b = M_b.dot(self._get_rel_matrix(rel_id))
                if M_b.nnz == 0:
                    break

        self.last_body_matrix = M_b
        self.last_score_matrix = M_b
        return self._metrics_from_body_and_head(M_b, M_h)

    # ------------------------Graph Structure Parsing and Anchor Inference ------------------------
    def _build_edges_from_A(self, A_rel: np.ndarray) -> Tuple[List[List[Tuple[int, int]]], np.ndarray, np.ndarray, List[List[Tuple[int, int]]]]:
        if not isinstance(A_rel, np.ndarray):
            A_rel = np.asarray(A_rel)
        key = self._adj_cache_key(A_rel)
        cached = self._adj_parse_cache.get(key)
        if cached is not None:
            return cached

        k = A_rel.shape[0]
        A_bin = (A_rel != -1)
        indeg = A_bin.sum(axis=0).astype(int).ravel()
        outdeg = A_bin.sum(axis=1).astype(int).ravel()

        edges_by_u: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
        in_edges_by_v: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
        for u in range(k):
            vs = np.flatnonzero(A_bin[u]).tolist()
            for v in vs:
                rid = int(A_rel[u, v])
                edges_by_u[u].append((rid, v))
                in_edges_by_v[v].append((u, rid))
        parsed = (edges_by_u, indeg, outdeg, in_edges_by_v)
        self._adj_parse_cache[key] = parsed
        return parsed
    
    def _compute_best_successor(self, k: int, edges_by_u: List[List[Tuple[int, int]]]):
        @lru_cache(maxsize=None)
        def dfs(u: int, stack_key: Tuple[int, ...] = ()):
            stack = set(stack_key)
            best_len = -10**9
            best_v, best_r = -1, -1
            if not edges_by_u[u]:
                return 0, -1, -1
            for rid, v in edges_by_u[u]:
                if v in stack: continue
                l, _, _ = dfs(v, tuple(list(stack_key) + [u]))
                cand = 1 + l
                if cand > best_len:
                    best_len, best_v, best_r = cand, v, rid
            if best_len < 0: return 0, -1, -1
            return best_len, best_v, best_r

        best_succ, best_rid, dist = {}, {}, {}
        for u in range(k):
            l, v, r = dfs(u)
            dist[u] = int(max(l, 0))
            best_succ[u] = int(v) if v is not None else -1
            best_rid[u] = int(r) if r is not None else -1
        return best_succ, best_rid, dist

    def anchor_nodes_from_adj(self, A_rel: np.ndarray) -> Optional[Tuple[int, int]]:
        try:
            if not isinstance(A_rel, np.ndarray): A_rel = np.asarray(A_rel)
            if A_rel.ndim != 2 or A_rel.shape[0] != A_rel.shape[1] or A_rel.shape[0] == 0: return None
            key = self._adj_cache_key(A_rel)
            if key in self._anchor_cache:
                self.last_anchor = self._anchor_cache[key]
                return self.last_anchor

            k = A_rel.shape[0]
            edges_by_u, indeg, outdeg, _ = self._build_edges_from_A(A_rel)
            best_succ, _, dist = self._compute_best_successor(k, edges_by_u)
            
            starts = [i for i in range(k) if indeg[i] == 0] or list(range(k))

            def _trace_end(u: int) -> int:
                seen, v, last = set(), u, u
                while v != -1 and v not in seen:
                    seen.add(v)
                    last = v
                    v = best_succ.get(v, -1)
                return int(last)

            cands = []
            for u in starts:
                d = dist.get(int(u), -1)
                if d >= 0: cands.append((u, d, outdeg[u], indeg[u]))
            
            if not cands: return None
            
            cands.sort(key=lambda t: (-t[1], -t[2], t[3], t[0]))
            start = int(cands[0][0])
            end = _trace_end(start)
            
            if start == end and k > 1:
                self._anchor_cache[key] = None
                return None # A single node graph is a valid case, otherwise start==end is trivial.
            
            self.last_anchor = (start, end)
            self._anchor_cache[key] = self.last_anchor
            return self.last_anchor
        except Exception:
            return None

    # ------------------------ General Metagraph Evaluation ------------------------
    def evaluate_metagraph(self,
                           A_rel: np.ndarray,
                           target_rel: str,
                           rel_value_map: dict = None, 
                           edge_value_map: dict = None, 
                           anchor: Optional[Tuple[int, int]] = None) -> Tuple[int, float, float, float]:


        if not isinstance(A_rel, np.ndarray):
            A_rel = np.asarray(A_rel)
        if A_rel.shape[0] == 0:
            return 0, 0.0, 0.0, 0.0
            
        k = A_rel.shape[0]
        N = self.N
        

        head_id = self.rel2idx.get(target_rel) if isinstance(target_rel, str) else int(target_rel)
        if head_id is None:
            return 0, 0.0, 0.0, 0.0
        M_h = self._get_rel_matrix(head_id)


        if anchor is None:
            anchor = self.anchor_nodes_from_adj(A_rel)
        if anchor is None:
            return 0, 0.0, 0.0, 0.0
        start_node, end_node = anchor
        self.last_anchor = anchor

        cache_key = self._score_cache_key(target_rel, anchor, A_rel)
        cached_score = self._metagraph_score_cache.get(cache_key)
        if cached_score is not None:
            self.eval_cache_hits += 1
            return cached_score
        self.eval_cache_misses += 1

        linear_score = self._evaluate_linear_chain(A_rel, target_rel, anchor, M_h)
        if linear_score is not None:
            if len(self._metagraph_score_cache) >= self._score_cache_limit:
                self._metagraph_score_cache.clear()
            self._metagraph_score_cache[cache_key] = linear_score
            return linear_score

        _, _, _, in_edges_by_v = self._build_edges_from_A(A_rel)
        candidate_nodes = tuple(
            v_idx for v_idx, in_edges in enumerate(in_edges_by_v)
            if v_idx != start_node and in_edges
        )


        node_states: Dict[int, csr_matrix] = {}
        node_states[start_node] = self._identity

        # 2. Iterative propagation
        for _ in range(k):
            updates = {} 

            for v_idx in candidate_nodes:
                in_edges = in_edges_by_v[v_idx]

                incoming_path_mats: List[csr_matrix] = []
                for u_idx, rel_id in in_edges:
                    if u_idx not in node_states: continue
                    
                    pred_mat = node_states[u_idx]
                    if pred_mat.nnz == 0:
                        continue
                    rel_mat = self._get_rel_matrix(rel_id)
                    if rel_mat.nnz == 0:
                        continue
                    
                    path_mat = pred_mat.dot(rel_mat)
                    if path_mat.nnz > 0:
                        incoming_path_mats.append(path_mat)

                if not incoming_path_mats: continue

                incoming_path_mats.sort(key=lambda mat: mat.nnz)
                aggregated_mat = incoming_path_mats[0]
                for mat in incoming_path_mats[1:]:
                    aggregated_mat = aggregated_mat.multiply(mat)
                    if aggregated_mat.nnz == 0:
                        break
                if aggregated_mat.nnz == 0:
                    continue
                
                old_mat = node_states.get(v_idx)
                
                if old_mat is None:
                    updates[v_idx] = aggregated_mat
                else:
                    new_mat = old_mat + aggregated_mat
                    
                    if new_mat.nnz > old_mat.nnz:
                        updates[v_idx] = new_mat
            
            if not updates:
                break
                
            node_states.update(updates)
        
        # 3. Get final rule body matrix
        M_b = node_states.get(end_node, self._empty_matrix)
        
        if M_b.nnz > 0:
            M_b.data[:] = 1.0 
        
        self.last_body_matrix = M_b
        self.last_score_matrix = M_b
        
        # 4. Calculate metrics
        score = self._metrics_from_body_and_head(M_b, M_h)
        if len(self._metagraph_score_cache) >= self._score_cache_limit:
            self._metagraph_score_cache.clear()
        self._metagraph_score_cache[cache_key] = score
        return score
