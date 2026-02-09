import numpy as np
import torch
from typing import Dict, Any, List, Tuple, Optional
from scipy.sparse import csr_matrix, identity
from collections import defaultdict
from functools import lru_cache

class MetaGraphEvaluator:
    """
    Meta-graph evaluator based on adjacency matrix (fixed-point iteration method).
    Calculation rules:
      1) Build a sparse boolean adjacency matrix M_r for each relation r in KG.
      2) Determine start and end points based on input metagraph A_rel (k x k adjacency matrix).
      3) Initialize a state dictionary 'node_states', where 'node_states[start]' is N x N identity matrix I.
      4) Perform k rounds of iterative propagation:
            - In each round, for each node u in the graph, based on the current state of all predecessor nodes p
                and the relation matrix M_r of edge (p, r, u), compute path matrix to u: path(p->u) = node_states[p] @ M_r.
            - According to 'branch_mode' ('and' or 'or'), aggregate all path(p->u) matrices reaching u
                (element-wise AND or OR) to get the update for u in current round.
            - OR operation between the update and old value of node_states[u] to accumulate all possible paths.
      5) After iteration, node_states[end] is the final rule body matrix M_b.
      6) Calculate metrics (support, confidence, etc.) based on M_b and head relation matrix M_h.
    """

    def __init__(self, dataset, branch_mode: str = 'and'):
        self.data = dataset
        self.N: int = int(dataset.N)
        
        self.rel2idx: Dict[str, int] = dict(getattr(dataset.rdict, 'rel2idx', {}))
        
        # Optimization: Do NOT pre-build all relation matrices to save memory.
        # self._build_kg_mats_by_id() 
        
        self.last_body_matrix: Optional[csr_matrix] = None
        self.last_score_matrix: Optional[csr_matrix] = None
        
        # Branch aggregation semantics: 'and' (default, all branches satisfied) or 'or' (any path suffices)
        self.branch_mode = str(branch_mode).lower()
        if self.branch_mode not in ['and', 'or']:
            raise ValueError("branch_mode must be 'and' or 'or'")
            
        self.last_anchor: Optional[Tuple[int, int]] = None

    # ------------------------ KG Matrix Retrieval (Optimized) ------------------------
    def _get_rel_matrix(self, rel_id: int) -> csr_matrix:
        """
        Get relation matrix on demand. Prefer using global cache in Dataset,
        if cache miss, build temporarily but don't write to global cache (prevent OOM).
        """
        rel_name = self.data.rdict.idx2rel.get(rel_id)
        if rel_name is None:
            return csr_matrix((self.N, self.N), dtype=np.float32)
        
        # 1. Try to read global cache (Read-Only)
        if hasattr(self.data, 'matrix_cache') and rel_name in self.data.matrix_cache:
            return self.data.matrix_cache[rel_name]
            
        # 2. Cache miss, build temporarily (don't write to global cache)
        pairs = self.data.graph_r2ht.get(rel_name, [])
        if not pairs:
            return csr_matrix((self.N, self.N), dtype=np.float32)
            
        pairs_arr = np.array(pairs)
        heads = pairs_arr[:, 0]
        tails = pairs_arr[:, 1]
        data = np.ones(len(heads), dtype=np.float32)
        mat = csr_matrix((data, (heads, tails)), shape=(self.N, self.N))
        
        return mat

    # ------------------------ Metrics Utilities (no modification) ------------------------
    @staticmethod
    def _metrics_from_body_and_head(M_b: csr_matrix, M_h: csr_matrix) -> Tuple[int, float, float, float]:
        if M_b is None or M_h is None or M_b.nnz == 0 or M_h.nnz == 0:
            return 0, 0.0, 0.0, 0.0
        M_and = M_b.multiply(M_h)
        support = int(M_and.nnz)

        nb = int(M_b.nnz)
        confidence = float(support / nb) if nb > 0 else 0.0

        nh = int(M_h.nnz)
        head_coverage = float(support / nh) if nh > 0 else 0.0

        body_row_nnzs = np.asarray(M_b.getnnz(axis=1)).ravel()
        and_row_nnzs = np.asarray(M_and.getnnz(axis=1)).ravel()
        valid_body = int(np.count_nonzero(body_row_nnzs > 0))
        valid_pca = int(np.count_nonzero((body_row_nnzs > 0) & (and_row_nnzs > 0)))
        pca_conf = float(valid_pca / valid_body) if valid_body > 0 else 0.0

        return support, confidence, head_coverage, pca_conf

    # ------------------------ Helper: Graph Structure Parsing and Anchor Inference (no modification) ------------------------
    def _build_edges_from_A(self, A_rel: np.ndarray) -> Tuple[List[List[Tuple[int, int]]], np.ndarray, np.ndarray, List[List[Tuple[int, int]]]]:
        if not isinstance(A_rel, np.ndarray):
            A_rel = np.asarray(A_rel)
        k = A_rel.shape[0]
        A_bin = (A_rel != -1)
        indeg = A_bin.sum(axis=0).astype(int).ravel()
        outdeg = A_bin.sum(axis=1).astype(int).ravel()

        edges_by_u: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
        in_edges_by_v: List[List[Tuple[int, int]]] = [[] for _ in range(k)]
        for u in range(k):
            vs = np.flatnonzero(A_bin[u]).tolist()
            for v in vs:
                rid = A_rel[u, v]
                edges_by_u[u].append((rid, v))
                in_edges_by_v[v].append((u, rid))
        return edges_by_u, indeg, outdeg, in_edges_by_v
    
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
            
            if start == end and k > 1: return None # A single node graph is a valid case, otherwise start==end is trivial.
            
            self.last_anchor = (start, end)
            return self.last_anchor
        except Exception:
            return None

    # ------------------------ Core: General Metagraph Evaluation (Fixed-Point Iteration) ------------------------
    def evaluate_metagraph(self,
                           A_rel: np.ndarray,
                           target_rel: str,
                           rel_value_map: dict = None, 
                           edge_value_map: dict = None, 
                           anchor: Optional[Tuple[int, int]] = None) -> Tuple[int, float, float, float]:
        """
        Evaluate metagraph using 'fixed-point iteration' semantics, precisely handling cycles and branches.
        Optimized: reduce matrix copies, use float32, load matrices on demand.
        """
        # 0. Preprocessing and validity check
        if not isinstance(A_rel, np.ndarray):
            A_rel = np.asarray(A_rel)
        if A_rel.shape[0] == 0:
            return 0, 0.0, 0.0, 0.0
            
        k = A_rel.shape[0]
        N = self.N
        
        # Get head relation matrix (using optimized retrieval method)
        head_id = self.rel2idx.get(target_rel) if isinstance(target_rel, str) else int(target_rel)
        if head_id is None:
            return 0, 0.0, 0.0, 0.0
        M_h = self._get_rel_matrix(head_id)

        # Determine anchor points (start and end)
        if anchor is None:
            anchor = self.anchor_nodes_from_adj(A_rel)
        if anchor is None:
            return 0, 0.0, 0.0, 0.0
        start_node, end_node = anchor
        self.last_anchor = anchor

        # Parse graph structure, get incoming edges for each node
        _, _, _, in_edges_by_v = self._build_edges_from_A(A_rel)

        # 1. Initialize state
        # node_states[u] stores path matrix from start_node to u
        # Use float32 to be consistent with data.py and avoid some bool type limitations
        node_states: Dict[int, csr_matrix] = {}
        node_states[start_node] = identity(N, dtype=np.float32, format='csr')

        # 2. Iterative propagation
        # Iterate k times (maximum path length)
        for _ in range(k):
            updates = {} # Store nodes and their new matrices to be updated this round
            
            # Traverse all nodes in the graph
            for v_idx in range(k):
                if v_idx == start_node: continue
                
                in_edges = in_edges_by_v[v_idx]
                if not in_edges: continue

                # Calculate path matrices from all predecessor nodes
                incoming_path_mats: List[csr_matrix] = []
                for u_idx, rel_id in in_edges:
                    if u_idx not in node_states: continue
                    
                    pred_mat = node_states[u_idx]
                    # FIX: Use _get_rel_matrix to get matrix (no cache or lightweight cache)
                    rel_mat = self._get_rel_matrix(rel_id)
                    
                    # Matrix multiplication: R(start, u) @ M(u, v)
                    path_mat = pred_mat.dot(rel_mat)
                    if path_mat.nnz > 0:
                        incoming_path_mats.append(path_mat)

                if not incoming_path_mats: continue

                # Aggregate based on branch_mode
                if self.branch_mode == 'and':
                    aggregated_mat = incoming_path_mats[0]
                    for mat in incoming_path_mats[1:]:
                        aggregated_mat = aggregated_mat.multiply(mat)
                else: # 'or'
                    aggregated_mat = incoming_path_mats[0]
                    for mat in incoming_path_mats[1:]:
                        aggregated_mat = aggregated_mat + mat
                
                # Check if update is needed
                old_mat = node_states.get(v_idx)
                
                if old_mat is None:
                    updates[v_idx] = aggregated_mat
                else:
                    # Accumulate paths: new = old + aggregated
                    # As long as new non-zero elements appear, consider it as an update
                    # Optimization: check nnz first, if nnz increases, definitely updated
                    # If nnz unchanged, for float32 addition, values change but structure doesn't
                    # For KGC task, we mainly care about 'reachability' (support), i.e., non-zero structure.
                    # For rigor, we perform addition and check structural changes
                    
                    new_mat = old_mat + aggregated_mat
                    
                    # Strict check: if new matrix has more non-zero elements, new paths discovered
                    if new_mat.nnz > old_mat.nnz:
                        updates[v_idx] = new_mat
                    # Note: if only weights increase (same path found multiple times), not 'new state' in boolean semantics
                    # This helps fast convergence
            
            if not updates:
                break
                
            # Batch update states, avoid modifying during iteration
            node_states.update(updates)
        
        # 3. Get final rule body matrix
        M_b = node_states.get(end_node, csr_matrix((N, N), dtype=np.float32))
        
        # Ensure M_b is binary (for support calculation, we only care about reachability)
        if M_b.nnz > 0:
            M_b.data[:] = 1.0 
        
        self.last_body_matrix = M_b
        self.last_score_matrix = M_b
        
        # 4. Calculate metrics
        return self._metrics_from_body_and_head(M_b, M_h)
