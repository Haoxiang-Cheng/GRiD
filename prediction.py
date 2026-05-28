import gc
import hashlib
import math
import random
import time
from collections import OrderedDict, defaultdict
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse import csr_matrix, identity
from tqdm import tqdm

from utils import parse_triple


class ADJDataset:
    def __init__(
        self,
        fact_rdf,
        test_rdf,
        ent2idx,
        idx2rel,
        score_id=3,
        use_buffer=True,
        rule_inv=False,
        dataset_name=None,
    ):
        self.ent2idx = ent2idx
        self.e_num = len(ent2idx)
        self.idx2rel = idx2rel
        self.dataset_name = dataset_name
        self.is_yago = dataset_name == "YAGO3-10"
        self.yago_body_cache_limit = 1024
        self.yago_body_cache_max_nnz = 5_000_000
        self.yago_inverse_pair_threshold = 50_000_000
        self.use_buffer = use_buffer and (self.e_num <= 50000 or self.is_yago)
        self.score_id = score_id
        self.idx2rel_noinv = {k // 2: v for k, v in idx2rel.items() if "inv_" not in v}
        self.rule_inv = rule_inv
        self.test_ents = {i[0] for i in test_rdf}

        rel_names = tuple(self.idx2rel.values())
        rel_rows = {r: [] for r in rel_names}
        rel_cols = {r: [] for r in rel_names}
        print("Init Adjacency Matrix For Prediction...")
        for rdf in fact_rdf:
            h, r, t = parse_triple(rdf)
            h_idx, t_idx = self.ent2idx[h], self.ent2idx[t]
            rel_rows[r].append(h_idx)
            rel_cols[r].append(t_idx)
            inv_r = "inv_" + r
            if "inv_" not in r and inv_r in rel_rows:
                rel_rows[inv_r].append(t_idx)
                rel_cols[inv_r].append(h_idx)

        self.matrices = {}
        for r in rel_names:
            rows = rel_rows[r]
            if rows:
                data = np.ones(len(rows), dtype=bool)
                mat = csr_matrix(
                    (data, (rows, rel_cols[r])),
                    shape=(self.e_num, self.e_num),
                    dtype=bool,
                )
            else:
                mat = csr_matrix((self.e_num, self.e_num), dtype=bool)
            self.matrices[r] = mat

        del rel_rows, rel_cols
        gc.collect()

        self.identity = identity(self.e_num, format="csr", dtype=bool)
        self.buffer = OrderedDict() if self.is_yago else {}
        self._inverse_pair_estimate_cache = {}
        self.rules = {}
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

    @staticmethod
    def _inverse_relation_name(relation):
        if relation.startswith("inv_"):
            return relation[4:]
        return "inv_" + relation

    def _is_inverse_pair(self, left, right):
        return self._inverse_relation_name(left) == right

    def _inverse_pair_estimate(self, left):
        cached = self._inverse_pair_estimate_cache.get(left)
        if cached is not None:
            return cached

        mat = self.matrices.get(left)
        if mat is None or mat.nnz == 0:
            estimate = 0
        else:
            col_counts = np.diff(mat.tocsc().indptr).astype(np.int64, copy=False)
            estimate = int(np.dot(col_counts, col_counts))
        self._inverse_pair_estimate_cache[left] = estimate
        return estimate

    def _should_skip_body(self, body):
        if not self.is_yago or len(body) < 2:
            return False, 0

        max_estimate = 0
        for left, right in zip(body, body[1:]):
            if self._is_inverse_pair(left, right):
                estimate = self._inverse_pair_estimate(left)
                max_estimate = max(max_estimate, estimate)
                if estimate > self.yago_inverse_pair_threshold:
                    return True, estimate
        return False, max_estimate

    def _get_cached_body(self, body):
        if not self.use_buffer:
            return None
        cached = self.buffer.get(body)
        if cached is None:
            return None
        if self.is_yago:
            self.buffer.move_to_end(body)
        return cached

    def _cache_body(self, body, body_adj):
        if not self.use_buffer:
            return
        if self.is_yago:
            if body_adj.nnz > self.yago_body_cache_max_nnz:
                return
            self.buffer[body] = body_adj
            self.buffer.move_to_end(body)
            while len(self.buffer) > self.yago_body_cache_limit:
                self.buffer.popitem(last=False)
        else:
            self.buffer[body] = body_adj

    def rel2adj(self, rel):
        start_time = time.time()
        path_count = sparse.csr_matrix((self.e_num, self.e_num), dtype=np.float32)
        if rel not in self.rules:
            return rel, path_count.tocsr()

        cache_hits = 0
        cache_misses = 0
        skipped = 0
        max_body_nnz = 0
        max_inverse_estimate = 0
        rel_rules = self.rules[rel]
        for body, conf in self.rules[rel].items():
            skip_body, inverse_estimate = self._should_skip_body(body)
            max_inverse_estimate = max(max_inverse_estimate, inverse_estimate)
            if skip_body:
                skipped += 1
                continue

            body_adj = self._get_cached_body(body)
            if body_adj is not None:
                cache_hits += 1
            else:
                cache_misses += 1
                body_adj = self.identity
                for relation in body:
                    body_adj = body_adj.dot(self.matrices[relation])
                    if body_adj.nnz == 0:
                        break
                self._cache_body(body, body_adj)
            max_body_nnz = max(max_body_nnz, body_adj.nnz)
            path_count += body_adj.astype(np.float32) * conf[self.score_id]

        if self.is_yago:
            print(
                "YAGO chain-score profile "
                f"rel={rel} rules={len(rel_rules)} skipped={skipped} "
                f"cache_hit={cache_hits} cache_miss={cache_misses} "
                f"max_body_nnz={max_body_nnz} "
                f"max_inverse_pair_estimate={max_inverse_estimate} "
                f"score_nnz={path_count.nnz} time={time.time() - start_time:.2f}s"
            )
        return rel, path_count.tocsr()


class Prediction:
    def __init__(self, args, dataset):
        for key, val in vars(args).items():
            setattr(self, key, val)
        for key in ["fact_rdf", "train_rdf", "valid_rdf", "test_rdf", "ent2idx", "rdict"]:
            setattr(self, key, vars(dataset)[key])

        self.e_num = len(self.ent2idx)
        self.adj_dataset = ADJDataset(
            self.fact_rdf + self.train_rdf,
            self.test_rdf,
            self.ent2idx,
            self.rdict.idx2rel,
            score_id=self.score_id,
            rule_inv=args.rule_inv,
            dataset_name=getattr(args, "dataset", None),
        )
        self.adj_dataset_eval = ADJDataset(
            self.fact_rdf + self.train_rdf,
            self.valid_rdf,
            self.ent2idx,
            self.rdict.idx2rel,
            use_buffer=True,
            score_id=self.score_id,
            dataset_name=getattr(args, "dataset", None),
        )

        self.truth = defaultdict(list)
        for rdf in self.fact_rdf + self.train_rdf + self.valid_rdf + self.test_rdf:
            h, r, t = parse_triple(rdf)
            self.truth[(h, r)].append(dataset.ent2idx[t])
            if "inv_" not in r:
                self.truth[(t, "inv_" + r)].append(dataset.ent2idx[h])

        self._mg_pred_cache = {}
        self._mg_adj_cache = {}
        self._mg_anchor_cache = {}
        self._truth_filter_cache = {}
        self._hashlib = hashlib

    @staticmethod
    def _adj_cache_key(A):
        if not isinstance(A, np.ndarray):
            A = np.asarray(A)
        return A.shape, A.dtype.str, A.tobytes()

    def _mg_cache_key(self, mg):
        A = mg.get("adjacency_matrix")
        rel = mg.get("explains") or mg.get("rel_head")
        try:
            a_bytes = np.asarray(A).tobytes()
        except Exception:
            a_bytes = str(A).encode("utf-8")

        return self._hashlib.sha1(
            b"|".join(
                [
                    str(rel).encode("utf-8"),
                    self._hashlib.sha1(a_bytes).digest(),
                ]
            )
        ).hexdigest()

    @staticmethod
    def _normalize_minmax(mat):
        mat = mat.astype(np.float64).copy()
        if mat.nnz == 0:
            return mat
        min_val = mat.data.min()
        max_val = mat.data.max()
        if max_val > min_val:
            mat.data = (mat.data - min_val) / (max_val - min_val)
        else:
            mat.data = np.ones_like(mat.data)
        return mat

    def _fuse_scores(self, chain_score, graph_score, alpha):
        if chain_score is None or chain_score.nnz == 0:
            return graph_score.copy() if graph_score is not None else None
        if graph_score is None or graph_score.nnz == 0:
            return chain_score.copy()

        chain_norm = self._normalize_minmax(chain_score)
        graph_norm = self._normalize_minmax(graph_score)
        return ((1.0 - alpha) * chain_norm + alpha * graph_norm).tocsr()

    def _mg_parse_adj(
        self, A: np.ndarray
    ) -> Tuple[List[List[Tuple[int, int]]], np.ndarray, List[List[Tuple[int, int]]]]:
        key = self._adj_cache_key(A)
        cached = self._mg_adj_cache.get(key)
        if cached is not None:
            return cached

        k = A.shape[0]
        A_bin = A != -1
        indeg = A_bin.sum(axis=0).astype(int).ravel()
        edges_by_u = [[] for _ in range(k)]
        in_edges_by_v = [[] for _ in range(k)]

        for u in range(k):
            for v in np.flatnonzero(A_bin[u]).tolist():
                try:
                    rel_id = int(A[u, v])
                except (TypeError, ValueError):
                    continue
                if rel_id < 0:
                    continue
                edges_by_u[u].append((rel_id, v))
                in_edges_by_v[v].append((u, rel_id))
        parsed = (edges_by_u, indeg, in_edges_by_v)
        self._mg_adj_cache[key] = parsed
        return parsed

    def _mg_find_anchors(self, A: np.ndarray) -> Optional[Tuple[int, int]]:
        try:
            key = self._adj_cache_key(A)
            if key in self._mg_anchor_cache:
                return self._mg_anchor_cache[key]

            k = A.shape[0]
            if k == 0:
                return None
            edges_by_u, indeg, _ = self._mg_parse_adj(A)

            @lru_cache(maxsize=None)
            def dfs(u: int, stack: tuple = ()):
                seen = set(stack)
                if not edges_by_u[u]:
                    return 0, -1
                best_len, best_v = -10**9, -1
                for _, v_node in edges_by_u[u]:
                    if v_node in seen:
                        continue
                    length, _ = dfs(v_node, tuple(list(stack) + [u]))
                    candidate = 1 + length
                    if candidate > best_len:
                        best_len, best_v = candidate, v_node
                if best_len < 0:
                    return 0, -1
                return best_len, best_v

            best_succ, dist = {}, {}
            for u in range(k):
                length, v_node = dfs(u)
                dist[u] = int(max(length, 0))
                best_succ[u] = int(v_node) if v_node is not None else -1

            starts = [i for i in range(k) if indeg[i] == 0] or list(range(k))
            starts.sort(key=lambda u: (-dist.get(u, 0), u))
            start_node = starts[0]

            end_node = start_node
            path_trace = {start_node}
            current = start_node
            while best_succ.get(current, -1) != -1:
                current = best_succ[current]
                if current in path_trace:
                    break
                path_trace.add(current)
                end_node = current

            if start_node == end_node and k > 1:
                anchor = None
            else:
                anchor = (start_node, end_node)
            self._mg_anchor_cache[key] = anchor
            return anchor
        except Exception:
            return None

    def _compute_metagraph_matrix(
        self,
        mg: Dict[str, Any],
        csr_mats_by_name: Dict[str, csr_matrix],
        idx2rel: Dict[int, str],
    ) -> csr_matrix:
        A = mg.get("adjacency_matrix")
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
        candidate_nodes = tuple(
            v_idx for v_idx, in_edges in enumerate(in_edges_by_v)
            if v_idx != start_node and in_edges
        )
        node_states: Dict[int, csr_matrix] = {
            start_node: self.adj_dataset.identity
        }

        for _ in range(k):
            next_node_states = dict(node_states)
            updated_in_round = False

            for v_idx in candidate_nodes:
                incoming_mats = []
                for u_idx, rel_id in in_edges_by_v[v_idx]:
                    if u_idx not in node_states:
                        continue
                    rel_name = idx2rel.get(rel_id)
                    if rel_name not in csr_mats_by_name:
                        continue
                    path_mat = node_states[u_idx].dot(csr_mats_by_name[rel_name])
                    if path_mat.nnz > 0:
                        incoming_mats.append(path_mat)

                if not incoming_mats:
                    continue

                aggregated_mat = incoming_mats[0]
                for mat in incoming_mats[1:]:
                    aggregated_mat = aggregated_mat.multiply(mat)

                old_mat = next_node_states.get(v_idx)
                new_mat = old_mat + aggregated_mat if old_mat is not None else aggregated_mat
                if old_mat is None or old_mat.nnz != new_mat.nnz:
                    next_node_states[v_idx] = new_mat
                    updated_in_round = True

            node_states = next_node_states
            if not updated_in_round:
                break

        return node_states.get(end_node, csr_matrix((self.e_num, self.e_num), dtype=bool))

    @staticmethod
    def _metagraphs_by_relation(metagraphs):
        if metagraphs and isinstance(next(iter(metagraphs.keys())), int):
            grouped = defaultdict(list)
            for _, items in metagraphs.items():
                for mg in items:
                    rel = mg.get("explains") or mg.get("rel_head")
                    if rel:
                        grouped[rel].append(mg)
            return grouped
        return defaultdict(list, metagraphs or {})

    @staticmethod
    def _select_top_percentage(items, percentage, score_fn):
        if percentage >= 1.0 or len(items) <= 1:
            return list(items)
        keep_num = max(1, int(math.ceil(len(items) * float(percentage))))
        return sorted(items, key=score_fn, reverse=True)[:keep_num]

    def _select_chain_rules(self, rules, percentage):
        if percentage >= 1.0:
            return rules
        selected = {}
        for rel_name, rel_rules in (rules or {}).items():
            top_items = self._select_top_percentage(
                list(rel_rules.items()),
                percentage,
                lambda item: float(item[1][1]) + float(item[1][2]),
            )
            selected[rel_name] = dict(top_items)
        return selected

    def _build_chain_scores(self, rules, rel=None, eval=False, show_progress=True, rule_prediction_percentage=1.0):
        adj_dataset = self.adj_dataset if not eval else self.adj_dataset_eval
        selected_rules = self._select_chain_rules(rules, rule_prediction_percentage)
        adj_dataset.update_rule(selected_rules)
        rel_list = list(selected_rules.keys()) if rel is None else [rel.replace("inv_", "")]
        scores = {}

        rel_iter = tqdm(rel_list, desc="Building chain-rule scores") if show_progress else rel_list
        for rel_name in rel_iter:
            if rel_name not in selected_rules:
                continue
            rel_out, mat = adj_dataset.rel2adj(rel_name)
            if mat.nnz > 0:
                scores[rel_out] = mat
        return scores

    @staticmethod
    def _graph_quality_score(mg):
        score = mg.get("score", (0, 0.0, 0.0))
        if not isinstance(score, (list, tuple)) or len(score) < 3:
            return 0.0
        return float(score[1]) + float(score[2])

    def _should_skip_yago_metagraph(self, mg, adj_dataset, idx2rel):
        if not adj_dataset.is_yago:
            return False, 0

        A = mg.get("adjacency_matrix")
        if not isinstance(A, np.ndarray):
            A = np.asarray(A)
        if A.ndim != 2 or A.shape[0] != A.shape[1] or A.shape[0] < 3:
            return False, 0

        edges_by_u, _, _ = self._mg_parse_adj(A)
        max_estimate = 0
        for _, mid_edges in enumerate(edges_by_u):
            for left_id, mid_node in mid_edges:
                left_name = idx2rel.get(left_id)
                if left_name is None:
                    continue
                for right_id, _ in edges_by_u[mid_node]:
                    right_name = idx2rel.get(right_id)
                    if right_name is None:
                        continue
                    if adj_dataset._is_inverse_pair(left_name, right_name):
                        estimate = adj_dataset._inverse_pair_estimate(left_name)
                        max_estimate = max(max_estimate, estimate)
                        if estimate > adj_dataset.yago_inverse_pair_threshold:
                            return True, estimate
        return False, max_estimate

    def _build_graph_scores(self, metagraphs, rel=None, eval=False, show_progress=True, rule_prediction_percentage=1.0):
        adj_dataset = self.adj_dataset if not eval else self.adj_dataset_eval
        csr_mats_by_name = adj_dataset.matrices
        idx2rel = self.rdict.idx2rel
        mg_by_rel = self._metagraphs_by_relation(metagraphs)
        rel_list = list(mg_by_rel.keys()) if rel is None else [rel.replace("inv_", "")]
        scores = {}

        rel_iter = tqdm(rel_list, desc="Building graph-rule scores") if show_progress else rel_list
        for rel_name in rel_iter:
            start_time = time.time()
            mats, weights = [], []
            skipped = 0
            cache_hits = 0
            cache_misses = 0
            max_inverse_estimate = 0
            rel_mgs = self._select_top_percentage(
                mg_by_rel.get(rel_name, []),
                rule_prediction_percentage,
                self._graph_quality_score,
            )
            for mg in rel_mgs:
                key = self._mg_cache_key(mg)
                pred_matrix = self._mg_pred_cache.get(key)
                if pred_matrix is None:
                    if adj_dataset.is_yago:
                        skip_mg, inverse_estimate = self._should_skip_yago_metagraph(
                            mg, adj_dataset, idx2rel
                        )
                        max_inverse_estimate = max(max_inverse_estimate, inverse_estimate)
                        if skip_mg:
                            skipped += 1
                            self._mg_pred_cache[key] = csr_matrix(
                                (self.e_num, self.e_num), dtype=bool
                            )
                            continue
                    cache_misses += 1
                    pred_matrix = self._compute_metagraph_matrix(
                        mg, csr_mats_by_name, idx2rel
                    )
                    self._mg_pred_cache[key] = pred_matrix
                else:
                    cache_hits += 1
                if pred_matrix.nnz > 0:
                    mats.append(pred_matrix)
                    weights.append(float(mg["score"][self.score_id]))

            if not mats:
                if adj_dataset.is_yago:
                    print(
                        "YAGO graph-score profile "
                        f"rel={rel_name} metagraphs={len(rel_mgs)} skipped={skipped} "
                        f"cache_hit={cache_hits} cache_miss={cache_misses} "
                        f"max_inverse_pair_estimate={max_inverse_estimate} "
                        f"score_nnz=0 time={time.time() - start_time:.2f}s"
                    )
                continue
            acc = mats[0].astype(np.float32) * weights[0]
            for pred_matrix, weight in zip(mats[1:], weights[1:]):
                acc += pred_matrix.astype(np.float32) * weight
            if acc.nnz > 0:
                scores[rel_name] = acc.tocsr()
            if adj_dataset.is_yago:
                print(
                    "YAGO graph-score profile "
                    f"rel={rel_name} metagraphs={len(rel_mgs)} skipped={skipped} "
                    f"cache_hit={cache_hits} cache_miss={cache_misses} "
                    f"max_inverse_pair_estimate={max_inverse_estimate} "
                    f"score_nnz={acc.nnz} time={time.time() - start_time:.2f}s"
                )
        return scores

    def _target_triples(self, pred_num=None, rel=None, eval=False):
        target_rdf = self.valid_rdf if eval else self.test_rdf
        if rel is None:
            triples = target_rdf
            if pred_num and pred_num > 0:
                triples = random.sample(triples, min(pred_num, len(triples)))
            if self.rule_inv:
                triples = triples + [[t, "inv_" + r, h] for h, r, t in triples]
            return triples

        triples = [rdf for rdf in target_rdf if rdf[1] == rel.replace("inv_", "")]
        if pred_num and pred_num > 0:
            triples = random.sample(triples, min(pred_num, len(triples)))
        if "inv_" in rel:
            triples = [[t, "inv_" + r, h] for h, r, t in triples]
        return triples

    def _filter_ents(self, head, relation, t_idx):
        key = (head, relation, t_idx)
        cached = self._truth_filter_cache.get(key)
        if cached is None:
            cached = tuple(set(self.truth[(head, relation)]) - {t_idx})
            self._truth_filter_cache[key] = cached
        return cached

    def _rank_target(self, score_matrix, h_idx, t_idx, filter_ents):
        if score_matrix is None:
            return None
        row = score_matrix[h_idx]
        if row.nnz == 0:
            return None

        scores = row.toarray().ravel()
        if filter_ents:
            scores[np.fromiter(filter_ents, dtype=np.intp)] = -np.inf
        pred_ranks = np.argsort(scores)[::-1]
        rank_indices = (pred_ranks == t_idx).nonzero()[0]
        if rank_indices.size == 0:
            return None
        return rank_indices.item() + 1

    def KGC_combined(
        self,
        rules,
        metagraphs,
        alpha=0.1,
        pred_num=None,
        rel=None,
        eval=False,
        show_progress=True,
        log_results=True,
        rule_prediction_percentage=1.0,
    ):
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError("alpha must be between 0 and 1 for combined prediction")
        if not 0.0 < float(rule_prediction_percentage) <= 1.0:
            raise ValueError("rule_prediction_percentage must be in (0, 1]")

        chain_scores = self._build_chain_scores(
            rules,
            rel=rel,
            eval=eval,
            show_progress=show_progress,
            rule_prediction_percentage=rule_prediction_percentage,
        )
        graph_scores = self._build_graph_scores(
            metagraphs,
            rel=rel,
            eval=eval,
            show_progress=show_progress,
            rule_prediction_percentage=rule_prediction_percentage,
        )
        all_rels = set(chain_scores) | set(graph_scores)
        combined_scores = {}

        rel_iter = tqdm(all_rels, desc="Fusing scores") if show_progress else all_rels
        for rel_name in rel_iter:
            combined = self._fuse_scores(
                chain_scores.get(rel_name),
                graph_scores.get(rel_name),
                float(alpha),
            )
            if combined is not None and combined.nnz > 0:
                combined_scores[rel_name] = combined

        mrr, hit_1, hit_10 = [], [], []
        target_triples = self._target_triples(pred_num, rel, eval)
        triple_iter = (
            tqdm(target_triples, desc="Evaluating combined KGC")
            if show_progress
            else target_triples
        )
        for rdf in triple_iter:
            head, relation, tail = parse_triple(rdf)
            if relation not in combined_scores:
                continue

            h_idx, t_idx = self.ent2idx[head], self.ent2idx[tail]
            filter_ents = self._filter_ents(head, relation, t_idx)
            rank = self._rank_target(combined_scores[relation], h_idx, t_idx, filter_ents)
            if rank is None:
                continue

            mrr.append(1.0 / rank)
            hit_1.append(1 if rank <= 1 else 0)
            hit_10.append(1 if rank <= 10 else 0)

        mrr_val = float(np.mean(mrr)) if mrr else 0.0
        hit1_val = float(np.mean(hit_1)) if hit_1 else 0.0
        hit10_val = float(np.mean(hit_10)) if hit_10 else 0.0
        num_eval = len(mrr)
        log_prefix = "Validation" if eval else "Combined"
        if log_results:
            self.logger.info(
                f"{log_prefix} Results - MRR {mrr_val:.4f}\t "
                f"Hits@1 {hit1_val:.4f}\t Hits@10 {hit10_val:.4f}"
            )
        return mrr_val, hit1_val, hit10_val, num_eval

    def switch_rel(self, rel):
        try:
            del self.adj_dataset_eval.buffer[rel]
        except Exception:
            pass
