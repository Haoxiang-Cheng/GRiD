from tqdm import tqdm
import numpy as np
import random
import hashlib
from collections import defaultdict
from evaluator import MetaGraphEvaluator

class RuleManager:
    def __init__(self, args, data):
        for key, val in vars(args).items():
            setattr(self, key, val)
        self.data = data
        self.metrics = 2 # 0 for support, 1 for conf, 2 for cover, 3 for pca
        self.heads = data.heads if not args.rule_inv else data.heads+['inv_'+i for i in data.heads]
        self.atoms = self.heads + ['inv_'+i for i in self.heads]
        self.sep = data.sep
        self.L = args.max_len 
        self.rule_sep = '<--'
        self.body_sep = ' & '
        self.evaluator = MetaGraphEvaluator(data)

        self.rules = defaultdict(dict) # rules by head {head:{body:score,body:score}} 
        self.rel2id_map = self.data.rdict.rel2idx
        self._edge_cycle_empty_pos_cache = {}
        self._node_cycle_empty_pos_cache = {}
        self._chain_padding_cache = {}

    def _passes_quality(self, support, confidence, coverage, pca_confidence):
        if support <= 0 or confidence <= 0 or coverage <= 0 or pca_confidence <= 0:
            return False
        min_support = float(self.rule_min_support)
        return support >= min_support

    def _mg_key(self, rel, mg):
        try:
            a_bytes = np.asarray(mg.get('adjacency_matrix')).tobytes()
            rti_bytes = str(sorted((mg.get('rel_to_idx') or {}).items())).encode('utf-8')
            return hashlib.sha1(
                b'|'.join([str(rel).encode('utf-8'), a_bytes, rti_bytes])
            ).hexdigest()
        except Exception:
            return None


    def load_examples(self, rel, path_dict, show_progress=False):

        num_fliter = 0 ; num_total = 0
        rel_paths = tqdm(path_dict, desc=f"Calculate scores and loading rules for {rel}") if show_progress else path_dict
        for rel_path in rel_paths:
            if not (len(rel_path)==1 and rel_path[0] == rel):
                if tuple(rel_path) not in self.rules[rel]:
                    num_total+=1
                    (supp,conf,cov,pca) = self.data.cal_score(rel, rel_path)
                    if not self._passes_quality(supp, conf, cov, pca):
                        num_fliter+=1
                        continue
                    self.rules[rel][tuple(rel_path)] = (supp,conf,cov,pca) 
        self.rules[rel] = dict(sorted(self.rules[rel].items(), key=lambda x: x[1][1]+x[1][2], reverse=True))
        return num_fliter, num_total

    def transform_inverse_rules(self, inv_rel):
        rule_body = list(self.rules[inv_rel.replace('inv_', '')].keys())
        rule_body = [tuple(map(lambda x:'inv_'+x, reversed(i))) for i in rule_body]
        rule_body = [tuple(map(lambda x: x.replace('inv_inv_', ''), i)) for i in rule_body]
        for body in rule_body:
            self.rules[inv_rel][tuple(body)] = self.data.cal_score(inv_rel, body)
        return


    def merge_rules_to_metagraphs(self, graph_num = 500):
        metagraphs_by_size = defaultdict(list)
        total_num = 0;filter_num = 0
        total_candidates = 0
        total_unique_candidates = 0
        total_duplicate_candidates = 0
        active_heads = [head for head in self.heads if self.rules[head] != {}]
        total_steps = len(active_heads) * graph_num
        progress = tqdm(total=total_steps, desc="Generating metagraphs")
        for head in active_heads:
            rule_items = list(self.rules[head].items())
            weights = [score[1] + score[2] for _, score in rule_items]
            candidate_entries = []
            unique_candidates = {}
            for _ in range(graph_num):
                graph_type = random.choice(['linear', 'branch', 'edge_cycle', 'node_cycle'])
                candidate_rules = random.choices(rule_items, weights=weights, k=2)
                if graph_type == 'linear':
                    mgs = self._create_linear_metagraph(candidate_rules)
                elif graph_type == 'branch':
                    mgs = self._create_branch_metagraph(candidate_rules)
                elif graph_type == 'edge_cycle':
                    mgs = self._create_edge_cycle_metagraph(candidate_rules)
                else:
                    mgs = self._create_node_cycle_metagraph(candidate_rules) 

                for mg in mgs:
                    mg['explains'] = head
                    key = self._mg_key(head, mg)
                    candidate_entries.append((key, mg))
                    if key is not None and key not in unique_candidates:
                        unique_candidates[key] = mg
                progress.update(1)

            score_by_key = {}
            total_candidates += len(candidate_entries)
            total_unique_candidates += len(unique_candidates)
            total_duplicate_candidates += max(0, len(candidate_entries) - len(unique_candidates))

            for key, mg in unique_candidates.items():
                try:
                    score_by_key[key] = self.evaluator.evaluate_metagraph(
                        A_rel=mg['adjacency_matrix'], target_rel=head, rel_value_map=mg['rel_to_idx'], anchor=mg["anchors"])
                except Exception as e:
                    score_by_key[key] = (0, 0.0, 0.0, 0.0)
                    self.logger.warning(f"Error {e}.")

            for key, mg in candidate_entries:
                if key is None:
                    try:
                        supp, conf, cov, pca = self.evaluator.evaluate_metagraph(
                            A_rel=mg['adjacency_matrix'], target_rel=head, rel_value_map=mg['rel_to_idx'], anchor=mg["anchors"])
                    except Exception as e:
                        supp, conf, cov, pca = 0, 0.0, 0.0, 0.0
                        self.logger.warning(f"Error {e}.")
                else:
                    supp, conf, cov, pca = score_by_key.get(key, (0, 0.0, 0.0, 0.0))

                if not self._passes_quality(supp, conf, cov, pca):
                    filter_num += 1
                    continue

                mg["score"] = (supp, conf, cov, pca)
                size = mg['adjacency_matrix'].shape[0]
                metagraphs_by_size[size].append(mg)
                total_num += 1
        progress.close()
    
        size_stats = {key: len(metagraphs_by_size[key]) for key in sorted(metagraphs_by_size)}
        self.logger.info(
            f"Initial metagraph generation complete: {total_num} generated, "
            f"{filter_num} low-quality candidates filtered, size distribution: {size_stats}"
        )
        if hasattr(self.evaluator, "eval_cache_hits"):
            self.logger.info(
                f"Initial metagraph evaluator cache: "
                f"{self.evaluator.eval_cache_hits} hits, {self.evaluator.eval_cache_misses} misses"
            )
        self.logger.info(
            f"Initial metagraph dedup stats: candidates {total_candidates}, "
            f"unique {total_unique_candidates}, duplicates {total_duplicate_candidates}"
        )
        return metagraphs_by_size

    def _padding_chain(self,seq):
        """
        Pad linear relation matrix: input relation sequence, output adjacency matrix and relation mapping
        """
        key = tuple(seq)
        cached = self._chain_padding_cache.get(key)
        if cached is None:
            n = len(key)
            A = np.full((n + 1, n + 1), fill_value=-1, dtype=np.int32)
            rel_to_idx = {i:self.rel2id_map[i] for i in key}
            for i in range(n):
                A[i, i + 1] = rel_to_idx[key[i]]  # Note: same position can only have one edge when writing relation id
            cached = (A, rel_to_idx)
            self._chain_padding_cache[key] = cached
        A, rel_to_idx = cached
        return A.copy(), dict(rel_to_idx)

    def _update_index(self, rel_to_idx, relations, add_relation):
        if type(add_relation) is not str:
            for item in add_relation:
                if item not in rel_to_idx:
                    rel_to_idx[item] = self.rel2id_map[item]
                    relations.append(item)
        else:
            if add_relation not in rel_to_idx:
                rel_to_idx[add_relation] = self.rel2id_map[add_relation]
                relations.append(add_relation)
        return relations, rel_to_idx

    def _edge_cycle_empty_positions(self, size):
        if size not in self._edge_cycle_empty_pos_cache:
            self._edge_cycle_empty_pos_cache[size] = [
                (i, j)
                for i in range(size)
                for j in range(size)
                if i != j and not (j == i + 1 and i < size - 1)
            ]
        return self._edge_cycle_empty_pos_cache[size]

    def _node_cycle_empty_positions(self, size):
        if size not in self._node_cycle_empty_pos_cache:
            self._node_cycle_empty_pos_cache[size] = [
                (i, j)
                for i in range(size)
                for j in range(size)
                if i != j and not (j == i + 1 and i < size - 2)
            ]
        return self._node_cycle_empty_pos_cache[size]
        
    def _create_linear_metagraph(self, relations_seq):

        mg = []
        rel_names = [item[0] for item in relations_seq]
        for rel_seq in rel_names:
            rel_seq = list(rel_seq)
            A,rel_to_idx = self._padding_chain(rel_seq)
            anchors = (0, len(rel_seq))
            mg.append({'type': 'linear', 'relations': rel_seq, 'anchors': anchors, 'rel_to_idx': rel_to_idx, 'adjacency_matrix': A})       
        return mg
    def _create_branch_metagraph(self, relations_seq):

        mg = []
        rel_names = [item[0] for item in relations_seq]
        add_seq = list(set(rel_names[0]+ rel_names[1]))
        for rel_seq in rel_names:
            rel_seq = list(rel_seq)
            A, rel_to_idx = self._padding_chain(rel_seq)
            anchors = (0, len(rel_seq))  
        
            A_1 = np.full((len(A)+ 1, len(A)+ 1), fill_value=-1, dtype=np.int32)
            A_1[:A.shape[0], :A.shape[1]] = A
            A = A_1

            add_relation =  random.choices(add_seq)[0]
            i  = random.choice(range(len(rel_seq)+1))
            A[i, -1] = self.rel2id_map[add_relation]
            relations, rel_to_idx = self._update_index(rel_to_idx, rel_seq, add_relation)
    
            mg.append({'type': 'branch',"anchors": anchors ,'relations': relations, 'rel_to_idx': rel_to_idx, 'adjacency_matrix': A})
        
        return mg
        

    def _create_edge_cycle_metagraph(self, relations_seq):

        mg = []
        rel_names = [item[0] for item in relations_seq]
        add_seq = list(set(rel_names[0]+ rel_names[1]))
        for rel_seq in rel_names:
            rel_seq = list(rel_seq)
            A, rel_to_idx = self._padding_chain(rel_seq)
            anchors = (0, len(rel_seq))
            add_relation =  random.choice(add_seq)
            empty_pos = self._edge_cycle_empty_positions(A.shape[0])
            (i, j) = random.choice(empty_pos)
            A[i, j] = self.rel2id_map[add_relation]

            relations, rel_to_idx = self._update_index(rel_to_idx, rel_seq, add_relation)
            mg.append({'type': 'edge_cycle', "anchors": anchors ,'relations': relations, 'rel_to_idx': rel_to_idx, 'adjacency_matrix': A})

        return mg
    
    def _create_node_cycle_metagraph(self, relations_seq):
  
        mg = []
        rel_names = [item[0] for item in relations_seq]
        add_seq = list(set(rel_names[0]+ rel_names[1]))
        for rel_seq in rel_names:
            rel_seq = list(rel_seq)
            A, rel_to_idx = self._padding_chain(rel_seq)
            anchors = (0, len(rel_seq))  
        
            A_1 = np.full((len(A)+ 1, len(A)+ 1), fill_value=-1, dtype=np.int32)
            A_1[:A.shape[0], :A.shape[1]] = A
            A = A_1

            empty_pos = self._node_cycle_empty_positions(A.shape[0])
            add_relations =  random.choices(add_seq, k=2)
            (i, j) = random.choice(empty_pos)
            A[i, -1] = self.rel2id_map[add_relations[0]]
            A[-1, j] = self.rel2id_map[add_relations[1]]

            relations, rel_to_idx = self._update_index(rel_to_idx, rel_seq, add_relations)
            mg.append({'type': 'node_cycle', "anchors": anchors ,'relations': relations, 'rel_to_idx': rel_to_idx, 'adjacency_matrix': A})

        return mg
