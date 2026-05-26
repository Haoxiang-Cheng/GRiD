from utils import load_txt, parse_triple, set_configure
from collections import defaultdict
import random
from scipy.sparse import identity, csr_matrix
from tqdm import tqdm
import numpy as np
import re

class RelationDict:
    def __init__(self, data_dir, inv=True):
        self.rel2idx, self.idx2rel = {}, {}
        self.idx = 0; self.noninv_idx = 0
        relations = load_txt(data_dir, merge_list=True)
        decimal_pattern = re.compile(r'\d+')
        relations = [rel for rel in relations if not decimal_pattern.match(rel)]
        for rel in relations:
            self.add_relation(rel)
            if inv: self.add_relation('inv_'+rel)
            self.noninv_idx += 1

    def add_relation(self, rel):
        if rel not in self.rel2idx:
            self.rel2idx[rel] = self.idx
            self.idx2rel[self.idx] = rel
            self.idx += 1

class Dataset:
    def __init__(self, data_dir, logger, sparsity=1, inv=True):
        self.logger = logger
        self.sep = '|'
        # Entity Dict
        entities = load_txt(data_dir+'entities.txt', merge_list=True)
        self.ent2idx = {ent:idx for idx, ent in enumerate(entities)}
        self.idx2ent = {i:j for j, i in self.ent2idx.items()}
        self.N = len(self.ent2idx)
        # Relation Dict
        self.rdict = RelationDict(data_dir+'relations.txt', inv=inv)
        # Load Triples
        self.fact_rdf = load_txt(data_dir+'facts.txt.inv' if inv else 'facts.txt')
        self.fact_rdf = random.sample(self.fact_rdf, int(len(self.fact_rdf)*sparsity))
        self.train_rdf = load_txt(data_dir+'train.txt')
        self.valid_rdf = load_txt(data_dir+'valid.txt')

        self.test_rdf = load_txt(data_dir+'test.txt')
        # Create Auxiliary
        self.graph_r2hrt = defaultdict(list)
        self.graph_h2rt = defaultdict(list)
        self.graph_r2ht = defaultdict(list)
        for rdf in self.fact_rdf+self.train_rdf+self.valid_rdf:
            h, r, t = parse_triple(rdf)
            self.graph_r2hrt[r].append((h, r, t))
            self.graph_h2rt[h].append((r, t))
            self.graph_r2ht[r].append([self.ent2idx[h],self.ent2idx[t]])

        self._empty_rt = ()
        self.graph_h2rt = {h: tuple(rt_list) for h, rt_list in self.graph_h2rt.items()}
        self.matrix_cache = {}
        self._rel_head_rows_cache = {}
        self._rel_edge_count_cache = {}
        self._score_cache = {}
        self._body_matrix_cache = {}
        self._body_matrix_cache_limit = 4096

        self.heads=sorted([r for r in self.rdict.rel2idx if "inv_" not in r], key=lambda x:len(self.graph_r2hrt[x]), reverse=True)
        self.logger.info(f'Sizes: {[":".join([r, str(len(self.graph_r2hrt[r]))]) for r in self.heads]}')

    def sample(self, r, max_len, anchor_num, show_progress=True):
        samples = random.sample(self.graph_r2hrt[r], anchor_num) if anchor_num<len(self.graph_r2hrt[r]) else self.graph_r2hrt[r]
        path_dict = defaultdict(list)
        sample_iter = tqdm(samples) if show_progress else samples
        for anchor_h, anchor_r, anchor_t in sample_iter:
            attempt = 0
            stack = [(anchor_h, 0, (), (anchor_h,))]
            path_dict_tmp, expended_node = defaultdict(list), set()
            while len(stack) > 0 and attempt<100000:
                cur_t, depth, rel_seq, path_parts = stack.pop(-1)
                rt_list = self.graph_h2rt.get(cur_t, self._empty_rt)
                # Step once for all out-going edges if possible
                if depth < max_len and len(rt_list) > 0 and cur_t not in expended_node:

                    for r_, t_ in rt_list:
                        # if r_ != anchor_r and t_!=anchor_t:
                        stack.append((
                            t_,
                            depth + 1,
                            rel_seq + (r_,),
                            path_parts + (r_, t_),
                        ))
                        attempt+=1
                    
                    if cur_t == anchor_t and depth == 1 and rel_seq[0] != anchor_r:
                        path_dict_tmp[rel_seq].append(self.sep.join(path_parts))
                    
                    if cur_t == anchor_t and depth > 1:
                        path_dict_tmp[rel_seq].append(self.sep.join(path_parts))

                else:
                    if anchor_t == cur_t:
                        path_dict_tmp[rel_seq].append(self.sep.join(path_parts))
                expended_node.add(cur_t)
            
            for rel_seq, paths in path_dict_tmp.items():
                if len(rel_seq)==1 and rel_seq[0] == r: continue
                paths_ = paths
                path_dict[rel_seq].extend(paths_)

        return path_dict, samples

    def _get_rel_matrix(self, rel):
        if rel in self.matrix_cache:
            return self.matrix_cache[rel]

        pairs = self.graph_r2ht.get(rel, [])
        if not pairs:
            mat = csr_matrix((self.N, self.N), dtype=np.float32)
        else:
            pairs_arr = np.array(pairs)
            heads = pairs_arr[:, 0]
            tails = pairs_arr[:, 1]
            data = np.ones(len(heads), dtype=np.float32)
            mat = csr_matrix((data, (heads, tails)), shape=(self.N, self.N))

        self.matrix_cache[rel] = mat
        return mat

    def _get_rel_edge_count(self, rel):
        if rel not in self._rel_edge_count_cache:
            self._rel_edge_count_cache[rel] = len(self.graph_r2ht.get(rel, []))
        return self._rel_edge_count_cache[rel]

    def _get_rel_head_rows(self, rel):
        if rel not in self._rel_head_rows_cache:
            mat = self._get_rel_matrix(rel)
            self._rel_head_rows_cache[rel] = np.where(np.diff(mat.indptr) > 0)[0]
        return self._rel_head_rows_cache[rel]

    def _get_body_matrix(self, rule_body):
        if len(rule_body) == 0:
            return identity(self.N, format='csr', dtype=np.float32)
        if len(rule_body) == 1:
            return self._get_rel_matrix(rule_body[0])

        if rule_body in self._body_matrix_cache:
            return self._body_matrix_cache[rule_body]

        result = self._get_rel_matrix(rule_body[0])
        for rel in rule_body[1:]:
            result = result.dot(self._get_rel_matrix(rel))

        if len(self._body_matrix_cache) >= self._body_matrix_cache_limit:
            self._body_matrix_cache.clear()
        self._body_matrix_cache[rule_body] = result
        return result

    def cal_score(self, rule_head, rule_body):
        rule_body = tuple(rule_body)
        score_key = (rule_head, rule_body)
        if score_key in self._score_cache:
            return self._score_cache[score_key]

        result = self._get_body_matrix(rule_body)
        head_matrix = self._get_rel_matrix(rule_head)
        
        result1 = result.multiply(head_matrix)
        supp = result1.nnz
        
        if supp == 0: 
            score = (0, 0, 0, 0)
        else:
            conf = float(supp/result.nnz) if result.nnz != 0 else 0
            cov = float(supp/self._get_rel_edge_count(rule_head))
            rel_heads_indices = self._get_rel_head_rows(rule_head)
            row_nnz = np.diff(result.indptr)
            pca_neg = int(row_nnz[rel_heads_indices].sum())
            pca_conf = float(supp/pca_neg) if pca_neg != 0 else 0
            score = (supp, conf, cov, pca_conf)

        self._score_cache[score_key] = score
        return score
    
    
