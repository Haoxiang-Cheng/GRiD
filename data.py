from utils import load_txt, parse_triple, set_configure
from collections import defaultdict
from itertools import chain
import random
from scipy.sparse import identity, csr_matrix
from copy import deepcopy
from tqdm import tqdm
import torch
import numpy as np
import re
import os
import pandas as pd
import csv, json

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
        # if inv:
        #     self.train_rdf = self.train_rdf+[[k,'inv_'+j,i] for i,j,k in self.train_rdf]
        #     self.valid_rdf = self.valid_rdf+[[k,'inv_'+j,i] for i,j,k in self.valid_rdf]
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
        # self.heads=[r for r in self.rdict.rel2idx if "inv_" not in r and len(r)>3]
        self.heads=sorted([r for r in self.rdict.rel2idx if "inv_" not in r], key=lambda x:len(self.graph_r2hrt[x]), reverse=True)
        self.logger.info(f'Sizes: {[":".join([r, str(len(self.graph_r2hrt[r]))]) for r in self.heads]}')

    def sample(self, r, max_len, anchor_num, show_progress=True):
        samples = random.sample(self.graph_r2hrt[r], anchor_num) if anchor_num<len(self.graph_r2hrt[r]) else self.graph_r2hrt[r]
        path_dict = defaultdict(list)
        sample_iter = tqdm(samples) if show_progress else samples
        for anchor_h, anchor_r, anchor_t in sample_iter:
            attempt = 0
            stack = [(anchor_h, anchor_h)]
            path_dict_tmp, expended_node = defaultdict(list), set()
            while len(stack) > 0 and attempt<100000:
                cur_path, cur_t = stack.pop(-1)
                rt_list = self.graph_h2rt[cur_t] if cur_t in self.graph_h2rt else []
                # Step once for all out-going edges if possible
                if len(cur_path.split(self.sep)) < 2*max_len and len(rt_list) > 0 and cur_t not in expended_node:
                    # rt_list = random.sample(rt_list, 3) if len(rt_list) >= 3 else rt_list
                    for r_, t_ in rt_list:
                        # if r_ != anchor_r and t_!=anchor_t:
                        stack.append((f'{cur_path}{self.sep}{r_}{self.sep}{t_}', t_)); attempt+=1
                    
                    if cur_t == anchor_t and len(cur_path.split(self.sep)) == 3 and cur_path.split(self.sep)[1] != anchor_r:
                        cur_path_seq = cur_path.split(self.sep); rel_seq, ent_seq = cur_path_seq[1::2], cur_path_seq[::2]
                        path_dict_tmp[tuple(rel_seq)].append(cur_path)
                    
                    if cur_t == anchor_t and len(cur_path.split(self.sep)) > 3:
                        cur_path_seq = cur_path.split(self.sep); rel_seq, ent_seq = cur_path_seq[1::2], cur_path_seq[::2]
                        path_dict_tmp[tuple(rel_seq)].append(cur_path)

                else:
                    cur_path_seq = cur_path.split(self.sep); rel_seq, ent_seq = cur_path_seq[1::2], cur_path_seq[::2]
                    if anchor_t == ent_seq[-1]:
                        path_dict_tmp[tuple(rel_seq)].append(cur_path)
                expended_node.add(cur_t)
            
            for rel_seq, paths in path_dict_tmp.items():
                if len(rel_seq)==1 and rel_seq[0] == r: continue
                paths_ = paths
                # paths_ = random.sample(paths, 2) if len(paths) > 2 and len(rel_seq)>3 else paths
                path_dict[rel_seq].extend(paths_)

        return path_dict, samples

    def cal_score(self, rule_head, rule_body):
        # Lazy initialization of matrix cache
        if not hasattr(self, 'matrix_cache'):
            self.matrix_cache = {}

        rel_dict = self.graph_r2ht
        matrix_dict = {}
        
        # Identify all unique relations needed
        needed_rels = set(rule_body)
        needed_rels.add(rule_head)
        
        for rel in needed_rels:
            if rel in self.matrix_cache:
                matrix_dict[rel] = self.matrix_cache[rel]
            else:
                pairs = rel_dict[rel]
                if not pairs:
                    mat = csr_matrix((self.N, self.N), dtype=np.float32)
                else:
                    # Use numpy for faster array creation
                    pairs_arr = np.array(pairs)
                    heads = pairs_arr[:, 0]
                    tails = pairs_arr[:, 1]
                    data = np.ones(len(heads), dtype=np.float32)
                    mat = csr_matrix((data, (heads, tails)), shape=(self.N, self.N))
                
                self.matrix_cache[rel] = mat
                matrix_dict[rel] = mat

        # Matrix multiplication chain
        if len(rule_body) == 0:
             result = identity(self.N, format='csr', dtype=np.float32)
        else:
             result = matrix_dict[rule_body[0]]
             for rel in rule_body[1:]:
                 result = result.dot(matrix_dict[rel])
        
        # Calculate Support
        result1 = result.multiply(matrix_dict[rule_head])
        supp = result1.nnz
        
        if supp == 0: 
            return 0, 0, 0, 0
        else:
            conf = float(supp/result.nnz) if result.nnz != 0 else 0
            cov = float(supp/len(rel_dict[rule_head]))
            
            # PCA Confidence
            # Get heads of the rule_head relation efficiently from CSR structure
            mat_head = matrix_dict[rule_head]
            # Rows with non-zero entries are the heads
            rel_heads_indices = np.where(np.diff(mat_head.indptr) > 0)[0]
            
            pca_neg = result[rel_heads_indices, :].nnz
            pca_conf = float(supp/pca_neg) if pca_neg != 0 else 0
            
            return supp, conf, cov, pca_conf
    
    
