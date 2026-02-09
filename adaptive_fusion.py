"""
Adaptive fusion strategy - dynamically adjust fusion method based on Chain and Graph similarity

Core idea:
1. High similarity (>0.8): both predictions consistent -> take average or maximum
2. Medium similarity (0.3~0.8): partially complementary -> weighted average based on respective confidence
3. Low similarity (<0.3): strongly complementary -> select best or joint voting

Author: Grid Team
Date: 2026-02-02
"""

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import norm as sparse_norm


class AdaptiveFusion:
    """Adaptive fusion module"""
    
    def __init__(self, mode='dynamic'):
        """
        Args:
            mode: Fusion mode
                - 'dynamic': dynamically select strategy based on similarity
                - 'confidence': weight based on confidence
                - 'rank': rank-based fusion
                - 'ensemble': ensemble multiple strategies
        """
        self.mode = mode
        
    def compute_similarity(self, rs, ms):
        """Compute cosine similarity of two sparse matrices"""
        if rs is None or ms is None or rs.nnz == 0 or ms.nnz == 0:
            return 0.0
        
        dot_prod = rs.multiply(ms).sum()
        norm_r = sparse_norm(rs)
        norm_m = sparse_norm(ms)
        cosine = dot_prod / (norm_r * norm_m + 1e-9)
        
        return float(cosine)
    
    def fuse_convex(self, rs, ms, alpha):
        """Standard convex combination: (1-α)*chain + α*graph"""
        if rs is None: return ms
        if ms is None: return rs
        return (1 - alpha) * rs + alpha * ms
    
    def fuse_confidence_weighted(self, rs, ms, alpha):
        """Confidence-weighted fusion
        
        Calculate confidence for each method, dynamically adjust weights:
        w_chain = conf_chain / (conf_chain + conf_graph)
        w_graph = conf_graph / (conf_chain + conf_graph)
        """
        if rs is None: return ms
        if ms is None: return rs
        
        # Calculate confidence: use mean of non-zero elements as proxy
        conf_chain = rs.data.mean() if rs.nnz > 0 else 0.0
        conf_graph = ms.data.mean() if ms.nnz > 0 else 0.0
        
        total = conf_chain + conf_graph
        if total < 1e-6:
            return self.fuse_convex(rs, ms, alpha)
        
        # Dynamic weights: base alpha + confidence adjustment
        w_chain = (1 - alpha) * (conf_chain / total)
        w_graph = alpha * (conf_graph / total)
        
        # Normalize weights
        w_sum = w_chain + w_graph
        w_chain /= w_sum
        w_graph /= w_sum
        
        return w_chain * rs + w_graph * ms
    
    def fuse_max(self, rs, ms):
        """Element-wise maximum - suitable for high similarity cases"""
        if rs is None: return ms
        if ms is None: return rs
        return rs.maximum(ms)
    
    def fuse_union(self, rs, ms, alpha):
        """Union fusion: union of respective predictions
        
        Suitable for low similarity (strongly complementary) scenarios:
        - Keep all positive predictions from Chain
        - Keep all positive predictions from Graph
        - Use alpha to control Graph's contribution
        """
        if rs is None: return ms
        if ms is None: return rs
        
        # Create boolean mask
        rs_bool = (rs > 0).astype(np.float32)
        ms_bool = (ms > 0).astype(np.float32)
        
        # Union region
        union_mask = (rs_bool + ms_bool).minimum(1.0)
        
        # Weight by alpha within union region
        combined = (1 - alpha) * rs + alpha * ms
        
        # Keep union mask
        combined = combined.multiply(union_mask)
        
        return combined
    
    def fuse_dynamic(self, rs, ms, alpha, rname=""):
        """Dynamic fusion strategy - automatically select best method based on similarity
        
        Strategy decision tree:
        1. cosine > 0.8: highly consistent -> take maximum (mutual reinforcement)
        2. 0.3 < cosine ≤ 0.8: partially complementary -> confidence weighted
        3. cosine ≤ 0.3: strongly complementary -> union fusion
        """
        if rs is None or rs.nnz == 0:
            return ms, 'graph_only', 0.0
        if ms is None or ms.nnz == 0:
            return rs, 'chain_only', 0.0
        
        # Calculate similarity
        cosine = self.compute_similarity(rs, ms)
        
        # Strategy selection
        if cosine > 0.8:
            strategy = 'max'
            result = self.fuse_max(rs, ms)
        elif cosine > 0.3:
            strategy = 'confidence'
            result = self.fuse_confidence_weighted(rs, ms, alpha)
        else:
            strategy = 'union'
            result = self.fuse_union(rs, ms, alpha)
        
        return result, strategy, cosine
    
    def fuse_ensemble(self, rs, ms, alpha):
        """Ensemble results of multiple strategies"""
        if rs is None: return ms, {}
        if ms is None: return rs, {}
        
        # Calculate multiple fusion results
        convex = self.fuse_convex(rs, ms, alpha)
        conf_w = self.fuse_confidence_weighted(rs, ms, alpha)
        max_f = self.fuse_max(rs, ms)
        union = self.fuse_union(rs, ms, alpha)
        
        # Simple average (can also use learned weights)
        ensemble = (convex + conf_w + max_f + union) / 4.0
        
        details = {
            'convex': convex,
            'confidence': conf_w,
            'max': max_f,
            'union': union
        }
        
        return ensemble, details
    
    def __call__(self, rs, ms, alpha, rname=""):
        """Unified calling interface"""
        if self.mode == 'dynamic':
            result, strategy, cosine = self.fuse_dynamic(rs, ms, alpha, rname)
            return result, {'strategy': strategy, 'cosine': cosine}
        
        elif self.mode == 'confidence':
            result = self.fuse_confidence_weighted(rs, ms, alpha)
            cosine = self.compute_similarity(rs, ms)
            return result, {'strategy': 'confidence', 'cosine': cosine}
        
        elif self.mode == 'rank':
            # TODO: Implement rank-based fusion
            result = self.fuse_convex(rs, ms, alpha)
            return result, {'strategy': 'rank', 'cosine': 0.0}
        
        elif self.mode == 'ensemble':
            result, details = self.fuse_ensemble(rs, ms, alpha)
            return result, {'strategy': 'ensemble', 'details': details}
        
        else:
            # Default convex combination
            result = self.fuse_convex(rs, ms, alpha)
            cosine = self.compute_similarity(rs, ms)
            return result, {'strategy': 'convex', 'cosine': cosine}


# ============ Usage Example ============

def example_usage():
    """Example: how to use in Prediction class"""
    
    # 1. Initialize fusion module
    fusion = AdaptiveFusion(mode='dynamic')
    
    # 2. Assume chain and graph score matrices
    # rs: chain rule score matrix
    # ms: graph metagraph score matrix
    # alpha: fusion weight
    
    # 3. Execute fusion
    # combined, info = fusion(rs, ms, alpha=0.5, rname="relation_name")
    
    # 4. Use fusion result
    # print(f"Strategy used: {info['strategy']}")
    # print(f"Cosine similarity: {info['cosine']:.4f}")
    
    pass


if __name__ == "__main__":
    print("Adaptive Fusion Module loaded.")
    print("Strategies available: dynamic, confidence, rank, ensemble")
