"""
Step 05: Graph Construction
==============================
Constructs symmetric and mutual kNN graphs from FAISS neighbor arrays.
Stores as scipy sparse CSR matrices.

Outputs:
  - graph_symmetric_k{k}_pca{dim}.npz
  - graph_mutual_k{k}_pca{dim}.npz
  - graph_stats.csv
"""

import os
import sys
import time
import numpy as np
import pandas as pd
import gc
from scipy import sparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

logger = config.setup_logging("s05_graph")


import numba

@numba.njit(parallel=True, fastmath=True)
def _numba_snn_jaccard_direct(indptr, indices, out_data):
    n = len(indptr) - 1
    for u in numba.prange(n):
        start_u = indptr[u]
        end_u = indptr[u+1]
        deg_u = end_u - start_u
        if deg_u == 0:
            continue
            
        for e in range(start_u, end_u):
            v = indices[e]
            
            start_v = indptr[v]
            end_v = indptr[v+1]
            deg_v = end_v - start_v
            
            # Two-pointer intersection of sorted lists N(u) and N(v)
            intersect = 0
            p_u = start_u
            p_v = start_v
            
            while p_u < end_u and p_v < end_v:
                val_u = indices[p_u]
                val_v = indices[p_v]
                if val_u == val_v:
                    intersect += 1
                    p_u += 1
                    p_v += 1
                elif val_u < val_v:
                    p_u += 1
                else:
                    p_v += 1
                    
            union = deg_u + deg_v - intersect
            if union > 0:
                out_data[e] = intersect / union
            else:
                out_data[e] = 0.0

@numba.njit(parallel=True, fastmath=True)
def _numba_snn_jaccard_masked(A_indptr, A_indices, mask_indptr, mask_indices, out_data):
    n = len(mask_indptr) - 1
    for u in numba.prange(n):
        start_u_A = A_indptr[u]
        end_u_A = A_indptr[u+1]
        deg_u_A = end_u_A - start_u_A
        
        start_u_mask = mask_indptr[u]
        end_u_mask = mask_indptr[u+1]
        
        for e in range(start_u_mask, end_u_mask):
            v = mask_indices[e]
            
            start_v_A = A_indptr[v]
            end_v_A = A_indptr[v+1]
            deg_v_A = end_v_A - start_v_A
            
            # Two-pointer intersection of sorted lists N(u) and N(v)
            intersect = 0
            p_u = start_u_A
            p_v = start_v_A
            
            while p_u < end_u_A and p_v < end_v_A:
                val_u = A_indices[p_u]
                val_v = A_indices[p_v]
                if val_u == val_v:
                    intersect += 1
                    p_u += 1
                    p_v += 1
                elif val_u < val_v:
                    p_u += 1
                else:
                    p_v += 1
                    
            union = deg_u_A + deg_v_A - intersect
            if union > 0:
                out_data[e] = intersect / union
            else:
                out_data[e] = 0.0

def _snn_jaccard_edgewise(A, n, edge_mask=None, chunk_size=5_000, checkpoint_dir=None):
    """Compute SNN-Jaccard weights on the edges of `edge_mask` (defaults to A)
    using an ultra-fast parallel Numba routine.
    """
    A = A.tocsr()
    # The Numba two-pointer intersection REQUIRES per-row column indices to be
    # ascending. scipy's binary ops usually return canonical (sorted) form, but
    # that is not guaranteed across versions/paths — an unsorted row would make
    # the intersection silently undercount and corrupt every Jaccard weight with
    # no error. sort_indices() is cheap and makes the contract explicit.
    A.sort_indices()
    if edge_mask is None:
        logger.info("    Computing SNN-Jaccard in parallel via Numba...")
        out_data = np.zeros_like(A.indices, dtype=np.float32)
        t_start = time.time()
        _numba_snn_jaccard_direct(A.indptr, A.indices, out_data)
        logger.info(f"    Completed SNN-Jaccard in {time.time() - t_start:.2f}s")
        return sparse.csr_matrix((out_data, A.indices, A.indptr), shape=(n, n))
    else:
        logger.info("    Computing SNN-Jaccard (Masked) in parallel via Numba...")
        edge_mask_csr = edge_mask.tocsr()
        out_data = np.zeros_like(edge_mask_csr.indices, dtype=np.float32)
        t_start = time.time()
        _numba_snn_jaccard_masked(A.indptr, A.indices, edge_mask_csr.indptr, edge_mask_csr.indices, out_data)
        logger.info(f"    Completed Masked SNN-Jaccard in {time.time() - t_start:.2f}s")
        return sparse.csr_matrix((out_data, edge_mask_csr.indices, edge_mask_csr.indptr), shape=(n, n))


def _build_directed_csr(neighbors, distances, n, k, chunk_rows=100_000):
    """Build directed kNN CSR without materializing full COO row arrays.

    This preserves the same graph semantics as the old vectorized path, but
    bounds the temporary row/mask arrays to one chunk.
    """
    logger.info("    Building directed CSR in chunks...")
    t_start = time.time()

    indptr = np.empty(n + 1, dtype=np.int64)
    indptr[0] = 0

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = neighbors[start:end]
        row_ids = np.arange(start, end, dtype=neigh.dtype)[:, None]
        keep = (neigh >= 0) & (neigh != row_ids)
        indptr[start + 1:end + 1] = keep.sum(axis=1, dtype=np.int64)

    np.cumsum(indptr, out=indptr)
    nnz = int(indptr[-1])
    logger.info(f"    Raw directed edges: {nnz:,}")

    indices = np.empty(nnz, dtype=np.int32)
    data = np.empty(nnz, dtype=np.float32)

    for start in range(0, n, chunk_rows):
        end = min(start + chunk_rows, n)
        neigh = neighbors[start:end]
        dist = distances[start:end]
        row_ids = np.arange(start, end, dtype=neigh.dtype)[:, None]
        keep = (neigh >= 0) & (neigh != row_ids)
        out_start = int(indptr[start])
        out_end = int(indptr[end])
        indices[out_start:out_end] = neigh[keep].astype(np.int32, copy=False)
        data[out_start:out_end] = dist[keep].astype(np.float32, copy=False)

    directed = sparse.csr_matrix((data, indices, indptr), shape=(n, n), copy=False)
    directed.sort_indices()
    logger.info(f"    Directed CSR built in {time.time() - t_start:.0f}s")
    return directed


def _build_graphs(neighbors, distances, n, k, tag, graph_types=None):
    """Build symmetric and mutual kNN graphs from neighbor arrays."""
    results = {}
    if graph_types is None:
        graph_types = config.GRAPH_TYPES

    for graph_type in graph_types:
        graph_file = config.graph_path_tag(graph_type, k, tag)
        if os.path.exists(graph_file):
            logger.info(f"  [CHECKPOINT] {graph_type} graph already exists")
            results[graph_type] = sparse.load_npz(graph_file)
            continue

        logger.info(f"  Building {graph_type} kNN graph (k={k})...")
        t0 = time.time()

        directed = _build_directed_csr(neighbors, distances, n, k)

        if graph_type == "symmetric":
            # Keep edge if i→j OR j→i, weight = max(w_ij, w_ji)
            graph = directed.maximum(directed.T)
        elif graph_type == "mutual":
            # Keep edge only if i→j AND j→i, weight = avg(w_ij, w_ji)
            # mutual = element-wise minimum of presence, then average weights
            mask_ij = (directed > 0).astype(np.float32)
            mask_ji = (directed.T > 0).astype(np.float32)
            mutual_mask = mask_ij.multiply(mask_ji)
            # Average the weights
            graph = (directed + directed.T).multiply(mutual_mask) * 0.5
        elif graph_type == "snn_jaccard":
            # Build symmetric adjacency A (1 where i or j has the other as neighbor)
            A = (directed.maximum(directed.T) > 0).astype(np.int32).tocsr()
            # Delete directed before entering heavy SNN computation
            del directed
            gc.collect()
            
            cp_dir = os.path.join(config.OUTPUT_DIR, f"checkpoints_snn_k{k}_{tag}")
            graph = _snn_jaccard_edgewise(A, n, checkpoint_dir=cp_dir)
            
            # Clean up checkpoints on success
            import shutil
            if os.path.exists(cp_dir):
                shutil.rmtree(cp_dir)
            del A

        elif graph_type == "mutual_snn_jaccard":
            # SNN Jaccard restricted to mutual edges of the directed graph.
            # Compute SNN edge-wise on the mutual mask itself (cheaper and equivalent
            # since multiply(mutual_mask) would prune everything else anyway).
            mask_ij = (directed > 0)
            mutual_mask = mask_ij.multiply(directed.T > 0).astype(np.int32).tocsr()
            # Use the full symmetric adjacency for the neighborhood sets, but
            # only score the edges that survive the mutual filter.
            A = (directed.maximum(directed.T) > 0).astype(np.int32).tocsr()
            # Delete directed before entering heavy SNN computation
            del directed
            gc.collect()
            
            cp_dir = os.path.join(config.OUTPUT_DIR, f"checkpoints_mutual_snn_k{k}_{tag}")
            graph = _snn_jaccard_edgewise(A, n, edge_mask=mutual_mask, checkpoint_dir=cp_dir)
            
            # Clean up checkpoints on success
            import shutil
            if os.path.exists(cp_dir):
                shutil.rmtree(cp_dir)
            del A, mask_ij, mutual_mask

        # Ensure no self-loops and remove zeros safely
        # Note: self-loops are already excluded in raw edge filtering (keep = ... != i_idx).
        # We avoid graph.setdiag(0) on large graphs because it causes massive RAM spikes in SciPy.
        if graph.nnz < 500_000_000:
            graph.setdiag(0)
            graph.eliminate_zeros()
        else:
            logger.info("    Skipping setdiag/eliminate_zeros to prevent SciPy memory spikes on large graph.")

        elapsed = time.time() - t0
        logger.info(f"    {graph_type} graph: {graph.nnz:,} edges in {elapsed:.0f}s")

        # Save atomically. Use an uncompressed NPZ to avoid the large transient
        # memory/CPU spike from ZIP deflate on billion-entry sparse matrices.
        tmp_graph_file = graph_file + ".tmp"
        sparse.save_npz(tmp_graph_file, graph, compressed=False)
        os.replace(tmp_graph_file + ".npz", graph_file)
        logger.info(f"    Saved: {graph_file}")
        results[graph_type] = graph

        gc.collect()

    return results


def _compute_graph_stats(graphs, k, tag, append=True):
    """Compute and save graph statistics."""
    output_path = config.graph_stats_path()

    records = []
    for graph_type, graph in graphs.items():
        n = graph.shape[0]

        # Degree distribution (symmetric -> degree = row count of nonzeros)
        # Using np.diff(graph.indptr) is highly optimized and uses almost zero RAM
        degrees = np.diff(graph.indptr)

        # Connected components (skip for extremely large graphs to prevent memory OOM crashes)
        if graph.nnz < 500_000_000:
            logger.info(f"    Computing connected components for {graph_type}...")
            n_components, component_labels = sparse.csgraph.connected_components(
                graph, directed=False
            )
            component_sizes = np.bincount(component_labels)
            giant_component_size = component_sizes.max()
            giant_component_pct = giant_component_size / n * 100
        else:
            logger.info(f"    Skipping connected components analysis for {graph_type} to prevent memory OOM crash.")
            n_components = -1
            giant_component_size = -1
            giant_component_pct = -1.0

        isolated = (degrees == 0).sum()

        # Edge weight quantiles
        edge_weights = graph.data
        if len(edge_weights) > 0:
            # For extremely large graphs, compute percentiles on a sample of edge weights to save RAM
            if len(edge_weights) > 10_000_000:
                sample_weights = np.random.choice(edge_weights, size=1_000_000, replace=False)
                w_quantiles = np.percentile(sample_weights, [10, 25, 50, 75, 90])
            else:
                w_quantiles = np.percentile(edge_weights, [10, 25, 50, 75, 90])
        else:
            w_quantiles = [0] * 5

        record = {
            'graph_type': graph_type,
            'k': k,
            'reduction': tag,
            'pca_dim': config.dim_from_tag(tag),
            'n_nodes': n,
            'n_edges': graph.nnz // 2,  # undirected
            'avg_degree': degrees.mean(),
            'median_degree': np.median(degrees),
            'min_degree': degrees.min(),
            'max_degree': degrees.max(),
            'p10_degree': np.percentile(degrees, 10),
            'p25_degree': np.percentile(degrees, 25),
            'p75_degree': np.percentile(degrees, 75),
            'p90_degree': np.percentile(degrees, 90),
            'n_connected_components': n_components,
            'giant_component_pct': giant_component_pct,
            'giant_component_size': int(giant_component_size),
            'n_isolated_nodes': int(isolated),
            'edge_weight_p10': w_quantiles[0],
            'edge_weight_p25': w_quantiles[1],
            'edge_weight_p50': w_quantiles[2],
            'edge_weight_p75': w_quantiles[3],
            'edge_weight_p90': w_quantiles[4],
        }
        records.append(record)

        logger.info(f"  {graph_type}: {record['n_edges']:,} edges, "
                     f"avg_deg={record['avg_degree']:.1f}, "
                     f"components={n_components}, "
                     f"giant={record['giant_component_pct']:.1f}%, "
                     f"isolated={isolated}")

    df_new = pd.DataFrame(records)
    if append and os.path.exists(output_path):
        try:
            df_old = pd.read_csv(output_path)
            # Legacy rows predate the 'reduction' column — derive it from pca_dim
            # so different reductions sharing a numeric dim don't collide.
            if 'reduction' not in df_old.columns and 'pca_dim' in df_old.columns:
                df_old['reduction'] = 'pca' + df_old['pca_dim'].astype(int).astype(str)
            keys = ['graph_type', 'k', 'reduction']
            # Convert keys in both dataframes to matching types
            for key in keys:
                if key in df_old.columns and key in df_new.columns:
                    df_old[key] = df_old[key].astype(df_new[key].dtype)
            df_old = df_old.set_index(keys)
            df_new_idx = df_new.set_index(keys)
            df_merged = df_new_idx.combine_first(df_old).reset_index()
            df_merged.to_csv(output_path, index=False)
            logger.info(f"  Merged and saved graph stats to: {output_path}")
            return df_merged
        except Exception as e:
            logger.warning(f"Failed to merge graph stats, overwriting: {e}")

    df_new.to_csv(output_path, index=False)
    logger.info(f"  Saved: {output_path}")
    return df_new


def run(k=None, graph_types=None):
    logger.info("=" * 60)
    logger.info("STEP 5: Graph Construction")
    logger.info("=" * 60)

    t0 = time.time()

    tag = config.active_reduction_tag()
    if k is None:
        k = config.REF_K if config.lean_comparison() else config.KNN_DEFAULT_K
    if graph_types is None:
        graph_types = ([config.REF_GRAPH] if config.lean_comparison()
                       else config.GRAPH_TYPES)
    elif isinstance(graph_types, str):
        graph_types = [graph_types]

    # Load kNN results
    neighbors_path = config.knn_neighbors_path_tag(tag, k)
    distances_path = config.knn_distances_path_tag(tag, k)

    logger.info(f"Loading kNN results: k={k}, reduction={tag}")
    neighbors = np.load(neighbors_path, mmap_mode="r")
    distances = np.load(distances_path, mmap_mode="r")
    n = neighbors.shape[0]
    logger.info(f"  {n:,} nodes, k={k}")

    # Build graphs
    graphs = _build_graphs(neighbors, distances, n, k, tag, graph_types)

    del neighbors, distances

    # Compute stats
    logger.info("\n--- Graph Statistics ---")
    _compute_graph_stats(graphs, k, tag)

    elapsed = time.time() - t0
    logger.info(f"\nGraph construction complete in {elapsed / 60:.1f} min")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Step 05: Graph Construction")
    parser.add_argument("--k", type=int, default=None, help="k value for kNN graph")
    parser.add_argument("--graph-types", nargs="+", default=None, 
                        help="Graph types to construct (symmetric, mutual, snn_jaccard, mutual_snn_jaccard)")
    args = parser.parse_args()

    run(k=args.k, graph_types=args.graph_types)
