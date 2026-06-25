import time
import numpy as np
from scipy.spatial import KDTree
from .color import rgb_to_lab, extract_grid_colors

# ─── 暴力解 ───────────────────────────────────────────────────────
def brute_force_mosaic(target, tile_lab, grid_h, grid_w, target_tile_size, chunk=256):
    cell_colors = rgb_to_lab(extract_grid_colors(target, grid_h, grid_w, target_tile_size))
    M = len(cell_colors)
    t0 = time.perf_counter()
    assignments = np.empty(M, dtype=np.int64)
    for s in range(0, M, chunk):
        batch = cell_colors[s:s+chunk]
        dists = np.linalg.norm(batch[:, None] - tile_lab[None], axis=2)
        assignments[s:s+chunk] = np.argmin(dists, axis=1)
    return assignments, time.perf_counter() - t0

# ─── KD-Tree（重複）───────────────────────────────────────────
def kdtree_mosaic(target, tile_lab, grid_h, grid_w, target_tile_size):
    cell_colors = rgb_to_lab(extract_grid_colors(target, grid_h, grid_w, target_tile_size))
    t0 = time.perf_counter()
    tree = KDTree(tile_lab)
    bt = time.perf_counter() - t0
    t1 = time.perf_counter()
    _, assignments = tree.query(cell_colors)
    return assignments, bt, time.perf_counter() - t1

# ─── KD-Tree（不重複）────────────────────────────────────────────
def kdtree_mosaic_no_reuse(target, tile_lab, grid_h, grid_w, target_tile_size):
    N = len(tile_lab)
    M = grid_h * grid_w
    cell_colors = rgb_to_lab(extract_grid_colors(target, grid_h, grid_w, target_tile_size))

    t0 = time.perf_counter()
    base_tree = KDTree(tile_lab)
    bt = time.perf_counter() - t0

    t1 = time.perf_counter()
    if M > N:
        _, assignments = base_tree.query(cell_colors)
        return assignments.astype(np.int64), bt, time.perf_counter() - t1

    k_search = min(N, 256)
    dists, idxs = base_tree.query(cell_colors, k=k_search)

    flat_dists = dists.ravel()
    flat_idxs = idxs.ravel()
    flat_cells = np.repeat(np.arange(M), k_search)

    sort_order = np.argsort(flat_dists)
    cells_c = flat_cells[sort_order].tolist()
    tiles_c = flat_idxs[sort_order].tolist()

    assignments = np.full(M, -1, dtype=np.int64)
    assigned_cells = np.zeros(M, dtype=bool)
    used_tiles = np.zeros(N, dtype=bool)

    for c, t in zip(cells_c, tiles_c):
        if not assigned_cells[c] and not used_tiles[t]:
            assignments[c] = t
            assigned_cells[c] = True
            used_tiles[t] = True

    missing = np.where(~assigned_cells)[0]
    t_greedy = time.perf_counter() - t1
    print(f"[匹配] greedy 分配完成 ({t_greedy:.2f}s, 未分配={len(missing)})")

    if len(missing) > 0:
        free_tiles = np.where(~used_tiles)[0]
        print(f"  [匹配] fallback 啟動：剩餘格子 {len(missing)}  剩餘素材 {len(free_tiles)}")

        fallback_ks = [4, 16, 64, 128, 256]
        for iter_idx, cur_k in enumerate(fallback_ks, 1):
            if len(missing) == 0:
                break

            t_start_iter = time.perf_counter()
            free_tiles = np.where(~used_tiles)[0]
            if len(free_tiles) == 0:
                break

            sub_tree = KDTree(tile_lab[free_tiles])
            k_sub = min(len(free_tiles), cur_k)

            sub_dists, sub_idxs = sub_tree.query(cell_colors[missing], k=k_sub)
            if k_sub == 1:
                sub_dists = sub_dists[:, np.newaxis]
                sub_idxs = sub_idxs[:, np.newaxis]

            flat_sub_dists = sub_dists.ravel()
            flat_sub_idxs = sub_idxs.ravel()
            flat_sub_cells = np.repeat(missing, k_sub)

            sub_sort = np.argsort(flat_sub_dists)
            sub_cells_l = flat_sub_cells[sub_sort].tolist()
            sub_tiles_l = flat_sub_idxs[sub_sort].tolist()

            cells_before = len(missing)
            assigned_this_iter = 0

            for c, local_t_idx in zip(sub_cells_l, sub_tiles_l):
                if not assigned_cells[c]:
                    real_t = free_tiles[local_t_idx]
                    if not used_tiles[real_t]:
                        assignments[c] = real_t
                        assigned_cells[c] = True
                        used_tiles[real_t] = True
                        assigned_this_iter += 1

            missing = np.where(~assigned_cells)[0]
            t_iter = time.perf_counter() - t_start_iter
            print(f"    [fallback iter {iter_idx}] cur_k={cur_k}  分配={assigned_this_iter}/{cells_before}  ({t_iter:.2f}s)")

        if len(missing) > 0:
            cells_before = len(missing)
            _, nearest_idx = base_tree.query(cell_colors[missing])
            dup_count = int(np.sum(used_tiles[nearest_idx]))
            for c, t in zip(missing, nearest_idx):
                assignments[c] = t
                assigned_cells[c] = True
            missing = np.where(~assigned_cells)[0]
            print(f"    [fallback emergency] 分配={cells_before}/{cells_before}（其中重複素材 {dup_count} 格）")

    qt = time.perf_counter() - t1
    return assignments, bt, qt