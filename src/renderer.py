import time
import numpy as np

def build_output(assignments: np.ndarray, output_arr, grid_h: int, grid_w: int,
                 blend: float = 0.3, cell_colors: np.ndarray = None, tile_rgb: np.ndarray = None) -> np.ndarray:
    ts = output_arr.shape[1]

    t0 = time.perf_counter()
    unique_ids, inverse = np.unique(assignments, return_inverse=True)
    K = len(unique_ids)
    print(f"  [拼圖] unique 計算完成 ({time.perf_counter()-t0:.2f}s, {K} 張)", flush=True)

    t0 = time.perf_counter()
    tile_subset = np.ascontiguousarray(output_arr[unique_ids])
    print(f"  [拼圖] mmap 讀取完成 ({time.perf_counter()-t0:.2f}s)", flush=True)

    if blend > 0 and cell_colors is not None:
        t0 = time.perf_counter()
        M = len(assignments)
        if K == M:
            order_inv = np.argsort(inverse)
            avg_target = cell_colors[order_inv].astype(np.float32)
        else:
            sums = np.zeros((K, 3), dtype=np.float64)
            counts = np.zeros(K, dtype=np.float64)
            np.add.at(sums, inverse, cell_colors)
            np.add.at(counts, inverse, 1)
            avg_target = (sums / counts[:, None]).astype(np.float32)

        if tile_rgb is not None:
            avg_tile = tile_rgb[unique_ids].astype(np.float32)
        else:
            avg_tile = tile_subset.mean(axis=(1, 2), dtype=np.float32) 

        blend_chunk = max(1, int(256 * 1024 * 1024 / (ts * ts * 3 * 4)))
        for s in range(0, K, blend_chunk):
            e = min(s + blend_chunk, K)
            piece = tile_subset[s:e].astype(np.float32)
            target_color = avg_target[s:e].reshape(-1, 1, 1, 3)
            tile_mean = avg_tile[s:e].reshape(-1, 1, 1, 3) 
            
            delta = (target_color - tile_mean) * blend
            piece += delta
            np.clip(piece, 0, 255, out=piece)
            tile_subset[s:e] = piece.astype(np.uint8)
        print(f"  [拼圖] blend 完成 ({time.perf_counter()-t0:.2f}s)", flush=True)

    t0 = time.perf_counter()
    out = np.empty((grid_h * ts, grid_w * ts, 3), dtype=np.uint8)
    bytes_per_row = grid_w * ts * ts * 3
    rows_per_chunk = max(1, int(256 * 1024 * 1024 / bytes_per_row))

    for r0 in range(0, grid_h, rows_per_chunk):
        r1 = min(r0 + rows_per_chunk, grid_h)
        idx_lo, idx_hi = r0 * grid_w, r1 * grid_w
        batch_inverse = inverse[idx_lo:idx_hi]
        batch = tile_subset[batch_inverse]
        nrows = r1 - r0
        out[r0*ts:r1*ts] = (batch
                            .reshape(nrows, grid_w, ts, ts, 3)
                            .transpose(0, 2, 1, 3, 4)
                            .reshape(nrows * ts, grid_w * ts, 3))

    print(f"  [拼圖] 分批展開+貼圖完成 ({time.perf_counter()-t0:.2f}s)", flush=True)
    return out
