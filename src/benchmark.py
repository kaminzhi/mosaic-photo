import time
import numpy as np
from PIL import Image
from .color import rgb_to_lab

def generate_tile_db(n: int, match_size: int = 16, output_size: int = 64):
    rng = np.random.default_rng(42)
    match_tiles, output_tiles = [], []
    for _ in range(n):
        base = rng.integers(0, 256, (output_size, output_size, 3), dtype=np.uint8)
        output_tiles.append(base)
        small = np.array(Image.fromarray(base).resize((match_size, match_size), Image.LANCZOS))
        match_tiles.append(small)
    return match_tiles, output_tiles

def generate_target_image(grid_h: int, grid_w: int, tile_size: int = 16) -> np.ndarray:
    rng = np.random.default_rng(0)
    colors = rng.integers(0, 256, (grid_h, grid_w, 3), dtype=np.uint8)
    return np.repeat(np.repeat(colors, tile_size, axis=0), tile_size, axis=1)

def run_benchmark():
    from .matcher import brute_force_mosaic, kdtree_mosaic
    tile_size = 16
    grid_h, grid_w = 50, 50
    target = generate_target_image(grid_h, grid_w, tile_size)
    print(f"{'='*72}")
    print(f"  Photo Mosaic 效能比較 — grid={grid_h}x{grid_w} ({grid_h*grid_w} 格), tile={tile_size}px")
    print(f"{'='*72}")
    print(f"{'素材數 N':>10} | {'暴力解(s)':>10} | {'KD建樹(s)':>10} | {'KD查詢(s)':>10} | {'加速倍數':>9}")
    print(f"{'-'*72}")
    for N in [1_000, 5_000, 10_000, 50_000, 100_000]:
        match_tiles, _ = generate_tile_db(N, tile_size, 64)
        rgb = np.array([t.reshape(-1, 3).mean(0) for t in match_tiles], dtype=np.float64)
        tile_lab = rgb_to_lab(rgb)
        _, bf = brute_force_mosaic(target, tile_lab, grid_h, grid_w, tile_size)
        _, bt, qt = kdtree_mosaic(target, tile_lab, grid_h, grid_w, tile_size)
        kd = bt + qt
        print(f"{N:>10,} | {bf:>10.4f} | {bt:>10.4f} | {qt:>10.4f} | {bf/kd:>8.1f}x")

if __name__ == "__main__":
    run_benchmark()
