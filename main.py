import time
from pathlib import Path
from PIL import Image
import numpy as np

from src.io_utils import load_target_image, load_tile_database
from src.color import extract_grid_colors
from src.renderer import build_output

from src.matcher import (
    kdtree_mosaic_no_reuse,
    kdtree_mosaic,
    brute_force_mosaic
)

def output(input_image: str = "image.jpg",
           tile_dir: str = "cat/",
           target_tile_size: int = 20,
           match_size: int = 16,
           output_size: int = 32,
           output_dir: str = "./output",
           blend: float = 0.35,
           method: str = "kdtree_no_reuse"):
    """
      - "kdtree_no_reuse"
      - "kdtree"
      - "brute_force"
    """
    t_total = time.perf_counter()

    t0 = time.perf_counter()
    tile_lab, tile_rgb, output_arr = load_tile_database(tile_dir, match_size=match_size, output_size=output_size)
    N = len(tile_lab)
    print(f"[載入] 素材 {N} 張  ({time.perf_counter()-t0:.2f}s)")

    target = load_target_image(input_image)
    H, W = target.shape[:2]
    grid_h = H // target_tile_size
    grid_w = W // target_tile_size
    M = grid_h * grid_w
    print(f"[目標] {W}x{H}px  ->  格子 {grid_w}x{grid_h} = {M} 格")

    if M > N and method == "kdtree_no_reuse":
        print(f"[警告] 格子數 {M} > 素材數 {N}，強制改用可重複模式")

    t0 = time.perf_counter()
    print(f"[匹配] 使用: {method}...")
    
    if method == "kdtree_no_reuse":
        assignments, bt, qt = kdtree_mosaic_no_reuse(target, tile_lab, grid_h, grid_w, target_tile_size)
        total_match_time = bt + qt
    elif method == "kdtree":
        assignments, bt, qt = kdtree_mosaic(target, tile_lab, grid_h, grid_w, target_tile_size)
        total_match_time = bt + qt
    elif method == "brute_force":
        assignments, total_match_time = brute_force_mosaic(target, tile_lab, grid_h, grid_w, target_tile_size)
    else:
        raise ValueError(f"未知: {method}")

    unique = len(np.unique(assignments))
    print(f"[匹配] 耗時 {total_match_time:.3f}s")
    print(f"        用到素材 {unique}/{N}  重複格子 {M - unique}")

    print("[生成] 開始讀取 unique tile...", flush=True)
    t0 = time.perf_counter()
    cell_rgb = extract_grid_colors(target, grid_h, grid_w, target_tile_size)
    out = build_output(assignments, output_arr, grid_h, grid_w,
                       blend=blend, cell_colors=cell_rgb, tile_rgb=tile_rgb)
    print(f"[生成] {out.shape[1]}x{out.shape[0]}px  ({time.perf_counter()-t0:.2f}s)")

    t0 = time.perf_counter()
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    out_path = f"{output_dir}/1mosaic_output.jpg"
    Image.fromarray(out).save(out_path, format="JPEG", quality=92, subsampling=0)
    print(f"[儲存] ({time.perf_counter()-t0:.2f}s)")
    print(f"總計 {time.perf_counter()-t_total:.2f}s  -> {out_path}")


if __name__ == "__main__":
    output(
        input_image="./img_source/in.jpg",
        tile_dir="cat/",
        target_tile_size=12,   
        match_size=16,
        output_size=128,
        blend=0.2,
        method="kdtree",  # "kdtree", "kdtree_no_reuse", "brute_force"
    )
