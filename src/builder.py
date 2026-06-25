import time
import argparse
import numpy as np
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor

from .color import rgb_to_lab
from .io_utils import scan_tile_paths

def build_cache(directory: str, match_size: int = 16, output_size: int = 32,
                n_workers: int = 32, cache_path: str = None) -> Path:
    directory = Path(directory)
    paths = scan_tile_paths(directory)
    n_files = len(paths)
    if n_files == 0:
        raise ValueError(f"{directory} 下找不到任何圖片")

    latest_mtime = max(p.stat().st_mtime for p in paths)

    if cache_path is None:
        cache_path = directory / f".mosaic_cache_{match_size}_{output_size}.npz"
    cache_path = Path(cache_path)
    cache_npy  = cache_path.with_suffix(".npy")

    if cache_path.exists() and cache_npy.exists():
        try:
            cache = np.load(cache_path, allow_pickle=False)
            if (int(cache["match_size"]) == match_size and
                    int(cache["output_size"]) == output_size and
                    int(cache["n_files"]) == n_files and
                    float(cache["latest_mtime"]) == latest_mtime):
                print(f"[快取] 已是最新（{n_files} 張），無需重建：{cache_path}")
                return cache_path
        except Exception:
            pass  

    def load_one(p):
        try:
            img = Image.open(p)
            img.draft("RGB", (output_size, output_size))
            img = img.convert("RGB")
            o = np.asarray(img.resize((output_size, output_size), Image.BILINEAR), dtype=np.uint8)
            avg = o.reshape(-1, 3).mean(axis=0).astype(np.float32)
            return avg, o
        except Exception:
            return None

    print(f"[掃描] {n_files} 張圖片（{n_workers} threads）...")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        results = list(ex.map(load_one, paths))
    print(f"[掃描] IO + resize ({time.perf_counter()-t0:.1f}s)")

    valid = [r for r in results if r is not None]
    failed = n_files - len(valid)
    if failed:
        print(f"[警告] {failed} 張圖片載入失敗")

    avg_colors = np.vstack([v[0] for v in valid])
    tile_lab   = rgb_to_lab(avg_colors.astype(np.float64))
    n = len(valid)

    t0 = time.perf_counter()
    with open(cache_npy, "wb") as f:
        for v in valid:
            f.write(v[1].tobytes())
    print(f"[寫入] 完成 ({time.perf_counter()-t0:.1f}s, {n} 張, {cache_npy.name})")

    np.savez(cache_path,
             tile_lab=tile_lab,
             tile_rgb=avg_colors.astype(np.uint8),  
             match_size=np.array(match_size),
             output_size=np.array(output_size),
             n_files=np.array(n),
             latest_mtime=np.array(latest_mtime))

    print(f"file：{cache_path.name}")
    print(f"completed，{n}")

    return cache_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build mosaic tile cache")
    parser.add_argument("tile_dir", default="cat/", help="Tile image directory (default: cat/)")
    parser.add_argument("--match_size", type=int, default=16, help="Thumbnail size for color matching (default: 16)")
    parser.add_argument("--output_size", type=int, default=128, help="Output tile resolution (default: 128)")
    parser.add_argument("--n_workers", type=int, default=32, help="Thread count (default: 32)")
    parser.add_argument("--cache_path", type=str, default=None, help="Cache file path")

    args = parser.parse_args()

    build_cache(
        directory=args.tile_dir,
        match_size=args.match_size,
        output_size=args.output_size,
        n_workers=args.n_workers,
        cache_path=args.cache_path,
    )