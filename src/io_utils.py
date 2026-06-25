import numpy as np
from PIL import Image
from pathlib import Path

def load_target_image(path: str) -> np.ndarray:
    return np.array(Image.open(path).convert("RGB"))

def scan_tile_paths(directory: str) -> list:
    directory = Path(directory)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted([
        p for p in directory.rglob("*")
        if p.is_file() and p.suffix.lower() in exts
    ])

def load_tile_database(directory: str, match_size: int = 16, output_size: int = 128, cache_path: str = None):
    directory = Path(directory)
    if cache_path is None:
        cache_path = directory / f".mosaic_cache_{match_size}_{output_size}.npz"
    cache_path = Path(cache_path)
    cache_npy  = cache_path.with_suffix(".npy")

    if cache_path.exists() and cache_npy.exists():
        cache = np.load(cache_path, allow_pickle=False)
        tile_lab = cache["tile_lab"]
        tile_rgb = cache["tile_rgb"] if "tile_rgb" in cache else None 
        n = int(cache["n_files"])
        os = int(cache["output_size"])
        output_arr = np.memmap(cache_npy, mode="r", dtype=np.uint8, shape=(n, os, os, 3))
        print(f"  [快取] {len(tile_lab)} 張（mmap）")
        return tile_lab, tile_rgb, output_arr

    raise FileNotFoundError(f"{cache_path.name} not found")
