import numpy as np

def avg_color(tile: np.ndarray) -> np.ndarray:
    return tile.reshape(-1, 3).mean(axis=0)

def rgb_to_lab(colors: np.ndarray) -> np.ndarray:
    # RGB (0-255) → CIELAB
    c = colors / 255.0
    mask = c > 0.04045
    c[mask] = ((c[mask] + 0.055) / 1.055) ** 2.4
    c[~mask] /= 12.92
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = c @ M.T
    xyz /= np.array([0.95047, 1.00000, 1.08883])
    mask2 = xyz > 0.008856
    xyz[mask2] = xyz[mask2] ** (1/3)
    xyz[~mask2] = 7.787 * xyz[~mask2] + 16/116
    L = 116 * xyz[:, 1] - 16
    a = 500 * (xyz[:, 0] - xyz[:, 1])
    b = 200 * (xyz[:, 1] - xyz[:, 2])
    return np.stack([L, a, b], axis=1)

def extract_grid_colors(target: np.ndarray, grid_h: int, grid_w: int, tile_size: int) -> np.ndarray:
    arr = target[:grid_h * tile_size, :grid_w * tile_size].astype(np.float64)
    arr = arr.reshape(grid_h, tile_size, grid_w, tile_size, 3)
    return arr.mean(axis=(1, 3)).reshape(-1, 3)
