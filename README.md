# mosaic-photo

A Python photo mosaic generator.

## Requirements

- Python >= 3.9
- [uv](https://github.com/astral-sh/uv) (or pip)

## Installation

```bash
uv sync
```

## Build Cache

For large tile collections, pre-build a cache to speed up loading:

```bash
uv run python -m src.builder cat/ --match_size 16 --output_size 128
```

### Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `tile_dir` | Tile image directory | `cat/` |
| `match_size` | Thumbnail size for color matching | `16` |
| `output_size` | Output tile resolution | `128` |
| `n_workers` | Thread count for loading | `32` |

## Usage

```bash
uv run main.py [options]
```

### Options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `input_image` | Target image path | `./img_source/in.jpg` |
| `tile_dir` | Tile image directory | `cat/` |
| `target_tile_size` | Mosaic tile size in pixels | `12` |
| `match_size` | Thumbnail size for color matching | `16` |
| `output_size` | Output tile resolution | `128` |
| `blend` | Color blend factor (0-1) | `0.35` |
| `method` | Matching algorithm | `kdtree` |
| `output_dir` | Output directory | `./output` |

### Methods

- `kdtree_no_reuse`: Builds a KD-tree, finds k-nearest candidates per cell, then greedily assigns unique tiles. Falls back with expanding k values if not enough tiles. Slowest but maximizes uniqueness.
- `kdtree`: Builds a KD-tree and queries nearest neighbor for each cell. Tiles can be reused. Fastest option.
- `brute_force`: Computes distance from every cell to every tile. Simplest but O(N·M) complexity, very slow on large datasets.

## Example

```bash
uv run main.py \
  --input_image ./img_source/in.jpg \
  --tile_dir cat/ \
  --target_tile_size 12 \
  --match_size 16 \
  --output_size 128 \
  --blend 0.2 \
  --method kdtree
```