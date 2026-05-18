# A Multi-Scale Evolutionary Framework for Fuzzy Hypergraph Community Detection

Official Python implementation of the FIHMM pipeline for hypergraph community detection.

## Paper

This repository accompanies the following paper:

> **A Multi-Scale Evolutionary Framework for Fuzzy Hypergraph Community Detection**  
> Authors: **Shengyue Jiang, Mingyu Kang, Xiaoke Xu, Jing Xiao, and Linyuan Lü**  
> Venue: **[Journal Placeholder]**, **[Year placeholder]**

If you use this repository in your research, please cite the paper above.

### BibTeX

Replace the placeholder entry below with the final publication metadata before uploading to GitHub:

```bibtex
@article{fihmm2026,
  title   = {A Multi-Scale Evolutionary Framework for Fuzzy Hypergraph Community Detection},
  author  = {Shengyue Jiang and Mingyu Kang and Xiaoke Xu and Jing Xiao and Linyuan L{\"u}},
  journal = {Journal Placeholder},
  year    = {2026}
}
```

## Repository Structure

```text
FIHMM/
|-- data/
|   `-- <dataset>/
|       |-- <dataset>_hyperedges.txt
|       |-- <dataset>_labels.txt
|       |-- <dataset>_line_graph_weights.pkl
|       |-- <dataset>_node_similarity_matrix_S.pkl
|       `-- <dataset>_node_hyperedge_membership_U.pkl
|-- output/
|-- DPSO.py
|-- DPSO_utils.py
|-- line_graph_builder.py
|-- main.py
|-- preprocess_membership.py
|-- utils.py
`-- fihmm_environment.yml
```

## Core Components

- **`main.py`**: Runs the end-to-end optimization pipeline and exports final node-to-community assignments.
- **`line_graph_builder.py`**: Builds a weighted line graph from overlapping hyperedges.
- **`preprocess_membership.py`**: Computes the node similarity matrix `S` and node-hyperedge membership matrix `U`.
- **`DPSO.py`**: Implements the discrete particle swarm optimization procedure.
- **`DPSO_utils.py`**: Provides modularity computation, fuzzy membership propagation, bridge-node refinement, and community-merging utilities.
- **`utils.py`**: Contains dataset loading, line-graph loading, and Louvain initialization helpers.

## Installation

We recommend using Conda and the provided environment file:

```bash
conda env create -f fihmm_environment.yml
conda activate FIHMM
```

## Input Data Format

Each dataset should be placed under `data/<dataset_name>/` and contain the following files:

1. **`<dataset_name>_hyperedges.txt`**  
   Each line represents one hyperedge as comma-separated node IDs.

   Example:

   ```text
   1,3,7
   2,5
   0,4,9,10
   ```

2. **`<dataset_name>_labels.txt`**  
   One integer label per line. In the current implementation, this file is required during membership preprocessing and is used to determine the node index range.

## Pipeline

The full workflow consists of three stages. The preprocessing steps must be completed before running the optimizer.

### 1. Build the Weighted Line Graph

This step constructs a dual graph in which each hyperedge becomes a node, and each pair of overlapping hyperedges is assigned a weighted connection.

```bash
python line_graph_builder.py --dataset contact_high_school --gamma 0.5
```

### 2. Precompute Fuzzy Membership Information

This step computes:

- the node similarity matrix `S`, and
- the node-to-hyperedge membership matrix `U`.

```bash
python preprocess_membership.py --dataset contact_high_school
```

If `S` has already been generated, you may skip recomputing it:

```bash
python preprocess_membership.py --dataset contact_high_school --skip_s
```

### 3. Run Community Detection

This step loads the precomputed data, and performs refinement.

```bash
python main.py --dataset contact_high_school --particles 100 --iters 100
```

## Command-Line Arguments

### `line_graph_builder.py`

- `--dataset`: Dataset name under `data/`. Default: `contact_high_school`
- `--base_dir`: Root directory containing datasets. Default: `data`
- `--gamma`: Balance coefficient between node-similarity and degree-based terms in line-graph weighting. Default: `0.5`

### `preprocess_membership.py`

- `--dataset`: Dataset name under `data/`. Default: `contact_high_school`
- `--base_dir`: Root directory containing datasets. Default: `data`
- `--skip_s`: Skip recomputing the `S` matrix if it already exists

### `main.py`

- `--dataset`: Dataset name under `data/`. Default: `contact_high_school`
- `--data_dir`: Root directory containing datasets. Default: `data`
- `--output_dir`: Directory for final outputs. Default: `output`
- `--particles`: Number of particles in the swarm. Default: `100`
- `--iters`: Number of DPSO iterations. Default: `100`
- `--c1`: Cognitive coefficient. Default: `0.4`
- `--c2`: Social coefficient. Default: `0.4`

## Outputs

The pipeline produces two kinds of outputs:

### Precomputed files under `data/<dataset_name>/`

- `<dataset_name>_line_graph_weights.pkl`: weighted line-graph edge dictionary
- `<dataset_name>_node_similarity_matrix_S.pkl`: node similarity matrix
- `<dataset_name>_node_hyperedge_membership_U.pkl`: fuzzy node-hyperedge membership matrix

### Final result under `output/`

- `<dataset_name>_pso_partition.json`: final mapping from node ID to community ID

## License

Please add the appropriate license information before public release.
