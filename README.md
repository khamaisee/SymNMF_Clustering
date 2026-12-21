# SymNMF Clustering

An implementation of **Symmetric Non-negative Matrix Factorization (SymNMF)**, a graph-based clustering algorithm. The numerical core is written in C and exposed to Python through a C extension module. An analysis script compares SymNMF with K-means using the silhouette score.

**Authors:** Khamaisee, Yazan Sultan

## How it works

Given *n* data points $x_1, \dots, x_n \in \mathbb{R}^d$ and a number of clusters *k*:

1. **Similarity matrix** $A \in \mathbb{R}^{n \times n}$:
   $a_{ij} = \exp\left(-\frac{\lVert x_i - x_j \rVert^2}{2}\right)$ for $i \neq j$, and $a_{ii} = 0$.
2. **Diagonal degree matrix** $D$: $d_{ii} = \sum_j a_{ij}$.
3. **Normalized similarity matrix** $W = D^{-1/2} A D^{-1/2}$.
4. **Initialization**: $H \in \mathbb{R}^{n \times k}$ is filled with random values from $\left[0,\ 2\sqrt{m/k}\right]$, where $m$ is the mean of $W$ (NumPy seed 1234).
5. **Optimization**: find a non-negative $H$ that minimizes $\lVert W - HH^T \rVert_F^2$ with the multiplicative update rule, applied element-wise:

$$
H^{(t+1)} = H^{(t)} \odot \left( (1 - \beta) + \beta \, \frac{W H^{(t)}}{H^{(t)} \left(H^{(t)}\right)^T H^{(t)}} \right)
$$

   This repeats until $\lVert H^{(t+1)} - H^{(t)} \rVert_F^2 < \varepsilon$ or the iteration limit is reached.

6. **Clustering**: point $i$ goes to cluster $\arg\max_j H_{ij}$.

| Parameter | Value |
|-----------|-------|
| β (`BETA`) | 0.5 |
| ε (`EPSILON`) | 1e-4 |
| Max iterations (`MAX_ITER`) | 300 |

## Project structure

| File | Description |
|------|-------------|
| `symnmf.c` | C implementation: reading input, `sym`, `ddg`, `norm`, the SymNMF optimization, and a standalone command-line `main` |
| `symnmf.h` | Function prototypes and the constants `EPSILON`, `MAX_ITER`, `BETA` |
| `symnmfmodule.c` | Python C extension: converts between Python lists and C `double**` matrices and exposes `sym`, `ddg`, `norm`, `symnmf` |
| `setup.py` | Builds the extension module `symnmfmodule` |
| `symnmf.py` | Python command-line interface for all four goals |
| `analysis.py` | Compares SymNMF and K-means (implemented from scratch) by silhouette score |
| `Makefile` | Builds the standalone C program with strict ANSI C flags |

## Requirements

- GCC and Make
- Python 3 with its development headers (`python3-dev` on Debian/Ubuntu)
- `numpy`, plus `scikit-learn` for `analysis.py`, which uses it only for the silhouette score

```bash
pip install numpy scikit-learn setuptools
```

Tested on Linux. On Windows, WSL is the easiest way to build it.

## Build

```bash
python3 setup.py build_ext --inplace   # Python extension module
make                                    # standalone C program (optional)
```

## Input format

Plain text with one point per line, coordinates separated by commas, and no header. For example, save this as `data.txt`:

```
1.0,2.0
1.5,1.8
5.0,8.0
8.0,8.0
1.0,0.6
9.0,11.0
```

## Usage

### Python interface

```bash
python3 symnmf.py <k> <goal> <input_file>
```

| Goal | Output |
|------|--------|
| `sym` | Similarity matrix A (n × n) |
| `ddg` | Diagonal degree matrix D (n × n) |
| `norm` | Normalized similarity matrix W (n × n) |
| `symnmf` | Final H matrix (n × k) |

`k` is only used by `symnmf`, and it must satisfy 1 < k < n. Results are printed as comma-separated values with 4 decimal places.

```bash
$ python3 symnmf.py 2 symnmf data.txt
0.0027,0.6091
0.0028,0.6222
0.5585,0.0110
0.7066,0.0155
0.0025,0.4906
0.4331,0.0110
```

Each row is a point. The column with the larger value is its cluster, so points 1, 2 and 5 form one cluster and points 3, 4 and 6 form the other.

### Standalone C program

```bash
./symnmf <goal> <input_file>     # goal: sym | ddg | norm
```

```bash
$ ./symnmf norm data.txt
0.0000,0.6826,0.0000,0.0000,0.3756,0.0000
0.6826,0.0000,0.0000,0.0000,0.4208,0.0000
0.0000,0.0000,0.0000,0.7888,0.0000,0.0004
0.0000,0.0000,0.7888,0.0000,0.0000,0.6143
0.3756,0.4208,0.0000,0.0000,0.0000,0.0000
0.0000,0.0000,0.0004,0.6143,0.0000,0.0000
```

### Comparing with K-means

```bash
python3 analysis.py <k> <input_file>
```

The script clusters the data with SymNMF and with K-means and prints each method's silhouette score. The score ranges from −1 to 1, and higher means better-separated clusters. K-means starts from the first *k* points and stops when no centroid moves by 1e-4 or more, or after 300 iterations.

```bash
$ python3 analysis.py 2 data.txt
nmf: 0.7480
kmeans: 0.7480
```

### Errors

Invalid arguments, unreadable files and failed computations all print `An Error Has Occurred` and exit with status 1.
