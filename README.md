# HNSW Vector Search Engine

An in-memory and `mmap`-backed C++17 HNSW (Hierarchical Navigable Small World) approximate nearest-neighbor engine built from scratch—featuring AVX2 FMA3 SIMD distance kernels, SQ8/PQ quantization, contiguous arena-allocated adjacency storage, per-node reader-writer concurrency, tombstone neighbor relinking, and `pybind11` NumPy bindings.

---

## Architecture & Key Features

- **Multi-Layer HNSW Graph (`src/hnsw.cpp`, `include/hnsw.h`):** Hierarchical skip-list routing with greedy upper-layer descent and dual-heap (`MinHeap` candidates + bounded `MaxHeap` top-$k$) Layer-0 beam search.
- **Relaxed $\alpha$-Pruning (`src/hnsw.cpp`):** Vamana-inspired $\alpha = 1.2$ angular diversity pruning on Layer 0 to preserve long-range edges across clustered distributions.
- **AVX2 FMA3 Distance Kernels (`include/distance.h`):** Vectorized Euclidean ($L_2$) and normalized Angular dot-product (`-DUSE_ANGULAR_DISTANCE`) kernels using `_mm256_fmadd_ps`.
- **Scalar & Product Quantization (`include/node.h`, `include/pq.h`):**
  - **SQ8 + Two-Phase Re-Ranking:** 8-bit min/max quantized vectors (`4x` lower vector footprint) scanned during graph traversal followed by exact Float32 top-$k$ re-ranking.
  - **PQ + Asymmetric Distance Computation (ADC):** Lloyd's K-Means subspace codebook training and lookup-table ADC scan (`_mm256_i32gather_ps` microbenchmark in `src/simd_pq_benchmark.cpp`).
- **Online Tombstone Deletion & Neighbor Relinking (`HNSWGraph::remove`):** Marks deleted nodes as tombstones, prunes incoming references, and relinks under-connected neighbors (`degree < M_limit / 2`) in place without full index rebuilds.
- **Concurrency & Contiguous Memory Layout (`include/arena.h`, `include/hnsw.h`):** Lock-free `std::atomic` entry-point updates, per-node `std::shared_mutex` reader-writer locking, and a pre-allocated `ArenaAllocator` (`ArenaSpan<NodeId>`) eliminating per-node heap fragmentation.
- **Persistence, Bindings & Experimental Prototypes:**
  - Binary index snapshot serialization (`save` / `load`)
  - Packed `DiskNode` out-of-core `mmap` reader with `MADV_RANDOM` (`src/mmap_hnsw.cpp`)
  - Zero-copy NumPy `pybind11` extension releasing the Python GIL during parallel index builds (`src/bindings.cpp`)
  - Multi-shard TCP scatter-gather prototype (`src/distributed.cpp`, `src/cluster_demo.cpp`) and `liburing` (`io_uring`) async socket server prototype (`src/uring_demo.cpp`)

---

## Repository Structure

```text
.
├── CMakeLists.txt
├── Makefile
├── requirements.txt
├── include/
│   ├── arena.h             # Contiguous bump allocator and ArenaSpan
│   ├── distance.h          # AVX2 L2, Angular dot-product, and SQ8 kernels
│   ├── distributed.h       # TCP shard worker and scatter-gather router prototype
│   ├── hnsw.h              # HNSWGraph declarations and reader-writer locks
│   ├── mmap_hnsw.h         # Packed DiskNode layout and mmap reader
│   ├── node.h              # Node storage (Float32, SQ8, PQ, ArenaSpan edges)
│   ├── pq.h                # Lloyd's K-Means Product Quantizer & ADC LUT
│   └── priority_queue.h    # MinHeap / MaxHeap typedefs
├── src/
│   ├── hnsw.cpp            # Core HNSW build, search, PQ, tombstone relinking, persistence
│   ├── bindings.cpp        # pybind11 module (custom_hnsw)
│   ├── benchmark.cpp       # End-to-end feature suite + benchmarks/results.csv
│   ├── recall_benchmark.cpp# Clustered 20K Recall@10 vs QPS sweep
│   ├── sift_benchmark.cpp  # Multi-dataset .fvecs/.ivecs benchmark runner
│   ├── simd_pq_benchmark.cpp # Isolated AVX2 gather ADC microbenchmark
│   ├── main.cpp            # Binary save/load verification test
│   ├── mmap_hnsw.cpp       # Out-of-core mmap traversal
│   ├── distributed.cpp     # TCP shard worker & cluster router prototype
│   ├── cluster_demo.cpp    # 3-shard local cluster test
│   └── uring_demo.cpp      # Optional liburing async query server prototype
├── scripts/
│   ├── download_datasets.py# Download & convert 5 ANN-Benchmarks datasets
│   ├── prep_cifar.py       # Prepare CIFAR-100 (3072-D) + exact L2 ground truth
│   ├── benchmark_faiss.py  # Single-core FAISS HNSW baseline runner
│   ├── run_benchmarks.sh   # Run C++ engine across all 6 datasets
│   ├── run_all_benchmarks.py # Orchestrate C++ Engine vs FAISS runs
│   └── benchmark_python.py # Exercise custom_hnsw Python bindings
└── benchmarks/
    ├── analyze.py          # Summarize benchmarks/results.csv
    ├── benchmark_results.json # Recorded C++ Engine vs FAISS metrics
    └── results.csv         # Per-query latency & Recall@10 log
```

---

## Building & Running

### Prerequisites
- Linux x86_64 CPU with AVX2 + FMA support
- `g++` (C++17) and `make` (or `cmake >= 3.14`)
- Python 3.10+ for dataset prep, FAISS baseline, and Python bindings (`pip install -r requirements.txt`)
- Optional: `liburing-dev` for building `uring_demo`

### 1. Build and Run Core C++ Suite

```bash
make all
make test
```

Executables built into `bin/`:
- `./bin/hnsw_main`: Verifies binary `save()` / `load()` round-trip equivalence (`10,000` vectors, `128-D`).
- `./bin/hnsw_benchmark`: Exercises multi-threaded insert, Recall@10 logging (`benchmarks/results.csv`), tombstone deletion & local neighbor relinking, `mmap` export/search, metadata filtering, PQ ADC, and concurrent read throughput.
- `./bin/hnsw_recall_benchmark`: Sweeps `ef_search = {10, 20, 40, 80, 160, 320}` against exact KNN on `20,000` clustered vectors.
- `./bin/hnsw_cluster`: Runs a 3-shard local TCP cluster query test.
- `./bin/simd_pq_benchmark`: Measures single-core AVX2 `_mm256_i32gather_ps` PQ ADC scan speed over 1M 64-byte codes.

### 2. Optional Targets (`uring_demo` and Python Bindings)

```bash
# Build io_uring server prototype (requires liburing-dev)
make uring && ./bin/uring_demo

# Build pybind11 Python extension and run Python test
make python
python3 scripts/benchmark_python.py
```

Or build via CMake:

```bash
cmake -B build && cmake --build build -j
```

### 3. Reproducing the 6-Dataset Benchmarks

Download the 5 [ann-benchmarks.com](http://ann-benchmarks.com/) datasets (`mnist`, `fashion-mnist`, `sift-128`, `glove-25`, `nytimes-256`) and prepare CIFAR-100 (`3072-D`):

```bash
python3 scripts/download_datasets.py
python3 scripts/prep_cifar.py
python3 scripts/run_all_benchmarks.py
```

---

## Verified Test & Benchmark Results

Measured on **12th Gen Intel Core i5-12500H (16 GB RAM, Ubuntu 24.04 Linux, `g++ -O3 -march=native -mavx2 -mfma -fopenmp`)** with `M = 16`, `efConstruction = 200`.

### Core Suite Verification (`1x ef_search`)
- **Binary Serialization (`./bin/hnsw_main`):** Save `6.23 ms`, load `7.60 ms`, exact Top-5 match after reload.
- **Lifecycle Suite (`./bin/hnsw_benchmark` + `benchmarks/analyze.py`):** `99.85%` Mean Recall@10 (`169.99 us` mean latency, `5,883 QPS`), in-place tombstone deletion + neighbor relinking in `8.03 us`, `54,825 QPS` concurrent multi-threaded reads.
- **Clustered 20K Sweep (`./bin/hnsw_recall_benchmark`):** `0.9580` Recall@10 at `ef=10` (`19,432.2 QPS`), reaching `1.0000` at `ef=40` (`10,565.1 QPS`).
- **PQ ADC Microbenchmark (`./bin/simd_pq_benchmark`):** `10.75 ms` per query over 1M 64-byte PQ vectors (`33.45` CPU cycles/vector) on Core 0.
- **MNIST-784 (`1x ef_search`, Core 0 isolated query loop, 3-run mean):**

| `ef_search` | C++ Engine Recall@10 | C++ Engine QPS | Latency (ms) | FAISS Recall@10 | FAISS QPS |
| --- | --- | --- | --- | --- | --- |
| 10 | **0.9655** | 5,328.0 | 0.188 | 0.9166 | 20,691.0 |
| 20 | **0.9918** | 3,508.3 | 0.285 | 0.9747 | 13,320.8 |
| 40 | **0.9983** | 2,214.1 | 0.452 | 0.9920 | 8,494.7 |
| 80 | **0.9995** | 1,341.6 | 0.745 | 0.9983 | 4,972.9 |
| 160 | **1.0000** | 834.3 | 1.199 | 0.9997 | 2,935.9 |
| 320 | **1.0000** | 502.6 | 1.990 | 0.9999 | 1,630.0 |

### 6-Dataset Comparison Baseline (`benchmarks/benchmark_results.json`)
Recorded across `2,643,514` vectors (`ef_search = 80`, `M = 16`, `efConstruction = 200`, single-core `taskset -c 0`, 3-run mean on the two-phase SQ8 traversal + exact Float32 re-ranking configuration):

| Dataset | Vectors | Dim | Metric | C++ Recall@10 | C++ QPS | FAISS Recall@10 | FAISS QPS |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST | 60,000 | 784 | L2 | 0.9984 | 963.9 | **0.9989** | 5,712.4 |
| Fashion-MNIST | 60,000 | 784 | L2 | **0.9998** | 1,160.0 | 0.9981 | 6,300.3 |
| GloVe-25 | 1,183,514 | 25 | Angular | **0.9918** | 1,919.5 | 0.9753 | 11,832.7 |
| CIFAR-100 | 50,000 | 3072 | L2 | 0.9736 | 158.8 | **0.9801** | 1,112.3 |
| NYTimes-256 | 290,000 | 256 | Angular | 0.7358 | 993.6 | **0.8600** | 4,854.0 |
| SIFT-1M | 1,000,000 | 128 | L2 | 0.6685 | 1,380.3 | **0.9775** | 8,182.1 |

*(Note: Per-vector 8-bit min/max quantization during beam traversal trades recall on high-variance unnormalized distributions like SIFT-1M at `M = 16` against 4x lower vector memory bandwidth compared to FAISS's full Float32 traversal. Complete `ef = {10, 20, 40, 80, 160, 320}` sweeps are recorded in `benchmarks/benchmark_results.json`.)*
