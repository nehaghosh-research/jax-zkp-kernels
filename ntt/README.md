# Negacyclic NTT in JAX

Forward negacyclic Number Theoretic Transform, batched over shape `(B, N)`:

```
y[k] = sum_{n=0}^{N-1} x[n] * psi^{(2k+1)n}   (mod q)
```

## Implementation

[`student.py`](student.py):

- Negacyclic pre-twist, bit-reversal permutation, then Cooley-Tukey
  decimation-in-time butterfly stages.
- All stages are traced into one JIT-compiled kernel, with the modulus `q` baked
  in as a constant.
- Kernels are cached per `(log_n, q)` with `functools.lru_cache`.
- `uint32` values with `uint64` intermediates for multiplication.

Montgomery and Barrett reduction were both tried and were slower, so neither is
used.

## Results

Hardware: NVIDIA RTX 4060 (laptop) and CPU, under WSL2.

### GPU median latency (ms)

| log2 N | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 2.02 | 1.25 | 1.96 | 1.97 | 1.99 | 2.08 |
| 9 | 1.99 | 2.00 | 2.01 | 2.02 | 2.05 | 4.10 |
| 10 | 4.27 | 4.09 | 4.31 | 4.63 | 4.55 | 5.17 |
| 11 | 3.77 | 4.29 | 4.07 | 4.61 | 4.19 | 5.18 |
| 12 | 3.71 | 4.10 | 6.84 | 4.75 | 4.21 | 4.64 |
| 13 | 5.01 | 4.31 | 5.11 | 4.26 | 5.35 | 6.19 |
| 14 | 4.62 | 4.25 | 4.95 | 4.73 | 5.02 | 5.82 |
| 15 | 4.24 | 4.47 | 6.40 | 5.24 | 5.62 | 8.00 |
| 16 | 4.10 | 4.99 | 7.15 | 6.22 | 7.53 | 17.77 |
| 17 | 4.70 | 5.28 | 6.77 | 8.40 | 19.21 | 3.33 |
| 18 | 1.97 | 2.26 | 8.27 | 19.93 | 4.34 | 17.68 |
| 19 | 1.98 | 6.40 | 15.13 | 4.37 | 10.92 | 27.53 |
| 20 | 3.08 | 9.02 | 33.57 | 12.31 | 26.83 | 53.73 |

![Heatmap of GPU median latency by transform size and batch size](figures/latency-heatmap.png)

### GPU throughput (Mcoeff/s)

| log2 N | B=1 | B=2 | B=4 | B=8 | B=16 | B=32 |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 0.1 | 0.4 | 0.5 | 1.0 | 2.1 | 3.9 |
| 9 | 0.3 | 0.5 | 1.0 | 2.0 | 4.0 | 4.0 |
| 10 | 0.2 | 0.5 | 0.9 | 1.8 | 3.6 | 6.3 |
| 11 | 0.5 | 1.0 | 2.0 | 3.6 | 7.8 | 12.6 |
| 12 | 1.1 | 2.0 | 2.4 | 6.9 | 15.6 | 28.3 |
| 13 | 1.6 | 3.8 | 6.4 | 15.4 | 24.5 | 42.3 |
| 14 | 3.5 | 7.7 | 13.2 | 27.7 | 52.3 | 90.1 |
| 15 | 7.7 | 14.7 | 20.5 | 50.0 | 93.3 | 131.0 |
| 16 | 16.0 | 26.3 | 36.7 | 84.3 | 139.3 | 118.0 |
| 17 | 27.9 | 49.6 | 77.5 | 124.9 | 109.2 | 1259.4 |
| 18 | 133.2 | 231.7 | 126.8 | 105.2 | 967.1 | 474.6 |
| 19 | 264.8 | 163.7 | 138.6 | 959.0 | 768.5 | 609.4 |
| 20 | 340.0 | 232.5 | 124.9 | 681.6 | 625.2 | 624.5 |

![Heatmap of GPU throughput by transform size and batch size](figures/throughput-heatmap.png)

Timings vary considerably between neighboring cells (for example at log2 N = 17,
batch 16 vs. 32), so treat isolated peaks, including the 1259.4 Mcoeff/s
maximum, with caution.

### CPU vs. GPU (batch 4, median ms)

| log2 N | CPU | GPU | GPU speedup |
|---:|---:|---:|---:|
| 10 | 0.198 | 4.31 | 0.05x |
| 16 | 10.317 | 7.15 | 1.44x |
| 20 | 287.911 | 33.57 | 8.58x |

Below the crossover, GPU launch overhead costs more than the transform itself.

### Correctness tests

All 5 tests in [`tests/test_ntt.py`](tests/test_ntt.py) pass:

| Test | What it checks |
|---|---|
| `test_matches_reference` | Output matches a SymPy reference NTT |
| `test_jit_matches_eager` | JIT-compiled and eager results match |
| `test_vmap_matches_direct` | `vmap` over the batch matches a direct batched call |
| `test_linearity` | NTT(a + b) equals NTT(a) + NTT(b) mod q |
| `test_output_range_and_dtype` | Outputs are `uint32` values in `[0, q)` |

They pass with the default settings and with `--logn 10 --batch 4`.

## Run it

```bash
bash scripts/setup.sh
uv run pytest
uv run pytest --logn 10 --batch 4
uv run python -m tests.benchmark --bench --logn 16 --batch 4
```

The original assignment specification is in [ASSIGNMENT.md](ASSIGNMENT.md).
