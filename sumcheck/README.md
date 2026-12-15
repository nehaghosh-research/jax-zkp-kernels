# SumCheck Prover in JAX

Prover side of the SumCheck protocol for sums of products of multilinear
polynomials over a 32-bit prime field. Challenges are supplied up front.

## Implementation

[`student.py`](student.py):

- **Linear extrapolation:** each variable's values at `t = 0..degree` come from
  its two table halves by repeated modular addition, with no multiplications and
  no `mle_update` calls during round evaluation.
- **General expressions:** `[["a","b"],["c"]]` means `a*b + c`; the degree is the
  length of the longest term.
- **Batched fold:** all tables are folded by the round challenge in one call.
- **JIT:** the round-evaluation kernel is compiled with the expression, degree
  and table size as static arguments.
- **Montgomery multiplication:** tables are converted to Montgomery form once,
  products are reduced without `%`, and round evaluations are converted back.
  The reduction is overflow-safe for the 32-bit primes in the test data.

Only the 32-bit path is implemented; 64-bit and 128-bit are not.

## Results

Hardware: NVIDIA RTX 4060 (laptop) and CPU, under WSL2. Benchmarked with
8 timed runs after 3 warmup runs. The results below are those reported in the project report.

### GPU median runtime, ms (throughput, Mpts/s)

| Expression | N = 2^4 | N = 2^16 | N = 2^20 |
|---|---:|---:|---:|
| `a` | 1.35 | 1.74 (38) | 2.56 (410) |
| `a*b` | 1.59 | 2.05 (32) | 3.77 (278) |
| `a*b + c` | 1.41 | 2.65 (25) | 6.68 (157) |
| `a*b*c` | 1.38 | 2.63 (25) | 8.63 (121) |

At N = 2^4, runtime is almost entirely GPU launch overhead.

![Median latency and throughput versus problem size for four expressions](figures/latency-throughput-vs-size.png)

![Median runtime by expression at three problem sizes](figures/runtime-by-expression.png)

The figures also come from the project report.

### CPU vs. GPU at N = 2^16 (average ms across test cases)

| Expression | CPU | GPU | GPU speedup |
|---|---:|---:|---:|
| `a` | 1.20 | 2.64 | 0.45x |
| `a*b` | 2.43 | 2.50 | 0.97x |
| `a*b + c` | 4.35 | 3.16 | 1.38x |
| `a*b*c` | 6.14 | 3.43 | 1.79x |

These are averages over several test cases, so the GPU column differs from the
medians above. The GPU pulls ahead only for the heavier expressions.

## Finding: Montgomery vs. `%`

Montgomery multiplication did not give an overall speedup, and it was
consistently slower for one expression on the GPU: `a*b + c` at N = 2^20 took
9.9 to 10.7 ms, compared with 6.2 to 7.5 ms using `%` (four runs of each).

This comparison was run separately from the report's results above, on the same
model of GPU (RTX 4060 laptop, WSL2), taking the median over five test cases.
The other expressions were compared only once. `a*b*c` was faster with
Montgomery at N = 2^20 (8.8 vs. 9.9 ms); the rest were about the same or slower.

## Run it

```bash
bash scripts/setup.sh
uv run pytest --all-32 --num-vars 4 --num-vars 16 --num-vars 20
uv run python -m tests.benchmark --bench --bits 32 --num-vars 20 --runs 8 --warmup 3
```

Background: [sumcheck_intro.md](sumcheck_intro.md). The original assignment
specification is in [ASSIGNMENT.md](ASSIGNMENT.md).
