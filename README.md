# GPU-Accelerated NTT and SumCheck in JAX

Two kernels that sit at the core of zero-knowledge proof systems and homomorphic
encryption, written in [JAX](https://github.com/jax-ml/jax) and benchmarked on an
NVIDIA RTX 4060 laptop GPU and on CPU.

| Module | What it does | Selected result (RTX 4060) |
|---|---|---|
| [`ntt/`](ntt/) | Batched negacyclic Number Theoretic Transform | 33.57 ms vs. 287.9 ms on CPU at N = 2^20, batch 4 (8.6x) |
| [`sumcheck/`](sumcheck/) | SumCheck prover over 32-bit prime fields | 2.56 to 8.63 ms median at N = 2^20 |

The GPU is not always faster: at small problem sizes, launch overhead makes the
CPU the better choice. Each module's README has the full numbers.

## Quick start

Requires [`uv`](https://docs.astral.sh/uv/), Python 3.11+ and a Bash shell
(use WSL2 on Windows for GPU support).

```bash
cd ntt            # or: cd sumcheck
bash scripts/setup.sh
uv run pytest
```

## Credits

This started as coursework for NYU Tandon ECE-GY 9413, Parallel and Customized
Computer Architecture. The assignment
specifications, test harnesses, test data and helper code come from the course
staff ([baahl-nyu/ECE-9413](https://github.com/baahl-nyu/ECE-9413)). The
implementations in `ntt/student.py` and `sumcheck/student.py` are my work, with
AI assistance for learning, debugging and optimization.
