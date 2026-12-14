import jax
import jax.numpy as jnp
import numpy as np
import functools
 
# -----------------------------------------------------------------------------
# Modular Arithmetic
# -----------------------------------------------------------------------------
 
def mod_add(a, b, q):
    s = a.astype(jnp.uint32) + b.astype(jnp.uint32)
    return jnp.where(s >= jnp.uint32(q), s - jnp.uint32(q), s)
 
def mod_sub(a, b, q):
    s = a.astype(jnp.uint32) + jnp.uint32(q) - b.astype(jnp.uint32)
    return jnp.where(s >= jnp.uint32(q), s - jnp.uint32(q), s)
 
def mod_mul(a, b, q):
    return (a.astype(jnp.uint64) * b.astype(jnp.uint64) % jnp.uint64(q)).astype(jnp.uint32)
 
# -----------------------------------------------------------------------------
# Core NTT
# -----------------------------------------------------------------------------
 
# Cache one JIT-compiled kernel per (N, log_n, q) triple.
# q is a Python int here (static), so jnp.uint32(q) is safe inside the kernel.
@functools.lru_cache(maxsize=None)
def _make_ntt_kernel(log_n, q):
    """Return a JIT-compiled butterfly function closed over static (log_n, q)."""
    q_u32 = jnp.uint32(q)
    q_u64 = jnp.uint64(q)
 
    def _mod_add(a, b):
        s = a.astype(jnp.uint32) + b.astype(jnp.uint32)
        return jnp.where(s >= q_u32, s - q_u32, s)
 
    def _mod_sub(a, b):
        s = a.astype(jnp.uint32) + q_u32 - b.astype(jnp.uint32)
        return jnp.where(s >= q_u32, s - q_u32, s)
 
    def _mod_mul(a, b):
        return (a.astype(jnp.uint64) * b.astype(jnp.uint64) % q_u64).astype(jnp.uint32)
 
    @jax.jit
    def kernel(output, twiddle_table, rev_idx):
        # Bit-reverse input
        output = output[:, rev_idx]
 
        # CT-DIT butterfly stages
        for s in range(log_n):
            m          = 1 << s
            N          = output.shape[1]
            num_groups = N >> (s + 1)
 
            view  = output.reshape(output.shape[0], num_groups, 2, m)
            u     = view[:, :, 0, :]
            v     = view[:, :, 1, :]
            w     = twiddle_table[m : 2*m].reshape(1, 1, m)
 
            wv    = _mod_mul(v, w)
            u_new = _mod_add(u, wv)
            v_new = _mod_sub(u, wv)
 
            output = jnp.stack([u_new, v_new], axis=2).reshape(output.shape[0], N)
 
        return output
 
    return kernel
 
 
def ntt(x, *, q, psi_powers, twiddles):
    twiddle_table, rev_idx, log_n = twiddles
    batch, N = x.shape
 
    # Negacyclic pre-twist
    output = mod_mul(x, psi_powers[:N].reshape(1, N), q)
 
    # Run JIT kernel with q baked in as a compile-time constant
    kernel = _make_ntt_kernel(log_n, int(q))
    return kernel(output, twiddle_table, rev_idx)
 
 
# -----------------------------------------------------------------------------
# Table preparation
# -----------------------------------------------------------------------------
 
def prepare_tables(*, q, psi_powers, twiddles):
    N     = len(psi_powers)
    log_n = int(np.log2(N))
 
    rev_idx = jnp.array(
        [int(format(i, f'0{log_n}b')[::-1], 2) for i in range(N)],
        dtype=jnp.int32,
    )
 
    return jnp.array(psi_powers), (jnp.array(twiddles), rev_idx, log_n)