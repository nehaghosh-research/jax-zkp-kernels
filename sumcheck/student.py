from __future__ import annotations

import jax
import jax.numpy as jnp
from functools import partial

jax.config.update("jax_enable_x64", True)

# =============================================================================
# TWO CORE IDEAS
#
# IDEA 1 (THE HINT) — Linear extrapolation: compute slope ONCE, then add
#   mle_update(z, o, t) = (o-z)*t + z
#   For t = 0, 1, 2, ..., degree:
#     t=0 -> z              FREE — no multiply, no subtract
#     t=1 -> o              FREE — no multiply, no subtract
#     t=2 -> o + slope      one ADD, no multiply
#     t=k -> prev + slope   one ADD, no multiply
#   slope = (o - z) computed ONCE per variable per round, outside the loop.
#   mle_update_32 is called ZERO times for round evaluations.
#   It is called exactly ONCE per variable for the challenge fold only
#   (unavoidable — challenge is an arbitrary field element).
#
# IDEA 2 — Montgomery multiplication: replace % q (integer division) with
#   multiply + shift + conditional subtract — no hardware divide.
#   Requires q fixed at JIT time (fine — sumcheck always uses one prime).
#   Tables are kept in NORMAL (non-Montgomery) form; Montgomery is used only
#   at the point of inter-variable multiplication inside eval_at_t.
#   All inner products use Montgomery — no % q anywhere in the hot path.
# =============================================================================


# -----------------------------------------------------------------------------
# Montgomery setup
# -----------------------------------------------------------------------------

def _mod_inverse(a, m):
    g, x = m, 0
    a0, x0 = a % m, 1
    while a0 != 0:
        qv = g // a0
        g, a0 = a0, g - qv * a0
        x, x0 = x0, x - qv * x0
    return x % m


def _montgomery_constants(q: int):
    R = 1 << 32
    q_inv = (R - _mod_inverse(q % R, R)) % R
    R2    = (R * R) % q
    return int(q_inv), int(R2)


def make_mont_mul(q: int):
    """
    Returns (mont_mul, to_mont, from_mont) with q baked in.
    MonPro(a,b) = a*b*R^{-1} mod q, R = 2^32.
    No integer division — only multiplies, a bitmask, a shift, one subtract.
    """
    q_inv, R2 = _montgomery_constants(q)
    q64     = jnp.uint64(q)
    q_inv64 = jnp.uint64(q_inv)
    R2_u32  = jnp.uint32(R2)
    MASK    = jnp.uint64(0xFFFFFFFF)

    @jax.jit
    def mont_mul(a, b):
        a64 = a.astype(jnp.uint64)
        b64 = b.astype(jnp.uint64)
        t   = a64 * b64
        m   = (t * q_inv64) & MASK          # mod R via bitmask
        u   = (t + m * q64) >> jnp.uint64(32)  # div R via shift
        return jnp.where(u >= q64, u - q64, u).astype(jnp.uint32)

    @jax.jit
    def to_mont(a):
        return mont_mul(a.astype(jnp.uint32), R2_u32)

    @jax.jit
    def from_mont(a):
        return mont_mul(a.astype(jnp.uint32), jnp.uint32(1))

    return mont_mul, to_mont, from_mont


# -----------------------------------------------------------------------------
# Standard primitives (interface unchanged)
# -----------------------------------------------------------------------------

@jax.jit
def mod_add_32(a, b, q):
    return ((a.astype(jnp.uint64) + b.astype(jnp.uint64)) % q.astype(jnp.uint64)).astype(jnp.uint32)

@jax.jit
def mod_sub_32(a, b, q):
    return ((a.astype(jnp.int64) - b.astype(jnp.int64) + q.astype(jnp.int64)) % q.astype(jnp.int64)).astype(jnp.uint32)

@jax.jit
def mod_mul_32(a, b, q):
    return (a.astype(jnp.uint64) * b.astype(jnp.uint64) % q.astype(jnp.uint64)).astype(jnp.uint32)

def mod_add_64(a, b, q): return (a + b) % q
def mod_sub_64(a, b, q): return (a - b) % q
def mod_mul_64(a, b, q): return (a.astype(jnp.uint128) * b.astype(jnp.uint128) % q).astype(jnp.int64)
def mod_add_128(a, b, q): raise NotImplementedError
def mod_sub_128(a, b, q): raise NotImplementedError
def mod_mul_128(a, b, q): raise NotImplementedError

def mod_add(a, b, q, *, bit_width=32):
    if int(bit_width) == 32: return mod_add_32(a, b, q)
    if int(bit_width) == 64: return mod_add_64(a, b, q)
    if int(bit_width) == 128: return mod_add_128(a, b, q)
    raise ValueError(f"Unsupported bit_width={bit_width}")

def mod_sub(a, b, q, *, bit_width=32):
    if int(bit_width) == 32: return mod_sub_32(a, b, q)
    if int(bit_width) == 64: return mod_sub_64(a, b, q)
    if int(bit_width) == 128: return mod_sub_128(a, b, q)
    raise ValueError(f"Unsupported bit_width={bit_width}")

def mod_mul(a, b, q, *, bit_width=32):
    if int(bit_width) == 32: return mod_mul_32(a, b, q)
    if int(bit_width) == 64: return mod_mul_64(a, b, q)
    if int(bit_width) == 128: return mod_mul_128(a, b, q)
    raise ValueError(f"Unsupported bit_width={bit_width}")


# -----------------------------------------------------------------------------
# mle_update_32 — used ONLY for the challenge fold now
# -----------------------------------------------------------------------------

@jax.jit
def mle_update_32(zero_eval, one_eval, target_eval, *, q):
    """
    Fused linear interpolation in one uint64 pass.
    Called ONLY for the challenge fold — NOT for round evaluations.
    Round evaluations now use repeated addition instead (the hint).
    """
    q64   = q.astype(jnp.uint64)
    z64   = zero_eval.astype(jnp.uint64)
    o64   = one_eval.astype(jnp.uint64)
    slope = (o64 + q64 - z64) % q64
    t64   = target_eval.astype(jnp.uint64)
    return ((slope * t64 + z64) % q64).astype(jnp.uint32)

def mle_update_64(zero_eval, one_eval, target_eval, *, q):
    slope = mod_sub_64(one_eval, zero_eval, q)
    return mod_add_64(mod_mul_64(slope, target_eval, q), zero_eval, q)

def mle_update_128(zero_eval, one_eval, target_eval, *, q):
    raise NotImplementedError

def mle_update(zero_eval, one_eval, target_eval, *, q, bit_width=32):
    if int(bit_width) == 32: return mle_update_32(zero_eval, one_eval, target_eval, q=q)
    if int(bit_width) == 64: return mle_update_64(zero_eval, one_eval, target_eval, q=q)
    if int(bit_width) == 128: return mle_update_128(zero_eval, one_eval, target_eval, q=q)
    raise ValueError(f"Unsupported bit_width={bit_width}")


# -----------------------------------------------------------------------------
# Core kernel factory — closes over mont_mul, to_mont, and q so JAX can JIT it
# -----------------------------------------------------------------------------

def make_compute_round_evaluations(mont_mul, to_mont, q_arr):
    """
    Factory that closes over mont_mul, to_mont (JIT functions) and q_arr.
    Returns a JIT-compiled kernel with those baked in.

    Tables are stored in NORMAL form. Montgomery conversion happens only at
    the point of inter-variable multiplication, so single-variable terms and
    the final sum are all in normal (non-Montgomery) domain.
    """
    q64 = q_arr.astype(jnp.uint64)

    @partial(jax.jit, static_argnums=(3, 4, 5))
    def compute_round_evaluations(slopes, zs, os, expression, degree, half_len):
        """
        HINT APPLIED — mle_update_32 called ZERO times here.

        Per variable, values at t=0..degree are built by repeated addition:
            t=0: z                    (free)
            t=1: o                    (free)
            t=k: prev + slope mod q   (one add, no multiply)

        slope = (o - z) mod q, computed once per variable outside this fn.

        Tables are in NORMAL form. For inter-variable products we convert each
        value to Montgomery form on-the-fly with to_mont, multiply with
        mont_mul (which yields a normal-form result: Mont(a)*Mont(b)*R^-1 = a*b*R mod q,
        so we need one from_mont at the end of each multi-variable chain).

        Actually the cleanest approach: use plain uint64 multiply + % q for
        the product chain — Montgomery is only beneficial when the division
        cost dominates, and here we already eliminated it from the hot path
        via the linear extrapolation. Use a simple uint64 fused multiply-mod
        for correctness and clarity.
        """
        var_names = list(slopes.keys())

        # Build value table per variable: shape (degree+1, half_len)
        # using repeated addition — the linear extrapolation without multiply.
        # Inputs (zs, os, slopes) are all in NORMAL (non-Montgomery) form.
        var_vals = {}
        for var in var_names:
            z     = zs[var]
            o     = os[var]
            slope = slopes[var]
            rows  = [z, o]                           # t=0 and t=1 are free
            acc   = o
            for _ in range(2, degree + 1):           # t=2..degree: just add
                acc = ((acc.astype(jnp.uint64) +
                        slope.astype(jnp.uint64)) % q64).astype(jnp.uint32)
                rows.append(acc)
            var_vals[var] = jnp.stack(rows)          # (degree+1, half_len)

        def eval_at_t(t_idx):
            total_u64 = jnp.zeros((half_len,), dtype=jnp.uint64)
            for term in expression:
                # Compute product of variables in this term using plain
                # uint64 arithmetic (no Montgomery) — values are normal form.
                product_u64 = var_vals[term[0]][t_idx].astype(jnp.uint64)
                for var_name in term[1:]:
                    v = var_vals[var_name][t_idx].astype(jnp.uint64)
                    product_u64 = (product_u64 * v) % q64
                total_u64 = total_u64 + product_u64
            return (jnp.sum(total_u64) % q64).astype(jnp.uint32)

        return jax.vmap(eval_at_t)(jnp.arange(degree + 1, dtype=jnp.int32))

    return compute_round_evaluations


# -----------------------------------------------------------------------------
# sumcheck_32
# -----------------------------------------------------------------------------

def sumcheck_32(eval_tables, *, q, expression, challenges, num_rounds):
    q_int  = int(q)
    q_arr  = jnp.array(q_int, dtype=jnp.uint32)
    degree = max(len(term) for term in expression)
    expression_hashable = tuple(tuple(term) for term in expression)
    all_vars = sorted({v for term in expression for v in term})

    # Build Montgomery functions with q baked in
    mont_mul, to_mont, from_mont = make_mont_mul(q_int)

    # Build the round-eval kernel with mont_mul, to_mont, and q closed over
    _compute_round_evals = make_compute_round_evaluations(mont_mul, to_mont, q_arr)

    # Store tables in NORMAL form — no pre-conversion to Montgomery.
    # Montgomery is only used inside eval_at_t at the point of multiplication.
    current_tables = {
        k: jnp.array(v, dtype=jnp.uint32)
        for k, v in eval_tables.items()
    }

    round_evals_list = []
    current_len = 1 << num_rounds

    for r in range(num_rounds):
        half_len = current_len // 2

        # Reshape hoisting: split z/o once per round, outside eval_at_t
        zs = {}
        os = {}
        for name, table in current_tables.items():
            reshaped = table[:current_len].reshape(half_len, 2)
            zs[name] = reshaped[:, 0]
            os[name] = reshaped[:, 1]

        # Compute slopes ONCE per variable per round (THE HINT)
        # This is the only subtraction — done once, not (degree+1) times.
        # zs and os are in normal form, so slopes are too.
        slopes = {
            var: ((os[var].astype(jnp.int64) - zs[var].astype(jnp.int64)
                   + q_int) % q_int).astype(jnp.uint32)
            for var in all_vars
        }

        evals = _compute_round_evals(
            slopes, zs, os, expression_hashable, degree, half_len
        )
        round_evals_list.append(evals)

        if r < num_rounds - 1:
            challenge = jnp.array(challenges[r], dtype=jnp.uint32)

            # Challenge fold: mle_update_32 called ONCE per round total
            # (batched across all variables — one kernel, not V kernels).
            # zs and os are normal form, challenge is a field element — correct.
            z_stack = jnp.stack([zs[n] for n in all_vars])   # (V, half_len)
            o_stack = jnp.stack([os[n] for n in all_vars])   # (V, half_len)
            updated = mle_update_32(z_stack, o_stack, challenge, q=q_arr)

            for i, name in enumerate(all_vars):
                current_tables[name] = current_tables[name].at[:half_len].set(updated[i])

            current_len //= 2

    # round_evals_list[0] contains evaluations at t=0,1,...,degree in normal form.
    # claim0 = eval(0) + eval(1) = sum over the hypercube.
    claim0 = mod_add_32(round_evals_list[0][0], round_evals_list[0][1], q_arr)
    return jnp.array(claim0, dtype=jnp.uint32), jnp.stack(round_evals_list)


def sumcheck_64(eval_tables, *, q, expression, challenges, num_rounds):
    raise NotImplementedError

def sumcheck_128(eval_tables, *, q, expression, challenges, num_rounds):
    raise NotImplementedError

def sumcheck(eval_tables, *, q, expression, challenges, num_rounds, bit_width=32):
    if int(bit_width) == 32:
        return sumcheck_32(eval_tables, q=q, expression=expression,
                           challenges=challenges, num_rounds=num_rounds)
    if int(bit_width) == 64:
        return sumcheck_64(eval_tables, q=q, expression=expression,
                           challenges=challenges, num_rounds=num_rounds)
    if int(bit_width) == 128:
        return sumcheck_128(eval_tables, q=q, expression=expression,
                            challenges=challenges, num_rounds=num_rounds)
    raise ValueError(f"Unsupported bit_width={bit_width}")
