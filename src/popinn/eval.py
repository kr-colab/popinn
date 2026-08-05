from collections.abc import Callable

import jax
import jax.numpy as jnp
from jaxtyping import Array, PyTree

# ──────────────────────────────────────────────────────────────
# Internal: one-vmap-per-axis construction
# ──────────────────────────────────────────────────────────────


def _vmap_axis(fn: Callable, n_coords: int, n_aux: int, axis: int) -> Callable:
    """Wrap fn in one vmap that maps exactly one grid axis.

    axis < n_coords        -> map coordinate argument `axis` at its axis 0
    axis >= n_coords       -> map aux tuple leaf `axis - n_coords` at axis 0

    All other coordinate arguments and aux leaves are broadcast (None).
    Uses pytree in_axes for the aux argument, so fn's signature
    fn(*coords, aux_tuple) is preserved at every level. A coordinate
    argument may itself be a pytree: the scalar in_axes (0) broadcasts over
    all of its leaves, so it is mapped leaf-wise along its shared leading
    axis with no special handling.

    Args:
        fn (Callable): function to vmap
        n_coords (int): number of coordinates
        n_aux (int): number of independent top-level aux elements
        axis (int): grid axis index to vmap. `axis <= n_coords + n_aux`

    Returns:
        Callable: fn vmapped over a single grid axis.
    """
    if axis < n_coords:
        # map a single coordinate axis
        in_axes = tuple(0 if j == axis else None for j in range(n_coords))
        in_axes += (None,)  # whole aux tuple broadcast
    else:
        # map a single auxiliary axis
        leaf = axis - n_coords
        aux_axes = tuple(0 if m == leaf else None for m in range(n_aux))
        in_axes = (None,) * n_coords + (aux_axes,)
    return jax.vmap(fn, in_axes=in_axes)


# ──────────────────────────────────────────────────────────────
# Nested-vmap tensor product
# ──────────────────────────────────────────────────────────────


def eval_grid(
    fn: Callable,
    coords: tuple[PyTree, ...],
    aux: tuple[PyTree, ...] = (),
    outer_batch_size: int | None = None,
) -> Array:
    """Evaluate `fn` on the cartesian product of coordinate and auxiliary axes.

    Args:
        fn (Callable): Per-point function with signature `fn(*coords, aux) -> scalar`, with `aux` a
            tuple of auxiliary inputs.
        coords (tuple[PyTree, ...]): Tuple of coordinate axes, one per grid
            dimension. Each element is one grid axis: commonly a 1-D array,
            but it may be ANY pytree whose leaves are all arrays sharing a
            common leading (0th) axis. That shared axis is the grid axis; all
            leaves are mapped along it together (staying zipped) and reach
            `fn` with the leading axis removed. `fn` must accept such an
            element as a pytree positional argument -- e.g. a frozen container
            of B-spline design matrices, evaluated as one point of a length-1
            axis -- not only as a bare array.
        aux (tuple[PyTree, ...]): Tuple of auxiliary axes, appended to `fn`'s
            arguments as the trailing `aux` tuple. Like `coords`, each
            top-level element is one grid axis: a single array, or ANY pytree
            whose leaves are all arrays sharing a common leading (0th) axis.
            That shared axis is the grid axis; a pytree element's leaves are
            mapped along it together (staying zipped) and reach `fn` with the
            leading axis removed. For example, this looks like

            ```python
                aux = (a, b)        # a.shape=(Na,), b.shape=(Nb,) -> Na x Nb grid
            ```

            for single arrays elements. For correlated quantities, e.g. a DeepONet whose
            initial conditions were generated from PDE parameters (IC[k] from
            param[k]), pass these as a pytree (here, we use a tuple):

            ```python
                # IC.shape = (N_IC, N_IC_PTS), param.shape = (N_IC,)
                aux = ((IC, param),)   # ONE axis of length N_IC, zipped
            ```

            so per call the function receives the pair `(IC[k], param[k])`.
        outer_batch_size (int | None): If not `None`, the OUTERMOST
            grid axis is batched with `jax.lax.map`, which dispatches `jax.vmap`
            on each batch. The outermost axis is axis 0 of `aux[-1]` when `aux` is non-empty
            and the last coordinate axis (axis 0 of `coords[-1]`) when
            `aux` is empty. Note that batching an axis shrinks the inner
            vectorized batch to the product of the remaining
            axes, so keep the largest coordinate axis as the first element and the largest
             `aux` axis as the last element.

    Returns:
        (Array): Array of shape `(*reversed(aux lens), *reversed(coord lens))`.
    """
    n_c, n_a = len(coords), len(aux)
    n_total = n_c + n_a

    g = fn
    n_vmapped = n_total if outer_batch_size is None else n_total - 1
    for i in range(n_vmapped):
        g = _vmap_axis(g, n_c, n_a, i)

    if outer_batch_size is None:
        return g(*coords, aux)

    # Chunked outermost axis: sequentially map over its slices,
    # `outer_batch_size` at a time. lax.map(batch_size=k) vmaps within
    # each chunk and scans across chunks, so only one chunk's activations
    # exist at any moment.
    if n_a > 0:
        # Outermost axis is the last aux component.
        body = lambda last: g(*coords, (*aux[:-1], last))
        return jax.lax.map(body, aux[-1], batch_size=outer_batch_size)

    # No aux components: the outermost grid axis is the last coordinate.
    body = lambda last_c: g(*coords[:-1], last_c, aux)
    return jax.lax.map(body, coords[-1], batch_size=outer_batch_size)


# ──────────────────────────────────────────────────────────────
# Joint chunking over ALL parameter combinations
# ──────────────────────────────────────────────────────────────


def eval_grid_flat_aux(
    fn: Callable,
    coords: tuple[PyTree, ...],
    aux: tuple[PyTree, ...] = (),
    batch_size: int | None = None,
) -> Array:
    """Like `eval_grid`, but enumerates the `aux` combinations by integer index and stacks them into an array with
     shape `(N_combinations, N_aux_elements)`. The computation is then performed on `batch_size` chunks of the combinations.

    If you don't intend to utilize the batching scheme, use `eval_grid` instead.

     Use this when even one full outermost-axis batch in `eval_grid` is too big, or when
     the aux axes are very uneven (e.g. `Na=2, Nb=10_000`).

     Args:
         fn (Callable): Per-point function with signature `fn(*coords, aux) -> scalar`, where `aux` is a
             tuple of auxiliary inputs.
         coords (tuple[PyTree, ...]): Tuple of coordinate axes, one per grid
             dimension. As in `eval_grid`, each element may be a 1-D array or
             ANY pytree whose leaves are all arrays sharing a common leading
             (0th) axis; that shared axis is the grid axis and all leaves are
             mapped along it together. Only the `aux` axes are flattened and
             chunked here, so a pytree coordinate is vmapped exactly as in
             `eval_grid`.
         aux (tuple[PyTree, ...]): Tuple of auxiliary axes, appended to `fn`'s
            arguments as the trailing `aux` tuple. Like `coords`, each
            top-level element is one grid axis: a single array, or ANY pytree
            whose leaves are all arrays sharing a common leading (0th) axis.
            That shared axis is the grid axis; a pytree element's leaves are
            mapped along it together (staying zipped) and reach `fn` with the
            leading axis removed. For example, this looks like

            ```python
                aux = (a, b)        # a.shape=(Na,), b.shape=(Nb,) -> Na x Nb grid
            ```

            for single arrays elements. For correlated quantities, e.g. a DeepONet whose
            initial conditions were generated from PDE parameters (IC[k] from
            param[k]), pass these as a pytree (here, we use a tuple):

            ```python
                # IC.shape = (N_IC, N_IC_PTS), param.shape = (N_IC,)
                aux = ((IC, param),)   # ONE axis of length N_IC, zipped
            ```

            so per call the function receives the pair `(IC[k], param[k])`.
         batch_size (int | None): The batch size for `jax.lax.map`.
     Returns:
         (Array): Array of shape `(*reversed(aux lens), *reversed(coord lens))`.
    """
    n_c, n_a = len(coords), len(aux)

    # Zero aux axes -> exactly one (empty) combination: chunking over
    # combinations is a no-op, so this is just the coord-grid evaluation.
    if n_a == 0:
        return eval_grid(fn, coords, aux)

    # Axis length of a component = leading-axis length of its first leaf
    # (for grouped components, all leaves share it by convention).
    aux_lens = tuple(jax.tree_util.tree_leaves(comp)[0].shape[0] for comp in aux)

    # Vectorize the coordinate axes only; the aux tuple stays per-call.
    g = fn
    for i in range(n_c):
        g = _vmap_axis(g, n_c, n_a, i)
    # g now maps (coord_vecs..., aux_slices_tuple) -> coord grid

    # Enumerate combinations in 'ij' (first-component-major) index order.
    idx_mesh = jnp.meshgrid(*(jnp.arange(n) for n in aux_lens), indexing="ij")
    idx = jnp.stack([m.ravel() for m in idx_mesh], axis=-1)  # (N_combos, n_a)

    # Gather one slice per component inside the loop body (dynamic gather
    # is fine under lax.map). tree_map handles plain arrays and grouped
    # (sub-tuple) components uniformly: every leaf is indexed at axis 0
    # by the same index, preserving zip pairing within a group.
    def body(ix):
        slices = tuple(jax.tree_util.tree_map(lambda leaf, k=k: leaf[ix[k]], aux[k]) for k in range(n_a))
        return g(*coords, slices)

    out = jax.lax.map(body, idx, batch_size=batch_size)
    # out: (N_combos, *reversed(coord lens)), combos first-component-major.

    # Match eval_grid's layout: unflatten, then reverse the aux axes so the
    # LAST component leads, as in the nested-vmap convention.
    out = out.reshape(*aux_lens, *out.shape[1:])
    perm = tuple(reversed(range(n_a))) + tuple(range(n_a, out.ndim))
    return jnp.transpose(out, perm)
