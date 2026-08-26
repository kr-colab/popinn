import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array


class BSplineCoords(eqx.Module):
    """Frozen bundle of coordinate + design arrays as one pytree.

    Takes a dict of arrays -- coordinate axes plus value/derivative design
    matrices, keyed however the caller likes -- and gives each a single
    leading axis of length 1 so all leaves stay zipped when the bundle is
    passed as ONE coordinate to eval_grid. Dict keys are exposed as
    attributes: with keys 'x', 'B', 'B_x', access c.x, c.B, c.B_x (or the
    always-safe c['B_x']).
    """

    arrays: dict

    def __init__(self, arrays: dict):
        self.arrays = {k: jnp.expand_dims(jnp.asarray(v), 0) for k, v in arrays.items()}

    def __getattr__(self, name):
        try:
            arrays = object.__getattribute__(self, "arrays")
        except AttributeError:
            raise AttributeError(name)
        if name in arrays:
            return arrays[name]
        raise AttributeError(name)

    def __getitem__(self, k):
        return self.arrays[k]


class BSpline(eqx.Module):
    """
    B-Spline with uniform, padded knot vector.
    """

    knots: Array
    interior_knots: Array
    order: int = eqx.field(static=True)
    n_bases: int = eqx.field(static=True)
    xrange: tuple[float, float] = eqx.field(static=True)
    coord_name: str = eqx.field(static=True)

    def __init__(self, n_bases, coord_name="x", xrange=(0, 1), order=4):
        if n_bases < order:
            raise ValueError(f"n_bases ({n_bases}) must be >= order ({order}).")
        self.order = order
        self.n_bases = n_bases
        self.xrange = xrange
        self.coord_name = coord_name
        k = order
        interior_knots = jnp.linspace(xrange[0], xrange[1], n_bases - k + 2)
        dx = interior_knots[1] - interior_knots[0]
        left_ext = xrange[0] - dx * jnp.arange(k - 1, 0, -1)
        right_ext = xrange[1] + dx * jnp.arange(1, k)
        knots = jnp.concatenate([left_ext, interior_knots, right_ext])
        self.knots = knots
        self.interior_knots = interior_knots

    def _Bik(self, x, k, dmat):
        kn = self.knots
        left = (x - kn[:-k]) / (kn[k - 1 : -1] - kn[:-k])
        right = (kn[k:] - x) / (kn[k:] - kn[1 : -(k - 1)])
        return left * dmat[:-1] + right * dmat[1:]

    def _dBik(self, k, dmat):
        kn = self.knots
        left = 1 / (kn[k - 1 : -1] - kn[:-k])
        right = 1 / (kn[k:] - kn[1 : -(k - 1)])
        return (k - 1) * (left * dmat[:-1] - right * dmat[1:])

    def _design(self, xs):
        dmats = []
        K = self.order
        N = self.n_bases
        for k in range(1, K + 1):
            if k == 1:

                def upper(xs, i):
                    return (xs < self.knots[i + 1]) if i != self.n_bases - 1 else (xs <= self.knots[i + 1])

                def lower(xs, i):
                    return (xs >= self.knots[i]) if i != self.n_bases else (xs > self.knots[i])

                dmat = jnp.zeros((N + K - 1, xs.shape[0]))
                dmat = jnp.array([jnp.where(lower(xs, i) & upper(xs, i), 1, dmat[i]) for i in range(N + K - 1)])
                dmats.append(dmat)
            else:
                dmat = jax.vmap(self._Bik, in_axes=(0, None, 1), out_axes=(1))(xs, k, dmat)
                dmats.append(dmat)
        return dmats

    def _deriv_design(self, xs, D_order=(1,)):

        if max(D_order) > (self.order - 1):
            raise ValueError(f"derivative order {max(D_order)} exceeds spline order - 1 = {self.order - 1}.")
        dmats = self._design(xs)
        dmats_dx = {"B": dmats[-1]}
        for d in D_order:
            dx = dmats[(self.order - d - 1)]
            for k in range(self.order - d + 1, self.order + 1):
                dx = jax.vmap(self._dBik, in_axes=(None, 1), out_axes=(1))(k, dx)
            dmats_dx[f"B_{self.coord_name * d}"] = dx
        dmats_dx[self.coord_name] = xs
        return dmats_dx

    def _sparse_idxs(self, xs):
        span = np.sum(self.interior_knots[None, :] <= xs[:, None], axis=1) - 1
        span = np.clip(span, 0, self.n_bases - self.order)
        return span[:, None] + np.arange(self.order)[None, :]

    def _sparse(self, dmat, idxs):
        return np.take_along_axis(np.asarray(dmat).T, idxs, axis=1)

    def design_matrices(self, xs, D_order=(1,), sparse=False):
        dmats = self._deriv_design(xs, D_order=D_order)
        if sparse:
            names = list(dmats.keys())
            names.remove(self.coord_name)
            idxs = self._sparse_idxs(xs)
            for name in names:
                dmats[name] = self._sparse(dmats[name], idxs)
            dmats[self.coord_name] = xs
            dmats["idxs"] = idxs
        return dmats

    def coords(self, xs, D_order=(1,)):
        dmats = self.design_matrices(xs, D_order=D_order)
        return BSplineCoords(dmats)

    @staticmethod
    def project(design_matrix, coefs):
        return jnp.einsum("i...,i->...", design_matrix, coefs)

    @staticmethod
    def sparse_project(vals, coefs):
        return jnp.sum(vals * coefs, axis=1)
