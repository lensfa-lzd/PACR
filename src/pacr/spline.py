"""Not-a-knot cubic spline with analytic derivatives up to order 3.

Math backbone of the physics-demand computation: given node values on an
equally spaced grid, solve the not-a-knot cubic spline in fp64 and expose
closed-form first/second/third derivatives at arbitrary sample points. All
ops are pure torch, so gradients flow back to the node values. No vehicle or
physics concepts live here.

Not-a-knot: third derivative continuous at nodes 1 and P-2 (the first/last
two segments each merge into a single cubic). Exact for node data drawn from
polynomials of degree <= 3, which removes the natural-BC boundary artifacts
(forced zero endpoint acceleration, overshoot, phantom jerk). Requires P >= 4.
"""

from typing import Tuple

import torch


class DifferentiableCubicSpline:
    def __init__(self, x: torch.Tensor, y: torch.Tensor, t_nodes: torch.Tensor):
        """
        :param x: [..., P] node values for coordinate x
        :param y: [..., P] node values for coordinate y, same shape as x
        :param t_nodes: [P] node abscissae, equally spaced, ascending
        """
        assert x.shape == y.shape, "x and y must share a shape"
        assert t_nodes.dim() == 1 and t_nodes.shape[0] == x.shape[-1]
        P = x.shape[-1]
        assert P >= 4, "not-a-knot cubic spline requires >= 4 nodes"
        dt = t_nodes.diff()
        h = dt[0]
        assert bool(h > 0), "t_nodes must be strictly ascending"
        assert bool((dt - h).abs().max() <= 1e-6 * float(h.abs())), \
            "t_nodes must be equally spaced"

        self._P = P
        self._lead_shape = x.shape[:-1]
        self._orig_dtype = x.dtype
        self._dtype = torch.float64
        self._t_nodes = t_nodes.to(self._dtype).to(x.device)
        self._h = (self._t_nodes[-1] - self._t_nodes[0]) / (P - 1)

        xf = x.reshape(-1, P).to(self._dtype)
        yf = y.reshape(-1, P).to(self._dtype)
        self._x_flat, self._y_flat = xf, yf
        self._mx = self._solve_not_a_knot_moments(xf)  # [M, P]
        self._my = self._solve_not_a_knot_moments(yf)

    # -- solver ---------------------------------------------------------

    def _solve_not_a_knot_moments(self, f: torch.Tensor) -> torch.Tensor:
        """Solve not-a-knot cubic-spline second derivatives (moments), batched.

        Interior nodes i = 1..P-2:
            M_{i-1} + 4*M_i + M_{i+1} = 6/h^2 * (f_{i+1} - 2*f_i + f_{i-1})
        Not-a-knot boundary rows:
            M_0 - 2*M_1 + M_2 = 0,    M_{P-3} - 2*M_{P-2} + M_{P-1} = 0

        Eliminating M_0 / M_{P-1} with the boundary rows collapses row i=1 to
        6*M_1 = rhs_1 and row i=P-2 to 6*M_{P-2} = rhs_{P-2}; the remaining
        unknowns M_2..M_{P-3} form a tridiagonal system (diag 4, off-diag 1)
        with known first/last contributions, solved by a batched Thomas sweep.
        Endpoints are then recovered from the boundary rows. Every op is linear
        in f, so gradients flow through the solve.

        :param f: [M, P] node values
        :return: [M, P] moments
        """
        M, P = f.shape
        h = self._h
        moments = torch.zeros_like(f)
        rhs_all = 6.0 * (f[:, 2:] - 2.0 * f[:, 1:-1] + f[:, :-2]) / (h * h)  # [M, P-2], col j = row i=j+1
        moments[:, 1] = rhs_all[:, 0] / 6.0
        moments[:, P - 2] = rhs_all[:, P - 3] / 6.0

        n = P - 4  # unknowns M_2..M_{P-3}
        if n > 0:
            rhs = rhs_all[:, 1:P - 3].clone()  # rows i = 2..P-3
            rhs[:, 0] -= moments[:, 1]         # known M_1 enters row i=2
            rhs[:, -1] -= moments[:, P - 2]    # known M_{P-2} enters row i=P-3
            moments[:, 2:P - 2] = _thomas_diag4(rhs)

        # recover endpoints from the not-a-knot rows
        moments[:, 0] = 2.0 * moments[:, 1] - moments[:, 2]
        moments[:, P - 1] = 2.0 * moments[:, P - 2] - moments[:, P - 3]
        return moments

    # -- evaluation -----------------------------------------------------

    def _eval_derivs(
        self, f_flat: torch.Tensor, m_flat: torch.Tensor, t_sample: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Closed-form derivatives on the segment containing each sample.

        Segment i covers the half-open interval [t_i, t_{i+1}); a sample
        exactly on a node takes its right segment (floor convention).
        On [t_i, t_{i+1}] with a = t_{i+1} - t, b = t - t_i:
            f(t)   = M_i*a^3/(6h) + M_{i+1}*b^3/(6h)
                     + (f_i/h - M_i*h/6)*a + (f_{i+1}/h - M_{i+1}*h/6)*b
            f'(t)  = -M_i*a^2/(2h) + M_{i+1}*b^2/(2h)
                     - (f_i/h - M_i*h/6) + (f_{i+1}/h - M_{i+1}*h/6)
            f''(t) =  M_i*a/h + M_{i+1}*b/h                     (linear in t)
            f'''(t)=  (M_{i+1} - M_i)/h                         (per-segment const)

        :param f_flat: [M, P], m_flat: [M, P], t_sample: [S] (fp64)
        :return: (f' [M, S], f'' [M, S], f''' [M, S])
        """
        P, h = self._P, self._h
        t = t_sample.to(f_flat.dtype).to(f_flat.device)

        seg = ((t - self._t_nodes[0]) / h).long().clamp(0, P - 2)  # [S]
        t_i = self._t_nodes[0] + seg.to(f_flat.dtype) * h          # [S]

        f_i = f_flat[:, seg]
        f_ip1 = f_flat[:, (seg + 1).clamp(max=P - 1)]
        m_i = m_flat[:, seg]
        m_ip1 = m_flat[:, (seg + 1).clamp(max=P - 1)]

        a = (t_i + h) - t  # t_{i+1} - t
        b = t - t_i        # t - t_i

        coef_i = f_i / h - m_i * h / 6.0
        coef_ip1 = f_ip1 / h - m_ip1 * h / 6.0

        fp = -m_i * a * a / (2.0 * h) + m_ip1 * b * b / (2.0 * h) - coef_i + coef_ip1
        fpp = m_i * a / h + m_ip1 * b / h
        fppp = (m_ip1 - m_i) / h  # broadcasts [M, S]
        return fp, fpp, fppp

    def eval(
        self, t_sample: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Analytic (x', y', x'', y'', x''', y''') at sample points.

        Samples outside [t_nodes[0], t_nodes[-1]] fall into the clamped
        boundary segment; callers wanting hard clamping should clamp first.

        :param t_sample: [S] sample abscissae
        :return: six tensors [..., S], dtype of the constructor input
        """
        t = t_sample.to(self._dtype).to(self._t_nodes.device)
        xp, xpp, xppp = self._eval_derivs(self._x_flat, self._mx, t)
        yp, ypp, yppp = self._eval_derivs(self._y_flat, self._my, t)
        shape = (*self._lead_shape, t.numel())
        return tuple(
            v.reshape(shape).to(self._orig_dtype)
            for v in (xp, yp, xpp, ypp, xppp, yppp)
        )

    # -- accessors ------------------------------------------------------

    @property
    def moments(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Node second-derivative arrays (mx, my), each [..., P], input dtype."""
        P = self._P
        return (
            self._mx.reshape(*self._lead_shape, P).to(self._orig_dtype),
            self._my.reshape(*self._lead_shape, P).to(self._orig_dtype),
        )


def _thomas_diag4(rhs: torch.Tensor) -> torch.Tensor:
    """Batched Thomas solve of  diag=4, sub=1, super=1  tridiagonal systems.

    :param rhs: [M, n]
    :return: solution [M, n]
    """
    M, n = rhs.shape
    c_prime = torch.zeros(M, n, dtype=rhs.dtype, device=rhs.device)
    d_prime = torch.zeros(M, n, dtype=rhs.dtype, device=rhs.device)
    if n > 1:
        c_prime[:, 0] = 1.0 / 4.0  # last row has no super-diagonal: stays 0
    d_prime[:, 0] = rhs[:, 0] / 4.0
    for i in range(1, n):
        denom = torch.clamp(4.0 - c_prime[:, i - 1], min=1e-12)
        if i < n - 1:
            c_prime[:, i] = 1.0 / denom
        d_prime[:, i] = (rhs[:, i] - d_prime[:, i - 1]) / denom
    sol = torch.zeros(M, n, dtype=rhs.dtype, device=rhs.device)
    sol[:, -1] = d_prime[:, -1]
    for i in range(n - 2, -1, -1):
        sol[:, i] = d_prime[:, i] - c_prime[:, i] * sol[:, i + 1]
    return sol
