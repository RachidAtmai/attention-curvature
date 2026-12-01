"""Independent high-precision reference for the double-softmax family.

Uses closed-form derivatives (no autograd):
    a = softmax(theta s),  w_i = s_i - <a, s>
    a'_i  = a_i w_i
    a''_i = a_i (w_i^2 - sum_j a_j w_j^2)          (replicator equation)
    z = beta V a,  log p = z - logsumexp(z)
    l1 = z' - <p, z'>
    l2 = z'' - <p, z''> - Var_p(z')
and Efron's formula evaluated directly at high precision.
"""

from __future__ import annotations

import mpmath as mp


def _softmax(x):
    m = max(x)
    e = [mp.e ** (xi - m) for xi in x]
    s = mp.fsum(e)
    return [ei / s for ei in e]


def gamma_and_fisher(scores, beta, values, theta, dps=60):
    with mp.workdps(dps):
        s = [mp.mpf(x) for x in scores]
        beta = mp.mpf(beta)
        theta = mp.mpf(theta)
        n = len(s)
        V = [[mp.mpf(v) for v in row] for row in values]
        K = len(V)

        a = _softmax([theta * si for si in s])
        mean_s = mp.fsum(ai * si for ai, si in zip(a, s))
        w = [si - mean_s for si in s]
        var_w = mp.fsum(ai * wi**2 for ai, wi in zip(a, w))
        a1 = [ai * wi for ai, wi in zip(a, w)]
        a2 = [ai * (wi**2 - var_w) for ai, wi in zip(a, w)]

        def mix(vec):
            return [beta * mp.fsum(V[k][j] * vec[j] for j in range(n)) for k in range(K)]

        z, z1, z2 = mix(a), mix(a1), mix(a2)
        p = _softmax(z)
        E = lambda x: mp.fsum(pk * xk for pk, xk in zip(p, x))
        mz1 = E(z1)
        var_z1 = E([(x - mz1) ** 2 for x in z1])
        l1 = [x - mz1 for x in z1]
        mz2 = E(z2)
        l2 = [x - mz2 - var_z1 for x in z2]

        nu20 = E([x * x for x in l1])
        nu11 = E([x * y for x, y in zip(l1, l2)])
        ml2 = E(l2)
        nu02 = E([x * x for x in l2]) - ml2**2
        gamma = mp.sqrt(max(nu20 * nu02 - nu11**2, 0) / nu20**3)
        return float(gamma), float(nu20)
