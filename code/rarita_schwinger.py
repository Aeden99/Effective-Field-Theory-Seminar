#!/usr/bin/env python3
"""The Rarita-Schwinger field strength on shell (Sec. II A of the report).

psi^(mu nu) = d^mu psi^nu - d^nu psi^mu has 24 components,
(3/2,0) + (0,3/2) + (1,1/2) + (1/2,1) + (1/2,0) + (0,1/2). We check that on these
components the equation gamma^(mu nu rho) psi_(nu rho) = 0 and gamma_mu psi^(mu nu) = 0
are the same 16 conditions, and that what they leave is (3/2,0) + (0,3/2). Representations
are read off from the Casimirs of SU(2)_L x SU(2)_R. Needs NumPy.
"""
import itertools
import math
import sys
from collections import Counter

import numpy as np

# chiral basis, metric diag(1, -1, -1, -1)
ETA = np.diag([1.0, -1.0, -1.0, -1.0])
PAULI = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]
ZERO = np.zeros((2, 2))
GAMMA = [np.block([[ZERO, PAULI[m]], [ETA[m, m] * PAULI[m], ZERO]]) for m in range(4)]
GAMMA_LOWER = [ETA[m, m] * GAMMA[m] for m in range(4)]

PAIRS = [(m, n) for m in range(4) for n in range(m + 1, 4)]
DIM = 4 * len(PAIRS)


def parity(perm):
    inversions = sum(1 for i, j in itertools.combinations(range(len(perm)), 2) if perm[i] > perm[j])
    return -1 if inversions % 2 else 1


def gamma_antisymmetrised(*indices):
    """gamma^[mu nu ...], antisymmetrised with weight one."""
    total = np.zeros((4, 4), complex)
    for perm in itertools.permutations(range(len(indices))):
        product = np.eye(4)
        for i in perm:
            product = product @ GAMMA[indices[i]]
        total += parity(perm) * product
    return total / math.factorial(len(indices))


def tensor_spinor(v):
    """psi^(mu nu), antisymmetric in mu nu with a spinor index, from its 24 components."""
    psi = np.zeros((4, 4, 4), complex)
    for i, (m, n) in enumerate(PAIRS):
        psi[m, n] = v[4 * i:4 * i + 4]
        psi[n, m] = -v[4 * i:4 * i + 4]
    return psi


def gamma_trace(v):
    psi = tensor_spinor(v)
    return np.concatenate([sum(GAMMA_LOWER[m] @ psi[m, n] for m in range(4)) for n in range(4)])


def rarita_schwinger(v):
    psi = tensor_spinor(v)
    # lower all three indices of gamma^(mu nu rho); the metric is diagonal
    return np.concatenate([sum(ETA[m, m] * ETA[n, n] * ETA[r, r] * gamma_antisymmetrised(m, n, r) @ psi[n, r]
                               for n in range(4) for r in range(4)) for m in range(4)])


def generator(a, b):
    """J^(ab) on the 24 components: (i/4)[gamma^a, gamma^b] on the spinor index and the
    vector generator i(eta^(a mu) delta^b_nu - eta^(b mu) delta^a_nu) on both vector indices."""
    spin = 0.25j * (GAMMA[a] @ GAMMA[b] - GAMMA[b] @ GAMMA[a])
    vector = np.zeros((4, 4), complex)
    for mu in range(4):
        vector[mu, b] += 1j * ETA[a, mu]
        vector[mu, a] -= 1j * ETA[b, mu]
    matrix = np.zeros((DIM, DIM), complex)
    for i in range(DIM):
        psi = tensor_spinor(np.eye(DIM)[i])
        image = (np.einsum('st,mnt->mns', spin, psi) + np.einsum('mk,knt->mnt', vector, psi)
                 + np.einsum('nk,mkt->mnt', vector, psi))
        matrix[:, i] = np.concatenate([image[m, n] for m, n in PAIRS])
    return matrix


def representations(basis):
    """Irreducible content of the span of the columns of basis, as {(l1, l2): copies}.

    A^2 + 10 B^2 has the eigenvalue l1(l1+1) + 10 l2(l2+1) on (l1,l2), which fixes
    (l1, l2) for spins up to 2."""
    rotations = [generator(2, 3), generator(3, 1), generator(1, 2)]
    boosts = [generator(0, 1), generator(0, 2), generator(0, 3)]
    for g in rotations + boosts:
        assert np.allclose(basis @ np.linalg.pinv(basis) @ g @ basis, g @ basis, atol=1e-9)
    left = [(j + 1j * k) / 2 for j, k in zip(rotations, boosts)]
    right = [(j - 1j * k) / 2 for j, k in zip(rotations, boosts)]
    casimir = sum(x @ x for x in left) + 10 * sum(x @ x for x in right)
    eigenvalues = np.linalg.eigvals(np.linalg.pinv(basis) @ casimir @ basis)
    spins = [0, 0.5, 1, 1.5, 2]
    decode = {round(l1 * (l1 + 1) + 10 * l2 * (l2 + 1), 6): (l1, l2) for l1 in spins for l2 in spins}
    states = Counter(decode[round(e.real, 6)] for e in eigenvalues)
    return {rep: n // int((2 * rep[0] + 1) * (2 * rep[1] + 1)) for rep, n in sorted(states.items())}


def show(content):
    def spin(x):
        return str(int(x)) if x == int(x) else f'{int(2 * x)}/2'
    return ' + '.join(f'({spin(l1)},{spin(l2)})' + ('' if n == 1 else f' x {n}') for (l1, l2), n in content.items())


def main():
    for m, n in itertools.product(range(4), repeat=2):
        assert np.allclose(GAMMA[m] @ GAMMA[n] + GAMMA[n] @ GAMMA[m], 2 * ETA[m, n] * np.eye(4))
    for n, r in itertools.product(range(4), repeat=2):
        assert np.allclose(sum(GAMMA_LOWER[m] @ gamma_antisymmetrised(m, n, r) for m in range(4)),
                           2 * gamma_antisymmetrised(n, r))

    unit = np.eye(DIM)
    trace_conditions = np.array([gamma_trace(unit[i]) for i in range(DIM)]).T
    rs_conditions = np.array([rarita_schwinger(unit[i]) for i in range(DIM)]).T
    rank = np.linalg.matrix_rank
    ranks = rank(trace_conditions), rank(rs_conditions), rank(np.vstack([trace_conditions, rs_conditions]))
    kernel = np.linalg.svd(trace_conditions)[2][ranks[0]:].conj().T
    full_content = representations(np.eye(DIM))
    kernel_content = representations(kernel)

    print(f'psi^(mu nu): {DIM} components, {show(full_content)}')
    print(f'rank of gamma_mu psi^(mu nu) = 0:              {ranks[0]}')
    print(f'rank of gamma^(mu nu rho) psi_(nu rho) = 0:     {ranks[1]}')
    print(f'rank of both together:                         {ranks[2]}')
    print(f'on shell: {kernel.shape[1]} components, {show(kernel_content)}')
    ok = ranks == (16, 16, 16) and kernel_content == {(0, 1.5): 1, (1.5, 0): 1}
    print('as in the report' if ok else 'NOT as in the report')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
