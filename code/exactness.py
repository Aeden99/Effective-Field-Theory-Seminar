#!/usr/bin/env python3
"""Exactness of the complex behind the character of a massless field strength.

For the field strength phi in (s,0) and S = Q[p_(alpha alphadot)], Sec. II B of the
report uses the complex

    0 -> F2 -d2-> F1 -d1-> F0,   F0 = S x (s,0),  F1 = S(-1) x (s-1/2,1/2),  F2 = S(-2) x (s-1,0),

where d1 is the equation of motion p^(alpha alphadot) phi_(alpha ...) and d2 contracts it
with a second momentum. In every degree n we check by Gaussian elimination modulo the
prime P = 1000003 that d1 d2 = 0, that d2 is injective, that rank d1 + rank d2 = dim F1
and that dim F0 - rank d1 = (n+1)(n+2s+1), for s = 1, 3/2, 2, 5/2, 3 and n = 0, ..., 5.
A rank can only drop modulo P, and d1 d2 = 0 gives rank d1 + rank d2 <= dim F1, so the
equalities found modulo P hold over the rationals.

A component of a symmetric spinor is labelled by the number k of its indices equal to 1:
e_k of (s,0) with k = 0, ..., 2s, r_(a,k) of (s-1/2,1/2) with dotted index a and
k = 0, ..., 2s-1, and t_k of (s-1,0) with k = 0, ..., 2s-2. Then

    d1 r_(a,k) = p_(1a) e_k - p_(0a) e_(k+1),
    d2 t_k = sum over a, b of (-1)^(a+b) p_(1-b,1-a) r_(a,k+b).
"""
import itertools
import sys

P = 1000003


def monomials(degree):
    """Exponents of the monomials of a given degree in p_00, p_01, p_10, p_11."""
    if degree < 0:
        return []
    return [m for m in itertools.product(range(degree + 1), repeat=4) if sum(m) == degree]


def times_p(monomial, alpha, alphadot):
    m = list(monomial)
    m[2 * alpha + alphadot] += 1
    return tuple(m)


def d1(monomial, a, k):
    """Image of monomial * r_(a,k) in F0, as {(monomial, k): coefficient}."""
    return {(times_p(monomial, 1, a), k): 1, (times_p(monomial, 0, a), k + 1): -1}


def d2(monomial, k):
    """Image of monomial * t_k in F1, as {(monomial, a, k): coefficient}."""
    image = {}
    for b in (0, 1):
        for a in (0, 1):
            key = (times_p(monomial, 1 - b, 1 - a), a, k + b)
            image[key] = image.get(key, 0) + (-1) ** (a + b)
    return image


def rank_mod_p(rows):
    """Rank modulo P of a matrix given by sparse rows {column: entry}."""
    pivots = {}
    for row in rows:
        row = {col: v % P for col, v in row.items() if v % P}
        while row:
            col = min(row)
            if col not in pivots:
                inverse = pow(row[col], P - 2, P)
                pivots[col] = {c: v * inverse % P for c, v in row.items()}
                break
            factor = row[col]
            for c, v in pivots[col].items():
                new = (row.get(c, 0) - factor * v) % P
                if new:
                    row[c] = new
                else:
                    row.pop(c, None)
    return len(pivots)


def degree_n(two_s, n):
    """Dimensions and ranks in degree n, and whether d1 d2 vanishes."""
    f0 = [(m, k) for m in monomials(n) for k in range(two_s + 1)]
    f1 = [(m, a, k) for m in monomials(n - 1) for a in (0, 1) for k in range(two_s)]
    f2 = [(m, k) for m in monomials(n - 2) for k in range(two_s - 1)]
    index0 = {x: i for i, x in enumerate(f0)}
    index1 = {x: i for i, x in enumerate(f1)}
    rank1 = rank_mod_p([{index0[key]: c for key, c in d1(*x).items()} for x in f1])
    rank2 = rank_mod_p([{index1[key]: c for key, c in d2(*x).items()} for x in f2])
    complex_ok = True
    for x in f2:
        total = {}
        for (m, a, k), c in d2(*x).items():
            for key, c1 in d1(m, a, k).items():
                total[key] = total.get(key, 0) + c * c1
        complex_ok &= not any(total.values())
    return len(f0), len(f1), len(f2), rank1, rank2, complex_ok


def main():
    print('s     n  dim F0  dim F1  dim F2  rank d1  rank d2  dim M  (n+1)(n+2s+1)')
    all_ok = True
    for two_s in (2, 3, 4, 5, 6):
        for n in range(6):
            dim0, dim1, dim2, rank1, rank2, complex_ok = degree_n(two_s, n)
            expected = (n + 1) * (n + two_s + 1)
            ok = complex_ok and rank2 == dim2 and rank1 + rank2 == dim1 and dim0 - rank1 == expected
            all_ok &= ok
            spin = str(two_s // 2) if two_s % 2 == 0 else f'{two_s}/2'
            print(f'{spin:3s} {n:3d} {dim0:7d} {dim1:7d} {dim2:7d} {rank1:8d} {rank2:8d} {dim0 - rank1:6d} '
                  f'{expected:14d}  {"ok" if ok else "FAIL"}')
    print('exact in every degree' if all_ok else 'NOT EXACT')
    return 0 if all_ok else 1


if __name__ == '__main__':
    sys.exit(main())
