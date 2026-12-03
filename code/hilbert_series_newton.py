#!/usr/bin/env python3
"""Second implementation of the Hilbert series, independent of hilbert_series.py.

The plethystic exponential of each field is built from Newton's identities between
the power sums p_k (the character with every variable raised to the power k) and
the characters h_n of the symmetric powers,

    n h_n = sum_{k=1}^{n} p_k h_(n-k),

with a factor (-1)^(k+1) in the sum for fermions, in exact fractions. The series is
the constant term in x1, x2 of (1 - x1^2)(1 - x2^2) (1/P) prod PE. Only Lorentz
invariance is imposed, which is enough for the models below.

    python3 hilbert_series_newton.py gravitino 12

prints a series; compare.py compares it with hilbert_series.py.
"""
import sys
from collections import defaultdict, namedtuple
from fractions import Fraction

# a field strength in (l1, l2), weighted by twice its mass dimension
Spurion = namedtuple('Spurion', 'name two_l1 two_l2 weight fermionic')

F_L, F_R = Spurion('FL', 2, 0, 4, False), Spurion('FR', 0, 2, 4, False)
C_L, C_R = Spurion('CL', 4, 0, 4, False), Spurion('CR', 0, 4, 4, False)
PSI_L, PSI_R = Spurion('psiL', 3, 0, 5, True), Spurion('psiR', 0, 3, 5, True)

MODELS = {
    'photon': [F_L, F_R],
    'gravity': [C_L, C_R],
    'gravitino': [C_L, C_R, PSI_L, PSI_R],
}


class Truncated:
    """Polynomials in x1, x2, D and the spurions, without the terms above max_weight.

    A polynomial is a dict {exponent tuple: coefficient}. The weights are 0 for x1 and
    x2, 2 for D and twice the mass dimension for each spurion.
    """

    def __init__(self, names, weights, max_weight):
        self.names = ['x1', 'x2', 'D'] + list(names)
        self.weights = [0, 0, 2] + list(weights)
        self.max_weight = max_weight

    def weight(self, exponents):
        return sum(e * w for e, w in zip(exponents, self.weights))

    def monomial(self, **exponents):
        e = [0] * len(self.names)
        for name, power in exponents.items():
            e[self.names.index(name)] = power
        return tuple(e)

    def mul(self, a, b):
        product = defaultdict(int)
        b_terms = [(eb, cb, self.weight(eb)) for eb, cb in b.items()]
        for ea, ca in a.items():
            wa = self.weight(ea)
            for eb, cb, wb in b_terms:
                if wa + wb <= self.max_weight:
                    product[tuple(x + y for x, y in zip(ea, eb))] += ca * cb
        return {e: c for e, c in product.items() if c}

    def add(self, a, b, sign=1):
        total = defaultdict(int, a)
        for e, c in b.items():
            total[e] += sign * c
        return {e: c for e, c in total.items() if c}

    def adams(self, a, k):
        """Every variable raised to the power k."""
        return {tuple(k * x for x in e): c for e, c in a.items() if k * self.weight(e) <= self.max_weight}


def su2_char(poly, two_j, position):
    char = {}
    for two_m in range(-two_j, two_j + 1, 2):
        e = [0] * len(poly.names)
        e[position] = two_m
        char[tuple(e)] = 1
    return char


def lorentz_char(poly, two_l1, two_l2):
    if two_l1 < 0 or two_l2 < 0:
        return {}
    return poly.mul(su2_char(poly, two_l1, 0), su2_char(poly, two_l2, 1))


def momentum_series(poly):
    """P(D;x) = 1/prod (1 - D x1^a x2^b) over the four weights of (1/2,1/2)."""
    series = {poly.monomial(): 1}
    for a, b in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
        geometric = {poly.monomial(D=n, x1=a * n, x2=b * n): 1 for n in range(poly.max_weight // 2 + 1)}
        series = poly.mul(series, geometric)
    return series


def momentum_inverse(poly):
    inverse = {poly.monomial(): 1}
    for a, b in [(1, 1), (-1, -1), (1, -1), (-1, 1)]:
        inverse = poly.mul(inverse, {poly.monomial(): 1, poly.monomial(D=1, x1=a, x2=b): -1})
    return inverse


def module_character(poly, two_l1, two_l2):
    """chi / D^Delta of the field strength in (l1,l2), l1 l2 = 0:
    P (chi_(s,0) - D chi_(s-1/2,1/2) + D^2 chi_(s-1,0)) for s >= 1 and its mirror,
    P (chi_(1/2,0) - D chi_(0,1/2)) for s = 1/2, P (1 - D^2) for s = 0."""
    d1, d2 = {poly.monomial(D=1): 1}, {poly.monomial(D=2): 1}
    if two_l1 == 0 and two_l2 == 0:
        bracket = poly.add({poly.monomial(): 1}, d2, -1)
    elif two_l2 == 0:
        bracket = poly.add(lorentz_char(poly, two_l1, 0), poly.mul(d1, lorentz_char(poly, two_l1 - 1, 1)), -1)
        if two_l1 >= 2:
            bracket = poly.add(bracket, poly.mul(d2, lorentz_char(poly, two_l1 - 2, 0)))
    else:
        bracket = poly.add(lorentz_char(poly, 0, two_l2), poly.mul(d1, lorentz_char(poly, 1, two_l2 - 1)), -1)
        if two_l2 >= 2:
            bracket = poly.add(bracket, poly.mul(d2, lorentz_char(poly, 0, two_l2 - 2)))
    return poly.mul(momentum_series(poly), bracket)


def plethystic_exponential(poly, name, char, fermionic):
    """sum_n phi^n h_n, with h_n the character of the n-th symmetric (antisymmetric) power."""
    position = poly.names.index(name)
    f = {}
    for e, c in char.items():
        e = list(e)
        e[position] += 1
        e = tuple(e)
        if poly.weight(e) <= poly.max_weight:
            f[e] = c
    n_max = poly.max_weight // poly.weights[position]
    power_sums = {k: poly.adams(f, k) for k in range(1, n_max + 1)}
    h = {0: {poly.monomial(): Fraction(1)}}
    for n in range(1, n_max + 1):
        acc = defaultdict(Fraction)
        for k in range(1, n + 1):
            sign = (-1) ** (k + 1) if fermionic else 1
            for e, c in poly.mul(power_sums[k], h[n - k]).items():
                acc[e] += sign * c
        h[n] = {e: c / n for e, c in acc.items() if c}
    pe = defaultdict(Fraction)
    for terms in h.values():
        for e, c in terms.items():
            pe[e] += c
    assert all(c.denominator == 1 for c in pe.values())
    return {e: int(c) for e, c in pe.items() if c}


def constant_term(poly, integrand):
    haar = poly.mul({poly.monomial(): 1, poly.monomial(x1=2): -1}, {poly.monomial(): 1, poly.monomial(x2=2): -1})
    integrand = poly.mul(poly.mul(integrand, momentum_inverse(poly)), haar)
    return {e: c for e, c in integrand.items() if e[0] == 0 and e[1] == 0}


def hilbert_series(fields, max_dim):
    """H_0 of a list of spurions through mass dimension max_dim."""
    poly = Truncated([f.name for f in fields], [f.weight for f in fields], 2 * max_dim)
    integrand = {poly.monomial(): 1}
    for f in fields:
        char = module_character(poly, f.two_l1, f.two_l2)
        integrand = poly.mul(integrand, plethystic_exponential(poly, f.name, char, f.fermionic))
    return poly, constant_term(poly, integrand)


def shift_scalar_series(max_derivatives):
    """Shift-symmetric scalar and graviton, graded by derivatives: C counts 2 and d(phi)
    counts 1. The module of d(phi) is the scalar one without phi, ((1 - D^2) P - 1)/D."""
    poly = Truncated(['CL', 'CR', 'dphi'], [4, 4, 2], 2 * max_derivatives + 2)
    p = momentum_series(poly)
    numerator = poly.add(poly.add(p, poly.mul({poly.monomial(D=2): 1}, p), -1), {poly.monomial(): 1}, -1)
    d = poly.names.index('D')
    dphi_char = {}
    for e, c in numerator.items():
        assert e[d] >= 1
        e = list(e)
        e[d] -= 1
        dphi_char[tuple(e)] = c
    integrand = {poly.monomial(): 1}
    for name, char in [('CL', module_character(poly, 4, 0)), ('CR', module_character(poly, 0, 4)),
                       ('dphi', dphi_char)]:
        integrand = poly.mul(integrand, plethystic_exponential(poly, name, char, False))
    series = constant_term(poly, integrand)
    return poly, {e: c for e, c in series.items() if poly.weight(e) <= 2 * max_derivatives}


def by_operator(poly, series):
    """{(power of D, (power of each spurion)): coefficient}."""
    return {(e[2], e[3:]): c for e, c in series.items()}


def show(poly, series):
    by_weight = defaultdict(list)
    for e, c in series.items():
        by_weight[poly.weight(e)].append((e, c))
    lines = []
    for w in sorted(by_weight):
        terms = []
        for e, c in sorted(by_weight[w], key=lambda t: tuple(-x for x in t[0][3:]) + (t[0][2],)):
            factors = [n if k == 1 else f'{n}^{k}' for n, k in zip(poly.names[3:], e[3:]) if k]
            if e[2]:
                factors.append('D' if e[2] == 1 else f'D^{e[2]}')
            terms.append(('' if c == 1 else f'{c} ') + (' '.join(factors) or '1'))
        lines.append(f'{w / 2:g}: ' + ' + '.join(terms) + f'   [{sum(c for _, c in by_weight[w])}]')
    return '\n'.join(lines)


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] not in list(MODELS) + ['shift-scalar']:
        sys.exit('usage: hilbert_series_newton.py {' + ','.join(list(MODELS) + ['shift-scalar'])
                 + '} MAXIMAL_DIMENSION')
    name, max_dim = sys.argv[1], int(sys.argv[2])
    if name == 'shift-scalar':
        poly, series = shift_scalar_series(max_dim)
    else:
        poly, series = hilbert_series(MODELS[name], max_dim)
    print(show(poly, series))
