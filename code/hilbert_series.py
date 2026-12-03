#!/usr/bin/env python3
"""Hilbert series of EFT operator bases with gravitons and gravitinos.

Computes H_0 of Ruhdorfer, Serra and Weiler, arXiv:1908.08050 (RSW), eq. (16): the
constant term in the Lorentz and gauge variables of

    (Haar measures) * (1/P) * prod_i PE[phi_i chi_i / D^Delta_i],

with every spurion phi_i and D weighted by its mass dimension. Equation and table
numbers are those of the arXiv version of RSW. Exact integer arithmetic, standard
library only.

    python3 hilbert_series.py check                 compare with the series of RSW
    python3 hilbert_series.py series gravity 12     pure gravity through dimension 12
    python3 hilbert_series.py series gravitino 11   graviton and gravitino
"""
import argparse
import math
import re
import sys
import time
from collections import defaultdict
from fractions import Fraction


# Laurent polynomials

class Ring:
    """Laurent polynomials in named variables, truncated by a grading.

    A polynomial is a dict {key: coefficient}. The key of a monomial packs the
    exponents into one integer, BITS bits per variable stored with an offset, and
    puts the grade sum(weight * exponent) above them. The key of a product of two
    monomials is then key_a + key_b - unit, where unit is the key of 1.
    """

    BITS = 8

    def __init__(self, variables, weights):
        self.variables = list(variables)
        self.weights = dict(weights)
        self.offset = 1 << (self.BITS - 1)
        self.mask = (1 << self.BITS) - 1
        self.shift = {v: i * self.BITS for i, v in enumerate(self.variables)}
        self.grade_shift = len(self.variables) * self.BITS
        self.unit = sum(self.offset << s for s in self.shift.values())

    def key(self, exponents):
        k = g = 0
        for v, e in exponents.items():
            k += e << self.shift[v]
            g += e * self.weights.get(v, 0)
        return k + self.unit + (g << self.grade_shift)

    def grade(self, key):
        return key >> self.grade_shift

    def exponent(self, key, var):
        return ((key >> self.shift[var]) & self.mask) - self.offset

    def decode(self, key):
        exponents = {v: self.exponent(key, v) for v in self.variables}
        if sum(e * self.weights.get(v, 0) for v, e in exponents.items()) != self.grade(key):
            raise OverflowError('exponent out of range in a packed key')
        return exponents

    def power(self, key, j):
        """Key of the j-th power of a monomial."""
        return j * key - (j - 1) * self.unit

    def one(self):
        return {self.unit: 1}

    def monomial(self, coeff=1, **exponents):
        return {self.key(exponents): coeff}

    def add(self, *polys):
        total = defaultdict(int)
        for p in polys:
            for k, c in p.items():
                total[k] += c
        return {k: c for k, c in total.items() if c}

    def scale(self, poly, c):
        return {k: v * c for k, v in poly.items()}

    def shift_by(self, poly, key):
        """Multiply by the monomial with the given key."""
        d = key - self.unit
        return {k + d: c for k, c in poly.items()}

    def mul(self, a, b, max_grade):
        """Product of a and b without the terms of grade above max_grade."""
        if len(a) < len(b):
            a, b = b, a
        b_by_grade = defaultdict(list)
        for kb, cb in b.items():
            b_by_grade[kb >> self.grade_shift].append((kb - self.unit, cb))
        b_by_grade = sorted(b_by_grade.items())
        a_by_grade = defaultdict(list)
        for ka, ca in a.items():
            a_by_grade[ka >> self.grade_shift].append((ka, ca))
        product = defaultdict(int)
        for ga, a_terms in a_by_grade.items():
            for gb, b_terms in b_by_grade:
                if ga + gb > max_grade:
                    break
                for ka, ca in a_terms:
                    for kb, cb in b_terms:
                        product[ka + kb] += ca * cb
        return {k: c for k, c in product.items() if c}

    def binomial_series(self, key, c, fermionic, max_power):
        """(1 - m)^(-c), or (1 + m)^c for fermions, through m^max_power (RSW eqs. (95), (101))."""
        series = {}
        for j in range(max_power + 1):
            if fermionic:
                a = math.comb(c, j) if c >= 0 else (-1) ** j * math.comb(-c + j - 1, j)
            else:
                a = math.comb(c + j - 1, j) if c > 0 else (-1) ** j * math.comb(-c, j)
            if a:
                series[self.power(key, j)] = a
        return series

    def adams(self, poly, r):
        """Every variable raised to the power r."""
        return {self.power(k, r): c for k, c in poly.items()}

    def constant_term(self, poly, variables):
        return {k: c for k, c in poly.items()
                if all(self.exponent(k, v) == 0 for v in variables)}

    def exponent_ranges(self, poly, variables):
        """For each variable, {grade: (smallest exponent, largest exponent)} over the terms."""
        ranges = {v: {} for v in variables}
        for k in poly:
            g = k >> self.grade_shift
            for v in variables:
                e = ((k >> self.shift[v]) & self.mask) - self.offset
                by_grade = ranges[v]
                if g in by_grade:
                    lo, hi = by_grade[g]
                    if e < lo:
                        lo = e
                    if e > hi:
                        hi = e
                    by_grade[g] = (lo, hi)
                else:
                    by_grade[g] = (e, e)
        return ranges

    def prune(self, poly, bounds, max_grade):
        """Drop the terms that the remaining factors cannot bring to the constant term.

        bounds[v] = (upper, lower), where upper[b] and lower[b] are the largest and the
        smallest exponent of v that the remaining factors give within grade b, or None
        if they cannot stay within b. A term of grade g with exponent e can reach the
        constant term only if -upper[b] <= e <= -lower[b] with b = max_grade - g.
        """
        tests = [(self.shift[v], upper, lower) for v, (upper, lower) in bounds.items()]
        kept = {}
        for k, c in poly.items():
            budget = max_grade - (k >> self.grade_shift)
            if budget < 0:
                continue
            for shift, upper, lower in tests:
                if upper[budget] is None:
                    break
                e = ((k >> shift) & self.mask) - self.offset
                if e > -lower[budget] or e < -upper[budget]:
                    break
            else:
                kept[k] = c
        return kept


def empty_bounds(variables, max_grade):
    """Exponent bounds of the empty product: 0 within every budget."""
    return {v: ([0] * (max_grade + 1), [0] * (max_grade + 1)) for v in variables}


def extend_bounds(bounds, ranges, max_grade):
    """Bounds after one more factor with the given exponent ranges:
    upper'[b] = max over g <= b of (hi_g + upper[b - g]), lower' with min."""
    extended = {}
    for v, (upper, lower) in bounds.items():
        items = sorted(ranges[v].items())
        new_upper, new_lower = [None] * (max_grade + 1), [None] * (max_grade + 1)
        for b in range(max_grade + 1):
            best_hi = best_lo = None
            for g, (lo, hi) in items:
                if g > b:
                    break
                if upper[b - g] is None:
                    continue
                hi_b, lo_b = hi + upper[b - g], lo + lower[b - g]
                if best_hi is None or hi_b > best_hi:
                    best_hi = hi_b
                if best_lo is None or lo_b < best_lo:
                    best_lo = lo_b
            new_upper[b], new_lower[b] = best_hi, best_lo
        extended[v] = (new_upper, new_lower)
    return extended


def combine_bounds(first, second, max_grade):
    """Bounds of the product of two independent sets of factors."""
    combined = {}
    for v in first:
        upper1, lower1 = first[v]
        upper2, lower2 = second[v]
        new_upper, new_lower = [None] * (max_grade + 1), [None] * (max_grade + 1)
        for b in range(max_grade + 1):
            best_hi = best_lo = None
            for b1 in range(b + 1):
                if upper1[b1] is None or upper2[b - b1] is None:
                    continue
                hi_b = upper1[b1] + upper2[b - b1]
                lo_b = lower1[b1] + lower2[b - b1]
                if best_hi is None or hi_b > best_hi:
                    best_hi = hi_b
                if best_lo is None or lo_b < best_lo:
                    best_lo = lo_b
            new_upper[b], new_lower[b] = best_hi, best_lo
        combined[v] = (new_upper, new_lower)
    return combined


# Characters and Haar measures (RSW appendix A)

def su2_exponents(two_j):
    """Exponents 2m, m = -j, ..., j, of chi_j(x) = sum_m x^(2m)."""
    return range(-two_j, two_j + 1, 2)


def lorentz_char(ring, two_l1, two_l2):
    """chi_(l1,l2)(x1, x2) = chi_l1(x1) chi_l2(x2), RSW eq. (78)."""
    return {ring.key({'x1': a, 'x2': b}): 1
            for a in su2_exponents(two_l1) for b in su2_exponents(two_l2)}


# weights in (z1, z2), with the fundamental 3 = z1 + z2/z1 + 1/z2 (RSW eq. (77))
SU3_WEIGHTS = {
    '1': [(0, 0)],
    '3': [(1, 0), (-1, 1), (0, -1)],
    '3bar': [(0, 1), (1, -1), (-1, 0)],
    '8': [(1, 1), (-1, 2), (2, -1), (0, 0), (0, 0), (1, -2), (-2, 1), (-1, -1)],
}
SU2_WEIGHTS = {'1': [0], '2': [1, -1], '3': [2, 0, -2]}


def gauge_char(ring, group, var, rep):
    """Characters of RSW eqs. (75)-(77). For U(1), rep is the hypercharge times 6."""
    char = defaultdict(int)
    if group == 'U1':
        char[ring.key({var: rep})] += 1
    elif group == 'SU2':
        for e in SU2_WEIGHTS[rep]:
            char[ring.key({var: e})] += 1
    elif group == 'SU3':
        z1, z2 = var
        for a, b in SU3_WEIGHTS[rep]:
            char[ring.key({z1: a, z2: b})] += 1
    else:
        raise ValueError(group)
    return dict(char)


def gauge_measure(ring, group, var):
    """Haar measure over the positive roots, RSW eqs. (71)-(73)."""
    if group == 'U1':
        return ring.one()
    if group == 'SU2':
        return ring.add(ring.one(), ring.monomial(-1, **{var: 2}))
    if group == 'SU3':
        z1, z2 = var
        measure = ring.one()
        for a, b in [(1, 1), (2, -1), (-1, 2)]:
            measure = ring.mul(measure, ring.add(ring.one(), ring.monomial(-1, **{z1: a, z2: b})), 10**9)
        return measure
    raise ValueError(group)


def lorentz_measure(ring):
    """(1 - x1^2)(1 - x2^2), RSW eq. (74)."""
    return ring.mul(ring.add(ring.one(), ring.monomial(-1, x1=2)),
                    ring.add(ring.one(), ring.monomial(-1, x2=2)), 10**9)


VECTOR_WEIGHTS = [(1, 1), (-1, -1), (1, -1), (-1, 1)]    # (1/2,1/2)


def momentum_series(ring, max_power, d='D'):
    """P(D;x) = 1/prod (1 - D x1^a x2^b) over the weights of (1/2,1/2), through D^max_power."""
    series = ring.one()
    for a, b in VECTOR_WEIGHTS:
        geometric = {ring.key({d: n, 'x1': a * n, 'x2': b * n}): 1 for n in range(max_power + 1)}
        series = ring.mul(series, geometric, 2 * max_power)
    return series


def momentum_inverse(ring, d='D'):
    """1/P(D;x), a polynomial."""
    poly = ring.one()
    for a, b in VECTOR_WEIGHTS:
        poly = ring.mul(poly, ring.add(ring.one(), ring.monomial(-1, **{d: 1, 'x1': a, 'x2': b})), 10**9)
    return poly


# Fields and models

def massless_bracket(two_s, chirality):
    """chi_(s,0) - D chi_(s-1/2,1/2) + D^2 chi_(s-1,0) for a field strength of spin s >= 1,
    or its mirror for (0,s), as a list of (power of D, 2 l1, 2 l2, coefficient)."""
    if chirality == 'L':
        return [(0, two_s, 0, 1), (1, two_s - 1, 1, -1), (2, two_s - 2, 0, 1)]
    return [(0, 0, two_s, 1), (1, 1, two_s - 1, -1), (2, 0, two_s - 2, 1)]


# brackets of the characters chi = D^Delta P * bracket, RSW eqs. (80)-(86), and the gravitino
BRACKETS = {
    'scalar': [(0, 0, 0, 1), (2, 0, 0, -1)],
    'weyl_L': [(0, 1, 0, 1), (1, 0, 1, -1)],
    'weyl_R': [(0, 0, 1, 1), (1, 1, 0, -1)],
    'F_L': massless_bracket(2, 'L'),
    'F_R': massless_bracket(2, 'R'),
    'psi_L': massless_bracket(3, 'L'),
    'psi_R': massless_bracket(3, 'R'),
    'C_L': massless_bracket(4, 'L'),
    'C_R': massless_bracket(4, 'R'),
}


class Field:
    """A spurion.

    weight is twice the mass dimension used for the grading (twice the number of
    derivatives for the shift-symmetric scalar), so that fermions get integer weights.
    bracket is a key of BRACKETS, or 'dphi' for the shift-symmetric scalar (RSW eq. (56)).
    gauge maps a group to a representation, e.g. {'U1': 1, 'SU2': '2', 'SU3': '3'}.
    copies > 1 stands for as many flavours with the flavour index suppressed (RSW eq. (66)).
    """

    def __init__(self, name, label, weight, bracket, fermionic=False, gauge=None, copies=1):
        self.name = name
        self.label = label
        self.weight = weight
        self.bracket = bracket
        self.fermionic = fermionic
        self.gauge = gauge or {}
        self.copies = copies

    def charged_under(self, group):
        return self.gauge.get(group) not in (None, 0, '1')


class Model:
    """Field content and gauge groups, with the ring in which the series is computed."""

    def __init__(self, name, fields, groups=(), derivatives=True):
        self.name = name
        self.fields = list(fields)
        self.groups = dict(groups)          # e.g. {'SU2': 'w', 'SU3': ('z1', 'z2')}
        self.derivatives = derivatives
        gauge_vars = []
        for var in self.groups.values():
            gauge_vars += list(var) if isinstance(var, tuple) else [var]
        self.integration_vars = ['x1', 'x2'] + gauge_vars
        weights = {'D': 2}
        weights.update({f.name: f.weight for f in self.fields})
        self.ring = Ring(self.integration_vars + ['D'] + [f.name for f in self.fields], weights)
        self._momentum = {}

    def momentum(self, max_power):
        if max_power not in self._momentum:
            self._momentum[max_power] = momentum_series(self.ring, max_power)
        return self._momentum[max_power]

    def reduced_character(self, field, max_power):
        """chi / D^Delta of a field through D^max_power, gauge character included."""
        ring = self.ring
        if not self.derivatives:
            # the primary alone (Molien-Weyl formula, RSW eq. (6))
            if field.bracket == 'dphi':
                raise ValueError('dphi has no character without derivatives')
            _, two_l1, two_l2, _ = next(t for t in BRACKETS[field.bracket] if t[0] == 0)
            char = lorentz_char(ring, two_l1, two_l2)
        elif field.bracket == 'dphi':
            # ((1 - D^2) P - 1)/D, RSW eq. (56)
            p = self.momentum(max_power + 1)
            numerator = ring.add(p, ring.shift_by(ring.scale(p, -1), ring.key({'D': 2})),
                                 ring.scale(ring.one(), -1))
            numerator = {k: c for k, c in numerator.items() if ring.grade(k) <= 2 * (max_power + 1)}
            d = ring.key({'D': 1}) - ring.unit
            char = {k - d: c for k, c in numerator.items()}
            assert all(ring.exponent(k, 'D') >= 0 for k in char)
        else:
            bracket = ring.add(*[ring.shift_by(ring.scale(lorentz_char(ring, two_l1, two_l2), c),
                                               ring.key({'D': n}))
                                 for n, two_l1, two_l2, c in BRACKETS[field.bracket]])
            char = ring.mul(self.momentum(max_power), bracket, 2 * max_power)
        for group, rep in field.gauge.items():
            if group not in self.groups:
                if rep in (0, '1'):
                    continue
                raise ValueError(f'{field.name} is charged under {group}, which is not in {self.name}')
            char = ring.mul(char, gauge_char(ring, group, self.groups[group], rep), 10**9)
        return char

    def field_series(self, field, max_grade):
        """phi * chi / D^Delta of one field, all terms of grade <= max_grade."""
        max_power = (max_grade - field.weight) // 2
        if max_power < 0:
            return {}
        char = self.reduced_character(field, max_power)
        series = self.ring.shift_by(char, self.ring.key({field.name: 1}))
        if field.copies != 1:
            series = self.ring.scale(series, field.copies)
        return series

    def monomial_str(self, n_deriv, powers, coeff=1):
        parts = []
        for field, n in zip(self.fields, powers):
            if n == 1:
                parts.append(field.label)
            elif n > 1:
                parts.append(f'{field.label}^{n}')
        if n_deriv == 1:
            parts.append('D')
        elif n_deriv > 1:
            parts.append(f'D^{n_deriv}')
        text = ' '.join(parts) if parts else '1'
        return text if coeff == 1 else f'{coeff} {text}'

    def series_str(self, terms):
        """{(n_deriv, powers): coefficient} as a sum, fields first."""
        if not terms:
            return '0'
        text = ''
        for n_deriv, powers in sorted(terms, key=lambda t: (tuple(-n for n in t[1]), t[0])):
            c = terms[(n_deriv, powers)]
            sign = ('-' if c < 0 else '') if not text else (' - ' if c < 0 else ' + ')
            text += sign + self.monomial_str(n_deriv, powers, abs(c))
        return text


# The Hilbert series

class Factor:
    """One factor of the integrand: a binomial (1 -+ m)^(-+c) of the plethystic
    exponential, the plethystic exponential of the required fields as one block,
    a Haar measure, or 1/P."""

    __slots__ = ('kind', 'label', 'series', 'key', 'coeff', 'fermionic', 'min_grade', 'ranges')

    def __init__(self, kind, label, series=None, key=None, coeff=0, fermionic=False, min_grade=0):
        self.kind = kind
        self.label = label
        self.series = series
        self.key = key
        self.coeff = coeff
        self.fermionic = fermionic
        self.min_grade = min_grade
        self.ranges = None


def plethystic_exponential(ring, f, max_grade, fermionic):
    """PE[f] (PEF[f] for fermions) as prod_m (1 -+ m)^(-+c_m), RSW eqs. (95), (101)."""
    pe = ring.one()
    for key, c in sorted(f.items(), key=lambda kc: ring.grade(kc[0])):
        grade = ring.grade(key)
        if grade <= 0:
            raise ValueError('the plethystic exponential needs monomials of positive grade')
        pe = ring.mul(pe, ring.binomial_series(key, c, fermionic, max_grade // grade), max_grade)
    return pe


def plethystic_exponential_log(ring, f, max_grade, fermionic):
    """PE[f] = exp(sum_r (+-1)^(r+1) f(z^r)/r), RSW eqs. (4), (5), in exact fractions.
    The exponential is built grade by grade from g E_g = sum_j j L_j E_(g-j)."""
    min_grade = min(ring.grade(k) for k in f)
    log = defaultdict(Fraction)
    for r in range(1, max_grade // min_grade + 1):
        sign = (-1) ** (r + 1) if fermionic else 1
        for k, c in ring.adams(f, r).items():
            if ring.grade(k) <= max_grade:
                log[k] += Fraction(sign * c, r)
    log_by_grade = defaultdict(dict)
    for k, c in log.items():
        log_by_grade[ring.grade(k)][k] = c
    exp_by_grade = {0: {ring.unit: Fraction(1)}}
    for g in range(1, max_grade + 1):
        acc = defaultdict(Fraction)
        for j, log_j in log_by_grade.items():
            if j > g or (g - j) not in exp_by_grade:
                continue
            for k1, c1 in log_j.items():
                for k2, c2 in exp_by_grade[g - j].items():
                    acc[k1 + k2 - ring.unit] += j * c1 * c2
        exp_by_grade[g] = {k: c / g for k, c in acc.items() if c}
    pe = {}
    for terms in exp_by_grade.values():
        for k, c in terms.items():
            assert c.denominator == 1
            pe[k] = int(c)
    return pe


def multiplication_order(model, required):
    """For each gauge group, starting with the one under which the fewest fields are
    charged, its charged fields and then its Haar measure, so that its variables are
    integrated out early. Then the neutral fields, the required block, 1/P and the
    Lorentz measure."""
    required = set(required)
    pending = []
    for f in model.fields:
        if f.name not in required:
            pending.append((('field', f), {g for g in model.groups if f.charged_under(g)}))
    if required:
        block = [f for f in model.fields if f.name in required]
        groups = set()
        for f in block:
            groups |= {g for g in model.groups if f.charged_under(g)}
        pending.append((('block', block), groups))
    order, open_groups = [], list(model.groups)
    while open_groups:
        group = min(open_groups, key=lambda g: sum(1 for _, gs in pending if g in gs))
        for item in [item for item in pending if group in item[1]]:
            order.append(item[0])
            pending.remove(item)
        order.append(('measure', group))
        open_groups.remove(group)
    order += [unit for unit, _ in pending]
    if model.derivatives:
        order.append(('inverse P', None))
    order.append(('measure', 'Lorentz'))
    return order


def hilbert_series(model, max_grade, required=None, verbose=False):
    """H_0 of the model, all terms of grade <= max_grade (grade = twice the mass dimension).

    With required = [field names], only the terms that contain at least one of these
    fields are computed. The other fields are then needed only up to max_grade minus
    the smallest weight of the required ones.
    Returns {(number of derivatives, (power of each field)): coefficient}.
    """
    start = time.time()
    ring = model.ring
    variables = model.integration_vars
    required = list(required or [])
    required_weight = min(f.weight for f in model.fields if f.name in required) if required else 0

    factors = []
    for kind, item in multiplication_order(model, required):
        if kind == 'field':
            series = model.field_series(item, max_grade - required_weight)
            for key, c in sorted(series.items(), key=lambda kc: ring.grade(kc[0])):
                factors.append(Factor('binomial', item.name, key=key, coeff=c, fermionic=item.fermionic))
        elif kind == 'block':
            block = ring.one()
            for f in item:
                pe = plethystic_exponential(ring, model.field_series(f, max_grade), max_grade, f.fermionic)
                block = ring.mul(block, pe, max_grade)
            del block[ring.unit]
            factors.append(Factor('block', '+'.join(f.name for f in item), series=block,
                                  min_grade=min(ring.grade(k) for k in block)))
        elif kind == 'measure':
            if item == 'Lorentz':
                measure = lorentz_measure(ring)
            else:
                measure = gauge_measure(ring, item, model.groups[item])
            factors.append(Factor('measure', item, series=measure))
        else:
            factors.append(Factor('inverse P', '1/P', series=momentum_inverse(ring)))
    n = len(factors)

    # smallest grade of the factors after factor i, and exponent bounds of factors i, i+1, ...
    tail_grade = [0] * (n + 1)
    for i in reversed(range(n)):
        tail_grade[i] = tail_grade[i + 1] + factors[i].min_grade
    tail_bounds = [None] * (n + 1)
    tail_bounds[n] = empty_bounds(variables, max_grade)
    for i in reversed(range(n)):
        f = factors[i]
        if f.kind == 'binomial':
            max_power = (max_grade - tail_grade[i + 1]) // ring.grade(f.key)
            f.series = ring.binomial_series(f.key, f.coeff, f.fermionic, max_power)
        f.ranges = ring.exponent_ranges(f.series, variables)
        tail_bounds[i] = extend_bounds(tail_bounds[i + 1], f.ranges, max_grade)

    # prune the block with the bounds of all other factors, and make sure that no
    # exponent of an intermediate product leaves its digit in the packed keys
    head_bounds, max_exponent = empty_bounds(variables, max_grade), 0
    for i, f in enumerate(factors):
        if f.kind == 'block':
            f.series = ring.prune(f.series, combine_bounds(head_bounds, tail_bounds[i + 1], max_grade),
                                  max_grade)
        head_bounds = extend_bounds(head_bounds, f.ranges, max_grade)
        for upper, lower in head_bounds.values():
            for e in upper + lower:
                if e is not None and abs(e) > max_exponent:
                    max_exponent = abs(e)
    if max_exponent >= ring.offset or max_grade >= (1 << ring.BITS) or max_grade // 2 >= ring.offset:
        raise OverflowError(f'exponents up to {max_exponent} or grade {max_grade} '
                            f'do not fit in {ring.BITS} bits; raise Ring.BITS')

    product, last_size, peak = ring.one(), 1, 1
    for i, f in enumerate(factors):
        product = ring.mul(product, f.series, max_grade - tail_grade[i + 1])
        peak = max(peak, len(product))
        last_of_field = i + 1 == n or factors[i + 1].kind != 'binomial' or factors[i + 1].label != f.label
        if last_of_field or f.kind != 'binomial' or len(product) > 1.3 * last_size:
            product = ring.prune(product, tail_bounds[i + 1], max_grade)
            last_size = len(product)
        if verbose and last_of_field:
            print(f'    {model.name}: {len(product)} terms after {f.label} '
                  f'(peak {peak}, {time.time() - start:.1f} s)', file=sys.stderr)

    result = {}
    for k, c in product.items():
        exponents = ring.decode(k)
        assert all(exponents[v] == 0 for v in variables)
        result[(exponents['D'], tuple(exponents[f.name] for f in model.fields))] = c
    return result


def by_grade(model, series):
    """Split a series by grade, 2 n_deriv + sum of weight * power."""
    split = defaultdict(dict)
    for (n_deriv, powers), c in series.items():
        g = 2 * n_deriv + sum(f.weight * n for f, n in zip(model.fields, powers))
        split[g][(n_deriv, powers)] = c
    return dict(sorted(split.items()))


def eps_label(grade):
    return f'eps^{grade // 2}' if grade % 2 == 0 else f'eps^({grade}/2)'


# Field content

def photon_fields():
    return [Field('FL', 'F_L', 4, 'F_L'), Field('FR', 'F_R', 4, 'F_R')]


def weyl_tensor_fields():
    # graded by the mass dimension 2 of C, although the module has Delta = 3 (RSW eq. (47))
    return [Field('CL', 'C_L', 4, 'C_L'), Field('CR', 'C_R', 4, 'C_R')]


def gravitino_fields(weight=5):
    return [Field('psiL', 'psi_L', weight, 'psi_L', fermionic=True),
            Field('psiR', 'psi_R', weight, 'psi_R', fermionic=True)]


def weyl_fermion_fields():
    return [Field('chiL', 'chi_L', 3, 'weyl_L', fermionic=True),
            Field('chiR', 'chi_R', 3, 'weyl_R', fermionic=True)]


def shift_scalar():
    # graded by derivatives: d(phi) counts 1 and C counts 2 (RSW sec. IV.2)
    return Field('dphi', 'dphi', 2, 'dphi')


SM_GROUPS = [('SU3', ('z1', 'z2')), ('SU2', 'w'), ('U1', 'v')]


def sm_fields(flavours=1):
    """RSW Table 1. Fermions are left-handed Weyl spinors, with u, d, e the conjugates of
    the right-handed fields, and the 'dag' fields are their conjugates. U(1) charges are 6Y."""
    conjugate = {'1': '1', '3': '3bar', '3bar': '3', '8': '8'}
    fields = []

    def add_pair(name, weight, left, right, fermionic, y6, su2, su3):
        copies = flavours if fermionic else 1
        fields.append(Field(name, name, weight, left, fermionic,
                            {'U1': y6, 'SU2': su2, 'SU3': su3}, copies))
        fields.append(Field(name + 'd', name + 'dag', weight, right, fermionic,
                            {'U1': -y6, 'SU2': su2, 'SU3': conjugate[su3]}, copies))

    add_pair('H', 2, 'scalar', 'scalar', False, 3, '2', '1')
    fields += [Field('BL', 'B_L', 4, 'F_L'), Field('BR', 'B_R', 4, 'F_R'),
               Field('WL', 'W_L', 4, 'F_L', gauge={'SU2': '3'}),
               Field('WR', 'W_R', 4, 'F_R', gauge={'SU2': '3'}),
               Field('GL', 'G_L', 4, 'F_L', gauge={'SU3': '8'}),
               Field('GR', 'G_R', 4, 'F_R', gauge={'SU3': '8'})]
    add_pair('Q', 3, 'weyl_L', 'weyl_R', True, 1, '2', '3')
    add_pair('u', 3, 'weyl_L', 'weyl_R', True, -4, '1', '3bar')
    add_pair('d', 3, 'weyl_L', 'weyl_R', True, 2, '1', '3bar')
    add_pair('L', 3, 'weyl_L', 'weyl_R', True, -3, '2', '1')
    add_pair('e', 3, 'weyl_L', 'weyl_R', True, 6, '1', '1')
    return fields


def sm_gravity_model(flavours=1):
    return Model('SM + gravity', sm_fields(flavours) + weyl_tensor_fields(), SM_GROUPS)


# Series of RSW, in the LaTeX of the paper

STRIP = [r'\begin{split}', r'\end{split}', r'\left', r'\right', r'\,', '&', '\\\\', ' ', '\n', '.']

TOKEN = re.compile(
    r'\\mathcal\{D\}(?:\^\{(\d+)\})?'                                # 1: power of D
    r'|d\\phi(?:\^\{(\d+)\})?'                                       # 2: power of d(phi)
    r'|\(([A-Za-z])\^\{\\dagger\}\)\^\{(\d+)\}'                      # 3, 4: (X^dagger)^n
    r'|([A-Za-z])(?:_\{([LR])\})?(\^\{\\dagger\})?(?:\^\{(\d+)\})?'  # 5-8: X, X_L, X^dagger, X^n
)


def parse_rsw(model, latex):
    """A sum of monomials written in the LaTeX of RSW as {(n_deriv, powers): coefficient}."""
    text = latex
    for s in STRIP:
        text = text.replace(s, '')
    text = re.sub(r'\\mathcal\{H\}_\{\d+\}=', '', text)
    index = {f.name: i for i, f in enumerate(model.fields)}
    series = defaultdict(int)
    for term in text.split('+'):
        if not term:
            continue
        coeff, n_deriv, powers, pos = 1, 0, [0] * len(model.fields), 0
        m = re.match(r'\d+', term)
        if m:
            coeff, pos = int(m.group()), m.end()
        while pos < len(term):
            m = TOKEN.match(term, pos)
            if not m or m.end() == pos:
                raise ValueError(f'cannot read {term[pos:]!r} in {term!r}')
            pos = m.end()
            if m.group().startswith('\\mathcal{D}'):
                n_deriv += int(m.group(1) or 1)
            elif m.group().startswith('d\\phi'):
                powers[index['dphi']] += int(m.group(2) or 1)
            elif m.group(3):
                powers[index[m.group(3) + 'd']] += int(m.group(4))
            else:
                name = m.group(5) + (m.group(6) or '') + ('d' if m.group(7) else '')
                powers[index[name]] += int(m.group(8) or 1)
        series[(n_deriv, tuple(powers))] += coeff
    return dict(series)


EQ25 = {8: r"F_{L}^{4}+F_{L}^{2}F_{R}^{2}+F_{R}^{4}",
        10: r"F_{L}^{4}\mathcal{D}^{2}+F_{L}^{3}F_{R}\mathcal{D}^{2}+F_{L}^{2}F_{R}^{2}\mathcal{D}^{2}"
            r"+F_{L}F_{R}^{3}\mathcal{D}^{2}+F_{R}^{4}\mathcal{D}^{2}"}
EQ47 = {4: r"C_{L}^{2}+C_{R}^{2}",
        6: r"C_{L}^{3}+C_{R}^{3}",
        8: r"C_{L}^{4}+C_{L}^{2}C_{R}^{2}+C_{R}^{4}",
        10: r"C_{L}^{5}+C_{L}^{3}C_{R}^{2}+C_{L}^{2}C_{R}^{3}+C_{R}^{5}+C_{L}^{4}\mathcal{D}^{2}"
            r"+C_{L}^{2}C_{R}^{2}\mathcal{D}^{2}+C_{R}^{4}\mathcal{D}^{2}"}
EQ58 = (r"\mathcal{H}_{6}=C_{L}^{3}+C_{R}^{3}+d\phi^{3}C_{L}\mathcal{D}+d\phi^{3}C_{R}\mathcal{D}"
        r"+d\phi^{2}C_{L}^{2}+d\phi^{2}C_{R}^{2}+d\phi^{6}+d\phi^{4}\mathcal{D}^{2}\,.")
EQ60 = (r"\begin{split}\mathcal{H}_{8}=\,&C_{L}^{4}+C_{L}^{2}C_{R}^{2}+C_{R}^{4}+d\phi^{8}+2d\phi^{6}\mathcal{D}^{2}"
        r"+d\phi^{5}\mathcal{D}^{3}+d\phi^{4}\mathcal{D}^{4}+d\phi^{5}\mathcal{D}C_{L}+d\phi^{5}\mathcal{D}C_{R}\\"
        r"&+d\phi^{4}C_{L}C_{R}+d\phi^{4}\mathcal{D}^{2}C_{L}+d\phi^{4}C_{L}^{2}+d\phi^{4}\mathcal{D}^{2}C_{R}"
        r"+d\phi^{4}C_{R}^{2}+2d\phi^{3}\mathcal{D}C_{L}^{2}\\"
        r"&+2d\phi^{3}\mathcal{D}C_{R}^{2}+d\phi^{2}\mathcal{D}^{2}C_{L}C_{R}+2d\phi^{2}\mathcal{D}^{2}C_{L}^{2}"
        r"+d\phi^{2}C_{L}^{3}+2d\phi^{2}\mathcal{D}^{2}C_{R}^{2}+d\phi^{2}C_{R}^{3}\,.\end{split}")
EQ67 = (r"\mathcal{H}_{6}=C_{L}^{3}+C_{R}^{3}+B_{L}^{2}C_{L}+B_{R}^{2}C_{R}+HC_{L}^{2}H^{\dagger}+HC_{R}^{2}H^{\dagger}"
        r"+C_{L}G_{L}^{2}+C_{R}G_{R}^{2}+C_{L}W_{L}^{2}+C_{R}W_{R}^{2}\,.")
EQ69 = (
    r"C_{L}^{4}+HH^{\dagger}C_{L}^{3}+H^{2}\left(H^{\dagger}\right)^{2}C_{L}^{2}+2B_{L}^{2}C_{L}^{2}+B_{R}^{2}C_{L}^{2}"
    r"+C_{R}^{2}C_{L}^{2}+2G_{L}^{2}C_{L}^{2}+G_{R}^{2}C_{L}^{2}+2W_{L}^{2}C_{L}^{2}"
    r"+W_{R}^{2}C_{L}^{2}+HQuC_{L}^{2}+H\mathcal{D}^{2}H^{\dagger}C_{L}^{2}+eLH^{\dagger}C_{L}^{2}+dQH^{\dagger}C_{L}^{2}"
    r"+He^{\dagger}L^{\dagger}C_{L}^{2}+Hd^{\dagger}Q^{\dagger}C_{L}^{2}"
    r"+H^{\dagger}Q^{\dagger}u^{\dagger}C_{L}^{2}+deu^{2}C_{L}+HH^{\dagger}B_{L}^{2}C_{L}+HH^{\dagger}G_{L}^{2}C_{L}"
    r"+B_{L}G_{L}^{2}C_{L}+HH^{\dagger}W_{L}^{2}C_{L}"
    r"+B_{L}W_{L}^{2}C_{L}+dQ^{2}uC_{L}+HQ\mathcal{D}^{2}uC_{L}+eLQuC_{L}+eL\mathcal{D}^{2}H^{\dagger}C_{L}"
    r"+dQ\mathcal{D}^{2}H^{\dagger}C_{L}"
    r"+HQuB_{L}C_{L}+d\mathcal{D}d^{\dagger}B_{L}C_{L}+e\mathcal{D}e^{\dagger}B_{L}C_{L}+H\mathcal{D}^{2}H^{\dagger}B_{L}C_{L}"
    r"+eLH^{\dagger}B_{L}C_{L}+dQH^{\dagger}B_{L}C_{L}"
    r"+L\mathcal{D}L^{\dagger}B_{L}C_{L}+Q\mathcal{D}Q^{\dagger}B_{L}C_{L}+\mathcal{D}uu^{\dagger}B_{L}C_{L}+HQuG_{L}C_{L}"
    r"+d\mathcal{D}d^{\dagger}G_{L}C_{L}+dQH^{\dagger}G_{L}C_{L}"
    r"+Q\mathcal{D}Q^{\dagger}G_{L}C_{L}+\mathcal{D}uu^{\dagger}G_{L}C_{L}+HQuW_{L}C_{L}+H\mathcal{D}^{2}H^{\dagger}W_{L}C_{L}"
    r"+eLH^{\dagger}W_{L}C_{L}"
    r"+dQH^{\dagger}W_{L}C_{L}+L\mathcal{D}L^{\dagger}W_{L}C_{L}+Q\mathcal{D}Q^{\dagger}W_{L}C_{L}+HH^{\dagger}B_{L}W_{L}C_{L}"
    r"+C_{R}^{4}+HH^{\dagger}C_{R}^{3}"
    r"+H^{2}\left(H^{\dagger}\right)^{2}C_{R}^{2}+B_{L}^{2}C_{R}^{2}+2B_{R}^{2}C_{R}^{2}+HQuC_{R}^{2}+H\mathcal{D}^{2}H^{\dagger}C_{R}^{2}"
    r"+eLH^{\dagger}C_{R}^{2}+dQH^{\dagger}C_{R}^{2}"
    r"+He^{\dagger}L^{\dagger}C_{R}^{2}+Hd^{\dagger}Q^{\dagger}C_{R}^{2}+H^{\dagger}Q^{\dagger}u^{\dagger}C_{R}^{2}+C_{R}^{2}G_{L}^{2}"
    r"+2C_{R}^{2}G_{R}^{2}+HH^{\dagger}C_{R}G_{R}^{2}+B_{R}C_{R}G_{R}^{2}"
    r"+C_{R}^{2}W_{L}^{2}+2C_{R}^{2}W_{R}^{2}+HH^{\dagger}C_{R}W_{R}^{2}+B_{R}C_{R}W_{R}^{2}+d^{\dagger}e^{\dagger}\left(u^{\dagger}\right)^{2}C_{R}"
    r"+HH^{\dagger}B_{R}^{2}C_{R}"
    r"+H\mathcal{D}^{2}e^{\dagger}L^{\dagger}C_{R}+H\mathcal{D}^{2}d^{\dagger}Q^{\dagger}C_{R}+d^{\dagger}\left(Q^{\dagger}\right)^{2}u^{\dagger}C_{R}"
    r"+\mathcal{D}^{2}H^{\dagger}Q^{\dagger}u^{\dagger}C_{R}+e^{\dagger}L^{\dagger}Q^{\dagger}u^{\dagger}C_{R}"
    r"+d\mathcal{D}d^{\dagger}B_{R}C_{R}+e\mathcal{D}e^{\dagger}B_{R}C_{R}+H\mathcal{D}^{2}H^{\dagger}B_{R}C_{R}+L\mathcal{D}L^{\dagger}B_{R}C_{R}"
    r"+He^{\dagger}L^{\dagger}B_{R}C_{R}"
    r"+Q\mathcal{D}Q^{\dagger}B_{R}C_{R}+Hd^{\dagger}Q^{\dagger}B_{R}C_{R}+\mathcal{D}uu^{\dagger}B_{R}C_{R}+H^{\dagger}Q^{\dagger}u^{\dagger}B_{R}C_{R}"
    r"+d\mathcal{D}d^{\dagger}C_{R}G_{R}"
    r"+Q\mathcal{D}Q^{\dagger}C_{R}G_{R}+Hd^{\dagger}Q^{\dagger}C_{R}G_{R}+\mathcal{D}uu^{\dagger}C_{R}G_{R}+H^{\dagger}Q^{\dagger}u^{\dagger}C_{R}G_{R}"
    r"+H\mathcal{D}^{2}H^{\dagger}C_{R}W_{R}"
    r"+L\mathcal{D}L^{\dagger}C_{R}W_{R}+He^{\dagger}L^{\dagger}C_{R}W_{R}+Q\mathcal{D}Q^{\dagger}C_{R}W_{R}+Hd^{\dagger}Q^{\dagger}C_{R}W_{R}"
    r"+H^{\dagger}Q^{\dagger}u^{\dagger}C_{R}W_{R}"
    r"+HH^{\dagger}B_{R}C_{R}W_{R}\,.")

# RSW Table 2: dimension-8 operators with the Weyl tensor per class, for N_f = 1 and N_f = 3
TABLE2 = {
    'C^4': (3, 3), 'C^3 H^2': (2, 2), 'C^2 H^4': (2, 2), 'C^2 X^2': (18, 18),
    'C H^2 X^2': (8, 8), 'C X^3': (4, 4), 'C^2 H psi^2': (12, 108), 'C H X psi^2': (16, 144),
    'C psi^4': (6, 480), 'C X psi^2 D': (20, 180), 'C^2 H^2 D^2': (2, 2), 'C H^2 X D^2': (4, 4),
    'C H psi^2 D^2': (6, 54),
}


def table2_class(model, n_deriv, powers):
    """Class of RSW Table 2 of an SM + gravity monomial, e.g. 'C X psi^2 D'."""
    count = defaultdict(int)
    for f, n in zip(model.fields, powers):
        if f.name in ('CL', 'CR'):
            count['C'] += n
        elif f.name in ('H', 'Hd'):
            count['H'] += n
        elif f.bracket in ('F_L', 'F_R'):
            count['X'] += n
        elif f.fermionic:
            count['psi'] += n
    count['D'] = n_deriv
    parts = []
    for s in ('C', 'H', 'X', 'psi', 'D'):
        if count[s] == 1:
            parts.append(s)
        elif count[s] > 1:
            parts.append(f'{s}^{count[s]}')
    return ' '.join(parts)


# Checks

def compare(model, computed, expected, label):
    if computed == expected:
        return True, [f'{label}: {model.series_str(computed)}']
    return False, [f'{label} differs from RSW',
                   f'  computed: {model.series_str(computed)}',
                   f'  RSW:      {model.series_str(expected)}']


def check_group_theory():
    """Singlets in a few tensor products, from the characters and Haar measures."""
    ring = Model('groups', [], SM_GROUPS).ring

    def singlets(chars, variables, measure):
        product = measure
        for char in chars:
            product = ring.mul(product, char, 0)
        return sum(ring.constant_term(product, variables).values())

    su2 = {r: gauge_char(ring, 'SU2', 'w', r) for r in ('2', '3')}
    su3 = {r: gauge_char(ring, 'SU3', ('z1', 'z2'), r) for r in ('3', '3bar', '8')}
    lorentz = {(a, b): lorentz_char(ring, a, b) for a, b in [(1, 1), (2, 0), (0, 2), (4, 0)]}
    m2, m3, mL = gauge_measure(ring, 'SU2', 'w'), gauge_measure(ring, 'SU3', ('z1', 'z2')), lorentz_measure(ring)
    cases = [
        ('SU(2) 2 x 2', singlets([su2['2'], su2['2']], ['w'], m2), 1),
        ('SU(2) 3 x 3', singlets([su2['3'], su2['3']], ['w'], m2), 1),
        ('SU(2) 2 x 2 x 3', singlets([su2['2'], su2['2'], su2['3']], ['w'], m2), 1),
        ('SU(2) 2', singlets([su2['2']], ['w'], m2), 0),
        ('SU(3) 3 x 3bar', singlets([su3['3'], su3['3bar']], ['z1', 'z2'], m3), 1),
        ('SU(3) 3 x 3 x 3', singlets([su3['3']] * 3, ['z1', 'z2'], m3), 1),
        ('SU(3) 8 x 8', singlets([su3['8']] * 2, ['z1', 'z2'], m3), 1),
        ('SU(3) 8 x 8 x 8', singlets([su3['8']] * 3, ['z1', 'z2'], m3), 2),
        ('SU(3) 3 x 3bar x 8', singlets([su3['3'], su3['3bar'], su3['8']], ['z1', 'z2'], m3), 1),
        ('(1/2,1/2) x (1/2,1/2)', singlets([lorentz[1, 1]] * 2, ['x1', 'x2'], mL), 1),
        ('(1,0) x (1,0)', singlets([lorentz[2, 0]] * 2, ['x1', 'x2'], mL), 1),
        ('(1,0) x (0,1)', singlets([lorentz[2, 0], lorentz[0, 2]], ['x1', 'x2'], mL), 0),
        ('(2,0) x (2,0) x (2,0)', singlets([lorentz[4, 0]] * 3, ['x1', 'x2'], mL), 1),
    ]
    return (all(got == want for _, got, want in cases),
            [f'{label}: {got} singlet(s), expected {want}' for label, got, want in cases])


def check_required_block():
    """Computing only the terms with the required fields gives those terms of the full series."""
    charged = [Field('phi', 'phi', 2, 'scalar', gauge={'U1': 6}),
               Field('phid', 'phidag', 2, 'scalar', gauge={'U1': -6}),
               Field('e', 'e', 3, 'weyl_L', True, {'U1': 12}),
               Field('ed', 'edag', 3, 'weyl_R', True, {'U1': -12}),
               Field('BL', 'B_L', 4, 'F_L'), Field('BR', 'B_R', 4, 'F_R')]
    cases = [
        (Model('Einstein-Maxwell', weyl_tensor_fields() + photon_fields()), 16, ['CL', 'CR']),
        (Model('graviton, Weyl fermion, photon', weyl_tensor_fields() + weyl_fermion_fields() + photon_fields()),
         14, ['chiL', 'chiR']),
        (Model('U(1) with a charged scalar and fermion, graviton', charged + weyl_tensor_fields(), [('U1', 'v')]),
         16, ['CL', 'CR']),
    ]
    ok, lines = True, []
    for model, max_grade, required in cases:
        full = hilbert_series(model, max_grade)
        positions = [i for i, f in enumerate(model.fields) if f.name in required]
        expected = {k: c for k, c in full.items() if any(k[1][i] for i in positions)}
        same = hilbert_series(model, max_grade, required=required) == expected
        ok &= same
        lines.append(f'{model.name} through {eps_label(max_grade)}, terms with {"/".join(required)}: '
                     f'{"same" if same else "different"}')
    return ok, lines


def check_plethystic():
    """The product formula for PE and PEF against the exponential of the plethystic logarithm."""
    ok, lines = True, []
    for model, max_grade in [(Model('photon', photon_fields()), 12),
                             (Model('Weyl fermion', weyl_fermion_fields()), 12),
                             (Model('gravitino', gravitino_fields()), 15)]:
        ring = model.ring
        f = ring.add(*[model.field_series(x, max_grade) for x in model.fields])
        fermionic = model.fields[0].fermionic
        product = plethystic_exponential(ring, f, max_grade, fermionic)
        same = product == plethystic_exponential_log(ring, f, max_grade, fermionic)
        ok &= same
        lines.append(f'{model.name}: {len(product)} terms through grade {max_grade}, '
                     f'{"same" if same else "different"}')
    return ok, lines


def check_characters(max_power=8):
    """sum_n q^n chi_(s+n/2,n/2) = P(q) * bracket for s = 0, 1/2, ..., 3, and the
    dimension (n+1)(n+2s+1) of level n."""
    ring = Ring(['x1', 'x2', 'q'], {'q': 2})
    p = momentum_series(ring, max_power, 'q')
    ok, lines = True, []
    for two_s in range(7):
        if two_s == 0:
            bracket = BRACKETS['scalar']
        elif two_s == 1:
            bracket = BRACKETS['weyl_L']
        else:
            bracket = massless_bracket(two_s, 'L')
        rhs = ring.mul(p, ring.add(*[ring.shift_by(ring.scale(lorentz_char(ring, a, b), c), ring.key({'q': n}))
                                     for n, a, b, c in bracket]), 2 * max_power)
        lhs = ring.add(*[ring.shift_by(lorentz_char(ring, two_s + n, n), ring.key({'q': n}))
                         for n in range(max_power + 1)])
        dims = [sum(c for k, c in lhs.items() if ring.exponent(k, 'q') == n) for n in range(max_power + 1)]
        good = lhs == rhs and dims == [(n + 1) * (n + two_s + 1) for n in range(max_power + 1)]
        ok &= good
        spin = str(two_s // 2) if two_s % 2 == 0 else f'{two_s}/2'
        lines.append(f's = {spin}: {"identity holds" if good else "identity fails"} through q^{max_power}')
    return ok, lines


def check_photon():
    model = Model('photon', photon_fields())
    series = by_grade(model, hilbert_series(model, 20))
    ok, lines = True, []
    for dim in (8, 10):
        good, text = compare(model, series.get(2 * dim, {}), parse_rsw(model, EQ25[dim]), f'eps^{dim}')
        ok &= good
        lines += text
    return ok, lines


def check_gravity():
    model = Model('pure gravity', weyl_tensor_fields())
    series = by_grade(model, hilbert_series(model, 20))
    ok, lines = True, []
    for dim in (4, 6, 8, 10):
        terms = dict(series.get(2 * dim, {}))
        if dim == 4:
            # H_0 contains D^4, which Delta H = -eps^4 D^4 removes (RSW footnote 10)
            spurious = terms.pop((4, (0, 0)), 0)
            ok &= spurious == 1
            lines.append(f'eps^4: H_0 contains {spurious} D^4, cancelled by Delta H')
        good, text = compare(model, terms, parse_rsw(model, EQ47[dim]), f'eps^{dim}')
        ok &= good
        lines += text
    return ok, lines


def check_no_derivatives():
    model = Model('pure gravity, no derivatives', weyl_tensor_fields(), derivatives=False)
    series = hilbert_series(model, 40)
    expected = defaultdict(int)       # 1/((1 - C_L^2)(1 - C_L^3)(1 - C_R^2)(1 - C_R^3)), degree <= 10
    for a in range(6):
        for b in range(4):
            for c in range(6):
                for d in range(4):
                    n_left, n_right = 2 * a + 3 * b, 2 * c + 3 * d
                    if n_left + n_right <= 10:
                        expected[(0, (n_left, n_right))] += 1
    return compare(model, series, dict(expected), 'degree <= 10')


def check_shift_scalar():
    model = Model('shift-symmetric scalar + gravity', weyl_tensor_fields() + [shift_scalar()])
    series = by_grade(model, hilbert_series(model, 16))
    ok, lines = True, []
    for n, equation, total in [(6, EQ58, 8), (8, EQ60, 26)]:
        terms = series.get(2 * n, {})
        good, text = compare(model, terms, parse_rsw(model, equation), f'{n} derivatives')
        good &= sum(terms.values()) == total
        ok &= good
        lines += text + [f'  {sum(terms.values())} operators']
    return ok, lines


def check_sm_gravity_6():
    model = sm_gravity_model()
    series = by_grade(model, hilbert_series(model, 12, required=['CL', 'CR']))
    return compare(model, series.get(12, {}), parse_rsw(model, EQ67), 'dimension 6')


def check_sm_gravity_8(flavours=1):
    model = sm_gravity_model(flavours)
    series = by_grade(model, hilbert_series(model, 16, required=['CL', 'CR']))
    column = 0 if flavours == 1 else 1
    ok, lines = not series.get(14), [f'dimension 7: {model.series_str(series.get(14, {}))}']
    terms = series.get(16, {})
    if flavours == 1:
        good, text = compare(model, terms, parse_rsw(model, EQ69), 'dimension 8')
        ok &= good
        lines += text
    counts = defaultdict(int)
    for (n_deriv, powers), c in terms.items():
        counts[table2_class(model, n_deriv, powers)] += c
    for cls, numbers in TABLE2.items():
        got = counts.pop(cls, 0)
        ok &= got == numbers[column]
        lines.append(f'  {cls:14s} {got:4d}   RSW {numbers[column]:4d}')
    for cls, got in counts.items():
        ok = False
        lines.append(f'  {cls:14s} {got:4d}   not a class of RSW Table 2')
    total = sum(terms.values())
    ok &= total == sum(numbers[column] for numbers in TABLE2.values())
    lines.append(f'  total          {total:4d}')
    return ok, lines


CHECKS = [
    ('characters and Haar measures, singlet counts', check_group_theory, False),
    ('restriction to terms with given fields', check_required_block, False),
    ('PE as a product of binomials and as exp of the plethystic log', check_plethystic, False),
    ('character of the spin-s module, s <= 3', check_characters, False),
    ('photon, RSW eq. (25)', check_photon, False),
    ('pure gravity through dimension 10, RSW eq. (47)', check_gravity, False),
    ('pure gravity without derivatives, RSW eq. (52)', check_no_derivatives, False),
    ('shift-symmetric scalar + gravity, RSW eqs. (58), (60)', check_shift_scalar, False),
    ('SM + gravity, dimension 6, RSW eq. (67)', check_sm_gravity_6, False),
    ('SM + gravity, dimensions 7 and 8, RSW eq. (69) and Table 2', check_sm_gravity_8, True),
    ('SM + gravity, dimension 8, three generations, RSW Table 2', lambda: check_sm_gravity_8(3), True),
]


def run_checks(skip_slow=False, verbose=False):
    start, passed, run = time.time(), 0, 0
    for title, check, slow in CHECKS:
        if slow and skip_slow:
            continue
        t = time.time()
        ok, lines = check()
        run += 1
        passed += ok
        print(f'{"ok  " if ok else "FAIL"}  {title:62s} {time.time() - t:5.1f} s')
        if verbose or not ok:
            for line in lines:
                print('        ' + line)
    print(f'{passed} of {run} checks passed ({time.time() - start:.0f} s)')
    return passed == run


# Command line

MODELS = {
    'photon': 'photon, F_L and F_R',
    'gravity': 'pure gravity, C_L and C_R',
    'gravitino': 'graviton and Majorana gravitino, psi of dimension 5/2',
    'gravitino-mpl': 'graviton and gravitino, psi normalised with 1/M_Pl (dimension 3/2)',
    'shift-scalar': 'shift-symmetric scalar and graviton, graded by derivatives',
    'sm-gravity': 'Standard Model and graviton, only the terms with C',
}


def build_model(name, flavours=1):
    """The model and the required fields for the series command."""
    if name == 'photon':
        return Model(MODELS[name], photon_fields()), None
    if name == 'gravity':
        return Model(MODELS[name], weyl_tensor_fields()), None
    if name == 'gravitino':
        return Model(MODELS[name], weyl_tensor_fields() + gravitino_fields()), None
    if name == 'gravitino-mpl':
        return Model(MODELS[name], weyl_tensor_fields() + gravitino_fields(weight=3)), None
    if name == 'shift-scalar':
        return Model(MODELS[name], weyl_tensor_fields() + [shift_scalar()]), None
    if name == 'sm-gravity':
        return sm_gravity_model(flavours), ['CL', 'CR']
    raise ValueError(name)


def print_series(name, max_dim, flavours=1, verbose=False):
    model, required = build_model(name, flavours)
    start = time.time()
    series = hilbert_series(model, 2 * max_dim, required=required, verbose=verbose)
    print(f'{MODELS[name]}, through {eps_label(2 * max_dim)} ({time.time() - start:.1f} s)')
    print('terms up to eps^4 are those of H_0 (Delta H is not included)')
    for grade, terms in by_grade(model, series).items():
        print(f'{eps_label(grade)}: {model.series_str(terms)}   [{sum(terms.values())}]')


def main(argv=None):
    parser = argparse.ArgumentParser(description='Hilbert series of EFT operator bases with '
                                                 'gravitons and gravitinos.')
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('check', help='compare with the series of RSW')
    check.add_argument('--fast', action='store_true', help='skip the two dimension-8 SM + gravity checks')
    check.add_argument('-v', '--verbose', action='store_true', help='print the compared series')
    series = commands.add_parser('series', help='print the series of a model',
                                 formatter_class=argparse.RawDescriptionHelpFormatter,
                                 epilog='models:\n' + '\n'.join(f'  {k:14s} {v}' for k, v in MODELS.items()))
    series.add_argument('model', choices=list(MODELS))
    series.add_argument('dimension', type=int,
                        help='highest mass dimension (number of derivatives for shift-scalar)')
    series.add_argument('--flavours', type=int, default=1, help='fermion generations for sm-gravity')
    series.add_argument('-v', '--verbose', action='store_true', help='show progress')
    args = parser.parse_args(argv)
    if args.command == 'check':
        return 0 if run_checks(args.fast, args.verbose) else 1
    print_series(args.model, args.dimension, args.flavours, args.verbose)
    return 0


if __name__ == '__main__':
    sys.exit(main())
