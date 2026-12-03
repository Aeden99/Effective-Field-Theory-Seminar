#!/usr/bin/env python3
"""Compare the series of hilbert_series.py and hilbert_series_newton.py term by term."""
import sys
import time

import hilbert_series as first
import hilbert_series_newton as second

CASES = [
    # name, model of hilbert_series.py, model of hilbert_series_newton.py, highest dimension
    ('photon', first.Model('photon', first.photon_fields()), second.MODELS['photon'], 12),
    ('pure gravity', first.Model('gravity', first.weyl_tensor_fields()), second.MODELS['gravity'], 12),
    ('graviton and gravitino', first.Model('gravitino', first.weyl_tensor_fields() + first.gravitino_fields()),
     second.MODELS['gravitino'], 12),
    ('shift-symmetric scalar and graviton', first.Model('scalar', first.weyl_tensor_fields() + [first.shift_scalar()]),
     'shift-scalar', 8),
]


def main():
    same = True
    for name, model, fields, max_dim in CASES:
        start = time.time()
        a = first.hilbert_series(model, 2 * max_dim)
        if fields == 'shift-scalar':
            poly, b = second.shift_scalar_series(max_dim)
        else:
            poly, b = second.hilbert_series(fields, max_dim)
        b = second.by_operator(poly, b)
        assert [f.name for f in model.fields] == poly.names[3:]
        ok = a == b
        same &= ok
        unit = 'derivatives' if fields == 'shift-scalar' else 'dimension'
        print(f'{name} through {unit} {max_dim}: {len(a)} terms, '
              f'{"same" if ok else "DIFFERENT"} ({time.time() - start:.1f} s)')
    return 0 if same else 1


if __name__ == '__main__':
    sys.exit(main())
