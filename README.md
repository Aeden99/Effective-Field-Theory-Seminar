# Operator construction with spin-2 and spin-3/2 fields: Hilbert-series methods

Seminar in PHY673 Effective Field Theory, IIT Kanpur, November 2026.

The independent operators of an effective field theory with gravitons and gravitinos are counted with the Hilbert series, modulo equations of motion, integration by parts and algebraic identities. The construction of Ruhdorfer, Serra and Weiler for the graviton ([arXiv:1908.08050](https://arxiv.org/abs/1908.08050)) is reviewed and its series are reproduced, and the same method is then applied to a massless gravitino.

| | |
| --- | --- |
| [Report](report/report.pdf) | 6 pages, RevTeX. Source in [`report/report.tex`](report/report.tex) |
| [Slides](slides/slides.pdf) | talk of 18 November 2026, 12 pages. Source in [`slides/slides.tex`](slides/slides.tex) |
| [Code](code) | the scripts behind every number in the report and the slides |

## Results

Independent operators, with the total derivatives at the lowest order of each sector dropped by hand.

| field content | dimension | operators |
| --- | --- | --- |
| graviton | 4, 6, 8, 10, 12 | 0, 2, 3, 7, 19 |
| Standard Model and graviton, operators with the Weyl tensor | 6, 7, 8 | 10, 0, 103 |
| the same with three generations | 8 | 1009 |
| graviton and Majorana gravitino, operators with the gravitino | 5, 6, 7, 8, 9 | 0, 0, 2, 0, 6 |

## Code

The scripts in [`code`](code) need only the Python 3 standard library (Python 3.8 or later), except `rarita_schwinger.py`, which also needs NumPy.

| script | computes | report |
| --- | --- | --- |
| [`hilbert_series.py`](code/hilbert_series.py) | the Hilbert series of a field content, and the comparison with the series of Ruhdorfer, Serra and Weiler | Secs. III–V |
| [`hilbert_series_newton.py`](code/hilbert_series_newton.py) | the same series from Newton's identities, with no code shared with the first script | Sec. VI |
| [`compare.py`](code/compare.py) | the term-by-term comparison of the two implementations | Sec. VI |
| [`exactness.py`](code/exactness.py) | the ranks of $d_1$ and $d_2$ in the proof of the Proposition | Sec. II B |
| [`rarita_schwinger.py`](code/rarita_schwinger.py) | the on-shell content of the gravitino field strength | Sec. II A |

```
cd code
python3 hilbert_series.py check                 # 11 checks, about 25 s; --fast skips the two dimension-8 ones
python3 hilbert_series.py series gravity 12
python3 hilbert_series.py series gravitino 11
python3 hilbert_series.py series gravitino-mpl 8
python3 hilbert_series.py series sm-gravity 8 --flavours 3
python3 compare.py
python3 exactness.py
python3 rarita_schwinger.py
```

`make check` runs the four scripts. `make` builds both PDFs with pdfLaTeX, for which RevTeX 4-2 and the metropolis beamer theme with the FiraSans and newtxsf packages are needed.
