LATEX = pdflatex -interaction=nonstopmode -halt-on-error
PYTHON = python3

.PHONY: all report slides check clean

all: report slides

report:
	cd report && $(LATEX) report.tex && $(LATEX) report.tex

slides:
	cd slides && $(LATEX) slides.tex && $(LATEX) slides.tex

check:
	cd code && $(PYTHON) hilbert_series.py check
	cd code && $(PYTHON) compare.py
	cd code && $(PYTHON) exactness.py
	cd code && $(PYTHON) rarita_schwinger.py

clean:
	rm -f report/*.aux report/*.log report/*.out report/*Notes.bib
	rm -f slides/*.aux slides/*.log slides/*.nav slides/*.out slides/*.snm slides/*.toc slides/*.vrb
	rm -rf code/__pycache__
