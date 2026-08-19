#!/usr/bin/env bash
# Rebuild report.pdf. Run twice: the table of contents needs a second pass.
set -euo pipefail
cd "$(dirname "$0")"
pdflatex -interaction=nonstopmode report.tex > /dev/null
pdflatex -interaction=nonstopmode report.tex > /dev/null
rm -f report.aux report.log report.out report.toc
echo "wrote $(pwd)/report.pdf"
