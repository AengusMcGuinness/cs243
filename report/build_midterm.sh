#!/usr/bin/env bash
# Requires Python/Matplotlib and a standard pdfLaTeX/BibTeX installation.
set -euo pipefail
report_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
midterm_build_dir=$(mktemp -d)
cleanup() {
  result=$?
  if (( result != 0 )); then
    for log in "$midterm_build_dir"/pass*.txt "$midterm_build_dir"/bibtex.txt; do
      if [[ -f "$log" ]]; then tail -n 25 "$log" >&2; fi
    done
  fi
  rm -rf "$midterm_build_dir"
}
trap cleanup EXIT
cd "$report_dir"
python3 make_midterm_architecture.py
python3 make_midterm_figure.py
export TEXINPUTS="$report_dir/icml2025/:$report_dir/:${TEXINPUTS:-}"
export BIBINPUTS="$report_dir/:${BIBINPUTS:-}"
export BSTINPUTS="$report_dir/icml2025/:${BSTINPUTS:-}"
pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
  -output-directory="$midterm_build_dir" midterm_report.tex > "$midterm_build_dir/pass1.txt"
(cd "$midterm_build_dir" && bibtex midterm_report > bibtex.txt)
for pass in 2 3; do
  pdflatex -no-shell-escape -interaction=nonstopmode -halt-on-error \
    -output-directory="$midterm_build_dir" midterm_report.tex > "$midterm_build_dir/pass$pass.txt"
done
if rg -n 'Overfull|undefined|destination with the same identifier' "$midterm_build_dir/pass3.txt"; then
  echo "Review the layout/citation/link warnings above." >&2
  exit 1
fi
page_count=$(pdfinfo "$midterm_build_dir/midterm_report.pdf" | awk '/^Pages:/ {print $2}')
if (( page_count < 2 || page_count > 4 )); then
  echo "Expected 2--4 pages; generated $page_count." >&2
  exit 1
fi
cp "$midterm_build_dir/midterm_report.pdf" "$report_dir/midterm_report.pdf"
echo "Built midterm_report.pdf ($page_count pages)."
