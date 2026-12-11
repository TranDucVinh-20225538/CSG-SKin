set -e
python3 build.py >/dev/null
(pdflatex -interaction=nonstopmode paper_b.tex >/dev/null; bibtex paper_b >/dev/null; pdflatex -interaction=nonstopmode paper_b.tex >/dev/null; pdflatex -interaction=nonstopmode paper_b.tex > /tmp/wo44_last.log) || true
grep -E "^! |Undefined|undefined" paper_b.log | sort | uniq | head
pdfinfo paper_b.pdf | grep Pages
for p in $(seq 12 17); do t=$(pdftotext -f $p -l $p paper_b.pdf - | grep -c -E "^References$"); [ "$t" != 0 ] && echo "References on page $p"; done
