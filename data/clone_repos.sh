#!/bin/bash
# Partial (blob-less) bare clones of the 12 SWE-bench Lite repositories, with retries.
# Only commits+trees are downloaded here; the .py blobs we need are fetched in one batch by scripts/prepare.py.
cd "$(dirname "$0")/repos"
for r in matplotlib/matplotlib mwaskom/seaborn psf/requests pydata/xarray pylint-dev/pylint pytest-dev/pytest \
         scikit-learn/scikit-learn sphinx-doc/sphinx sympy/sympy astropy/astropy django/django pallets/flask; do
  d="${r//\//__}.git"
  [ -d "$d" ] && continue
  for attempt in 1 2 3 4 5 6; do
    echo "[$(date +%T)] cloning $r (attempt $attempt)"
    rm -rf "$d.tmp"
    if git -c http.postBuffer=524288000 clone --quiet --bare --filter=blob:none "https://github.com/$r.git" "$d.tmp"; then
      mv "$d.tmp" "$d"; break
    fi
    sleep 5
  done
  [ -d "$d" ] || echo "FAILED $r"
done
echo "[$(date +%T)] ALL DONE"; du -sh .
