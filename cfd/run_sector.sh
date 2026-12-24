#!/bin/bash
# Task R10 on a runner: bash cfd/run_sector.sh DESIGN.json NAME [options of rocket_r10_sector.py write]
# Result: results/rocket_cfd/NAME.json; the log shows the end of every OpenFOAM log.
set -e
design=$1; name=$2; shift 2
python scripts/rocket_r10_sector.py write "$design" run/case "$@"
docker run --rm --shm-size=2g --user root --entrypoint bash -v "$PWD:/w" -w /w -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 opencfd/openfoam-dev:2512 -c '
  source /usr/lib/openfoam/openfoam*/etc/bashrc || true
  timeout 300m bash run/case/run.sh 4' || echo "OpenFOAM stopped with an error"
sudo chown -R "$USER" run
for f in precursor start; do echo "=== extremes in $f"; grep -h "^Time = \|max(mag\|min(mag(T\|Min/max T\|continuity" run/case/log.$f > run/lines || true; head -n 16 run/lines | cut -c1-170; echo ...; awk '/^Time = /{keep = ($3 % 25 == 0)} keep' run/lines | cut -c1-170 | tail -n 160; done
for f in run/case/log.*; do echo "=== $f"; grep -m1 -A25 "FOAM FATAL" "$f" || true; tail -n 45 "$f"; done
python scripts/rocket_r10_sector.py read run/case "results/rocket_cfd/$name.json"
