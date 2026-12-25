#!/bin/bash
# Task R10 on a runner: bash cfd/run_sector.sh DESIGN.json NAME [options of rocket_r10_sector.py write]
# With FIELDS=1 also results/rocket_cfd/NAME_fields.npz, velocity and temperature on a uniform grid.
# Result: results/rocket_cfd/NAME.json; the log shows the end of every OpenFOAM log.
set -e
design=$1; name=$2; shift 2
python scripts/rocket_r10_sector.py write "$design" run/case "$@"
docker run --rm --shm-size=2g -e FIELDS --user root --entrypoint bash -v "$PWD:/w" -w /w -e OMPI_ALLOW_RUN_AS_ROOT=1 -e OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1 opencfd/openfoam-dev:2512 -c '
  source /usr/lib/openfoam/openfoam*/etc/bashrc || true
  timeout 300m bash run/case/run.sh 4
  if [ -n "$FIELDS" ]; then cd run/case; for r in fluid solid; do reconstructPar -region $r -latestTime > log.reconstruct_$r 2>&1; foamToVTK -region $r -latestTime -no-boundary -fields "(TMean UMean T U)" > log.vtk_$r 2>&1; done; fi' || echo "OpenFOAM stopped with an error"
sudo chown -R "$USER" run
for f in precursor start; do echo "=== extremes in $f"; grep -h "^Time = \|max(mag\|min(mag(T\|Min/max T\|continuity" run/case/log.$f > run/lines || true; head -n 16 run/lines | cut -c1-170; echo ...; awk '/^Time = /{keep = ($3 % 25 == 0)} keep' run/lines | cut -c1-170 | tail -n 160; done
for f in run/case/log.*; do echo "=== $f"; grep -m1 -A25 "FOAM FATAL" "$f" || true; tail -n 45 "$f"; done
python scripts/rocket_r10_sector.py read run/case "results/rocket_cfd/$name.json"
if [ -n "$FIELDS" ]; then pip install -q pyvista; find run/case/VTK -maxdepth 4 | head -n 30; python scripts/rocket_cfd_fields.py run/case "results/rocket_cfd/${name}_fields.npz"; fi
