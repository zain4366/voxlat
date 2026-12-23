#!/bin/bash
# Prints the parts of the OpenFOAM installation that the case files of Task R10 follow (run inside the container).
source /usr/lib/openfoam/openfoam*/etc/bashrc || true
cd "$WM_PROJECT_DIR"
S=src/thermophysicalModels
show() { echo "##### $1"; sed -n "${2:-1,400p}" "$1" 2>/dev/null | grep -v '^ *//\|^ *$' | head -"${3:-90}"; }
ls; ls tutorials/heatTransfer 2>/dev/null
echo "##### thermo combinations"; grep -rn -i "icoTabulated" $S --include=*.C --include=*.H -l | head -20
grep -n -i -B9 -A4 "icoTabulated" $S/basic/rhoThermo/rhoThermos.C | head -60
show $S/specie/equationOfState/icoTabulated/icoTabulatedI.H 40,200p 110
show $S/specie/equationOfState/icoTabulated/icoTabulated.H 30,90p 60
show $S/specie/thermo/hTabulated/hTabulatedThermo.H 30,90p 60
show $S/specie/transport/tabulated/tabulatedTransport.H 30,100p 60
show src/meshTools/mappedPatches/mappedPolyPatch/mappedPatchBase.H 28,130p 110
for f in $(find src/TurbulenceModels -name "turbulentTemperature*CoupledMixed*.H" -o -name "turbulentTemperature*CoupledBaffleMixed*.H" | grep -v lnInclude); do show "$f" 28,130p 90; done
show src/TurbulenceModels/compressible/turbulentFluidThermoModels/derivedFvPatchFields/externalWallHeatFluxTemperature/externalWallHeatFluxTemperatureFvPatchScalarField.H 28,120p 80
show applications/solvers/heatTransfer/chtMultiRegionFoam/chtMultiRegionSimpleFoam/chtMultiRegionSimpleFoam.C 50,200p 120
show applications/solvers/heatTransfer/chtMultiRegionFoam/chtMultiRegionSimpleFoam/fluid/createFluidFields.H 1,260p 200
find . -path "*chtMultiRegionSimpleFoam/multiRegionHeaterRadiation*" -type f | head -40
R=$(find . -type d -path "*chtMultiRegionSimpleFoam/multiRegionHeaterRadiation" | head -1)
if [ -n "$R" ]; then
  show "$R/constant/regionProperties"; show "$R/system/fvSolution"; show "$R/system/controlDict"
  for f in changeDictionaryDict fvSchemes fvSolution; do show "$R/system/bottomWater/$f"; show "$R/system/heater/$f"; done
  for f in thermophysicalProperties turbulenceProperties radiationProperties; do show "$R/constant/bottomWater/$f"; show "$R/constant/heater/$f"; done
fi
