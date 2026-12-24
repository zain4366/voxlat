# Lattice cooling jackets with one to three cells across the gap: finite-size error of turbulent TPMS closures and design of a methane-cooled thrust chamber

*Draft of Task R11 with the results of all tasks. `[CHECK n]` marks statements
that rest on a source we could not read in full; the list is at the end.*

## Abstract

Triply periodic minimal surface (TPMS) lattices are candidates for printed regenerative cooling jackets. Design models treat the
lattice as a homogeneous medium with friction and heat-transfer laws of an infinite lattice. In a thrust chamber the coolant gap
is only one to three cells high, so the premise is doubtful. We compute turbulent flow and heat transfer in periodic gyroid, diamond
and blended network cells (Reynolds numbers 10^3 to 3x10^5, solid fraction 0.25 to 0.55) and in gaps of 0.75 to 4 cells, and
quantify the error of the bulk laws. Heat transfer in the gap follows the bulk law within 6.5 % (rms), friction rises by up to 150 % in the thinnest dense strips. The corrected laws enter a jacket model with
supercritical methane, liner fatigue and printing limits. Optimized graded lattices are compared with optimized milled
channels, a uniform gyroid and a density-graded lattice for a 5 kN LOX/methane chamber. For this engine optimized milled channels beat every lattice: 615 K at 2.6 bar against 668 K at 14.4 bar for the graded lattice (knee designs). Among lattices grading helps. A conjugate simulation at
the throat gives a hot wall 46 to 55 K cooler than the model and 10 to 15 % more pressure loss; the cause is the property correction for supercritical methane, which was fitted to smooth tubes and is too strong for lattices. Correcting it does not change the ranking. All code, data and geometry are open.

## 1. Introduction

- Printed copper-alloy chambers allow coolant passages that cannot be milled. TPMS channels have been tested for regenerative
  cooling, including graded and conformal versions (Gao et al. 2025) `[CHECK 1]`, and strut lattices have been studied for rocket
  chambers (Fu et al. 2026) `[CHECK 2]`. We do not claim lattice cooling itself as new.
- Design by homogenization needs friction and Nusselt laws. Published turbulent laws are for sheet cells in open flow; for
  network cells we found none. They also assume many cells in every direction.
- Questions: **RQ-R1** How large is the error of bulk laws when 0.75 to 4 cells fit across the gap, and does a correction of the form
  1 + b/N remove it? **RQ-R2** With corrected laws and supercritical methane, does a graded lattice beat well-optimized milled
  channels? **RQ-R3** Does a sample-efficient optimizer reach the front of an evolutionary one with far fewer evaluations?

## 2. Reference engine and heat load

LOX/methane, 5 kN at sea level, 25 bar, mixture ratio 3.0, contraction ratio 8, characteristic length 1.0 m, bell nozzle to 1 bar.
All methane cools the CuCrZr liner (0.8 mm) in counterflow, entering at 120 K and 80 bar. Combustion states come from NASA CEA, the
gas-side coefficient from Bartz's equation. Uncertainty of the gas side is about 20 % and shifts all designs alike.

## 3. Lattice closures

### 3.1 Simulation of periodic cells
Incompressible k-omega SST flow (OpenFOAM v2512), driven by a uniform pressure gradient; laminar below Re 500. Mesh: hexahedra that are
exactly periodic by construction, with complete wall layers (y+ about 1). Heat transfer: fully developed problem with constant wall
flux on the mean flow field, turbulent Prandtl number 0.85, molecular Prandtl numbers 0.7, 1.5 and 3.
Definitions: d_h = 4 phi / a_sf, pore velocity, Darcy friction factor.

### 3.2 Verification
- Creeping flow: permeability of the gyroid at solid fraction 0.40 within 2.5 % of the published law (Gajetti et al. 2025).
- Balance of wall force and driving pressure gradient within 3 %.
- Steady, SIMPLEC and time-resolved solutions at Re 10^4 agree within 7 % (friction) and 5 % (heat transfer). The flow keeps oscillating
  by about 10 % in the pressure gradient, so all values are averages.
- Mesh study: 40 against 56 cells per lattice period changes f by up to 6 % and Nu by up to 7.4 %.

### 3.3 Fitted laws
ln y = c0 + c1 w + c2 (rho - 0.4) + c3 ln(D / 0.69) + (n0 + n1 w) ln(Re / 10^4) (+ m ln Pr for the Nusselt number). D is the diffusive conductance of the pores. Friction: c = 0.604, -0.236, -4.816, -5.778, n = -0.096, -0.078; rms error 17 %, 22 % with one geometry left out. Nusselt number: c = 4.932, 0.073, -1.186, -1.069, n = 0.760, -0.052, m = 0.417; 6 % and 7 %.
Comparison with sheet-cell data (Prusack et al. 2024, Brambati et al. 2024, Reynolds et al. 2023): figure `rocket_r4_closure`; the skeletal cells lie between the two sheet-cell correlations in Nu. No test data for skeletal cells at these Reynolds numbers were found.

## 4. Thin gaps (RQ-R1)

Strips of N = 0.75, 1, 1.5, 2, 3 and 4 cells between a heated and an adiabatic wall, two to three positions of the wall in the cell, nine
cell geometries, Re 3x10^3, 10^4 and 3x10^4. Every strip is compared with the bulk cell on the same grid at the same superficial velocity,
which is the comparison a homogenized model makes. From the heated-wall case we also obtain the ratio of bare-wall to lattice heat transfer
and the constant of transverse mixing, both assumed so far in such models. Results: no correction of Nu beats none on geometries left out; friction factor 1 + w (0.143 + 1.365 r) + (0.148 + 0.033 r) / N with r = rho - 0.4 (rms 20 % of the bulk value left out, 28 % without); bare wall 0.83 times the lattice coefficient; mixing constant 0.025. Figures `rocket_r5_error_vs_n`, `rocket_r5_slices`.

## 5. Jacket model

March along the wall with real methane properties (CoolProp); liner conduction, bare wall in parallel with the lattice as a fin, transverse
mixing; correction for supercritical property variation calibrated on hot-fire data of smooth channels (Haemisch et al. 2019, 48 wall
temperatures, 50 K rms). Mechanics: biaxial thermal strain by force balance, Coffin-Manson life with wrought CuCrZr data, hoop stress with the
homogenized stiffness. Printing limits: wall 0.35 mm, pore 0.5 mm, density change per cell.

## 6. Optimization (RQ-R2, RQ-R3)

Objectives: peak hot-wall temperature, pressure drop, mass. Families: graded lattice (density, blend, cell size, gap), milled channels
(rib, height, number), uniform gyroid, density-graded lattice. NSGA-II (20,000 evaluations), qNEHVI (200) and Sobol, five seeds each. Hypervolume (NSGA-II, mean of five seeds): channels 0.293, graded lattice 0.052, density-graded 0.044, uniform gyroid 0.009. Table `rocket_r7_table_cfd.csv`, figures `rocket_r8_fronts_cfd`, `rocket_r8_designs_cfd`.

At a pressure drop of up to 10 bar the coolest designs reach 562 K (channels), 666 K (graded), 695 K (density-graded); the uniform gyroid has none below 12.9 bar. The conjugate
check (section 8) supports a weaker property correction for lattices. With it the lattices improve to 630, 656 and 722 K, hypervolumes 0.080, 0.072 and 0.033, and the
order does not change. The graded lattice buys surface with a friction factor near one; the milled channels reach the same wall temperature with a fraction of the pressure drop.

RQ-R3: 200 evaluations of qNEHVI reach 73 % (channels, graded lattice) to 92 % (the two smaller lattice families) of the hypervolume of 20,000 evaluations of NSGA-II.

## 7. Printable geometry

Liner, conformal graded lattice, jacket, manifolds and flanges built from one implicit function in PicoGK (Apache 2.0). Checks on voxels:
smallest wall, smallest pore, connection from inlet to outlet, enclosed voids, loose pieces. The knee design passes: wall 0.360 mm, pore 0.674 mm, one connected passage, no trapped powder pocket; the only loose pieces are four specks smaller than a voxel. A 30 degree sector
built with PicoGK at 0.1 mm (15 million triangles) has the volume of the independent numpy field within 0.09 %.

## 8. Conjugate check at the throat

Flat sector with the local cell, gap and liner; coolant with tabulated methane properties, gas side as coefficient and driving temperature.
The homogenized model is marched through the same sector. Hot-wall temperature, pressure loss, heat flux are compared over six cells for three positions of the wall in the cell.

| cut position | mean hot wall, CFD | model | pressure loss over five cells, CFD / model |
|---|---|---|---|
| 0 | 625 K | 680 K | 1.95 / 1.76 bar |
| 0.30 | 628 K | 680 K | 2.01 / 1.76 bar |
| 0.45 | 633 K | 680 K | 1.94 / 1.76 bar |

Two-cell runs with 44 instead of 32 mesh cells per period change the wall by 5 to 7 K. With a tenth of the gas-side coefficient, where properties are nearly constant, CFD and model agree
within 3 K. The friction and heat-transfer laws therefore carry over, and the difference comes from the property correction: scaling its exponents by 0.70 to 0.81 (mean 0.77, nine runs)
reproduces the CFD, and the model then follows the wall temperature within 10 K in every cell (figure `rocket_r10_wall`). The CFD uses k-omega SST with wall functions and was not validated against
heated supercritical lattice tests, of which we know none; the scale is an indication, not a law.

## 9. Limitations

- No hot-fire or flow test of the lattice. The closures come from RANS with a constant turbulent Prandtl number; supercritical property
  effects in the lattice use a factor calibrated on smooth channels, checked by CFD at the throat only.
- Smooth walls. As-printed roughness raises friction and heat transfer; tests of printed channels report a pressure drop above models
  (Waugh et al. 2020).
- Bartz's equation for the gas side; no film cooling, injector effects or combustion instability.
- Fatigue data are for wrought alloy, so lives rank designs and do not predict service life. Creep and ratcheting are left out.
- The conjugate check is flat, one cell wide and covers the throat only.

## 10. Conclusions

1. **RQ-R1.** In gaps of 0.75 to 4 cells the bulk Nusselt number holds within 6.5 % (rms). Friction depends on where the wall cuts the cell and rises by up to 150 % in dense strips one cell high.
   The form 1 + b/N does not describe it; an offset that grows with the diamond share and the density does better, with 20 % rms error on lattices left out.
2. **RQ-R2.** For this 5 kN methane-cooled chamber a graded lattice does not beat optimized milled channels, neither with the property correction of smooth tubes nor with the weaker one the conjugate CFD
   supports. At up to 10 bar the channels are 104 K and 67 K cooler. Among lattices, grading density, cell size and gap together is best.
3. **RQ-R3.** 200 evaluations of qNEHVI reach 73 to 92 % of the hypervolume of 20,000 evaluations of NSGA-II.
4. Property corrections fitted to smooth tubes should not be carried over to lattices unchecked: here they made the wall about 50 K too hot.

## Statements to verify before submission

1. Gao et al. 2025, *Energy* 322, 135530: only the abstract was read. Does it treat few cells across the gap, real fluids, or a homogenized model?
2. Fu et al. 2026, *Int. Commun. Heat Mass Transf.* 175, 111069: only a listing was read.
3. "No published turbulent law for network TPMS cells" and "no published finite-gap error at turbulent Re": based on our searches; repeat them before submission.
4. Xu, Rao and Yeranee 2026 (turbulent gyroid and diamond channels, Re 9,000 to 33,400): not read; closest to our Reynolds range.
5. Listings used for LPBF CuCrZr conductivity and strength (docs/rocket_r0_literature.md, section 2d).
