# Figures of the rocket extension

Made by `scripts/rocket_run_all.py`; captions name the task script.

## rocket_r0_reference

Mixture ratio sweep (NASA CEA) and heat capacity of methane near the pseudo-critical point. Script: `scripts/rocket_r0_reference_check.py`

![rocket_r0_reference](rocket_r0_reference.png)

## rocket_r1_contour

Contour of the 5 kN reference engine. Script: `scripts/rocket_r1_r2_engine.py`

![rocket_r1_contour](rocket_r1_contour.png)

## rocket_r2_heat_flux

Gas-side heat flux (Bartz) along the wall. Script: `scripts/rocket_r1_r2_engine.py`

![rocket_r2_heat_flux](rocket_r2_heat_flux.png)

## rocket_r3_validation

1D channel model against the hot-fire wall temperatures of Haemisch et al. 2019. Script: `scripts/rocket_r3_validation.py --jobs 4`

![rocket_r3_validation](rocket_r3_validation.png)

## rocket_r4_closure

Friction factor and Nusselt number of the periodic cells with the fitted closures. Script: `scripts/rocket_r4_closure.py`

![rocket_r4_closure](rocket_r4_closure.png)

## rocket_r5_error_vs_n

Error of the bulk closures against the number of cells across the gap. Script: `scripts/rocket_r5_gap.py`

![rocket_r5_error_vs_n](rocket_r5_error_vs_n.png)

## rocket_r5_slices

Velocity and temperature near the walls of thin gaps. Script: `scripts/rocket_r5_gap.py`

![rocket_r5_slices](rocket_r5_slices.png)

## rocket_r6_profiles

Profiles of three lattice jackets along the wall. Script: `scripts/rocket_r6_jacket.py`

![rocket_r6_profiles](rocket_r6_profiles.png)

## rocket_r6_sensitivity

Sensitivity of the peak wall temperature. Script: `scripts/rocket_r6_jacket.py`

![rocket_r6_sensitivity](rocket_r6_sensitivity.png)

## rocket_r8_fronts_cfd

Non-dominated designs of the four families. Script: `scripts/rocket_r7_r8_optimize.py report`

![rocket_r8_fronts_cfd](rocket_r8_fronts_cfd.png)

## rocket_r8_designs_cfd

Knee designs along the wall. Script: `scripts/rocket_r7_r8_optimize.py report`

![rocket_r8_designs_cfd](rocket_r8_designs_cfd.png)

## rocket_r8_fronts_cfd_property76

The same with the weaker property correction that the conjugate CFD supports for lattices. Script: `scripts/rocket_r7_r8_optimize.py --property-scale 0.76 report`

![rocket_r8_fronts_cfd_property76](rocket_r8_fronts_cfd_property76.png)

## rocket_r8_designs_cfd_property76

Knee designs with that correction. Script: `scripts/rocket_r7_r8_optimize.py --property-scale 0.76 report`

![rocket_r8_designs_cfd_property76](rocket_r8_designs_cfd_property76.png)

## rocket_r9_final

Printable geometry of the chosen design. Script: `scripts/rocket_r9_export.py figure results/rocket_designs/cfd_graded_knee.json --name final`

![rocket_r9_final](rocket_r9_final.png)

## rocket_r9_final_render

The chosen design with a quarter cut away. Script: `scripts/rocket_r9_export.py render results/rocket_designs/cfd_graded_knee.json --name final`

![rocket_r9_final_render](rocket_r9_final_render.png)

## rocket_r10_wall

Hot wall at the throat: conjugate CFD against the jacket model. Script: `scripts/rocket_r10_property.py`

![rocket_r10_wall](rocket_r10_wall.png)
