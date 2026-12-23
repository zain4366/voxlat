# VoxLat-R Task R0: literature sweep, gap table, reference engine, validation engine

Search date: 2026-12-23. Plan: project doc `claude/voxlat_rocket_plan.md`.
Config: `configs/rocket_reference.yaml`. Validation data: `data/validation/`.

**Access levels.** Every source below carries one, because the novelty claim depends on it.
**full** = full text read. **abstract** = abstract only. **listing** = title, authors and the summary shown by a
search or Crossref record only; numbers from a listing must be verified before they go into a paper.

## 1. Result in short

- We found no published work that (a) quantifies the error of homogenized TPMS friction or heat transfer when only
  0.5–3 cells fit across the gap at turbulent Re, or (b) optimizes a graded TPMS regen jacket with real-fluid methane
  closures and Bayesian optimization.
- TPMS regen cooling **itself is not new**: Gao et al. 2025 (gradient and conformal TPMS, with an experiment) and
  Fu et al. 2026 (lattice-core regen channels for rocket engines). The second paper was not in the plan.
- The two closest competitors were readable only as an abstract (Gao) and a listing (Fu). The novelty statement in
  section 3 is provisional until the full texts of **Gao et al. 2025** and **Fu et al. 2026** have been read.
- Main physical risk found: at the throat the heat-flux-to-mass-flux ratio q/G is 7–20 kJ/kg, against 1.6–3.2 kJ/kg in
  the DLR tests and a deterioration threshold of about 2.3 kJ/kg (section 5.2).

## 2. Sources

### 2a. TPMS and lattice regenerative cooling

| Source | What it does | What it leaves open (as far as we can see) | Access |
|---|---|---|---|
| Gao et al. 2025, *Energy* 322, doi:10.1016/j.energy.2025.135530 | Conformal TPMS regen channels, gradient and modular designs, CFD validated by experiment. Best design against grooved channels: +46 % cooling performance, +69 % circumferential uniformity, 7 % lower specific pressure drop. Diamond is least sensitive to Boolean cuts | Abstract does not mention the coolant, finite-gap error, real-fluid closures or a formal optimization | abstract |
| Fu et al. 2026, *Int. Commun. Heat Mass Transf.* 175:111069, doi:10.1016/j.icheatmasstransfer.2026.111069 | Lattice-core (streamlined BCC) regen channels for rocket engines | Strut lattice, not TPMS; anything beyond that is unknown to us | listing |
| Wang et al. 2020, *CMES* 123:495–508, doi:10.32604/cmes.2020.09778 | TPMS porous regen cooling for hypersonic thermal protection | Not a thrust chamber | listing |
| Xiong et al. 2025, *Appl. Therm. Eng.* 266:125683, doi:10.1016/j.applthermaleng.2025.125683 | Supercritical methane **transpiration** cooling in P, G and D TPMS | Transpiration, not a closed jacket | listing |
| Ge et al. 2026, *Aerosp. Sci. Technol.* 168:110743, doi:10.1016/j.ast.2025.110743 | Transcritical methane **transpiration** in P, G and D TPMS | As above | listing |
| Xu, Rao & Yeranee 2026, *Int. J. Therm. Sci.* 220:110334, doi:10.1016/j.ijthermalsci.2025.110334 | Turbulent gyroid and diamond channels, correlations for Re about 9,000–33,400. **Input for R4** | Constant-property correlations; real-fluid use not seen | listing |
| Yeranee & Rao 2023, doi:10.1115/1.4062429 | TPMS cooling channels (turbulent) | Starting point for R4 | listing |
| Brambati et al. 2024, *Appl. Therm. Eng.* 242:122492 | Nu = 0.0964 Re^0.7136 Pr^0.4, Re 5,000–50,000, Pr 0.7–7, porosity 0.7–0.9 | **Sheet** TPMS at higher porosity than ours (0.45–0.75, network type) | full (Task 8, H7) |
| arXiv 2510.10622, arXiv 2512.10207 | Homogenization-based (macroscopic) optimization of TPMS two-fluid heat exchangers | Cells assumed small against the device; no rocket jacket | listing |

Optimization of plain (lattice-free) regen channels is established: Deng et al. 2026, *Int. J. Heat Mass Transf.*,
doi:10.1016/j.ijheatmasstransfer.2026.128729 (wavy methane channel, neural surrogate with NSGA-II, listing) and the DLR neural
surrogates for methane channels (arXiv 1907.11281, listing). A search for Bayesian optimization, graded TPMS, regen cooling
and methane together returned nothing that combines them.

### 2b. Supercritical methane heat transfer and deterioration (HTD)

| Source | Content | Access |
|---|---|---|
| **Haemisch, Suslov & Oschwald 2019**, *J. Propuls. Power* 35(4):819–826, doi:10.2514/1.B37394 | Hot-fire test, four channel shapes. Threshold (q/G)_tr = 2.4 (43.2e-6 p_in + 31.4) U/L_HG in J/kg with p in Pa; more than 98 % of points sorted correctly, not for high aspect ratio | full |
| Urbano & Nasuti 2013, *J. Thermophys. Heat Transf.* 27(2):298–308, doi:10.2514/1.T4001 | Onset of deterioration in light hydrocarbons | listing |
| Pizzarelli 2016, *Numer. Heat Transf. A* 69(3):242–264, doi:10.1080/10407782.2015.1080575 | Methane correlation including deteriorated conditions | listing |
| Shokri & Ebrahimi 2019, *Appl. Therm. Eng.* 147:216–230, doi:10.1016/j.applthermaleng.2018.10.042 | Rectangular-channel correction, below 10 % error at 6–12 MPa per listing | listing |
| Pizzarelli 2018, *Int. Commun. Heat Mass Transf.* 95:132–138 | Review of HTD in rocket cooling | listing |
| Yao et al. 2025, *Appl. Therm. Eng.* 258:124572, doi:10.1016/j.applthermaleng.2024.124572 | Review | listing |

All thresholds are for smooth, open channels. We found none for a lattice-filled channel.

### 2c. Regeneratively cooled chambers with measured data

| Source | Chamber | Usable for R3? | Access |
|---|---|---|---|
| **Haemisch et al. 2019 (chosen)** | CuCrZr, LOX/LNG, methane-cooled, 80 mm × 200 mm cylindrical segment, 30–53 bar chamber, 58–121 bar coolant, 9–15 MW/m² | **Yes**, see section 4 | full |
| Wadel & Meyer 1996, NASA TM-107270 | 89 kN contoured, LH2-cooled OFHC copper, throat 66 mm, nine rib thermocouples | Runner-up: has a throat, but channel dimensions are incomplete and data are only plotted | full |
| NASA/TM-1998-206313 | Analytical companion with channel tables | Supports the runner-up | full |
| Votta et al. 2016, *Appl. Therm. Eng.* 101:61–70, doi:10.1016/j.applthermaleng.2015.12.019 | Methane-cooled channel test | Possible second case | listing |
| Waugh et al., SP2020+1 paper 219 | Printed CuCrZr, 25 mm throat, 70 mm chamber, up to 3 kN, 14–45 bar | Size and print reference, no wall-temperature profile | full |
| Cruz et al. 2025, doi:10.13009/EUCASS2025-537 | 15 kN LOX/LNG regen chamber, combustion efficiency 0.94–1.0 | Performance reference | full |
| Yatsuyanagi 2009, *Trans. JSASS* 52(177):180–187 | NAL 6 kN LOX/CH4 chamber, 3.1–5.2 MPa, O/F 2.2–5.0 | Size reference | full |

### 2d. CuCrZr

| Source | Content | Access |
|---|---|---|
| Zhang, Gaganidze & Gorley 2019 (EUROfusion handbook paper) | Temperature fits of E, yield and ultimate strength; LCF: Δε/2 [%] = 3.5286 N^−0.26199 (aged), 4.9741 N^−0.27269 (over-aged); test temperature below 500 °C has a marginal effect on life | full; **wrought material** |
| Waugh et al. (as above) | Channels print true to shape down to 0.5 mm, with a blockage and roughness risk; pressure drop significantly above the model; heat flux about 20 % above an empirical equation | full |
| LPBF conductivity after heat treatment | 314.3 ± 5.3, 326.5 and 370 ± 15 W/mK at room temperature; 283 W/mK at 600 °C | listing |
| LPBF strength | Yield 256 MPa at 600 °C (one listing); this is above the wrought fit, so treat with caution | listing |

**We found no low-cycle fatigue data for LPBF CuCrZr at temperature.** Fatigue lives in R6 will therefore rest on
wrought data and can only be used to rank designs, not to predict life.

## 3. Gap table and novelty

"Yes" = done; "part" = done in a different setting; "none found" = our searches returned nothing, which is not proof of absence;
"?" = the text we could access does not say.

| Topic | Gao 2025 | Fu 2026 | Methane-in-TPMS (Xiong, Ge) | TPMS correlations (Xu, Brambati) | Homogenized TPMS optimization (arXiv) | Milled-channel work | **VoxLat-R** |
|---|---|---|---|---|---|---|---|
| Lattice or TPMS in a regen jacket | Yes | Yes (BCC) | part (transpiration) | no | no | no | R6 |
| Graded lattice | Yes | ? | ? | no | part | no | R6–R8 |
| Turbulent TPMS f and Nu closures | ? | ? | ? | Yes, constant properties | ? | no | R4 |
| **Finite-gap error at N ≈ 0.5–3 cells, turbulent Re** | ? | ? | none found | none found | no, cells assumed small | not applicable | **R5** |
| **Homogenized closures with supercritical methane** | ? | ? | part (pore-scale, transpiration) | none found | none found | Yes, for open channels | **R4, R6** |
| **Deterioration in a lattice-filled channel** | ? | ? | ? | none found | none found | Yes, for open channels | flag in R6, check in R10 |
| Multi-objective optimization of a regen jacket | ? | ? | none found | none found | part (heat exchangers) | Yes (Deng 2026: NSGA-II, neural surrogate) | R8 |
| **… of a graded lattice, with Bayesian optimization** | ? | ? | none found | none found | none found | no | **R8** |
| Liner fatigue life in the lattice trade-off | ? | ? | none found | none found | none found | Yes | R6, R8 |
| Printable-geometry checks of the optimum | part | ? | ? | ? | ? | part | R9 |

**Novelty statement (provisional).** To our knowledge, no published study:
1. quantifies and corrects the finite-cell-count error of homogenized TPMS friction and heat transfer at turbulent
   Reynolds numbers in gaps of about 0.5–2.7 cells;
2. builds homogenized TPMS closures for a closed regenerative jacket with supercritical methane and tests them against
   constant-property correlations near the pseudo-critical point;
3. uses these corrected closures in a sample-efficient multi-objective optimization of a graded gyroid–diamond jacket,
   with coolant pressure drop, mass, hot-wall temperature and liner life as competing measures.

Item 1 is the strongest: three targeted searches found nothing, and it does not depend on what the two unread papers
say about design. We do **not** claim TPMS regen cooling, gradient TPMS regen cooling, or methane flow through TPMS as new.

## 4. Validation engine for Task R3

**Choice: Haemisch, Suslov & Oschwald 2019 (DLR bench P8).** Data: `haemisch2019_harcc.yaml` (geometry and Tables 2–7)
and `haemisch2019_wall_temperature.csv` (62 temperatures read from the vector figures). Loader: `load_haemisch2019()`.

Why this one:
- same coolant (methane) and liner alloy (CuCrZr) as our engine;
- geometry and boundary conditions are complete;
- heat flux is measured, so the coolant side is tested separately from Bartz;
- aspect ratios 1.7 to 30 and nine load points, with and without deterioration.

What it cannot validate: the gas-side model near a throat, and coolant curvature effects. The segment is a straight
cylinder. R2 needs its own check (published Bartz example), and TM-107270 is the fallback if a throat case is wanted.

Known inconsistencies in the source, kept visible in the data file:
- q/G reported for sector Q1 implies 3–21 % more flow than an equal four-way split, while the energy balance of case c1
  agrees with the equal split (0.2068 against 0.2075 kg/s). R3 should run both as bounds.
- Plotted axial positions (55/85/115/150–155 mm) differ slightly from Table 3 (52/85/119/152 mm).
- The Table 3 header prints "P1 P1 P3 P4"; it is read as P1–P4.

## 5. Reference engine: every number

### 5.1 Draft against final

| Item | Plan draft | Final | Basis |
|---|---|---|---|
| Propellants | LOX / CH4 | same | Plan |
| Thrust, sea level | 5 kN | same | Plan; between the 3 kN, 6 kN and 15 kN chambers in 2c |
| Chamber pressure | 25 bar | same | Inside the 14–45 bar range of the printed 3 kN chamber. With an 80 bar coolant inlet the methane side needs a pump or a high-pressure tank; feed system is out of scope |
| **Mixture ratio** | ~3.2 | **3.0** | CEA ideal sea-level Isp peaks at 3.0 (276.1 s against 275.3 s at 3.2), with 5 % more methane for cooling and a 41 K cooler flame |
| L* | ~1.0 m | 1.0 m | Plan range; not re-derived |
| Contraction ratio | 6–10 | 8 | Waugh 3 kN: 7.8; NAL 6 kN: 8.2 |
| Nozzle | Rao bell to ~1 bar | same | CEA area ratio 4.59 |
| Coolant path | full regen, counterflow | same | Plan |
| Coolant inlet temperature | ~120 K | 120 K | Plan; DLR tests ran at 135–144 K |
| **Coolant inlet pressure** | ~60 bar | **80 bar**, sweep 60/80/100 | Critical pressure is 45.99 bar. 60 bar leaves too little room for pressure drop, and DLR saw deterioration below about 70 bar already at q/G ≈ 2.4 kJ/kg. The c_p peak falls from 19.4 to 9.2 kJ/kgK |
| Minimum outlet pressure | – | 50 bar | **Assumed** margin above critical pressure |
| Liner material | CuCrZr, LPBF | same | Section 2d |
| Hot-wall limit | ~750 K | 750 K | 477 °C is inside the 460–500 °C ageing window, so strength falls with accumulated time. Short-life limit only |
| Liner thickness | 0.7–1.0 mm | 0.8 mm (0.7–1.0) | Printed 3 kN chamber used 1 mm; 0.8 mm costs about 68 K at the throat |
| Conductivity | – | 320 W/mK | Lower part of the 314–370 listing range; DLR measured 350 for wrought |
| Strength, E, fatigue | – | fits | Zhang et al. 2019, wrought, aged |
| Jacket gap | 1.5–4 mm | same | Plan |
| Relative density, blend | 0.25–0.55, 0–1 | same | Plan |
| **Cell size** | 1.0–3.0 mm | **1.5–3.0 mm** | See 5.3 |
| Minimum wall, pore | – | 0.35 mm, 0.5 mm | Motor-jacket limit; smallest true-to-shape channel in Waugh et al. |
| Outer wall | – | 1.5 mm | **Assumed**, checked in R6 |
| c* and nozzle efficiency | – | 0.95, 0.98 | **Assumed**; Cruz et al. report 0.94–1.0 combustion efficiency |
| Density, Poisson ratio | – | 8900 kg/m³, 0.33 | **Assumed**, typical values |

### 5.2 What the engine looks like (scoping estimates)

`scripts/rocket_r0_reference_check.py`: CEA plus Bartz with frozen transport properties at a fixed 700 K wall and simple
cones. Tasks R1–R3 replace these numbers.

| Quantity | Value |
|---|---|
| c* (ideal), chamber temperature | 1848 m/s, 3352 K |
| Isp at sea level, ideal / delivered | 276.1 s / 257.1 s |
| Total flow / methane flow | 1.983 / 0.496 kg/s |
| Throat / chamber / exit diameter | 42.1 / 119.1 / 90.3 mm |
| Throat heat transfer coefficient, heat flux | 11.8 kW/m²K, about 27 MW/m² |
| Heat load, coolant outlet temperature | about 530 kW, about 395 K |
| Pseudo-critical temperature at 60/80/100 bar | 199.5 / 210 / 218 K |

**Key risk.** At the throat q/G is 7.0 kJ/kg with a 1.5 mm gap and 19.7 kJ/kg with a 4 mm gap (ρ* = 0.4). The DLR tests
reached 3.2 kJ/kg, and their threshold at 80 bar is 2.3 kJ/kg for an open channel of aspect ratio 1.7. So the throat runs
well outside every deterioration correlation listed here. The lattice adds area and mixing, which should help, but nobody
has shown by how much. Consequences: keep the gap small near the throat, flag q/G in every R6 result, and make the
throat sector the R10 CFD case. The threshold is for the heated-perimeter definition of an open channel, so it is a
warning here and not a design limit.

### 5.3 Cell size and number of cells across the gap

Smallest cell with a 0.35 mm wall and a 0.5 mm pore (Task 1 morphology tables):

| ρ* | 0.25 | 0.40 | 0.55 |
|---|---|---|---|
| Gyroid | 1.29 mm | 1.00 mm | 1.21 mm |
| Diamond | 1.53 mm | 1.18 mm | 1.46 mm |

A 1.0 mm cell is therefore printable at best at one density. With L = 1.5–3.0 mm and a 1.5–4 mm gap, N = h/L runs from
**0.5 to 2.67**. The R5 plan covers N = 1–4. Either R5 adds N = 0.5 and 0.75, or the design space gets the rule h ≥ L.
Recommendation: include N = 0.75 in R5 and require h ≥ 0.75 L, because the throat wants a small gap.

## 6. Open items

1. Read the full texts of Gao et al. 2025 and Fu et al. 2026, then confirm or narrow section 3.
2. Verify every value marked "listing" before it is cited in a manuscript.
3. LPBF CuCrZr: temperature-dependent conductivity and any fatigue data (R6).
4. Print roughness: Waugh et al. saw a pressure drop significantly above their model, so R4 and R6 need a roughness allowance.
