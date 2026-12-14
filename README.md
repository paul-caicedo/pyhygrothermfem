# pyhygrothermfem

Run THERM models without the THERM application. This package wraps
[HygroThermFEM](https://github.com/LBNL-ETA/HygroThermFEM), LBNL's open-source THERM
engine, for Python (the way pyWinCalc wraps WINDOW's engine). It reads a THERM 8 `.thmz`
file, meshes it if needed, solves it and writes the results back into the file in THERM's
own layout, so THERM, Fairyfly's `THMZResult` or any other THERM reader can open them.
The code is portable C++20 and Python, with a cibuildwheel set-up for Windows, macOS and
Linux, but so far it has only been built and tested on Windows with Python 3.15.

**Status:** a working prototype that is not maintained long-term. The aim is for LBNL,
or failing that Ladybug Tools, to take it on, so it is not published on PyPI.

It follows the plan Chris Mackey set out on the Ladybug Tools forum on 24 September 2026
for running Fairyfly without THERM 8:

| Step in that plan | Here |
|---|---|
| 1. Python wrapper around the engine | `pyhygrothermfem.MultiDomain` (pybind11 binding of the engine's model, solver, error estimator and cavity states) |
| 2. Mesh the Fairyfly geometry for the engine (instead of THERM's proprietary Simmetrix mesher) | `pyhygrothermfem.mesher`: conforming Delaunay meshing of the THMZ polygons, refined by the engine's error estimator until THERM's target is met |
| 3. Replace the function that runs a THMZ through THERM 8 | `pyhygrothermfem.run_thmz`: fairyfly-therm can call it where it now calls THERM 8 (see [Fairyfly](#fairyfly)) |

## Install

The core needs only numpy. It solves files that already hold a mesh (THERM's, or one you
write yourself). Meshing geometry-only files here needs scipy, which comes with the
`mesh` extra.

From the wheel on the [v0.2.0 release](https://github.com/paul-caicedo/pyhygrothermfem/releases/tag/v0.2.0)
(Windows, 64-bit, Python 3.15), with the mesher:

```
pip install "pyhygrothermfem-0.2.0-cp315-cp315-win_amd64.whl[mesh]"
```

Leave out `[mesh]` for the numpy-only core.

From source, a C++20 compiler and CMake are needed; the engine and its dependencies
(KeffCavity, Windows-CalcEngine, LBNLCPPCommon, Eigen) are fetched at the release tag
set in `CMakeLists.txt` (`v_1.0.80`):

```
pip install "pyhygrothermfem[mesh] @ git+https://github.com/paul-caicedo/pyhygrothermfem"
```

On Windows, `build.cmd setup` creates `.venv` and `build.cmd` builds and installs the
wheel with the Visual Studio toolset.

## Use

```python
from pyhygrothermfem import run_thmz

result = run_thmz('sill.thmz')               # solves and writes the results into the file
print(result.summary())
result.u_factor('Frame', 'Projected Y')      # W/m2-K
```

- A file that already holds a mesh (THERM saved it after a run) is solved on that mesh.
  `remesh=True` meshes the geometry here instead.
- A file with geometry only (as Fairyfly writes it) is meshed here (this needs the `mesh`
  extra) and refined by the engine's error estimator, using the file's mesh controls (mesh parameter, error target,
  maximum passes). `mesh_parameter`, `max_error` and `max_mesh_iterations` override them.
- `output='other.thmz'` writes a copy and leaves the input untouched.

Results of any solved file, THERM's or this package's:

```python
from pyhygrothermfem.thmz import read_results

case = read_results('sill.thmz')[0]
case.u_factors['Edge']['heat_flux']          # W/m
case.temperature_at([(250.0, -120.0)])       # C at points in model millimetres
```

Command line:

```
pyhygrothermfem run sill.thmz
pyhygrothermfem run wall.thmz -o solved.thmz --remesh --max-error 5
```

### Fairyfly

fairyfly-therm can call `run_thmz` where it now calls THERM 8. The results go into the
file in THERM's layout, so its `THMZResult` reads them unchanged. That glue belongs in
fairyfly-therm (AGPL-3.0). This package has no Fairyfly code or dependency, so it can
stay BSD-3.

### The engine itself

```python
from pyhygrothermfem import MultiDomain

d = MultiDomain()                         # thermal only
d.add_solid_material('concrete', 1.95, emissivity=0.9)
d.add_nodes(nodes_m, temperature=0.0)     # (n, 2) metres
d.add_elements(quads_1based, materials)   # triangles repeat their third node
d.add_bc_convection(n1, n2, -18.0, 26.0)
solution = d.steady_state()
```

## Validation

All run with HygroThermFEM v_1.0.80 (`pytest`, plus `pytest --runslow` for the jamb; the
meshing tests need scipy and are skipped without it).

| Case | Reference | Result |
|---|---|---|
| ISO 10211:2017 Annex C case 1 (2D, analytical), written as a THMZ by the tests, meshed here | 28 temperatures, ±0.1 K | all within 0.049 K |
| ISO 10211:2017 Annex C case 2 (aluminium-framed section), written as a THMZ by the tests, meshed here | 9 temperatures ±0.1 K; 9.5 ±0.1 W/m | within 0.06 K; 9.54 W/m |
| Two-layer wall | series resistances | exact |
| THERM sample sill, THERM's mesh | THERM 8 results | tags within 0.01 %, nodes within 0.004 K |
| THERM sample sill, meshed here | THERM 8 results | tags within 0.6 % |
| THERM cellular-shade sample (Radiance mode) | THERM 8 results | +0.08 %, nodes within 0.002 K |
| THERM 8.1 mullion jamb, 69 frame cavities, THERM's 87,000-node mesh | −5.0085 W/m | −4.973 W/m (−0.71 %) |
| Same, meshed here (3 passes, 7.1 % error estimate) | −5.0085 W/m | −4.975 W/m (−0.68 %) |

Two of these differences come from THERM, not from this package:

- **Mullion jamb.** The stored result is from a July 2026 THERM 8.1 build. Its frame
  cavities conduct up to twice what the current engine's ISO 15099 model gives them.
  With the conductivities THERM's own field implies, this package matches that field
  within 0.03 K and the tag within 0.03 %, so everything else (films, radiation
  enclosure, glazing, solids) agrees.
- **Sill, Condensation Resistance case, "Frame" tag (+9.1 %).** THERM reports that tag
  9 % below the sum of its own segment heat rates. This package reports the sum.

## Differences from THERM

- **Ventilated frame cavities** are solved as unventilated, with a warning. ISO 15099
  doubles their effective conductivity, but the engine does not take that option yet.
- **Automatic-enclosure surroundings** are black, as THERM's defaults are. An emissivity
  other than 1 is reported and not used.
- **Geometry-only files** get the U-factor case only. THERM also runs a Condensation
  Resistance case for models with a glazing system.
- **Steady-state thermal only** from `run_thmz`. Transient and moisture runs are open
  through `MultiDomain`.
- **JSON-layout `.thmz` files** are not read. Save them in THERM's XML layout.
- **Separate automatic enclosures stay separate.** Older Fairyfly files gave the exterior
  boundary automatic-enclosure radiation. THERM then joins it to the interior enclosure
  and closes both with one black surface at the interior temperature, so the exterior
  surface sees 26 °C: 1.97 W/m²K for Fairyfly's test wall, against 2.31 W/m²K
  physically. Re-solving THERM's own mesh reproduces THERM's 1.97 (with a warning).
  Meshing the model here gives 2.31. Current Fairyfly writes black-body radiation for
  exterior conditions, so new files are not affected.
- **The mesher is not Simmetrix.** Node counts and error estimates differ from THERM's;
  as the error target tightens both converge to the same answer.

## Engine notes

Found while wrapping v_1.0.80; worked around here:

- A thermal-only model keeps the moisture terms in the default physics options. In a
  gas cavity, the vapour-diffusion latent heat then acts as a source, about 3 % of the
  heat flow. The binding switches those terms off when moisture is off, as THERM's
  thermal runs do.
- A solid material built from empty property tables crashes. The binding builds
  materials through the name-only constructor and setters.
- Ventilated frame cavities: KeffCavity supports them, but the engine does not pass the
  flag.

## Licence

BSD 3-Clause (see `LICENSE`). Binary wheels contain HygroThermFEM and its dependencies
under their own licences (`LICENSE-HygroThermFEM.txt`). The THERM sample files in
`tests/assets` come from LBNL's LibraryFEMTherm under its licence
(`tests/assets/LICENSE-LibraryFEMTherm.txt`).
