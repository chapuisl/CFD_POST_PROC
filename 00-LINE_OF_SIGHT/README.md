# los_average.py — line-of-sight integration of averaged AVBP solutions

Computes line-of-sight (LOS) maps along **x** of the averaged fields of AVBP solutions
(`Average/` group): for every point (y, z) of an image plane, the mean (or the integral) of
a field along the line x ∈ [x_min, x_max]. Typical use: compare LES results with
line-of-sight optical diagnostics (chemiluminescence, absorption, PLIF projections).

It works on any AVBP averaged solution, including the output of
`azimuthal_average_antares.py` (same `Average/` structure).

Dependencies: `numpy`, `h5py`, `joblib`, `matplotlib`. Antares is **not** needed.

---

## Method

1. **Mesh reading** (once, with h5py): `Coordinates/` and `Connectivity/` of the AVBP mesh.
   Only the cells crossing the window z ∈ [`Z_BOT`, `Z_TOP`] are kept. Prisms, pyramids and
   hexahedra are split into tetrahedra; the nodes are renumbered to the window.
2. **Lattice**: `NB_CUTS` planes x = const between x_min and x_max, and a regular (y, z)
   grid with spacing `GRID_RES`.
3. **Location + interpolation**: each lattice point is located in its tetrahedron
   (rasterisation of the cell bounding boxes, then barycentric test) and the fields are
   interpolated linearly (P1, the representation used by AVBP). This gives what the former
   plane cuts (`acut`) gave, without building any cut surface.
4. **LOS**, with N = `NB_CUTS`:

   | mode | formula | unit |
   |---|---|---|
   | mean (`INTEGRAL = False`) | φ_LOS(y, z) = 1/N · Σᵢ φ(xᵢ, y, z) | [φ] |
   | integral (`INTEGRAL = True`) | φ_LOS(y, z) = (x_max − x_min)/N · Σᵢ φ(xᵢ, y, z) | [φ·m] |

   Lattice points outside the fluid (walls, injectors, outside the chamber) contribute **0**
   and the sum is still divided by N (same convention as the former script). Grid points
   with no fluid at all on the line of sight are set to NaN.
5. **RMS fields** (`<name>_rms`) are computed at the mesh nodes before the integration:
   √max(⟨φ²⟩ − ⟨φ⟩², 0), using the second moment stored by AVBP
   (`T → T2`, `YNH3 → Y2NH3`, `u → u2`, `ksi → ksi2`, …).

### Why it is fast

- The mesh is read **once** (the former script re-read it in every worker).
- No cut surface and no 401 Antares interpolations: one vectorised pass over the lattice.
- Locating the lattice points does not depend on the solution, so **all the solutions and
  all the fields** are integrated in the same pass.
- The x planes are split into slabs processed in parallel (joblib, `N_SLABS_PER_CORE`
  slabs per core for load balancing). Candidate points are processed in cache-sized batches
  (`CHUNK`), with early rejection in the barycentric test.

Order of magnitude: 1.1 M tetrahedra, 22 M lattice points (401 × 201 × 276) → about 40 s on
one core, i.e. a few seconds on 13 cores. The cost scales with the number of lattice points
(≈ 10 candidate tests per point) plus a light pass over the cells of the window.

---

## Parameters (top of the script)

| parameter | default | meaning |
|---|---|---|
| `NB_CUTS` | 401 | number of x planes along the line of sight |
| `GRID_RES` | 0.2 | spacing of the (y, z) output grid [mm] |
| `Z_BOT`, `Z_TOP` | −5, 50 | z window [mm] |
| `X_MIN`, `X_MAX` | None | integration bounds [mm]; None = mesh extent in the window |
| `Y_MIN`, `Y_MAX` | None | image bounds [mm]; None = mesh extent in the window |
| `NUM_CORES` | 13 | parallel processes |
| `FIELDS` | `['YNH2','YOH','YNH']` | fields of `Average/`, `'all'`, or `<name>_rms` |
| `INTEGRAL` | False | mean (False) or integral (True) along x |
| `PATH2MESH` | `./mesh_to_adapt.h5` | AVBP mesh |
| `PATH2SOLUT` | `./sol_ave_azimuthal.h5` | one `.h5` file or a folder of `.h5` files |
| `OUT_DIR` | `./SAVE_LOS_average_results/` | output folder |
| `AVG_GROUP` | `Average` | HDF5 group of the averaged fields |
| `MISSING_ITERS` | `[]` | folder mode: only files whose name contains one of these |
| `PNG_CMAP`, `PNG_DPI` | `inferno`, 200 | PNG options |

Performance parameters (no need to change in general): `N_SLABS_PER_CORE`, `CHUNK`,
`READ_CHUNK`, `EPS_BARY`.

---

## Usage

```bash
python los_average.py                                  # parameters of the script
python los_average.py --list                           # fields of Average/ and possible RMS
python los_average.py --fields T YNH3 HR T_rms         # field selection
python los_average.py --fields all
python los_average.py --solution ./SOLUT/ --mesh ./mesh.h5 --out ./LOS/
python los_average.py --cores 32 --nb-cuts 801 --res 0.1
```

Command-line options override the parameters of the script:

| option | overrides |
|---|---|
| `--fields` | `FIELDS` |
| `--solution` | `PATH2SOLUT` |
| `--mesh` | `PATH2MESH` |
| `--out` | `OUT_DIR` |
| `--cores` | `NUM_CORES` |
| `--nb-cuts` | `NB_CUTS` |
| `--res` | `GRID_RES` [mm] |
| `--list` | prints the available fields and exits |

The requested fields are checked against every solution **before** the mesh is read, so a
typo stops the run immediately with the list of the available fields.

---

## Outputs

For each solution `<name>.h5`, in `OUT_DIR`:

- `LOS_<name>.h5`
  - `Coordinates/y`, `Coordinates/z` — grid axes [m]
  - `Fields/<field>` — LOS maps, shape (nz, ny, 1)
  - `Fields/fluid_fraction` — fraction of the line of sight that crosses fluid (1 = fluid
    everywhere along x; < 1 where walls or injectors cut the line)
  - attributes `nb_cuts`, `x_range` [m], `integral`
- `LOS_<name>.xmf` — open this one in ParaView (structured `3DCoRectMesh` grid in the plane
  x = (x_min + x_max)/2)
- `LOS_<name>_<field>.png` — one map per field in the (y, z) plane [mm]

---

## Terminal output

Five coloured steps, followed by a summary:

1. Reading the AVBP mesh (cells per type, cells and nodes kept in the z window)
2. Building the LOS lattice (ranges, number of planes and points)
3. Reading the averaged fields (fields per solution, RMS definitions, memory of the field array)
4. LOS integration (progress bar with ETA, fraction of the lattice in the fluid)
5. Writing outputs

Errors are printed in red on stderr and stop the run with exit code 1. Colours are switched
off when the output is redirected to a file or when `NO_COLOR` is set.

HDF5 file locking is disabled (`HDF5_USE_FILE_LOCKING=FALSE`) to avoid the
`unable to lock file, errno = 11` error on cluster file systems.

---

## Validation

Tested on synthetic AVBP-format meshes and solutions:

| case | result |
|---|---|
| linear fields, 1.1 M random tetrahedra | exact LOS (error 1e-6 on T ≈ 1000, float32 weights; 1e-12 on Y) |
| RMS with constant variance (T2 = T² + 25) | T_rms = 5 to 1e-13 |
| prism mesh (split into tetrahedra) | exact LOS, full coverage |
| solid rod inside the domain | `fluid_fraction` < 1 behind the rod, mean reduced accordingly |

---

## Notes and limitations

- **Memory**: the field array holds every requested field of every solution at the window
  nodes (`n_fields × n_solutions × n_nodes × 8 bytes`, printed in step 3). With
  `--fields all` (~85 fields) on a large mesh this can reach several GB; select fields or
  process the solutions in smaller groups.
- **Mesh format**: standard AVBP mesh layout is expected (`Coordinates/x|y|z`,
  `Connectivity/<type>->node`, 1-based). Boundary elements (`tri`, `qua`) are ignored.
- **Mixed meshes**: prisms, pyramids and hexahedra are split into tetrahedra independently;
  on non-conforming splits of shared quadrilateral faces, a few lattice points lying exactly
  in such a face may be missed (negligible). Pure tetrahedral meshes are not affected.
- **Field location**: fields must be at the mesh nodes (one value per node); otherwise the
  script stops with an explicit message.
- **Difference from the former Antares version**: the old script interpolated each cut onto
  the reference cut x = 0 with inverse-distance weighting, and its output was the
  triangulated cut. This version uses exact P1 interpolation and a regular (y, z) grid, so
  values close to steep gradients and walls can differ slightly (the new ones are more
  accurate).
