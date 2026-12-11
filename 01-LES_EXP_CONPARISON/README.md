# les-exp-compare

Half/half comparison image of a burner flame: **LES on the left, experiment on the right**, on
the same physical (y, z) grid in mm. Every length (domain, z = 0, injector width) is taken from
the LES. The data start at z = 0 (chamber back plane). Below it, a drawing of the burner is shown
down to -10 mm, as in the experimental papers. It is placed and scaled with the LES injector.

The camera looks along x, z is the burner axis, and z = 0 is the flat face of the injector (chamber
back plane). Every setting is in a single TOML file.

## Installation

```bash
python -m venv ~/venvs/lesexp          # or conda / an existing environment
source ~/venvs/lesexp/bin/activate
cd les-exp-compare
pip install -e .                        # editable install: changes to src/ are used directly
pip install -e ".[test]" && pytest      # optional: tests
```

This installs two commands:

| command | what it does |
|---|---|
| `les-exp-compare` | comparison image (this package) |
| `los-average` | your `los_average.py`, unchanged (same options as before) |

The package uses `opencv-python-headless`, which needs no display and runs on clusters. If
`opencv-python` is already installed in the environment, keep only one of the two.

## Use

```bash
les-exp-compare --init parameters.toml        # SIMPLE template: paths, field, z = 0, domain, cmap
les-exp-compare --init-full parameters.toml   # FULL template: every setting, commented
# edit parameters.toml
les-exp-compare parameters.toml --calib-only    # check RESULTS/..._calib.png once per camera
les-exp-compare parameters.toml
```

**Several figures in one run.** `paths.experiment_file`, `les.field`, `figure.cmap`,
`figure.threshold_min` and `figure.threshold_max` can be lists, paired by position; a single value is used for every figure. For example:

```toml
experiment_folder = "../"
experiment_file   = ["OH-anchored.tif", "NH2-anchored.tif"]
field             = ["YOH", "YNH2"]          # in [les]
cmap              = ["hot", "inferno"]       # in [figure]
```

The output names are automatic: `<output_folder>/<image>_<field>[_abel][_log].png/.pdf/_data.h5`,
with `calib_<target>.png` for the calibration check. The calibration is done once. The LOS and CUT
files are computed once, in `LOS_SAVE/`, and reused by the next figures.

**Mole fractions.** With `les.fraction = "X"`, species fields (`YOH` → `XOH`) are shown as mole
fractions, computed at the mesh nodes from the mean mass fractions of every species of
`Average/`: X_k = (Y_k/W_k) / Σ_j (Y_j/W_j). The molar masses come from the formula (H, C, N, O,
Ar, He). Others can be given in `les.molar_masses`. With `"Y"` (default), the fields are shown as
in the solution.

Both templates are read the same way. Any setting of the full template can be added to a simple
file, and every missing setting keeps its default. Relative paths are relative to the TOML file.
If `figure.cmap = ""`, the colour map is asked for in the terminal.

## What it does

1. **Calibration** (once per camera, saved in `paths.calibration` and reused afterwards):
   - The checkerboard lattice is found in the image spectrum.
   - The corners are placed on the intensity saddle points and refined to sub-pixel by a local
     quadratic fit.
   - A homography board → pixel is fitted with RANSAC. It gives scale, rotation and perspective.
   - `board_squares = [27, 27]` makes the board centre exact. With `[]`, the size is estimated
     from the target, to ±1 square when the target edges are badly lit.
   - **z = 0 and the axis are placed with the mouse.** If the calibration file does not exist,
     or with `les-exp-compare --recalibrate parameters.toml`, a window opens on the target. There
     are three steps:
     1. Click on z = 0 (chamber back plane, bottom of the cylinder): a rough click on the
        whole image, then a precise click in a zoomed view (±3 mm).
     2. Click on the burner axis y = 0 in the same way, or press Enter to keep the board centre.
     3. In the check view with the 5 mm grid, Enter accepts and `r` redoes.
   - Without a screen (cluster), give `calibration.zc_mm` (height of the board centre above
     z = 0) or `z0_px`, and `y0_mm`, in the parameters instead. Or calibrate once on a machine
     with a screen and copy the `.json`.
   - Use one calibration file per camera. If the saved file was made with another target than
     `paths.target`, it is recomputed. If the experimental image does not have the size of the
     target, the run stops before the LES step.
2. **Experiment** (`[experiment]`): a .tif stack is averaged, and colour images are converted to
   luminance or to one channel. A background is subtracted if given, then the image is resampled
   on the grid. Experimental data are shown above `experiment.z_min` (0) only.
   The symmetry axis of the image is always printed, and `recenter = true` moves the axis onto
   it.
3. **LES** (`[les]`): your `los_average` computes, in a single mesh reading, two maps:
   - `LOS_SAVE/LOS_<solution>.h5`: the field averaged along x (line of sight, like the camera);
   - `LOS_SAVE/CUT_<solution>.h5`: the field on the plane x = 0 over the whole height, used below
     `geometry.z_cut`. An older CUT file that stops at z_cut is recomputed automatically.

   Both files contain every field of `Average/` (`les.los_fields = "all"`), integrated in the
   same pass. Put the LOS file in `paths.los_file` to skip the computation in later runs; the
   CUT file next to it is found automatically. Changing `les.field` then needs no new
   integration. With many fields on a large mesh, memory can be high (the terminal prints the
   size). In that case, give a list instead, e.g. `los_fields = ["HR", "YOH", "T"]`.
4. **Mode** (`[processing]`):
   - `los`: LES LOS map compared with the camera image.
   - `abel`: the same regularised Abel inversion (Tikhonov, `abel_reg`) is applied to both LOS
     maps. The fields must vanish at `r_max`.
5. **Domain and geometry** (`[domain]`, `[geometry]`): every length comes from the LES. A
   commented `z_min`, `z_max` or `r_max` takes the extent of the LES.
   - z = 0 is the chamber back plane on both halves. On the experiment it comes from the
     calibration (`zc_mm`). On the LES it is detected on the cut x = 0 (`les_z0 = "auto"`): it is
     the lowest z where the fluid fills the chamber. The LES is shifted accordingly, and the
     terminal prints the shift. If the back plane is known, give its z in the LES coordinates
     instead (e.g. `les_z0 = -2.0`).
   - Below z = 0, by default (`below = "drawing"`) the figure shows a drawing of the burner
     down to `domain.z_min` (-10 mm), as in the experimental papers. The data start at z = 0.
     The drawing is `burner_hylon.png` from the package, or `paths.burner`. It is placed
     automatically:
     - z = 0 is the first row of the plates (`burner.z0_row = "auto"`, or a row number).
       Parts of the burner above it, such as the injector lip, are drawn too, and the white
       background is transparent.
     - The centre of the injector body of the drawing (the part whose grey level differs from
       the plates) is put on the centre of the LES injector passage (`burner.center = "auto"`,
       or a y in mm). The terminal prints that centre; if the LES axis is not at y = 0, the
       drawing follows it. The experimental flame axis is printed too (`Exp. symmetry axis`);
       `experiment.recenter = true` moves the image onto it.
     - The width of that body is set to the width of the LES injector passage at the back plane
       (`burner.injector_width_mm = "auto"`, or a value in mm).
     - The drawing is extended to the edges of the figure if needed.
   - With `below = "les"`, the figure shows the LES inside the injector instead:
   - Above `z_cut` (0 mm), each half shows its own map.
   - Below `z_cut`, the line of sight would hide the lance and the walls of the injector. The
     LES half therefore shows the field on the plane x = 0 (`les_below = "cut"`), with all its
     values. Only the walls are blanked (`nan_color`). The colour reference is the maximum of
     that cut over the whole height (`below_norm = "same"`), so the injector and the flame are on
     the same physical scale. The experimental half shows the mirror image of that geometry,
     with the fluid in `fluid_color` (black).
   - Default `r_max`: the LES half width, cropped so that the experimental image covers every
     row up to the edges (no white strip on the sides).
6. **Colour scale** (`[figure]`):
   - `cmap` accepts the 132 continuous colour maps of ParaView 6 ("Cool to Warm", "Rainbow
     Uniform", "Black-Body Radiation", "Turbo", "Viridis", "Jet" ...), rebuilt in their
     ParaView colour space (RGB, Lab, HSV, diverging Msh, step). Any matplotlib name works too,
     and `_r` at the end reverses a map. The list is printed at the end of both parameter
     templates and by `les-exp-compare --list-cmaps`.
   - `log = true` gives a logarithmic scale from `log_min` to `vmax`. Values below `log_min` are
     shown at `log_min`, and only the walls stay in `nan_color`.
   - `threshold_min` / `threshold_max` hide values like a ParaView threshold (normalised
     units, both halves). Each is a value for every figure, or a list paired with the images,
     like `cmap`. For example, `threshold_min = [0.05, 0.1]` and `threshold_max = ["", 0.8]`.
     `""` means no bound. Hidden values are shown in `threshold_color` (default:
     `nan_color`). The older `threshold = 0.05` or `[min, max]` still applies to every figure
     when both are `""`.

Outputs (in `output_folder`): `<image>_<field>.png/.pdf`, `<image>_<field>_data.h5` and
`calib_<target>.png`. The data file holds
the normalised halves, the full maps, the cut and the fluid mask below `z_cut`, the calibration
and all the parameters.

## Layout

```
src/les_exp_compare/
  cli.py          command line, the 5 steps
  config.py       TOML reading, defaults, checks
  calibration.py  target detection, homography, calibration figure
  images.py       image reading
  processing.py   resampling, LOS (los_average), halves, Abel, normalisation
  figure.py       colour map choice, threshold, half/half figure
  colormaps.py    ParaView colour maps (paraview_colormaps.json, from ParaView 6)
  burner.py       burner drawing below z = 0 (placed with the LES lengths)
  burner_hylon.png  HYLON injector drawing
  los_average.py  your LOS script (unchanged)
  parameters_simple.toml   essential settings (--init)
  parameters_full.toml     every setting (--init-full)
tests/            Abel, calibration and parameter tests (pytest)
```
