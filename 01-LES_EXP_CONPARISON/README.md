# les-exp-compare

Half/half comparison image of a burner flame: **LES on the left, experiment on the right**, on
the same physical (y, z) grid in mm. The figure can go below z = 0: there the LES is shown inside
the injector, and the experimental half shows a drawing of the burner.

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
les-exp-compare --init parameters.toml      # commented template
# edit parameters.toml (paths, field, z range, colour map, burner...)
les-exp-compare parameters.toml --calib-only    # check RESULTS/..._calib.png once per camera
les-exp-compare parameters.toml
```

Relative paths in the TOML are relative to the TOML file. If `figure.cmap = ""`, the colour map
is asked for in the terminal.

## What it does

1. **Calibration** (`[calibration]`, saved in `paths.calibration` and reused afterwards):
   - The checkerboard lattice is found in the image spectrum.
   - The corners are placed on the intensity saddle points and refined to sub-pixel by a local
     quadratic fit.
   - A homography board → pixel is fitted with RANSAC. It gives scale, rotation and perspective.
   - The board centre is put on the burner axis (y = 0). z = 0 is set by `zc_mm`, the height of
     the board centre above z = 0, which is the same for every camera.
   - `board_squares = [27, 27]` makes the centre exact. With `[]`, the size is estimated from the
     target, to ±1 square when the target edges are badly lit.
2. **Experiment** (`[experiment]`): a .tif stack is averaged, and colour images are converted to
   luminance or to one channel. A background is subtracted if given, then the image is resampled
   on the grid. Experimental data are shown above `experiment.z_min` (0) only.
   The symmetry axis of the image is always printed, and `recenter = true` moves the axis onto
   it.
3. **LES** (`[les]`): your `los_average` integrates the field along x down to `domain.z_min`
   (inside the injector). It writes `LOS_<solution>.h5`; put that file in `paths.los_file` to
   skip the integration in later runs.
4. **Mode** (`[processing]`):
   - `los`: LES LOS map compared with the camera image.
   - `abel`: the same regularised Abel inversion (Tikhonov, `abel_reg`) is applied to both LOS
     maps. The fields must vanish at `r_max`.
5. **Burner** (`[burner]`): the drawing is a cut of the fluid domain (dark = fluid, as in
   `burner_hylon.png`). It is placed automatically: z = 0 at the bottom of the chamber, y = 0 at the
   centre of the injector. The scale comes from `injector_width_mm`, `chamber_width_mm` or
   `extent_mm`. Walls are drawn in `solid_color` and passages in `fluid_color`. With
   `extend = true`, the bottom of the drawing is repeated down to `domain.z_min`.

Outputs: `<output>.png/.pdf`, `<output>_calib.png`, and `<output>_data.h5`. The data file holds
the normalised halves, the full maps, the calibration and all the parameters.

## Layout

```
src/les_exp_compare/
  cli.py          command line, the 5 steps
  config.py       TOML reading, defaults, checks
  calibration.py  target detection, homography, calibration figure
  images.py       image reading
  processing.py   resampling, LOS (los_average), halves, Abel, normalisation
  burner.py       burner drawing
  figure.py       colour map, half/half figure
  los_average.py  your LOS script (unchanged)
  parameters_template.toml
tests/            Abel and calibration tests (pytest)
burner_hylon.png  HYLON burner drawing
```
