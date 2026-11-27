# photonhub

The Apache-2.0 Python SDK for PhotonHub, 3D FDTD for photonics, made by
LeapField. The pydantic models in
`photonhub.components` are the single source of truth for the simulation
JSON wire format; the published simulation schema is generated from them via
`python -m photonhub.schema emit`.

PhotonHub is in an invitation-only beta. Anyone can install this SDK to
build and check simulations, estimate their cost, solve modes and read
results. Running a
simulation needs the `phsolver` engine or a cloud account, and both come
with an invitation. There is no public signup. To request an invitation,
join the waitlist at [leapfield.ai](https://leapfield.ai/#request). Local
runs need a license, which `photonhub login` sets up. It renews itself while
you use the solver and allows offline runs for up to 30 days. Local runs are
free for education accounts, and for invited closed-test testers until their
invitation ends; other accounts start with a 30-day trial. Invitations come
with starter cloud credit.

## Install

Python 3.11 or newer is required. Check the version before creating `.venv`.
If Python is missing or the version is older than 3.11, install Python 3.11
or newer, open a new terminal, and check again. If `.venv` was created with an
older Python, delete it before trying again; creating it over the old directory
keeps the old interpreter. On macOS or Linux, run `rm -rf .venv`. On Windows,
run `rmdir /s /q .venv` in Command Prompt or
`Remove-Item -Recurse -Force .venv` in PowerShell. The `.venv` folder is
hidden in Finder because its name starts with a dot.

On macOS or Linux, check:

```sh
python3 --version
```

If the newer Python has a versioned name (for example `python3.12`), use that
name in the version check and environment command instead of `python3`.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install photonhub
```

For this published package, pip on an older Python reports
`No matching distribution found for photonhub`.

On Windows, in Command Prompt or PowerShell, check:

```bat
py -3 --version
```

If `py` is not found, install Python from python.org with its launcher.
`py -3 --version` must report 3.11 or newer.

```bat
py -3 -m venv .venv
```

Run Python as `.venv\Scripts\python.exe`, or activate the environment with
`.venv\Scripts\activate.bat` in Command Prompt or `.venv\Scripts\Activate.ps1`
in PowerShell (which the default script policy may refuse); the path form
always works.

```bat
.venv\Scripts\python.exe -m pip install photonhub
```

For later pip commands on Windows, use `.venv\Scripts\python.exe -m pip`.
Run `photonhub` as `.venv\Scripts\photonhub.exe` unless the environment is
activated.

That installs the full scripting client: build simulations, estimate cost
and read results, with no compiler. Running needs a local solver or a cloud
account, both by invitation. Sign in once for both:

```sh
photonhub login
```

The command shows a short code. Approve it in a browser on any device.

**Local** runs (`ph.run_local`) need the `phsolver` engine binary, which pip
does not ship. Signed in on an account with local solver access, install it:

```sh
photonhub install
```

It downloads the CPU-only solver for this computer over https and checks
it. It shows the solver's terms and asks you to accept them. Then it
installs the solver and activates its license. Off a terminal, such as in a
notebook, add `--accept-terms`. The command covers macOS 14 or later on
Apple Silicon, x86-64 Linux with glibc 2.28 or later, and Windows through
WSL. `photonhub upgrade` is the same command. Run it later to move the
client and the solver to the version your account is offered.

If you already have a solver archive, install it with
`photonhub install-solver --archive <file> --sha256 <digest>`, then run
`photonhub login`. The
[headless guide](https://leapfield.ai/docs/get-started/headless-solver/)
shows both routes.

A local run can contact the PhotonHub service to refresh the saved sign-in
and to activate or renew the solver license. That contact carries no
simulation inputs or results.

**Cloud GPU** runs
(`ph.cloud.run_quoted(sim, device=..., solver=..., max_usd=...)`) need a
beta account. After `photonhub login` they need no key. On a cluster or in
CI, set an SDK key instead. Without a local release solver, pass
`solver=` with the solver build your invitation gives, or the call stops
before any request. Pass `device=` as the
[cloud guide](https://leapfield.ai/docs/guides/cloud/) shows.

Optional extras: `photonhub[viz]` (interactive/3D plots), `[gds]` (GDSII
import/export), `[hdf5]` (HDF5 result export), `[replicate]`, `[notebook]`,
and the service extras below.

```python
import photonhub as ph

sim = ph.Simulation(
    size_um=(4.0, 4.0, 4.0),
    grid=ph.UniformMesh(dl_um=0.05),
    run=ph.RunSpec(run_time_s=8.0e-14),
    sources=[
        ph.PointDipole(
            center_um=(2.0, 2.0, 2.0),
            polarization="Ez",
            source_time=ph.GaussianPulse(freq0_hz=1.934e14, fwidth_hz=4.0e13),
        )
    ],
    monitors=[
        ph.TimeMonitor(name="probe", center_um=(3.0, 2.0, 2.0), fields=["Ez"]),
        ph.SnapshotMonitor(name="final", fields=["Ex", "Ey", "Ez"]),
    ],
)

data = ph.run_local(sim)        # finds phsolver, runs it, parses outputs
probe = data["probe"]           # xarray.DataArray, dims ('t', 'component')
```

Optional command-line services are kept out of the base SDK dependency set.
Install them with the environment activated:

```sh
python -m pip install "photonhub[mcp]"
photonhub-mcp                    # optionally pass a result directory to preload

python -m pip install "photonhub[server]"
photonhub-serve-viz              # local result/preview HTTP service (loopback, unauthenticated:
                                 # single-user machines only; --enable-notebook opts into code cells)
```

The `photonhub[app]` extra includes both service dependency sets plus the
desktop app's file-format integrations.

## Inspect settings and results in your browser

Keep defining and running simulations in Python, and use the local browser
viewer whenever you want to check a setup or explore a recorded result:

```sh
python -m pip install "photonhub[viewer]"
```

```python
ph.view(sim)                         # geometry, permittivity cuts, and settings
data = ph.run_local(sim, output_dir="runs/example")
ph.view(data)                        # recorded settings, fields, and spectra
ph.view("runs/example")              # reopen results in a later session
ph.view("simulation.sim.json")       # inspect a saved setup without running it
```

Each call opens your browser after the local service is ready and waits until
Ctrl-C. In a notebook or interactive Python session, use
`viewer = ph.view(sim, block=False)` to continue working, then `viewer.close()`
when finished. The viewer lasts as long as its Python process; closing its
browser tab does not stop the service. Combine `open_browser=False` with
`block=False` to get its local `viewer.url` without opening a tab.

The viewer shows a read-only snapshot. Change settings in your Python code and
call `ph.view` again to inspect the new setup. Inspection never starts a solver,
saves over your files, executes notebook cells, or submits a cloud job. Existing
results and settings can be inspected without a solver installed. The service
binds only to `127.0.0.1`; it is intended for your own local machine.

The published wheel and source archive include the compiled browser UI. No
desktop application or Node.js installation is needed to use them. Maintainers
building the SDK from source need npm; the build hook uses the locked
frontend dependencies and includes their license notices in both artifacts.
The browser UI is Apache-2.0; its license and bundled dependency notices are
included alongside the assets. The native solver and desktop shell have their
own terms.

To check an installed release on a clean machine, run:

```sh
python -m photonhub.viewer_smoke
```

This checks the installed UI files and the settings/results HTTP workflow,
including HDF5, read-only enforcement, and shutdown. It needs only the SDK's
`viewer` extra and no solver, source checkout, Node.js, or browser binary.
Opening a browser to check the rendered interface remains a separate step.

## See your simulation before you run it

Every `Simulation` plots itself: geometry, sources, monitors, PML, and the
**permittivity the solver actually meshes**, with matplotlib (built in; plotly
for 3D). `grid=True` overlays the mesh cell edges so you can check resolution:

```python
sim.plot(z=2.0)                   # scene cross-section through the source
sim.plot_index(z=2.0, grid=True)    # the permittivity the run sees + the mesh overlay
sim.plot_3d()                     # interactive 3D  (python -m pip install "photonhub[viz]")
```

## What you can do today

Shipped surface as of schema **v1.22.0-alpha.1** (a dispersive solver core
cross-checked against analytic references: multi-pole Lorentz + Drude ADE
with a fitted metals library (Au/Ag/Cu/Al) and PEC structures, with recorded
CPU↔GPU equivalence under the numerical contract's tolerances; plus full-vector mode
injection, GDS import (`ph.import_gds`), adjoint gradients, and silicon
photonic-circuit tools):

- **Ports and declarative setup:** `ph.Port` names a plane, a guide and a
  mode. `ph.Simulation(ports=..., source="in", wlens_um=...,
  domain=ph.Domain(...), mesh=ph.Mesh(...))` fits the box around your
  structures, builds the mesh, launches the driven port and records every
  port; `data.transmission("out")` and `data.reflection()` read them back as
  spectra. `symmetry=` reduces a symmetric device to the half the solver
  steps, and every view and readout shows the whole device.
- **Run a simulation:** `ph.run_local(sim)` (subprocess + file protocol),
  `ph.submit(sim)` and `ph.Batch(...)` for many sims in flight. The
  distributed solver archive runs on the CPU; GPU runs go through
  `ph.cloud`.
- **Know the cost first:** `sim.cost_estimate()` (or `ph.quote(sim)`)
  returns a dollar estimate
  from an overridable planning rate per cell and time step *before* you press run; the
  default is an estimator input, not a production billing commitment.
- **Geometry:** `Box`, `Sphere`, `Cylinder` (full, or an annular sector / ring
  via `inner_radius_um` + `angle_start_rad` / `angle_stop_rad`), and `Polygon` (an
  extruded polygon, e.g. a taper).
- **Sources:** `PointDipole`, `PlaneWave` (normal-incidence TF/SF; oblique
  via `Simulation.with_oblique_plane_wave` + Bloch boundaries, schema 1.18),
  the closed `TFSFBox` scattering box (single-run cross-sections with PML on
  all sides), and the `mode_launch` waveguide-mode builder that declared ports
  use, all driven by a `GaussianPulse` or a steady-state `CW` carrier. The
  `ModeSource` wire type remains for legacy scalar-mode compatibility.
- **Monitors:** `TimeMonitor`, `SnapshotMonitor`, `ProfileMonitor`,
  and `PowerMonitor`: fp64 DFT field and flux power. A DFT plane may carry the
  optional `ModePort` authoring recipe; the engine strictly validates and then
  ignores that metadata while recording the same raw fields, and result
  post-processing performs the requested modal projection. Workbench keeps one
  shared wavelength sweep across ports; port planes/windows stay outside
  PML/absorber cells; and preflight requires one downstream driven port linked
  to the first wire-order normalization source with no other active excitation,
  so an unevaluable S-column is rejected before the time-domain run.
- **Component library:** `ph.library.straight / bend / taper / crossing /
  coupler / ring`: each returns a `Component` (structures + ports) in ~one line.
- **Material library:** `ph.materials`: 20 literature materials (Si, SiO2,
  Si3N4, GaAs, InP, Ge, LiNbO3, sapphire, AlN, TiO2, MgF2, CaF2, PMMA, ...)
  with cited dispersion data and validity ranges. `Si.medium(1.55)` freezes
  the index at one wavelength; `Si.medium(band_um=(1.5, 1.6))` least-squares
  fits the engine's single Lorentz pole over the band (Courant-safe pole
  placement; it warns when the fitted index is off by more than 1e-3).
  Bring measured ellipsometry data
  via `materials.Material.from_nk_data(...)`.
- **Mode-resolved transmission by hand:** the `photonhub.analysis` pipeline
  that declared ports build for you, `solve_yee_mode` → `mode_launch` →
  `mode_monitor` → `transmission(out, in, data)`, returns `{freq_hz: T}`. Use
  `solve_yee_mode_bank` / `solve_modes_by_freq` for a broadband launch and readout;
  the legacy `ModeSolver` / `mode_source` path remains for scalar and adjoint
  compatibility. Full complex multiport S-matrices:
  `analysis.smatrix` (`SPort` + `assemble_smatrix`, one run per driven port,
  a multi-port S-parameter driver).
- **Meshing:** `UniformMesh`, or `GradedMesh` + `auto_mesh` for a
  cells-per-λ graded mesh; `MeshOverride` (a per-structure mesh override) forces
  a target spacing inside a geometry regardless of material:
  `sim.with_mesh_overrides(MeshOverride(geometry=Box(...), dl_um=(0.02,0.02,None)))`.
  Graded meshes run on CPU, single GPU, and multi-GPU with PML/absorber,
  dispersive media, DFT/flux monitors, and plane-wave/mode sources. They
  reject the full-tensor subpixel methods (`tensor_full`, `contour_full`).
- **Mode solving:** the FDE plugins provide the lightweight semi-vectorial
  `ModeSolver` and the full-vector `VectorModeSolver`, including bent/leaky
  modes with complex `n_eff` and bend-loss readout.
- **Visualization:** `Simulation.plot` / `plot_index` (draws Box / Sphere /
  Cylinder / Polygon; `grid=True` overlays the mesh) / `plot_3d`,
  `RunResult.plot_field`, and the module-level `photonhub.viz.plot_mode`
  (FDE mode heatmap) and `photonhub.viz.plot_spectrum` (`T` vs λ).
- **Export:** HDF5 converter for the parsed results.
- **Correctness aids:** pydantic models reject structural errors at
  construction, the capability manifest catches client/engine drift, and
  `phsolver validate` is authoritative for grid/device constraints. Subpixel
  smoothing supports Box / Sphere / Cylinder / Polygon; non-dispersive scenes
  default to contour smoothing, while dispersive scenes default off unless the
  user opts in.

### Limits (today)

This is a **dispersive** solver core cross-checked against analytic references,
plus silicon photonic-circuit tools:

- Dispersion is **multi-pole ADE**: Lorentz + Drude poles per medium
  (metals/plasmonics; the single- and multi-pole/Drude scenes are in the
  recorded GPU equivalence inventory, dated 2026-08-27) on
  top of relative permittivity + Ohmic conductivity; a passivity-enforced
  pole fitter and anisotropic poles are still open. Explicit
  subpixel + Lorentz runs are supported and equivalence-tested, but the client
  keeps their construction default off and warns callers to use the stabilized
  PML profile.
- S-matrix assembly (`analysis.smatrix`) costs **one simulation per driven
  port**; there is no single-run multiport solve.
- Open issues and their workarounds are listed on the documentation site's
  [known limitations](https://leapfield.ai/docs/guides/known-limitations/)
  page.

Net: shapes go in and **mode-resolved transmission** comes out: declare ports
and read `data.transmission("out")`, or solve the eigenmode, inject it with
`mode_launch`, ratio two `mode_monitor` planes, and plot `T(λ)`; or assemble
the full S-matrix with `analysis.smatrix`.

## Learn more

- **[API documentation and guides](https://leapfield.ai/docs/)**: the reference for
  the supported simulation, analysis, cloud and visualization namespaces, plus
  install and quickstart guides.
- [PhotonHub product overview](https://leapfield.ai/#product)
- [Join the waitlist](https://leapfield.ai/#request); beta help at
  [beta@leapfield.ai](mailto:beta@leapfield.ai)
- [Examples](https://leapfield.ai/docs/examples/): executed device studies
  with their settings
