# BOUBOU elastic bounce

Requested 2 December 2026: soft elastic letters lifted slightly above the floor, bounce, no heat transfer, initially a 5 s target. The user later chose the existing contact model and then requested stopping at the current time. The saved result ends at 2.45 s, after 6.3 minutes wall time. This was a requested stop, not a numerical failure. Open `index.html` for the result.

The retained case `soft-bounce-5s` keeps 9,950 particles. The initial lift is 0.06 m. Density is 1,000 kg/m³; shear modulus is 5,000 Pa; bulk modulus is 25,000 Pa. Gravity is 9.81 m/s². Plastic projection is explicitly bypassed in this separate build. The initial solid phase and enthalpy remain unchanged because the driver calls `step(dt, true, false)`. Conductivity and viscosity are zero. No restitution kicks, prescribed bouncing trajectories, or thermal solve are added. Rebounds lose amplitude and settle; the user chose to retain this contact model.

The mechanical grid has 64 cells per axis. Solid velocity transfer uses 99.5% FLIP and 0.5% PIC. The maximum step is 0.0025 s; the driver also limits each step to 80% of the solver's native speed limit and aligns output to 0.025 s intervals. A rejected step rolls particle state back and halves the step; every attempt is recorded. Solver time is explicitly kept consistent with the variable step size. The unused thermal-grid allocation has 8 cells per axis.

The floor is y = 0.1875 m. The retaining planes are x = 0.08/0.92 m and z = 0.25/0.75 m. Their visible sections extend to y = 0.45 m. Sphere glyphs show saved material-point centres and are not physical grains. Rebound peaks in `derived/summary.json` are measured centre-height peaks with 0.002 m prominence, not an exact analytic bounce count.

`cases/soft-bounce-5s/inputs` holds the exact scene. `raw` holds binary frames, actual step sizes, diagnostics, retry records, and the source/executable snapshot. `derived` holds the movie, images, plots, and checks. Setup checks remain in their own case folders. Shared build source is in `../../../software/builds/boubou_bounce`.

From the project root:

```powershell
python tools/run_case.py 09_boubou_bounce/soft-bounce-5s --output reruns/boubou-bounce-repeat
powershell -File tools/build.ps1 -Build boubou_bounce -CudaRoot C:/path/to/CUDA/v12.6
```

Python analysis requires NumPy, SciPy, and Matplotlib. Rendering uses VTK, NumPy, Pillow, and FFmpeg. The original build command retains staging paths; the package build tool provides portable rebuilding. The preceding melting scene and report evidence are preserved.

ALLIED MASTERCOMPUTER

## White-background surface render — 7 December 2026

The main page now displays the derived `cases/soft-bounce-5s/derived/surface-white/BOUBOU-bounce-white-surface.mp4`. It uses all 99 saved frames through 2.45 s, at 1920 × 1080 and 40 fps. The original particle movie and all raw data remain unchanged. Retaining walls are hidden only in the rendering.

The surface is estimated from saved current volumes using a Gaussian density field and a fixed isovalue. It is a graphical reconstruction, not a new simulation or an exact material boundary. Detached fragments are retained. No new motion or time interpolation is added. The final saved frame is displayed for one frame interval.

From this experiment directory, render to a new destination with a Python environment containing VTK, NumPy, SciPy and Pillow:

```powershell
pvpython --no-mpi methods/render_surface_white.py cases/soft-bounce-5s derived-new-surface --kind bounce --ffmpeg C:/path/to/ffmpeg.exe
```

Exact rendering parameters, source hashes and verification are stored beside the movie. Earlier wall and sphere descriptions refer to the original particle rendering.

ALLIED MASTERCOMPUTER
