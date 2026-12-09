# BOUBOU heated-floor presentation intro

This addition was requested on 2 December 2026. It is separate from the unchanged report evidence.

The retained partial case is `tray-gradient-5s`: 9,950 particles, 53 complete saved frames through 1.3 s, and 16.4 minutes of runtime. The 5 s target was not completed. The solver reached 1.3175 s and stopped with state/stencil validation error 2. The user then requested stopping and saving the partial result. Open `index.html` for the movie, saved-frame sequence, measurements, and all run records.

## Scene and method

The six letter volumes use the approved 9,950-point sample, uniformly scaled by 0.125. Density is 1,000 kg/m³. The floor is at y = 0.1875 m. Its prescribed temperature increases linearly from 305 K at x = 0.14 m to 350 K at x = 0.86 m and is clamped outside that interval. The exposed material surfaces and retaining walls have no prescribed heat input.

The existing mould demonstration supplies the phase-change material: melting temperature 300 K, heat capacity 100 J/(kg K), latent heat 2,000 J/kg, conductivity 30 W/(m K), shear modulus 10,000 Pa, bulk modulus 50,000 Pa, and liquid viscosity 5 Pa s. The initial temperature is 290 K. Gravity is 9.81 m/s² downward. The mechanical and thermal grids each use 64 cells per axis. Thermal beta = 1 transfers enthalpy increments. The mechanical field choice matches the mould driver. These are demonstration parameters, not a calibrated copper model.

The floor-gradient extension is confined to this build. The baseline build remains unchanged. The retaining planes are x = 0.08/0.92 m and z = 0.25/0.75 m. Their visible lower sections cover the word height. The time step is 0.0025 s; 2,000 steps were requested, but only 527 completed. Frames were saved every 10 steps, through step 520. The movie shows these saved frames at 40 fps and is approximately 1.3 seconds long; it is not stretched to imply a completed 5 s simulation.

## Files and replay

- `cases/tray-gradient-5s/inputs`: exact particle input, labels, and scene parameters.
- `cases/tray-gradient-5s/raw`: immutable binary frames, diagnostics, console log, and source/executable snapshots.
- `cases/tray-gradient-5s/derived`: video, images, measured responses, and checks.
- `methods`: preparation, launch, analysis, rendering, and delivery scripts.
- `../../../software/builds/boubou_intro`: CUDA source snapshot, executable, and original build log.

From the project root, replay into a new directory:

```powershell
python tools/run_case.py 08_boubou_intro/tray-gradient-5s --output reruns/boubou-repeat
```

Use `tools/build.ps1 -Build boubou_intro -CudaRoot C:/path/to/CUDA/v12.6` to rebuild. The original build command is retained as a record; it contains its staging paths. Analysis and rendering use NumPy, Matplotlib, Pillow, and VTK; the renderer accepts `--ffmpeg` for MP4 encoding. Each sphere marks a saved material point. The display does not invent motion between states.

All runs remain in separate case folders. None completed the 5 s target. The saved partial states are finite and preserve all particle masses. Particle temperatures reach about 398 K despite the maximum prescribed floor temperature of 350 K; this numerical overshoot is retained and disclosed. Read the retained case's `derived/summary.json` for executed checks and limitations. Replay retains the requested 5 s arguments and may reproduce the original failure; it is not a repaired or adaptive solver.

ALLIED MASTERCOMPUTER

## White-background surface render — 7 December 2026

The main page now displays the derived `cases/tray-gradient-5s/derived/surface-white/BOUBOU-melting-white-surface.mp4`. It uses all 53 saved frames through 1.3 s, at 1920 × 1080 and 40 fps. The original particle movie and all raw data remain unchanged. Retaining walls are hidden only in the rendering.

The surface is estimated from saved current volumes using a Gaussian density field and a fixed isovalue. It is a graphical reconstruction, not a new simulation or an exact material boundary. Detached fragments are retained. No new motion or time interpolation is added. The final saved frame is displayed for one frame interval.

From this experiment directory, render to a new destination with a Python environment containing VTK, NumPy, SciPy and Pillow:

```powershell
pvpython --no-mpi methods/render_surface_white.py cases/tray-gradient-5s derived-new-surface --kind melting --ffmpeg C:/path/to/ffmpeg.exe
```

Exact rendering parameters, source hashes and verification are stored beside the movie. Earlier wall and sphere descriptions refer to the original particle rendering.

ALLIED MASTERCOMPUTER
