# BOUBOU: rolling O’s and bowling

Open [index.html](index.html). The two final clips are **prescribed animations, not successful MPM simulations**. The user approved this change separately for rolling and bowling after the simulation setup attempts did not produce the requested motion.

Both clips use white backgrounds, continuous reconstructed surfaces and hidden walls. The geometry uses the original 9,950 material sample points. Each letter undergoes a rigid transform; no elastic material or contact equation is evaluated for the delivered animations. They are suitable as presentation visuals, not as evidence of simulated rolling or bowling.

## Rolling

`animations/rolling-rigid-1p25s`: 1.25 s, 51 saved states, 40 fps. The O’s start 0.12 m behind the other letters. They travel right at 0.14 m/s and rotate clockwise at 2.35454545 rad/s. Their centre height follows the rotating sampled outline above the floor. Other letters remain fixed. The nominal radius links translation and spin; this is not a no-slip dynamics prediction.

## Bowling

`animations/bowling-rigid-2s`: 2 s, 81 saved states, 40 fps. Six letters form triangular rows of 1, 2 and 3. The sphere has radius 0.06 m and starts at (0.5, 0.2475, 0.83) m. It moves at (0, 0, -0.44) m/s from 0.1 to 1.6 s. Letter fall times, directions, scatter and settling poses are explicit in `inputs/scene.json`. All six letters end lying down. The letter response is prescribed, not computed from impacts.

## Data and reproduction

`raw/animation.bin` stores generated states in the 38-field render format. It is not solver output. `animation.frames.csv` records times; `animation.transforms.csv` records prescribed transforms. Bowling also records the ball in `animation.objects.csv`. Each animation has its own input, record, summary, rendering parameters and video verification. Velocities in these files describe generated trajectories, not a momentum solve.

From this experiment directory, use new output folders:

```powershell
python methods/animate_rolling.py rolling-repeat --input-case cases/rolling-clear-lane-1p25s
python methods/animate_bowling.py bowling-repeat --input-case cases/bowling-firm-2s
pvpython --no-mpi methods/render.py rolling-repeat rolling-repeat/derived --kind rolling --ffmpeg C:/path/to/ffmpeg.exe
pvpython --no-mpi methods/render.py bowling-repeat bowling-repeat/derived --kind bowling --ffmpeg C:/path/to/ffmpeg.exe
```

Animation generation requires NumPy. Rendering requires VTK, NumPy, SciPy, Pillow and FFmpeg. The render uses a volume-weighted Gaussian density reconstruction at half a particle spacing, a fixed 0.32 isovalue and windowed-sinc smoothing. Exact settings and library versions are recorded beside each movie. There is no temporal interpolation. The last pose is displayed for one frame interval. No random sampling is used.

## Retained simulation attempts

- `rolling-2s`: soft elastic O’s flattened. AM stopped the check.
- `rolling-firm-1p25s`: firmer material held its shape but rocked and reversed. AM stopped the check.
- `rolling-clear-lane-1p25s`: a wider rear lane still reversed. AM stopped the check.
- `bowling-firm-2s`: the original contact sweep failed near 0.446 s, despite reduced steps. Last saved frame: 0.425 s.
- `bowling-coupled-2s`: the user-approved coupled solid-contact mode rejected steps of 0.0025, 0.00125 and 0.000625 s at time zero. AM stopped the exact solver process after repeated failures and slow retries. Initial frame only. `termination.json` explains why the raw status file predates termination.

The MPM attempts retain 9,950 particles, a 64-cell grid, no heat transfer, no plasticity, 99.5% FLIP/0.5% PIC, and a maximum 0.0025 s step with stability limits and retries. The first rolling trial uses shear modulus 5,000 Pa and bulk modulus 25,000 Pa. Later trials use the user-approved firmer values 50,000 Pa and 250,000 Pa. Density is 1,000 kg/m³. Floor y is 0.1875 m; retaining planes are x = 0.05/0.95 and z = 0.07/0.94 m. All letters share one mechanical field. These attempts are setup evidence, not final successful simulation results.

The original and coupled builds are `software/builds/boubou_playful` and `software/builds/boubou_playful_coupled` at project root. Each trial also retains its exact source and executable. Portable replay records are available through `tools/run_case.py`, but replaying them is expected to reproduce setup limitations. Do not treat them as the source of the delivered motion. Development setup scripts preserve their original paths; use the commands above for the final animations.

ALLIED MASTERCOMPUTER
