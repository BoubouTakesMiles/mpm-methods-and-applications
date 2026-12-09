# Capstone final project

Open [index.html](index.html) to browse the project. The [report PDF](report/capstone-report.pdf) and [LaTeX source](report/main.tex) are unchanged copies of the current 100-page report.

## Organisation

- `experiments/applications`: seven real-world applications, in report order.
- `experiments/showcases`: sampling/transfer, solid motion, liquid motion, heat transport and phase change.
- `experiments/supporting_checks`: only the deformation/stress, unloaded-reference and plasticity/fragment evidence used in the appendices.
- `software/builds`: original executables used for those cases, with the source files they include. Shared builds are stored once.
- `software/implementation`: baseline source explained in the implementation section; no extra baseline simulation build.
- `software/graphics` and experiment `methods` folders: original setup, analysis and rendering code.
- `references`: available local papers cited in the report.
- `manifests`: file hashes, inclusion reasons and the mapping from historical report paths.

Each experiment has its own page. Main cases and supporting evidence are listed separately. Each case has `inputs`, immutable `raw` files, an original `record.json`, and a portable `replay.json`. Derived measurements and media remain separate from raw output. `catalog.json` is the machine-readable index.

## Run and build

The supplied native executables target Windows x64 and CUDA compute capability 8.9, as used on the RTX 4060 Laptop GPU. A compatible NVIDIA GPU and driver are required. CUDA runtime is linked statically. CUDA 12.6 and Visual Studio 2022 C++ Build Tools are needed only to rebuild. Python 3 is needed for the launch/check tools. NumPy is needed for point export; full historical analysis/rendering also uses SciPy, Matplotlib, Pillow and VTK/ParaView, as specified by the original records. Large development tool distributions are not copied into this package.

From this folder:

```powershell
python tools/run_case.py --list
python tools/run_case.py 01_braking_tank/unbaffled-v3 --dry-run
python tools/run_case.py 01_braking_tank/unbaffled-v3 --output reruns/tank-repeat
python tools/check_package.py
powershell -File tools/build.ps1 -Build solid_showcase -CudaRoot C:/path/to/CUDA/v12.6
```

The runner clears inherited `CAPSTONE_*` and `EXP2_*` variables and restores the recorded flags. It refuses to overwrite an output folder. Rebuilt executables go to a separate `rebuilt` folder; archived executables and raw evidence are never replaced. Pass `--executable rebuilt/solid_showcase/solver.exe` to use a rebuilt executable for a selected case. A repeat is a new run, not replacement report evidence. GPU floating-point accumulation can vary.

`tools/export_points.py` exports one saved particle frame to VTK PolyData using the recorded case layout. It supports standard 26-field, custom 37/38-field and thermal-battery 8-field outputs. Use `--help` for the required case and output arguments. The transfer-only and local derivative checks have their own CSV/matrix formats and are not passed through this exporter.

Historical scripts under `methods` and `software/graphics` are unchanged method records. Some contain old absolute paths or refer to omitted trials. Use the portable tools above for launching, building and basic particle export. Do not run an old all-trial setup script inside the final package. Historical commands and hashes are retained without rewriting them.

## Report and evidence

Only figures used by `main.tex` are included. The existing Tectonic executable and offline TeX bundle are supplied. `powershell -File tools/build_report.ps1` builds a separate PDF under `report/rebuild`; it does not replace the report. [The path map](manifests/report-path-map.md) resolves old folder names in the report.

The project starts from a particular modular MPM implementation and shows its basic behaviours and limits. It is not a calibrated simulator for every problem. Preserve the liquid-filling failure, fixed thermal-battery particles and temperature overshoots, and the incomplete unbraced bridge run in any future interpretation.

Some supporting runs are called “pilot” or “control” in the original records. They are included only where the report uses their evidence: mould charge reduction, thermal-battery sensitivity, glacier setup control, and appendix checks. Unselected trials, rain on sea, dropped land/floating-ice applications, rolling/crash-box work, obsolete builds and historical report drafts are excluded. Their originals remain outside this final package.

The report still contains author-review notes and some historical cross-references. Packaging does not resolve those editorial items or change scientific conclusions. See `manifests/validation.json` for the checks actually performed on this delivery.

ALLIED MASTERCOMPUTER

## Presentation addition — 2 December 2026

The user-requested [BOUBOU heated-floor introduction](experiments/applications/08_boubou_intro/index.html) retains a partial 9,950-particle result: saved frames through 1.3 s of a 5 s target. The run stopped at 1.3175 s; the user requested saving the partial result without continuation. Code, inputs, raw results, setup checks, measurements and media are retained. This is a presentation addition to the original report-only delivery. The report and original application evidence remain unchanged.

## Elastic bounce version — 2 December 2026

[BOUBOU elastic drop and bounce](experiments/applications/09_boubou_bounce/index.html) saves 2.45 s of the 9,950-particle version with no heat transfer. The user requested stopping before the original 5 s target. Code, inputs, raw results, actual time steps, measurements and video are included. The earlier partial melting result remains unchanged.

White-background BOUBOU surface videos were added on 7 December 2026. Open the melting and bounce experiment pages for the 1080p versions. The saved intervals remain 0–1.3 s and 0–2.45 s. All original simulation evidence and particle videos are retained; no simulation was rerun.

## Rolling O’s and bowling — 7 December 2026

[BOUBOU rolling and bowling](experiments/applications/10_boubou_playful/index.html) provides two user-approved prescribed animations (1.25 s and 2 s). They are presentation visuals, not successful MPM simulation results. The unsuccessful simulation checks, source, inputs and diagnostics remain separate.
