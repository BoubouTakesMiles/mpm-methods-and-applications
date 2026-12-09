# Report path map

The report is copied unchanged. Its paths identify historical records. Use this table for their locations in the final package. Only selected cases are copied, even when the historical directory held more trials.

| Name in the report / previous project | Final location |
|---|---|
| braking-cylinder | [Cylindrical braking tank](../experiments/applications/01_braking_tank/index.html) |
| application-followup | [Gravel scooping](../experiments/applications/02_gravel_scoop/index.html) |
| glacier-undercutting | [Glacier undercutting](../experiments/applications/03_glacier_undercutting/index.html) |
| application-followup | [Extrusion and viscosity](../experiments/applications/04_extrusion/index.html) |
| bridge-supports | [Bridge supports and diagonal bracing](../experiments/applications/05_bridge_supports/index.html) |
| exergy-battery | [Phase-change thermal battery and exergy](../experiments/applications/06_thermal_battery/index.html) |
| melt-channel | [Melting and cooling in a V-shaped mould](../experiments/applications/07_v_mould/index.html) |
| particle-transfer-characterization | [Material sampling and transfer checks](../experiments/showcases/01_sampling_and_transfer/index.html) |
| showcase-revision | [Solid rotation and elastic release](../experiments/showcases/02_solid_motion/index.html) |
| liquid-characterization, showcase-revision | [Liquid viscosity and contact](../experiments/showcases/03_liquid_motion/index.html) |
| thermal-characterization | [Heat transport](../experiments/showcases/04_heat_transport/index.html) |
| melting-characterization | [Melting and cooling](../experiments/showcases/05_phase_change/index.html) |
| deformation-stress-characterization | [Deformation, stress and derivatives](../experiments/supporting_checks/01_deformation_and_stress/index.html) |
| solid-recovery-characterization | [Unloaded solid reference](../experiments/supporting_checks/02_unloaded_reference/index.html) |
| plastic-fragment-characterization | [Plasticity and fragment images](../experiments/supporting_checks/03_plasticity_and_fragments/index.html) |

Implementation: `software/implementation`. Graphics: `software/graphics`. Compiled solvers and their exact source dependencies: `software/builds`.

## Presentation addition — outside the report

`boubou-intro/simulation-20261202` → [experiments/applications/08_boubou_intro](../experiments/applications/08_boubou_intro/index.html). Added 2 December 2026 at the user’s request; no report path or report text was changed.

`boubou-intro/bounce-20261202` → [BOUBOU elastic bounce](../experiments/applications/09_boubou_bounce/index.html). Presentation-only addition; no report text or figures were changed.

BOUBOU presentation-only surface renders (7 December 2026): `experiments/applications/08_boubou_intro/cases/tray-gradient-5s/derived/surface-white/` and `experiments/applications/09_boubou_bounce/cases/soft-bounce-5s/derived/surface-white/`. Renderer source is `methods/render_surface_white.py` in each experiment. These additions do not change report assets.

`boubou-intro/playful-20261207` → `experiments/applications/10_boubou_playful`. Presentation-only prescribed animations and separately retained MPM setup attempts. Report assets unchanged.
