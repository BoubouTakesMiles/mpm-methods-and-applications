from pathlib import Path
import hashlib,json,platform,sys
import numpy as np
R=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
spacing=1/64
lower=np.array([.375,.25,.4375]);upper=np.array([.625,.375,.5625])
axes=[np.arange(a+spacing/2,b,spacing) for a,b in zip(lower,upper)]
xyz=np.array(np.meshgrid(*axes,indexing='ij')).reshape(3,-1).T
q=np.column_stack([xyz,np.full(len(xyz),spacing**3),np.full(len(xyz),1000*spacing**3)])
np.savetxt(R/'inputs'/'capsule.particles.txt',q,fmt='%.17g')
protocol=dict(purpose='Compare charging speed and thermal exergy for moderate and hotter walls; method-first demonstration',
 geometry=dict(lower_m=lower.tolist(),upper_m=upper.tolist(),heated_face='bottom y=0.25 m',other_boundaries='adiabatic',particle_count=len(q),mass_kg=float(q[:,4].sum()),spacing_m=spacing),
 model=dict(mode='existing heat-only MPM mode; stationary particles, no flow or mechanical work',source='melt-channel/snapshot/src, unchanged',thermal_grid=32,beta=1,cp_J_kg_K=1000,latent_J_kg=20000,melting_K=300,conductivity_W_m_K=3000,density_kg_m3=1000,initial_temperature_K=290,reference_environment_K=290,reference_volume='fixed',material='illustrative parameters; not a calibrated PCM'),
 comparison=dict(wall_temperatures_K=[320,360],target_energy_increase_J_kg=25000,endpoint='same increase in particle thermal energy; final step shortened to target',hold_s=0,notes='Same energy does not imply same melt fraction or exergy. Both final states are retained in the comparison.'),
 analysis=dict(entropy='cp*ln(T/T0) below melt; cp*ln(Tm/T0)+e/Tm in the latent interval; cp*ln(Tm/T0)+L/Tm+cp*ln(T/Tm) above melt',thermal_exergy='sum mass * ((e-e0)-T0*(s-s0)); fixed volume',heat_exergy='(1-T0/Twall) * cumulative boundary heat',destroyed='heat_exergy - stored_exergy; includes discretisation effects, not claimed wholly physical',checks=['boundary heat versus particle energy','thermal solver residual','nonnegative total entropy generation','time step and thermal grid sensitivity']),
 status='Preparation; executed cases recorded separately',randomness='None; regular deterministic lattice')
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
reports=[Path('C:/Users/Lenovo/Documents/ChatGPT/Capstone/report-draft/main.tex'),Path('C:/Users/Lenovo/Documents/ChatGPT/Capstone/output/pdf/capstone-report.pdf')]
provenance=dict(source_hashes={p.name:sha(p) for p in (R/'snapshot'/'src').iterdir() if p.is_file()},reports_before={str(p):sha(p) for p in reports if p.exists()},software=dict(python=sys.version,numpy=np.__version__,platform=platform.platform()))
(R/'provenance.json').write_text(json.dumps(provenance,indent=2))
print(json.dumps(protocol,indent=2))
