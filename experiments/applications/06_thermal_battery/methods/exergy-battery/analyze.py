from pathlib import Path
import json,hashlib,platform,subprocess,sys
import numpy as np
R=Path(__file__).resolve().parent
PRIMARY=['moderate-refined','hotter-refined']
CP=1000.;LATENT=20000.;TM=300.;T0=290.;E0=CP*(T0-TM)
def thermal(e):
    t=TM+np.minimum(e,0)/CP+np.maximum(e-LATENT,0)/CP
    s=CP*np.log(np.minimum(t,TM)/T0)+np.clip(e,0,LATENT)/TM+CP*np.log(np.maximum(t,TM)/TM)
    return t,np.clip(e/LATENT,0,1),s,(e-E0)-T0*s
def load(name):
    d=R/'runs'/name;rec=json.loads((d/'run.json').read_text());q=np.loadtxt(rec['command'][1]);
    frames=np.genfromtxt(d/'simulation.frames.csv',delimiter=',',names=True)
    diag=np.genfromtxt(d/'simulation.steps.csv',delimiter=',',names=True)
    states=np.memmap(d/'simulation.bin',dtype='<f8',mode='r',shape=(len(frames),len(q),8))
    return rec,q,frames,diag,states
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
results={};checks={}
for d in sorted((R/'runs').iterdir()):
    if not (d/'simulation.status.txt').exists():continue
    name=d.name;rec,q,f,a,p=load(name);last=a[-1];wall=float(rec['command'][3]);m=q[:,4]
    t,lf,s,b=thermal(p[:,:,5]);energy=((p[:,:,5]-E0)*m).sum(axis=1);exergy=(b*m).sum(axis=1)
    ids=np.searchsorted(a['step'],f['step'])
    assert np.all(a['step'][ids]==f['step'])
    status=dict(line.split('=',1) for line in (d/'simulation.status.txt').read_text().splitlines())
    c=dict(exit_code=rec['exit_code'],solver_error=status['error'],all_finite=bool(np.isfinite(p).all() and all(np.isfinite(a[n]).all() for n in a.dtype.names)),
      mass_unchanged=bool(np.array_equal(p[:,:,3],np.broadcast_to(q[:,4],p[:,:,3].shape))),
      position_unchanged=bool(np.array_equal(p[:,:,:3],np.broadcast_to(q[:,:3],p[:,:,:3].shape))),
      volume_unchanged=bool(np.array_equal(p[:,:,4],np.broadcast_to(q[:,3],p[:,:,4].shape))),
      target_error_J=float(last['energy_added_J']-m.sum()*25000),
      max_energy_balance_error_J=float(abs(a['energy_residual_J']).max()),
      max_state_energy_recompute_difference_J=float(abs(energy-a['energy_added_J'][ids]).max()),
      max_state_exergy_recompute_difference_J=float(abs(exergy-a['exergy_stored_J'][ids]).max()),
      minimum_cumulative_entropy_generation_J_K=float(a['entropy_generated_J_K'].min()),
      minimum_step_entropy_generation_J_K=float(np.diff(a['entropy_generated_J_K']).min()),
      max_thermal_residual_ratio=float(np.max(a['thermal_residual'][1:]/a['thermal_target'][1:])),
      max_particle_temperature_K=float(a['T_max_K'].max()),temperature_overshoot_K=float(max(0,a['T_max_K'].max()-wall)))
    checks[name]=c
    results[name]=dict(wall_K=wall,dt_s=float(rec['command'][4]),thermal_grid=int(rec['command'][7]),particles=len(q),mass_kg=float(m.sum()),
      charging_s=float(last['time']),energy_kJ=float(last['energy_added_J']/1000),exergy_stored_kJ=float(last['exergy_stored_J']/1000),
      exergy_supplied_kJ=float(last['exergy_in_J']/1000),exergy_destroyed_kJ=float(last['exergy_destroyed_J']/1000),
      exergy_efficiency_percent=float(last['exergy_efficiency']*100),liquid_fraction_percent=float(last['liquid_fraction']*100),
      temperature_min_K=float(last['T_min_K']),temperature_mean_K=float(last['T_mean_K']),temperature_max_K=float(last['T_max_K']),
      runtime_s=rec['wall_seconds'],**{k:c[k] for k in ['temperature_overshoot_K','max_energy_balance_error_J']})
    assert c['exit_code']==0 and c['solver_error']=='' and c['all_finite']
    assert c['mass_unchanged'] and c['position_unchanged'] and c['volume_unchanged']
    assert abs(c['target_error_J'])<1e-5 and c['max_energy_balance_error_J']<1e-3
    assert c['max_state_energy_recompute_difference_J']<1e-5 and c['max_state_exergy_recompute_difference_J']<1e-5
    assert c['minimum_cumulative_entropy_generation_J_K']>=-1e-8 and c['max_thermal_residual_ratio']<=1.00001
    np.savetxt(R/'derived'/f'{name}-final-particles.csv',np.column_stack([p[-1,:,:6],t[-1],lf[-1],b[-1]]),delimiter=',',header='x_m,y_m,z_m,mass_kg,volume_m3,enthalpy_J_kg,temperature_K,liquid_fraction,thermal_exergy_J_kg',comments='')
moderate,hot=[results[n] for n in PRIMARY]
comparison=dict(primary=PRIMARY,charging_speed_ratio=moderate['charging_s']/hot['charging_s'],hotter_time_reduction_percent=100*(1-hot['charging_s']/moderate['charging_s']),
    destroyed_exergy_ratio=hot['exergy_destroyed_kJ']/moderate['exergy_destroyed_kJ'],
    efficiency_difference_percentage_points=hot['exergy_efficiency_percent']-moderate['exergy_efficiency_percent'])
sensitivity={}
for label,base,test in [('coarse moderate','moderate-half-dt','moderate-refined'),('coarse hotter','hotter-half-dt','hotter-refined'),('half dt moderate','moderate-refined','moderate-refined-half-dt'),('half dt hotter','hotter-refined','hotter-refined-half-dt')]:
    if test in results:
        a,b=results[base],results[test]
        sensitivity[label]=dict(base=base,test=test,charging_time_change_percent=100*(b['charging_s']/a['charging_s']-1),stored_exergy_change_percent=100*(b['exergy_stored_kJ']/a['exergy_stored_kJ']-1),destroyed_exergy_change_percent=100*(b['exergy_destroyed_kJ']/a['exergy_destroyed_kJ']-1),efficiency_change_percentage_points=b['exergy_efficiency_percent']-a['exergy_efficiency_percent'])
provenance=json.loads((R/'provenance.json').read_text())
reports={p:sha(Path(p))==v for p,v in provenance['reports_before'].items()}
assert all(reports.values())
summary=dict(primary=PRIMARY,comparison=comparison,results=results,sensitivity=sensitivity,limitations=[
 'Stationary particles: no natural convection, liquid rearrangement, mechanical work or electrical power generation.',
 'Illustrative material and conductivity: seconds are demonstration-model time, not a prediction for an actual PCM.',
 'Incremental grid-to-particle temperature transfer can overshoot the source temperature. These values are retained, not clipped.',
 'The exergy balance is a computed thermal diagnostic. Its destruction includes numerical entropy effects; it is not a validated physical loss measurement.',
 'Time-step sensitivity is small; grid and particle sensitivity remain. No spatial convergence claim.',
 'Equal stored energy yields different melt fractions and temperature fields; hotter heating does not provide the same final state.'])
(R/'derived'/'summary.json').write_text(json.dumps(summary,indent=2))
(R/'derived'/'verification.json').write_text(json.dumps(dict(cases=checks,reports_unchanged=reports),indent=2))
protocol=json.loads((R/'protocol.json').read_text());protocol.update(status='Executed and analysed',primary_cases=PRIMARY,primary_numerics=dict(thermal_grid=64,particles=8192,spacing_m=1/128,dt_s=.001,thermal_transfer_beta=1),case_registry=list(results),selection='Use the matched grid-and-particle refinement at 2 particles per grid cell per axis; preserve all coarse, mixed-resolution and half-step runs.')
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
text=['EXERGY: PHASE-CHANGE THERMAL BATTERY','Executed independent comparison; no report edits.','',
 'Same 25 x 12.5 x 12.5 cm capsule, 3.90625 kg, initially 290 K; melting point 300 K.',
 'Bottom plate at 320 K or 360 K, other faces adiabatic. Stationary conduction-only MPM thermal mode.',
 'Identical 97.65625 kJ thermal-energy increase; final step shortened to meet the target.',
 'Illustrative cp=1000 J/(kg K), latent heat=20000 J/kg, conductivity=3000 W/(m K).',
 'Main runs: 64 thermal cells per unit-domain axis, 8192 particles, dt=0.001 s, beta=1 (incremental thermal transfer).','']
for name in PRIMARY:text.extend([name,json.dumps(results[name],indent=2),''])
text.extend(['Comparison:',json.dumps(comparison,indent=2),'Sensitivity:',json.dumps(sensitivity,indent=2),'Limitations:',*summary['limitations'],'',
 'Accounting: T0=290 K. B=sum m[(e-e0)-T0(s-s0)]; Bin=(1-T0/Twall)Q; Bdestroyed=Bin-B.',
 'Entropy follows the same constant-cp enthalpy model, including latent entropy L/Tm.',
 'Source: NASA/TP-20205003644, section 4.2.1.1, printed pp.46-47, Eqs.7-8 and Table 1. Full text accessed 2026-11-26.',
 'https://www.nasa.gov/wp-content/uploads/2018/09/nasa_tp_20205003644_interactive2.pdf',
 'This source supports exergy accounting, not the chosen material parameters or simulated charging comparison.',
 'Source solver hashes and software recorded in provenance.json; commands and run-specific hashes in runs/*/run.json.',
 'Raw particle data and per-step diagnostics preserved. Derived outputs are separate. No random sampling.',
 'ALLIED MASTERCOMPUTER'])
(R/'RESULTS.txt').write_text('\n'.join(text),encoding='utf-8')
print(json.dumps(dict(comparison=comparison,primary={n:results[n] for n in PRIMARY},sensitivity=sensitivity,checks={n:checks[n] for n in PRIMARY}),indent=2))
