from pathlib import Path
import json
import numpy as np

p=Path(__file__).resolve().parent
d=p/'runs/unbraced-load300'
rec=json.loads((d/'run.json').read_text())
q=np.loadtxt(p/'inputs'/f'{rec["case"]}.particles.txt')
s=np.memmap(d/'simulation.bin',dtype='<f8',mode='r').reshape(-1,len(q),38)[-1]
dt=float(rec['arguments'][0]);lower=2/32;upper=(32-2.5)/32
predicted=s[:,:3]+dt*s[:,3:6]
near=np.flatnonzero(np.min(np.minimum(s[:,:3]-lower,upper-s[:,:3]),axis=1)<0.002)
out={
 'saved_state_bounds_m':{'min':s[:,:3].min(axis=0).tolist(),'max':s[:,:3].max(axis=0).tolist()},
 'valid_coordinate_interval_m':[lower,upper],
 'status':dict(line.split('=',1) for line in (d/'simulation.status.txt').read_text().splitlines()),
 'code_1_meaning':'Native prepare and particle-update kernels reject nonfinite positions, coordinates outside grid padding, or invalid grid stencils. This is not the CUDA allocation-error code.',
 'near_padding_particles':[dict(id=int(i),tag=int(q[i,5]),position=s[i,:3].tolist(),velocity=s[i,3:6].tolist(),constant_velocity_next_position=predicted[i].tolist()) for i in near],
 'inference_limit':'Constant-velocity next positions are a diagnostic extrapolation, not a simulated step. The rejected state and exact offending particle were not exported.'
}
(p/'derived/stop-diagnosis.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
