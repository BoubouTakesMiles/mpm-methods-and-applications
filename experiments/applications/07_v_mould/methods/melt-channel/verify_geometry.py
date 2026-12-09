from pathlib import Path
import json,numpy as np
R=Path(__file__).resolve().parent
p=json.loads((R/'protocol.json').read_text());g=p['channel']
depth=g['rim_y']-g['bottom_y'];slope=.75;flat=g['ramp_start_x']-g['x'][0]
# The end plane clips the V bottom. At ramp rise u the area is (depth^2-u^2)/slope.
# It does NOT translate the whole V profile upward, which would give (depth-u)^2/slope.
capacity=(flat*depth**2+2*depth**3/3)/slope
x=np.linspace(*g['x'],1001);z=np.linspace(*g['z'],1001)
floor=np.maximum(g['bottom_y']+.75*np.abs(z[None,:]-.5),g['bottom_y']+x[:,None]-g['ramp_start_x'])
numerical=float(np.trapezoid(np.trapezoid(np.maximum(0,g['rim_y']-floor),z,axis=1),x))
assert abs(numerical-capacity)/capacity<2e-6
record=dict(analytic_capacity_m3=capacity,numerical_capacity_m3=numerical,relative_integration_error=abs(numerical-capacity)/capacity,formula='(flat_length * depth^2 + (2/3) * depth^3) / V_slope',geometry='Exact intersection of the V-plane halfspaces and the oblique end plane used by the driver',correction='The initial calculation used one third of the full V area times ramp length; this clipped-floor geometry requires two thirds. All simulation inputs, trajectories and above-rim measurements are unchanged.',previous_capacity_m3=p.get('capacity_calculation_correction',{}).get('previous_capacity_m3',p['channel']['capacity_m3']))
p['channel']['capacity_m3']=capacity
p['initial_block']['capacity_fraction']=p['initial_block']['volume_m3']/capacity
p['smaller_revision']['capacity_fraction']=p['smaller_revision']['volume_m3']/capacity
p['smaller_revision']['reason']='The larger fill pilot retained about one quarter of its mass above the rim after cooling.'
p['capacity_calculation_correction']=record
(R/'protocol.json').write_text(json.dumps(p,indent=2));(R/'derived/geometry-verification.json').write_text(json.dumps(record,indent=2));print(json.dumps(record,indent=2))
