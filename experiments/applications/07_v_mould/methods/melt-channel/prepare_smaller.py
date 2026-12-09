from pathlib import Path
import numpy as np,json
R=Path(__file__).resolve().parent
p=np.loadtxt(R/'inputs/block.particles.txt')
# Keep length and width, remove the upper particle layer: 50.56% of cavity capacity.
p=p[p[:,1]<.4375]
target=R/'inputs/thin-block.particles.txt'
if target.exists():raise RuntimeError('Existing input is preserved')
np.savetxt(target,p,fmt='%.17g')
protocol=json.loads((R/'protocol.json').read_text())
protocol['smaller_revision']=dict(input=str(target),lower=[.265625,.40625,.390625],upper=[.671875,.4375,.609375],volume_m3=float(p[:,3].sum()),mass_kg=float(p[:,4].sum()),capacity_fraction=float(p[:,3].sum()/protocol['channel']['capacity_m3']),change='Same initial length and width; reduce thickness from 3 particle layers to 2',reason='The larger fill pilot retained about one quarter of its mass above the rim after cooling.',comparison='Melt-first and initially liquid at the identical smaller volume; same heat/hold/cool schedule and material laws')
(R/'protocol.json').write_text(json.dumps(protocol,indent=2))
print(json.dumps(protocol['smaller_revision'],indent=2))
