"""User-approved coupled solid contact; retain the failed original-contact run."""
from pathlib import Path
import shutil,json
r=Path(__file__).resolve().parent
src=r/'software';dst=r/'software-coupled';assert not dst.exists()
shutil.copytree(src/'source',dst/'source')
p=dst/'source/scene.cu';s=p.read_text();s=s.replace('bool bowling=std::string(argv[7])=="bowling";','bool bowling=std::string(argv[7])=="bowling";\n if(bowling)c.solidWallContact=true; // User-approved coupled grid contact, 7 December 2026.')
p.write_text(s)
for name in ['build.cmd','cuda-version.txt','gpu-version.txt']:
    if name=='build.cmd':(dst/name).write_text((src/name).read_text().replace(str(src),str(dst)))
    else:shutil.copy2(src/name,dst/name)
case=r/'cases/bowling-coupled-2s';assert not case.exists()
shutil.copytree(r/'cases/bowling-firm-2s/inputs',case/'inputs');(case/'raw').mkdir();(case/'derived').mkdir()
p=case/'inputs/scene.json';s=json.loads(p.read_text());s['solid_wall_contact']=True
s['contact_method']='User-approved existing coupled solid-wall contact mode. Ball and floor constraints are enforced together on the grid, with the particle sweep retained as a consistency guard. No restitution kick.'
p.write_text(json.dumps(s,indent=2));print(dst)
