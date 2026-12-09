"""Export a single saved particle frame as ASCII VTK PolyData; no reconstruction."""
from pathlib import Path
import argparse,csv,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def load_frame(case_id,index):
    catalog=json.loads((ROOT/'catalog.json').read_text(encoding='utf-8'))
    c=next(c for c in catalog['cases'] if c['id']==case_id)
    fields=c['fields']
    if fields not in (8,26,37,38):raise ValueError('This check stores CSV/matrix data; use its own analysis method.')
    binary=next(ROOT/p for p in c['raw'] if Path(p).name==c['output_prefix']+'.bin')
    frames_path=binary.with_name(binary.stem+'.frames.csv')
    raw=np.memmap(binary,dtype='<f8',mode='r')
    if frames_path.exists():
        with frames_path.open(newline='') as f:frames=sum(1 for _ in csv.reader(f))-1
        if raw.size%(frames*fields):raise ValueError('Frame size mismatch')
        n=raw.size//(frames*fields)
    else:
        rec=json.loads((ROOT/c['original_record']).read_text(encoding='utf-8'))
        n=rec.get('n',rec.get('particle_count'))
        if not n:
            inp=(ROOT/c['inputs'][0]).read_text().split()
            assert inp[0].startswith('MPM')
            n=int(inp[1])
        if raw.size%(n*fields):raise ValueError('Particle count mismatch')
        frames=raw.size//(n*fields)
    arr=raw.reshape(frames,n,fields)[index]
    if not np.isfinite(arr).all():raise ValueError('Nonfinite saved values')
    return arr,c,frames
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('case');p.add_argument('--frame',type=int,default=-1)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();a,c,nframes=load_frame(args.case,args.frame)
    out=args.output.resolve()
    for d in ['experiments','report','software','manifests','tools']:
        if out.is_relative_to(ROOT/d):p.error('Export outside archived package folders')
    out.parent.mkdir(parents=True,exist_ok=True)
    def data(name,values,components=1,kind='Float64'):
        nums=' '.join(format(float(v),'.17g') if kind=='Float64' else str(int(v)) for v in np.asarray(values).ravel())
        return f'<DataArray type="{kind}" Name="{name}" NumberOfComponents="{components}" format="ascii">{nums}</DataArray>'
    fields=a.shape[1];attrs=[]
    if fields in (26,37,38):attrs.append(data('velocity',a[:,3:6],3))
    phase_index={8:6,26:25,37:35,38:35}[fields]
    enthalpy_index={8:5,26:24,37:36,38:36}[fields]
    attrs += [data('phase',a[:,phase_index]),data('enthalpy',a[:,enthalpy_index])]
    if fields in (37,38,8):attrs.append(data('mass',a[:,3 if fields==8 else 33]))
    n=len(a)
    xml='<?xml version="1.0"?><VTKFile type="PolyData" version="0.1" byte_order="LittleEndian"><PolyData>'
    xml+=f'<Piece NumberOfPoints="{n}" NumberOfVerts="{n}" NumberOfLines="0" NumberOfStrips="0" NumberOfPolys="0"><Points>'+data('position',a[:,:3],3)+'</Points><PointData>'+''.join(attrs)+'</PointData><Verts>'+data('connectivity',np.arange(n),kind='Int64')+data('offsets',np.arange(1,n+1),kind='Int64')+'</Verts></Piece></PolyData></VTKFile>'
    with out.open('x',encoding='utf-8') as f:f.write(xml)
    print(json.dumps({'case':c['id'],'frame':args.frame,'saved_frames':nframes,'particles':n,'fields':fields,'output':str(out)},indent=2))
if __name__=='__main__':main()
