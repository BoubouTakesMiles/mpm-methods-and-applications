"""Offline point and reconstructed-surface views; never used for measurements."""
from pathlib import Path
import sys,json,itertools
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont
R=Path(__file__).resolve().parents[1];W=R.parent;OUT=R/'media';OUT.mkdir(exist_ok=True)
FONT=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',17)
SMALL=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',13)

def load_case(prefix,fields):
 status=dict(l.split('=',1) for l in prefix.with_suffix('.status.txt').read_text().splitlines())
 assert not status['error'],status
 meta=np.loadtxt(prefix.with_suffix('.frames.csv'),delimiter=',',skiprows=1,ndmin=2)
 a=np.memmap(prefix.with_suffix('.bin'),dtype='<f8',mode='r').reshape(len(meta),int(status['particles']),fields)
 return a,meta[:,2] if meta.shape[1]>2 else meta[:,1]

def items():
 cases=json.loads((R/'protocol.json').read_text())['cases']
 for c in cases:
  if not (R/'runs'/f"{c['id']}.status.txt").exists():continue
  a,t=load_case(R/'runs'/c['id'],c['fields'])
  yield c['id'],a,t,dict(kind='solid' if c['family']!='viscosity' else 'fluid',field='speed',range=(0,1 if c['family']=='rotation' else 3),floor=.25 if c['family']=='viscosity' else None)
 for name in ('wall-oblique','liquid-solid'):
  a,t=load_case(W/'liquid-characterization/runs'/name,38)
  yield name,a,t,dict(kind='fluid',field='phase',range=(0,1),floor=.25 if name=='wall-oblique' else None)
 for name in ('front-grid','front-pair','release-grid','release-pair'):
  a,t=load_case(W/'melting-characterization/runs'/name,38)
  yield 'melting-'+name,a,t,dict(kind='heat' if name.startswith('front') else 'fluid',field='fraction',range=(0,1),floor=.46875 if name.startswith('release') else None)
 for variant in ('grid','pair'):
  for family,tag in [('slab',f'1B-{variant}-n8-g32-dt0.01-j0'),('two-particle',f'1A-{variant}-r1-dt0.02-k100')]:
   d=W/'thermal-characterization/runs'/tag;m=json.loads((d/'run.json').read_text());raw=np.memmap(d/'simulation.bin',dtype='<f8',mode='r').reshape(-1,m['n'],26)
   a=np.zeros((len(raw),m['n'],38));a[:,:,:24]=raw[:,:,:24];a[:,:,33]=m['mass'];a[:,:,34]=m['h']**3;a[:,:,35]=raw[:,:,25];a[:,:,36]=raw[:,:,24]
   t=np.arange(len(a))*m['stride']*m['dt']
   yield family+'-'+variant,a,t,dict(kind='heat' if family=='slab' else 'pair',field='temperature',range=(255,265),floor=None)
 for n in (4,8,12):
  a=np.zeros((1,n**3,38));x=np.array(list(itertools.product(*[.4375+(np.arange(n)+.5)*.125/n]*3)));a[0,:,:3]=x;a[0,:,6:15]=np.eye(3).ravel();a[0,:,15:24]=np.eye(3).ravel();a[0,:,34]=(.125/n)**3
  yield f'representation-{n**3}',a,np.array([0.]),dict(kind='solid',field='sample',range=(0,1),floor=None,orbit=True)

def poly(points,faces=None,values=None):
 p=vtk.vtkPolyData();v=vtk.vtkPoints();v.SetData(numpy_to_vtk(np.asarray(points),deep=True));p.SetPoints(v)
 if faces is not None:
  cells=vtk.vtkCellArray()
  for face in faces:
   cells.InsertNextCell(len(face))
   for k in face:cells.InsertCellPoint(int(k))
  p.SetPolys(cells)
 if values is not None:p.GetPointData().SetScalars(numpy_to_vtk(np.asarray(values),deep=True))
 return p

def solid_surface(f,initial,values):
 dims=[len(np.unique(initial[:,i])) for i in range(3)];nx,ny,nz=dims
 if np.prod(dims)!=len(f):return None
 corner=np.zeros((nx+1,ny+1,nz+1,3));weight=np.zeros((nx+1,ny+1,nz+1));val=weight.copy()
 F=(f[:,6:15].reshape(-1,3,3)@f[:,15:24].reshape(-1,3,3));h=np.cbrt(f[:,34]);x=f[:,:3]
 for b in itertools.product((0,1),repeat=3):
  sl=tuple(slice(b[i],b[i]+dims[i]) for i in range(3));offset=(np.array(b)-.5)[None,:]*h[:,None]
  corner[sl]+=(x+np.einsum('nij,nj->ni',F,offset)).reshape(*dims,3);weight[sl]+=1;val[sl]+=values.reshape(*dims)
 corner/=weight[...,None];val/=weight
 ids=np.arange(weight.size).reshape(weight.shape);faces=[]
 for axis in range(3):
  other=[i for i in range(3) if i!=axis]
  for side in (0,dims[axis]):
   for i in range(dims[other[0]]):
    for j in range(dims[other[1]]):
     face=[]
     for di,dj in ((0,0),(1,0),(1,1),(0,1)):
      q=[0,0,0];q[axis]=side;q[other[0]]=i+di;q[other[1]]=j+dj;face.append(ids[tuple(q)])
     faces.append(face)
 return poly(corner.reshape(-1,3),faces,val.ravel())

def liquid_surface(f,values):
 x=f[:,:3];h=np.median(np.cbrt(f[:,34]));dx=h/2;lo=x.min(0)-2*h;hi=x.max(0)+2*h;dims=np.ceil((hi-lo)/dx).astype(int)+1
 if np.prod(dims)>3000000:dx*=2;dims=np.ceil((hi-lo)/dx).astype(int)+1
 hist=np.zeros(dims);ind=np.rint((x-lo)/dx).astype(int);np.add.at(hist,tuple(ind.T),f[:,34]/dx**3)
 density=gaussian_filter(hist,.85);im=vtk.vtkImageData();im.SetDimensions(*map(int,dims));im.SetOrigin(*lo);im.SetSpacing(dx,dx,dx);im.GetPointData().SetScalars(numpy_to_vtk(density.ravel(order='F'),deep=True))
 contour=vtk.vtkFlyingEdges3D();contour.SetInputData(im);contour.SetValue(0,.35);contour.Update();p=vtk.vtkPolyData();p.DeepCopy(contour.GetOutput())
 if p.GetNumberOfPoints():
  points=vtk_to_numpy(p.GetPoints().GetData());_,ix=cKDTree(x).query(points);p.GetPointData().SetScalars(numpy_to_vtk(values[ix],deep=True))
 return p

def render(name,a,t,c):
 assert np.isfinite(a).all();folder=OUT/name;folder.mkdir(exist_ok=True)
 sample=bool(c.get('orbit'));indices=np.zeros(48,dtype=int) if sample else np.unique(np.linspace(0,len(a)-1,min(101,len(a))).astype(int))
 pos=a[:,:,:3];h=float(np.median(np.cbrt(a[0,:,34])));low=pos.min((0,1))-h;high=pos.max((0,1))+h;centre=(low+high)/2;span=max(high-low)
 if name.startswith('viscosity'):low=np.array([.22,.22,.22]);high=np.array([.78,.56,.78]);centre=(low+high)/2;span=.56
 if name.startswith(('rotation-','release-')):centre=np.array([.5,.5,.5]);span=.2;low=centre-.1;high=centre+.1
 if name.startswith('representation-'):centre=np.array([.5,.5,.5]);span=.16;low=centre-.08;high=centre+.08
 if name.startswith(('melting-','slab-')):centre=np.array([.5,.5,.5]);span=.3125;low=centre-np.array([.15625,.08,.06]);high=centre+np.array([.15625,.08,.06])
 ren=vtk.vtkRenderer();ren.SetBackground(.95,.97,.99);win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(640,460);win.AddRenderer(ren);win.SetMultiSamples(4)
 cam=ren.GetActiveCamera();cam.SetFocalPoint(*centre);cam.SetPosition(*(centre+span*np.array([1.6,1.05,1.9])));cam.SetViewUp(0,1,0);cam.ParallelProjectionOn();cam.SetParallelScale(span*.82)
 lut=vtk.vtkLookupTable();lut.SetNumberOfTableValues(256);lut.SetRange(*c['range'])
 for i in range(256):
  v=i/255;lut.SetTableValue(i,.12+.8*v,.32+.28*np.sin(np.pi*v),.85-.67*v,1)
 lut.Build();bar=vtk.vtkScalarBarActor();bar.SetLookupTable(lut);bar.SetTitle(dict(speed='Speed (m/s)',phase='Phase: solid 0 / liquid 1',fraction='Liquid fraction',temperature='Temperature (K)',sample='')[c['field']]);bar.SetNumberOfLabels(3);bar.SetPosition(.82,.12);bar.SetWidth(.12);bar.SetHeight(.55);bar.GetLabelTextProperty().SetColor(.15,.2,.3);bar.GetTitleTextProperty().SetColor(.15,.2,.3);bar.GetTitleTextProperty().SetFontSize(12)
 # Draw a fixed-size legend with PIL to avoid VTK label overlap in small panels.
 if c['floor'] is not None:
  floor=vtk.vtkPlaneSource();floor.SetOrigin(low[0],c['floor'],low[2]);floor.SetPoint1(high[0],c['floor'],low[2]);floor.SetPoint2(low[0],c['floor'],high[2]);mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(floor.GetOutputPort());act=vtk.vtkActor();act.SetMapper(mapper);act.GetProperty().SetColor(.65,.69,.73);act.GetProperty().SetOpacity(.3);ren.AddActor(act)
 manifest=dict(version=3,case=name,frames=len(indices),source_frames=len(a),time_start=float(t[0]),time_end=float(t[-1]),colour=c['field'],range=c['range'],camera_centre=centre.tolist(),camera_span=float(span),surface='Shared reconstructed corners from x and F for intact structured solids/heat slabs; Gaussian occupancy isosurface for fluids; spheres for two-particle illustration. Display only, not a measured interface.',smoothing='Fluid voxel h/2; Gaussian sigma0.85 voxels; occupancy isovalue0.35. Same settings for all viscosity cases.')
 for style in ('points','surface'):
  images=[];actor=None
  for k,j in enumerate(indices):
   f=np.asarray(a[j]);field=c['field'];values=np.linalg.norm(f[:,3:6],axis=1) if field=='speed' else f[:,35] if field=='phase' else np.clip(f[:,36]/2000,0,1) if field=='fraction' else 300+f[:,36]/100 if field=='temperature' else np.full(len(f),.15)
   if actor:ren.RemoveActor(actor)
   if style=='points' or c['kind']=='pair':
    p=poly(f[:,:3],values=values);mapper=vtk.vtkPointGaussianMapper();mapper.SetInputData(p);mapper.SetScaleFactor(h*(.14 if style=='points' else .48));mapper.EmissiveOff();mapper.SetSplatShaderCode('//VTK::Color::Impl\n float dist = dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy); if(dist>1.0){discard;} float z=sqrt(1.0-dist); ambientColor*=0.3+0.7*z; diffuseColor*=0.3+0.7*z;')
   else:
    p=solid_surface(f,a[0,:,:3],values) if c['kind'] in ('solid','heat') else liquid_surface(f,values)
    normals=vtk.vtkPolyDataNormals();normals.SetInputData(p);normals.SetFeatureAngle(60);normals.Update();mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(normals.GetOutput())
   mapper.SetLookupTable(lut);mapper.SetScalarRange(*c['range']);actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetSpecular(.22);actor.GetProperty().SetSpecularPower(25);ren.AddActor(actor)
   if sample:
    angle=2*np.pi*k/len(indices);cam.SetPosition(*(centre+span*np.array([2*np.cos(angle),1.1,2*np.sin(angle)])))
   ren.ResetCameraClippingRange();win.Render();capture=vtk.vtkWindowToImageFilter();capture.SetInput(win);capture.ReadFrontBufferOff();capture.Update();arr=vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(460,640,-1);im=Image.fromarray(np.flipud(arr).copy()).convert('RGB');draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,55),fill='#f2f7fc');draw.text((15,8),name.replace('-',' ')+' | '+style,font=FONT,fill='#172f49');draw.text((15,32),'Static sample; camera orbit' if sample else f'Simulation time: {t[j]:.4f} s',font=SMALL,fill='#324f69');draw.text((15,439),'Saved particle positions' if style=='points' else 'Display reconstruction; not the collision or pressure surface',font=SMALL,fill='#324f69')
   if field!='sample':
    draw.rectangle((530,85,639,410),fill='#f2f7fc');draw.text((535,92),dict(speed='Speed (m/s)',phase='Phase (0/1)',fraction='Liquid fraction',temperature='Temp. (K)')[field],font=SMALL,fill='#324f69')
    for yy in range(220):
     colour=lut.GetTableValue(round((1-yy/219)*255));draw.line((540,130+yy,557,130+yy),fill=tuple(int(v*255) for v in colour[:3]))
    for frac in (0,.5,1):draw.text((563,342-220*frac),f'{c["range"][0]+frac*(c["range"][1]-c["range"][0]):g}',font=SMALL,fill='#324f69')
   images.append(im)
  durations=[80]*len(images);durations[-1]=700
  images[0].save(folder/f'{style}.gif',save_all=True,append_images=images[1:],duration=durations,loop=0,optimize=False)
  for tag,k in [('initial',0),('middle',len(images)//2),('final',len(images)-1)]:images[k].save(folder/f'{style}-{tag}.png')
  if actor:ren.RemoveActor(actor)
 win.Finalize();(folder/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Rendered',name,flush=True)

if __name__=='__main__':
 wanted=sys.argv[1:]
 for name,a,t,c in items():
  if wanted and name not in wanted:continue
  if (OUT/name/'manifest.json').exists() and json.loads((OUT/name/'manifest.json').read_text()).get('version')==3:continue
  render(name,a,t,c)
