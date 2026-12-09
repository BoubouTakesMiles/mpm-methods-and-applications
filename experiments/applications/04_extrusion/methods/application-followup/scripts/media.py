"""Point and graphical GIFs of saved states and prescribed tool geometry."""
from pathlib import Path
import sys,json,importlib.util
import numpy as np
import PIL
import vtk
from vtk.util.numpy_support import vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont
from analyze import R,P,load
spec=importlib.util.spec_from_file_location('previous_media',R.parent/'showcase-revision/scripts/media.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
FONT=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',18)
SMALL=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',14)
TITLE={0:'Mould casting',1:'Continuous gravel approximation',2:'Piston extrusion',3:'Braking tank',4:'Rolling a solid slab'}
VAR={0:['Heating and cooling','No heat control'],1:['Low-stiffness solid','Viscous liquid'],2:['Viscosity 5 Pa s','Viscosity 50 Pa s'],3:['Open tank','Two internal baffles'],4:['Elastic','Plastic']}
COLOUR={0:(.85,.43,.12),1:(.64,.42,.20),2:(.18,.63,.43),3:(.12,.48,.86),4:(.92,.67,.30)}
BOUNDS={0:([.26,.235,.26],[.74,.58,.74]),1:([.06,.235,.10],[.94,.69,.90]),2:([.26,.235,.32],[.94,.52,.68]),3:([.15,.235,.38],[.85,.73,.62]),4:([.09,.235,.38],[.85,.52,.62])}

def stage(f,t):
 if f==0:return 'Heating' if t<3 else 'Cooling' if t<6 else 'Mould walls removed'
 if f==1:return 'Pile settling' if t<.4 else 'Scoop enters' if t<1.2 else 'Scoop lifts' if t<1.8 else 'Scoop withdraws' if t<2.6 else 'Released motion'
 if f==2:return 'Initial rest' if t<.2 else 'Piston advances' if t<2.2 else 'Piston stopped'
 if f==3:return 'Before braking' if t<.4 else 'Braking: 2 m/s2' if t<.9 else 'After braking'
 return 'Before pass' if t<.2 else 'Roller passes' if t<2.6 else 'Roller stopped'

def actor_from_source(source,colour,opacity=1):
 mapper=vtk.vtkPolyDataMapper();mapper.SetInputConnection(source.GetOutputPort())
 actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(*colour);actor.GetProperty().SetOpacity(opacity)
 return actor

def geometry_actor(o,low,high,family):
 kind=o['kind'];centre=np.array(o['center']);size=np.array(o['size'])
 if kind==0:
  axis=int(np.argmax(np.abs(o['normal'])));other=[i for i in range(3) if i!=axis]
  q0=np.array(low,dtype=float);q0[axis]=centre[axis];q1=q0.copy();q2=q0.copy();q1[other[0]]=high[other[0]];q2[other[1]]=high[other[1]]
  s=vtk.vtkPlaneSource();s.SetOrigin(*q0);s.SetPoint1(*q1);s.SetPoint2(*q2)
  a=actor_from_source(s,(.30,.39,.49),.06);a.GetProperty().EdgeVisibilityOn();a.GetProperty().SetEdgeColor(.35,.43,.52)
 elif kind==1:
  s=vtk.vtkCubeSource();s.SetCenter(*centre);s.SetXLength(size[0]*2);s.SetYLength(size[1]*2);s.SetZLength(size[2]*2)
  a=actor_from_source(s,(.38,.45,.53),.42 if family==1 else .28 if family==2 else .22 if family==0 else .50);a.GetProperty().EdgeVisibilityOn();a.GetProperty().SetEdgeColor(.22,.29,.37)
 else:
  s=vtk.vtkCylinderSource();s.SetRadius(size[0]);s.SetHeight(2*size[1]);s.SetResolution(64)
  a=actor_from_source(s,(.42,.49,.58),.80)
  if kind==4:a.RotateX(90)
  a.SetPosition(*centre)
 return a

def render(c,name):
 a,t,geom,status=load(name);family=c['family'];folder=R/'media'/name;folder.mkdir(exist_ok=True)
 if not np.isfinite(a).all():raise ValueError(name+' has nonfinite states')
 indices=np.unique(np.linspace(0,len(t)-1,min(121,len(t))).astype(int))
 low,high=np.array(BOUNDS[family][0]),np.array(BOUNDS[family][1]);centre=(low+high)/2;span=max(high-low)
 if family==2:low=np.array([.26,.235,.10]);high=np.array([.94,.52,.90]);centre=(low+high)/2;span=max(high-low)
 if family==1:
  low=np.minimum(low,a[:,:,:3].min((0,1))-.025);high=np.maximum(high,a[:,:,:3].max((0,1))+.025);centre=(low+high)/2;span=max(high-low)
 if family==4 and name.endswith('-retry1'):low=np.array([-.35,.235,.38]);high=np.array([.85,.52,.62]);centre=(low+high)/2;span=max(high-low)
 if family==0:low=np.array([.12,.235,.12]);high=np.array([.66,.69,.66]);centre=(low+high)/2;span=max(high-low)
 ren=vtk.vtkRenderer();ren.SetBackground(.95,.97,.99);ren.SetUseDepthPeeling(1)
 win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(760,520);win.SetMultiSamples(0);win.SetAlphaBitPlanes(1);win.AddRenderer(ren)
 if family==4:centre[1]=.32
 cam=ren.GetActiveCamera();cam.SetFocalPoint(*centre);cam.SetPosition(*(centre+span*np.array([1.05,.85,2.1])));cam.SetViewUp(0,1,0);cam.ParallelProjectionOn();cam.SetParallelScale(span*(.67 if family==0 else .62 if family==0 else .48 if family==4 else .52))
 floor_low=np.minimum(low,a[:,:,:3].min((0,1))-.03);floor_high=np.maximum(high,a[:,:,:3].max((0,1))+.03)
 floor=vtk.vtkPlaneSource();floor.SetOrigin(floor_low[0],.25,floor_low[2]);floor.SetPoint1(floor_high[0],.25,floor_low[2]);floor.SetPoint2(floor_low[0],.25,floor_high[2]);ren.AddActor(actor_from_source(floor,(.72,.76,.79),.45))
 h=float(np.cbrt(a[0,0,34]));complete=not status['error'] and status['completed_steps']==status['requested_steps']
 lut=vtk.vtkLookupTable();lut.SetRange(270,330);lut.SetNumberOfTableValues(256)
 for i in range(256):
  z=i/255;lut.SetTableValue(i,.16+.78*z,.42+.23*np.sin(np.pi*z),.91-.76*z,1)
 lut.Build()
 for style in ('points','surface'):
  images=[];actors=[]
  for j in indices:
   for actor in actors:ren.RemoveActor(actor)
   actors=[];f=np.asarray(a[j]);values=300+np.minimum(f[:,36],0)/100+np.maximum(f[:,36]-2000,0)/100
   for o in geom[j]['objects']:
    actor=geometry_actor(o,low,high,family);actors.append(actor);ren.AddActor(actor)
   if style=='points':
    p=old.poly(f[:,:3],values=values);mapper=vtk.vtkPointGaussianMapper();mapper.SetInputData(p);mapper.SetScaleFactor(h*.18);mapper.EmissiveOff()
    mapper.SetSplatShaderCode('//VTK::Color::Impl\n float dist=dot(offsetVCVSOutput.xy,offsetVCVSOutput.xy); if(dist>1.0){discard;} float z=sqrt(1.0-dist);ambientColor*=0.3+0.7*z;diffuseColor*=0.3+0.7*z;')
   else:
    p=old.solid_surface(f,a[0,:,:3],values) if family==4 else old.liquid_surface(f,values)
    normals=vtk.vtkPolyDataNormals();normals.SetInputData(p);normals.SetFeatureAngle(70);normals.Update();mapper=vtk.vtkPolyDataMapper();mapper.SetInputData(normals.GetOutput())
   actor=vtk.vtkActor();actor.SetMapper(mapper);actor.GetProperty().SetColor(*COLOUR[family]);actor.GetProperty().SetSpecular(.25);actor.GetProperty().SetSpecularPower(24)
   if family==0:mapper.SetLookupTable(lut);mapper.SetScalarRange(270,330)
   else:mapper.ScalarVisibilityOff()
   actors.append(actor);ren.AddActor(actor);ren.ResetCameraClippingRange();win.Render()
   capture=vtk.vtkWindowToImageFilter();capture.SetInput(win);capture.ReadFrontBufferOff();capture.Update()
   pixels=vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(520,760,-1)
   im=Image.fromarray(np.flipud(pixels).copy()).convert('RGB');d=ImageDraw.Draw(im)
   support=(' | sticking floor' if name.endswith('-retry2') else ' | free-slip floor') if family==4 else ''
   if family==0:support=' | compact cavity'
   d.rectangle((0,0,760,77),fill='#f2f7fc');heading=TITLE[family]+' | '+c['label']+support
   size=18;heading_font=FONT
   while d.textlength(heading,font=heading_font)>730 and size>11:size-=1;heading_font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',size)
   d.text((15,9),heading,font=heading_font,fill='#172f49')
   d.text((15,35),f'{style.capitalize()} view  |  t = {t[j]:.3f} s  |  '+('Stationary piston: gravity outflow' if family==2 and c.get('geometry')==3 else 'Liquid gravity control' if family==0 and c['variant']==2 else 'Fixed particles: heat only' if not c.get('mechanics',1) else stage(family,t[j])),font=SMALL,fill='#324f69')
   label='RUN STOPPED: last saved states only' if not complete else 'Camera fits the full trajectory; continuous material, not grains' if family==1 else 'Illustrative parameters; no material calibration'
   d.text((15,56),label,font=SMALL,fill='#a73525' if not complete else '#536779')
   d.rectangle((0,487,760,520),fill='#f2f7fc');d.text((15,495),'Saved material particles' if style=='points' else 'Graphical reconstruction; not an independently measured physical surface',font=SMALL,fill='#324f69')
   if family==0:
    d.rectangle((560,82,758,129),fill='#f2f7fc')
    for xx in range(120):
     rgb=lut.GetTableValue(round(xx/119*255));d.line((575+xx,90,575+xx,101),fill=tuple(round(v*255) for v in rgb[:3]))
    d.text((565,105),'270 K         300         330',font=SMALL,fill='#324f69')
    d.text((15,82),f'Liquid phase: {100*np.mean(f[:,35]):.0f}%',font=SMALL,fill='#324f69')
    d.text((15,103),f'Temperature: {values.min():.0f}-{values.max():.0f} K',font=SMALL,fill='#324f69')
   images.append(im)
  if len(images)==1:images.append(images[0].copy())
  duration=[max(35,round(6000/max(1,len(images)-1)))]*len(images);duration[-1]=1000
  images[0].save(folder/f'{style}.gif',save_all=True,append_images=images[1:],duration=duration,loop=0,optimize=False)
  for tag,k in [('initial',0),('middle',len(images)//2),('final',len(images)-1)]:images[k].save(folder/f'{style}-{tag}.png')
  if family==0:
   old_position=cam.GetPosition();old_focus=cam.GetFocalPoint();old_up=cam.GetViewUp();old_scale=cam.GetParallelScale()
   top_low=f[:,:3].min(0)-h;top_high=f[:,:3].max(0)+h;top_centre=(top_low+top_high)/2;top_span=max(top_high[0]-top_low[0],top_high[2]-top_low[2])
   cam.SetFocalPoint(top_centre[0],.25,top_centre[2]);cam.SetPosition(top_centre[0],.25+2*span,top_centre[2]);cam.SetViewUp(0,0,-1);cam.SetParallelScale(top_span*.65)
   ren.ResetCameraClippingRange();win.Render();capture=vtk.vtkWindowToImageFilter();capture.SetInput(win);capture.ReadFrontBufferOff();capture.Update()
   pixels=vtk_to_numpy(capture.GetOutput().GetPointData().GetScalars()).reshape(520,760,-1);im=Image.fromarray(np.flipud(pixels).copy()).convert('RGB');d=ImageDraw.Draw(im)
   d.rectangle((0,0,760,52),fill='#f2f7fc');d.text((15,9),TITLE[family]+' | final top view | '+style,font=FONT,fill='#172f49');d.text((15,32),f't = {t[-1]:.3f} s; walls removed if t >= 6 s',font=SMALL,fill='#324f69');im.save(folder/f'{style}-top.png')
   cam.SetPosition(*old_position);cam.SetFocalPoint(*old_focus);cam.SetViewUp(*old_up);cam.SetParallelScale(old_scale)
  for actor in actors:ren.RemoveActor(actor)
 win.Finalize()
 manifest=dict(view_version=4,case=name,source_frames=len(t),displayed_frames=len(indices),last_time_s=float(t[-1]),complete=complete,camera_centre=centre.tolist(),camera_span=float(span),surface='Rolling slab: shared corners reconstructed from x and Fe Fp. Other cases: occupancy isosurface at voxel h/2, Gaussian sigma .85, isovalue .35. Display only. No granular bodies are drawn.',time='About six seconds playback plus final hold. Each frame labels actual simulated time; playback is not real time.')
 (folder/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Rendered',name,flush=True)

if __name__=='__main__':
 (R/'environment-renderer.json').write_text(json.dumps(dict(python=sys.version,vtk=vtk.vtkVersion.GetVTKVersion(),numpy=np.__version__,pillow=PIL.__version__),indent=2))
 wanted=sys.argv[1:]
 for c in P['cases']:
  names=[c['id']]  # Each preserved attempt has its own protocol entry.
  for name in names:
   if wanted and name not in wanted:continue
   if not (R/'runs'/f'{name}.status.txt').exists():continue
   manifest=R/'media'/name/'manifest.json'
   required=4 if c['family'] in [1,2] else 0
   if manifest.exists() and json.loads(manifest.read_text()).get('view_version',0)>=required:continue
   render(c,name)
