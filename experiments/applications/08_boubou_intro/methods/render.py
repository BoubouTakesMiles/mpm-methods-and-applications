"""Render saved MPM particles; no animation is synthesized between states."""
from pathlib import Path
import argparse,json,subprocess
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk,vtk_to_numpy
from PIL import Image,ImageDraw,ImageFont
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('case');ap.add_argument('--preview',action='store_true');ap.add_argument('--ffmpeg')
args=ap.parse_args();case=ROOT/'cases'/args.case;raw=case/'raw';out=case/'derived';out.mkdir(exist_ok=True)
times=np.loadtxt(raw/'simulation.frames.csv',delimiter=',',skiprows=1,ndmin=2)
N=9950;fields=38;complete=(raw/'simulation.bin').stat().st_size//(N*fields*8)
times=times[:complete];data=np.memmap(raw/'simulation.bin',dtype='<f8',mode='r',shape=(complete,N,fields))
scene=json.loads((case/'inputs/scene.json').read_text());h=scene['particle_spacing_m']
initial=np.load(case/'inputs/initial-points.npz');labels=initial['labels']
ren=vtk.vtkRenderer();ren.SetBackground(.025,.035,.05)
win=vtk.vtkRenderWindow();win.SetOffScreenRendering(1);win.SetSize(1280,720);win.SetMultiSamples(0);win.AddRenderer(ren)
points=vtk.vtkPoints();cloud=vtk.vtkPolyData();cloud.SetPoints(points)
glyph=vtk.vtkSphereSource();glyph.SetRadius(.43*h);glyph.SetThetaResolution(12);glyph.SetPhiResolution(10)
mapper=vtk.vtkGlyph3DMapper();mapper.SetInputData(cloud);mapper.SetSourceConnection(glyph.GetOutputPort());mapper.ScalingOff();mapper.ScalarVisibilityOff()
actor=vtk.vtkActor();actor.SetMapper(mapper);prop=actor.GetProperty();prop.SetColor(.90,.46,.19)
prop.SetAmbient(.20);prop.SetDiffuse(.72);prop.SetSpecular(.30);prop.SetSpecularPower(40);ren.AddActor(actor)
floor=vtk.vtkPlaneSource();floor.SetOrigin(-1,.1875,0);floor.SetPoint1(2,.1875,0);floor.SetPoint2(-1,.1875,1.5);floor.SetXResolution(128);floor.Update()
fp=vtk_to_numpy(floor.GetOutput().GetPoints().GetData());blend=np.clip((fp[:,0]-.14)/.72,0,1)[:,None]
colors=((1-blend)*np.array([27,37,49])+blend*np.array([66,31,23])).astype(np.uint8)
floor.GetOutput().GetPointData().SetScalars(numpy_to_vtk(colors,deep=True,array_type=vtk.VTK_UNSIGNED_CHAR))
fm=vtk.vtkPolyDataMapper();fm.SetInputData(floor.GetOutput());fa=vtk.vtkActor();fa.SetMapper(fm);fa.GetProperty().SetAmbient(.35);fa.GetProperty().SetDiffuse(.65);ren.AddActor(fa)
if 'retaining_walls' in scene:
    # Visible lower sections of the mechanical retaining planes, including the full material height.
    wall_points=[[(.08,.1875,.25),(.92,.1875,.25),(.08,.35,.25)],[(.08,.1875,.75),(.92,.1875,.75),(.08,.35,.75)],[(.08,.1875,.25),(.08,.1875,.75),(.08,.35,.25)],[(.92,.1875,.25),(.92,.1875,.75),(.92,.35,.25)]]
    for origin,p1,p2 in wall_points:
        plane=vtk.vtkPlaneSource();plane.SetOrigin(*origin);plane.SetPoint1(*p1);plane.SetPoint2(*p2)
        wm=vtk.vtkPolyDataMapper();wm.SetInputConnection(plane.GetOutputPort());wa=vtk.vtkActor();wa.SetMapper(wm)
        wa.GetProperty().SetColor(.52,.61,.70);wa.GetProperty().SetOpacity(.10);ren.AddActor(wa)
        outline=vtk.vtkActor();outline.SetMapper(wm);outline.GetProperty().SetRepresentationToWireframe();outline.GetProperty().SetColor(.40,.50,.60);outline.GetProperty().SetOpacity(.4);ren.AddActor(outline)
ren.AutomaticLightCreationOff()
for pos,color,intensity in [((.1,.9,1.2),(1,.93,.85),1.2),((1,.7,.1),(.65,.8,1),1.5),((.6,.6,1.3),(1,.97,.92),.3)]:
    light=vtk.vtkLight();light.SetLightTypeToSceneLight();light.SetPosition(*pos);light.SetFocalPoint(.5,.23,.5);light.SetColor(*color);light.SetIntensity(intensity);ren.AddLight(light)
cam=ren.GetActiveCamera();cam.SetPosition(.66875,.4535473,1.8125);cam.SetFocalPoint(.5,.2385473,.5)
cam.SetViewUp(0,1,0);cam.ParallelProjectionOn();cam.SetParallelScale(.28 if 'retaining_walls' in scene else .235);cam.SetClippingRange(.1,5)
basic=vtk.vtkRenderStepsPass();ssao=vtk.vtkSSAOPass();ssao.SetDelegatePass(basic);ssao.SetRadius(.0125);ssao.SetBias(.001875);ssao.SetKernelSize(64);ssao.BlurOn();ren.SetPass(ssao);ren.UseFXAAOn()
cap=vtk.vtkWindowToImageFilter();cap.SetInput(win);cap.SetInputBufferTypeToRGB();cap.ReadFrontBufferOff()
font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',22)
frames=[len(times)-1] if args.preview else range(len(times));still_indices=set(np.argmin(abs(times[:,1]-t)) for t in np.linspace(0,times[-1,1],6))
movie_name='BOUBOU-melting-5s.mp4' if times[-1,1]>=5-1e-10 else 'BOUBOU-melting-partial.mp4'
encoder=None
if not args.preview and args.ffmpeg:
    encoder=subprocess.Popen([args.ffmpeg,'-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r','40','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out/movie_name)],stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=(out/'encoding.log').open('w'),creationflags=0x08000000)
posters=[]
for j in frames:
    state=np.asarray(data[j]);assert np.isfinite(state).all(),f'Nonfinite frame {j}'
    points.SetData(numpy_to_vtk(np.ascontiguousarray(state[:,:3]),deep=True));cloud.Modified();win.Render();cap.Modified();cap.Update()
    px=vtk_to_numpy(cap.GetOutput().GetPointData().GetScalars()).reshape(720,1280,3)[::-1].copy()
    if encoder:encoder.stdin.write(px.tobytes())
    if j in still_indices or args.preview:
        img=Image.fromarray(px);img.save(out/(f'frame-{times[j,1]:.3f}s.png'))
        annotated=img.copy();draw=ImageDraw.Draw(annotated)
        draw.text((28,26),f'BOUBOU | {N:,} material points | t = {times[j,1]:.3f} s',font=font,fill='#dde5ef')
        draw.text((28,674),f'Floor: {scene["floor_temperature"]["left_K"]} K (left) to {scene["floor_temperature"]["right_K"]} K (right) | melting point: 300 K',font=font,fill='#dde5ef')
        annotated.save(out/('preview.png' if args.preview else f'annotated-{times[j,1]:.3f}s.png'))
        posters.append(annotated.resize((640,360)))
    if j%25==0:print(f'rendered {j}/{len(times)-1}',flush=True)
if encoder:
    encoder.stdin.close();assert encoder.wait()==0
if not args.preview:
    sheet=Image.new('RGB',(1280,360*((len(posters)+1)//2)),'#0c121b')
    for i,img in enumerate(posters):sheet.paste(img,((i%2)*640,(i//2)*360))
    sheet.save(out/'sequence.png')
    summary={'particle_count':N,'saved_frames':len(times),'simulated_time_s':float(times[-1,1]),'all_saved_values_finite':bool(np.isfinite(data).all()),'rendering':'One sphere per saved material point; fixed display radius, no invented motion','video_fps':40,'video_frames':len(times),'video':movie_name}
    (out/'render-summary.json').write_text(json.dumps(summary,indent=2))
win.Finalize();print(str(out))
