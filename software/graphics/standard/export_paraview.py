"""Export complete MPM4 particle sequences; run with ParaView's pvpython."""
from pathlib import Path
import argparse, datetime, hashlib, json, time
import xml.etree.ElementTree as ET
import numpy as np
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData, vtkCellArray
from vtkmodules.vtkIOXML import vtkXMLPolyDataWriter, vtkXMLPolyDataReader
from vtkmodules.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray, vtk_to_numpy

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def export(run):
    start = time.perf_counter()
    meta = json.loads((run/'run.json').read_text())
    if meta.get('input_format') != 'MPM4':
        raise ValueError('This exporter requires complete native MPM4 output.')
    prefix = meta.get('native_prefix', 'simulation')
    report_path = run/(prefix+'.json')
    report = json.loads(report_path.read_text())
    source = run/meta.get('native_input', 'input.txt')
    if digest(source) != meta.get('initial_sha256', meta.get('input_sha256')):
        raise ValueError('Saved input hash differs from run record.')
    n, steps, stride, dt = (report[k] for k in ('particles','steps','stride','dt'))
    if steps % stride or steps != meta['planned_steps']:
        raise ValueError('Incomplete run or nonuniform output sampling.')
    frames = steps//stride+1
    paths = [source, report_path, run/(prefix+'.bin'), run/(prefix+'.phase.bin')]
    raw_hashes = {p.name:digest(p) for p in paths}
    for p, width in [(paths[2],26),(paths[3],4)]:
        if p.stat().st_size != frames*n*width*8:
            raise ValueError('Incomplete output: '+str(p))
    state = np.memmap(paths[2], dtype='<f8', mode='r', shape=(frames,n,26))
    phase = np.memmap(paths[3], dtype='<f8', mode='r', shape=(frames,n,4))
    lines = source.read_text().splitlines(); h = lines[0].split()
    cp, tm, latent = map(float,h[10:13])
    destination = run/'paraview'
    candidates = [destination] + sorted(run.glob('paraview-*'), reverse=True)
    for candidate in candidates:
        manifest = candidate/'manifest.json'
        if not manifest.exists():
            continue
        previous = json.loads(manifest.read_text())
        if previous.get('source_run') == str(run) and previous.get('raw_sha256') == raw_hashes and previous.get('exporter_sha256') == digest(Path(__file__)):
            if all((candidate/p).is_file() and digest(candidate/p)==v for p,v in previous['derived_sha256'].items()):
                print('PARAVIEW_STATE='+str(candidate/'view.pvsm'),flush=True)
                return
    if destination.exists():
        destination = run/('paraview-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))
    destination.mkdir(); (destination/'frames').mkdir()
    collection = ET.Element('VTKFile',type='Collection',version='0.1',byte_order='LittleEndian')
    entries = ET.SubElement(collection,'Collection')
    original_solid = (state[0,:,25]<.5).astype(np.uint8)
    ids = np.arange(n,dtype=np.int64)
    verts = vtkCellArray()
    verts.SetData(numpy_to_vtkIdTypeArray(np.arange(n+1,dtype=np.int64),deep=True),numpy_to_vtkIdTypeArray(ids,deep=True))
    low,high = float('inf'),float('-inf')
    for frame in range(frames):
        s, p = state[frame], phase[frame]
        if not np.isfinite(s).all() or not np.isfinite(p).all() or (p[:,2]<=0).any():
            raise ValueError(f'Invalid values in frame {frame}; raw data retained.')
        if not np.array_equal(p[:,0],phase[0,:,0]):
            raise ValueError('Particle masses changed.')
        e = s[:,24]; temperature = tm+np.minimum(e,0)/cp+np.maximum(e-latent,0)/cp
        low=min(low,float(temperature.min())); high=max(high,float(temperature.max()))
        poly = vtkPolyData(); points = vtkPoints()
        points.SetData(numpy_to_vtk(np.ascontiguousarray(s[:,:3]),deep=True));poly.SetPoints(points);poly.SetVerts(verts)
        arrays = {'ParticleID':ids,'OriginalSolid':original_solid,
            'Velocity_m_s':s[:,3:6], 'Enthalpy_J_kg':e, 'Temperature_K':temperature,
            'MechanicalPhase':s[:,25].astype(np.uint8), 'LiquidFraction':p[:,3],
            'Mass_kg':p[:,0], 'ReferenceVolume_m3':p[:,1], 'Volume_m3':p[:,2],
            'VolumeRatio':p[:,2]/p[:,1], 'DisplayRadius_m':.5*np.cbrt(p[:,2])}
        for name, values in arrays.items():
            arr=numpy_to_vtk(np.ascontiguousarray(values),deep=True);arr.SetName(name);poly.GetPointData().AddArray(arr)
        path=destination/'frames'/f'particles-{frame:06d}.vtp'
        writer=vtkXMLPolyDataWriter();writer.SetFileName(str(path));writer.SetInputData(poly)
        writer.SetDataModeToAppended();writer.EncodeAppendedDataOff();writer.SetCompressorTypeToZLib()
        if writer.Write()!=1:raise RuntimeError('VTK write failed')
        reader=vtkXMLPolyDataReader();reader.SetFileName(str(path));reader.Update();loaded=reader.GetOutput()
        if loaded.GetNumberOfPoints()!=n or not np.array_equal(vtk_to_numpy(loaded.GetPoints().GetData()),s[:,:3]):raise ValueError('Position round trip failed')
        for name,values in arrays.items():
            if not np.array_equal(vtk_to_numpy(loaded.GetPointData().GetArray(name)),values):raise ValueError('Field round trip failed: '+name)
        ET.SubElement(entries,'DataSet',timestep=format(frame*stride*dt,'.17g'),group='',part='0',file=path.relative_to(destination).as_posix())
        if frame%50==0:print(f'Exported and verified {frame+1}/{frames} frames',flush=True)
    ET.ElementTree(collection).write(destination/'particles.pvd',encoding='utf-8',xml_declaration=True)
    from paraview.simple import PVDReader, GetAnimationScene, GetActiveViewOrCreate, Show, ColorBy, GetColorTransferFunction, GetScalarBar, SaveState, SaveScreenshot, Render, Box, SetActiveSource
    data=PVDReader(registrationName=run.name,FileName=str(destination/'particles.pvd'))
    scene=GetAnimationScene();scene.UpdateAnimationUsingDataTimeSteps()
    view=GetActiveViewOrCreate('RenderView');view.ViewSize=[1200,900]
    display=Show(data,view);display.Representation='Point Gaussian';display.GaussianRadius=float(.4*np.cbrt(phase[0,:,2]).min())
    ColorBy(display,('POINTS','MechanicalPhase'))
    lut=GetColorTransferFunction('MechanicalPhase');lut.RGBPoints=[0,.20,.48,.85,1,1,.48,.15];lut.RescaleTransferFunction(0,1)
    display.SetScalarBarVisibility(view,True);bar=GetScalarBar(lut,view);bar.Title='Mechanical phase';bar.ComponentTitle='0 solid / 1 liquid'
    # Only finite box supports are shown by default; infinite walls stay in input.txt.
    for i,line in enumerate(lines[n+2:]):
        v=list(map(float,line.split()))
        if int(v[0])==1:
            box=Box(registrationName=f'Support {i}');box.Center=v[2:5];box.XLength=2*v[5];box.YLength=2*v[6];box.ZLength=2*v[7]
            b=Show(box,view);b.DiffuseColor=[.45,.45,.45]
    bounds=np.array([state[0,:,:3].min(axis=0),state[0,:,:3].max(axis=0)])
    center=bounds.mean(axis=0);span=max(bounds[1]-bounds[0])
    view.CameraPosition=[float(center[0]),float(center[1]),float(center[2]+3*span)]
    view.CameraFocalPoint=center.tolist();view.CameraViewUp=[0,1,0];view.CameraParallelProjection=1;view.CameraParallelScale=float(span*.65)
    view.UseColorPaletteForBackground=0;view.Background=[.10,.12,.16]
    SetActiveSource(data)
    scene.AnimationTime=0;Render(view);SaveState(str(destination/'view.pvsm'))
    scene.AnimationTime=steps*dt;Render(view);SaveScreenshot(str(destination/'preview-final.png'),view,ImageResolution=[1200,900])
    assert all(digest(p)==raw_hashes[p.name] for p in paths)
    derived={p.relative_to(destination).as_posix():digest(p) for p in destination.rglob('*') if p.is_file()}
    manifest_data=dict(source_run=str(run),raw_sha256=raw_hashes,derived_sha256=derived,exporter_sha256=digest(Path(__file__)),frames=frames,particles=n,seconds=time.perf_counter()-start,temperature_range_K=[low,high],round_trip='All frames and exported fields compared exactly with source arrays',limitations='Particle sprites, not reconstructed surfaces. Fragment IDs are not in saved per-particle output and are not inferred. Default markers use fixed display radius, not physical geometry. No temporal interpolation added.')
    (destination/'manifest.json').write_text(json.dumps(manifest_data,indent=2))
    print('PARAVIEW_STATE='+str(destination/'view.pvsm'),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('run',type=Path)
    export(parser.parse_args().run.resolve())
