"""Open IndoorStereo.ttt via bytes to avoid Windows path encoding issues."""
import pathlib,sys,subprocess,time,socket
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from coppelia_remote_test import RemoteAPIClient,root
import numpy as np,json
from bench_motion import run
from bench_vision import predict
def listening():
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1',23000))==0
if listening():
    raise SystemExit("Port 23000 in use. Close the previous simulator before launching.")
data=(D/'IndoorStereo.ttt').read_bytes()
proc=subprocess.Popen([str(root/'coppeliaSim.exe')],cwd=root)
for _ in range(100):
    if proc.poll() is not None: raise SystemExit("Simulator exited")
    if listening():break
    time.sleep(.2)
else:raise TimeoutError("Simulator did not start")
client=RemoteAPIClient()
sim=client.require('sim')
if sim.getSimulationState()!=0 or len(sim.getObjectsInTree(sim.handle_scene,sim.handle_all,0))!=15 or sim.getStringParam(sim.stringparam_scene_path_and_name):
    raise RuntimeError('Expected fresh default scene')

s=sim
W=s.handle_world
out=D/'stereo'
out.mkdir(exist_ok=True)
def capture():
    mats=[]
    for side in ('Left','Right'):
        h=s.getObject('/StereoRig/'+side)
        mats.append(np.array(s.getObjectMatrix(h,W)).reshape(3,4))
        angle=s.getFloatProperty(h,'viewAngle')
        s.setExplicitHandling(h,1)
        s.handleVisionSensor(h)
        raw,(w,height)=s.getVisionSensorImg(h)
        rgb=np.frombuffer(raw,np.uint8).reshape(height,w,3)[::-1]
        np.save(out/(side+'.npy'),rgb)
        if side=='Left':

            params=(w,height,angle)
        assert params==(w,height,angle)
        s.setExplicitHandling(h,0)
    L,R=mats
    offset=L[:,:3].T@(R[:,3]-L[:,3])
    assert np.allclose(offset,[-.12,0,0],atol=1e-6) and np.allclose(L[:,:3],R[:,:3])
    f=w/(2*np.tan(angle/2))
    cal=dict(width=w,height=height,fx=f,fy=f,cx=(w-1)/2,cy=(height-1)/2,baseline_m=-offset[0],distortion=[0]*5,
             left_to_world=L.tolist(),right_to_world=R.tolist(),axes='CoppeliaSim camera: left, up, forward')
    (out/'calibration.json').write_text(json.dumps(cal,indent=2))
