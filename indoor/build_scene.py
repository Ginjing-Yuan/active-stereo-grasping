"""Build the scene with the locally installed Franka library."""
import pathlib,sys,subprocess,time,socket
D=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(D.parent))
from coppelia_remote_test import RemoteAPIClient,root
import numpy as np,json
import gzip, math
def listening():
    with socket.socket() as sock:
        return sock.connect_ex(('127.0.0.1',23000))==0
if listening():
    raise SystemExit("Port 23000 in use. Close the previous simulator before launching.")
scene=D/'IndoorStereo.ttt'
if scene.exists():raise SystemExit('IndoorStereo.ttt exists. Move it aside before rebuilding.')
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

try:

    def objects(h=s.handle_scene,t=s.handle_all):return s.getObjectsInTree(h,t,0)
    def name(h):return s.getObjectAlias(h)
    def pos(h):return np.array(s.getObjectPosition(h,W))
    def place(h,x):s.setObjectPosition(h,W,list(x))
    def parent(h,p):s.setObjectParent(h,p,True)
    def alias(h,n):s.setObjectAlias(h,n);return h
    if s.getSimulationState()!=0 or s.getStringParam(s.stringparam_scene_path_and_name).endswith('.ttt'):raise RuntimeError('Use empty unsaved scene')
    if any(name(h) not in ['DefaultCamera','XYZCameraProxy','DefaultLights','Floor'] for h in objects() if s.getObjectParent(h)==-1):raise RuntimeError('Expected default scene')
    s.removeModel(s.getObject('/Floor'))
    p=s.loadModel(str(root/'models/robots/non-mobile/FrankaEmikaPanda.ttm'))
    g=s.loadModel(str(root/'models/components/grippers/Franka gripper.ttm'))
    s.removeObjects([h for h in objects(p)+objects(g) if s.getObjectType(h)==17])
    flange=next(h for h in objects(p) if name(h)=='connection')
    s.setObjectOrientation(p,W,[0,0,-.48])
    base=[-.15,.185,.76]
    place(p,pos(p)+base-pos(objects(p,1)[0]))
    s.setObjectPose(g,flange,s.getObjectPose(g,W))
    parent(g,flange)
    print('pads',pos(next(h for h in objects(g) if name(h)=='leftPad')))
    robot=[]
    for h in objects(p,0):
     if s.getObjectInt32Param(h,s.objintparam_visibility_layer)&255:
      v,f,_=s.getShapeMesh(h)
      mat=np.array(s.getObjectMatrix(h,W)).reshape(3,4)
      v=np.array(v).reshape(-1,3)@mat[:,:3].T+mat[:,3]
      c=s.getShapeColor(h,None,s.colorcomponent_ambient_diffuse)[1]
      robot.append([name(h),v.tolist(),f,c])
    print('robot parts',len(robot))
    (D/'robot.json').write_text(json.dumps(robot))
    def primitive(d,x,k='cuboid',angle=0):
     h=s.createPrimitiveShape(getattr(s,'primitiveshape_'+k),d,0)
     place(h,x)
     s.setObjectOrientation(h,W,[0,0,angle])
     return h
    def body(n,parts,m=0):
     h=parts[0] if len(parts)==1 else s.groupShapes(list(reversed(parts)))
     alias(h,n)
     for key,val in [(s.objintparam_visibility_layer,256),(s.shapeintparam_static,int(not m)),(s.shapeintparam_respondable,1),(s.shapeintparam_respondable_mask,65535)]:
      s.setObjectInt32Param(h,key,val)
     if m:
      s.computeMassAndInertia(h,800)
      s.setShapeMass(h,m)
     return h
    groups={'Interior':body('Interior',[primitive([5.6,4,.08],[0,0,-.04])])}
    for x,n in [(-.55,'PickTable'),(.55,'PlaceTable')]:
     groups[n]=body(n,[primitive([1.06,1,.045],[x,0,.7375])]+[primitive([.058,.058,.715],[a,y,.3575]) for a in [x-.44,x+.44] for y in [-.41,.41]])
    groups['Mug']=body('Mug',[primitive([.069,.069,.095],[-.51,-.105,.8085],'cylinder'),primitive([.031,.01,.064],[-.558,-.105,.81])],.24)
    groups['Apple']=body('Apple',[primitive([.068,.068,.062],[-.292,-.195,.795],'spheroid'),primitive([.036,.036,.01],[-.292,-.195,.766],'cylinder')],.147)
    groups['Pen']=body('Pen',[primitive([.012,.15,.013],[-.159,-.316,.7675],'cuboid',-.263)],.016)
    groups['Banana']=body('Banana',[primitive([.07,.036,.038],[-.5,-.335,.78])]+[primitive([.069,.029,.031],[-.5+i*.061,-.316,.783],'cuboid',i*.47) for i in [-1,1]],.118)
    rng=np.random.default_rng(34)
    y,x=np.indices((512,512))
    grain=202+6*np.sin(y*1.7+3*np.sin(x/63+y/19))+6*np.sin(y*.37+np.sin(x/80))+rng.normal(0,3,x.shape)
    tex=np.clip(grain[:,:,None]*[1,.81,.59],0,255).astype('uint8').tobytes()
    for n,colors in json.loads(gzip.decompress((D/'meshes.json.gz').read_bytes())).items():
     for c,(v,f) in colors.items():
      v=np.asarray(v);center=(v.min(0)+v.max(0))/2
      wood=c in ['D5AA78','BC9068','C59B72','AA7951']
      args=[None,(v[f,:2]*[.72,1.15]).flatten().tolist(),tex,[512,512]] if wood else []
      h=s.createShape(0,.57,(v-center).flatten().tolist(),f,*args)
      place(h,center)
      alias(h,n+'_'+c)
      col=[int(c[i:i+2],16)/255 for i in (0,2,4)] if not wood else ([1,1,1] if n!='Interior' else [.8,.78,.74])
      s.setShapeColor(h,None,s.colorcomponent_ambient_diffuse,col)
      s.setObjectInt32Param(h,s.shapeintparam_static,1)
      s.setObjectInt32Param(h,s.shapeintparam_respondable,0)
      s.setObjectSpecialProperty(h,s.objectspecialproperty_renderable|s.objectspecialproperty_detectable_all)
      parent(h,groups[n])
     print(n,pos(groups[n]),flush=True)
    def look(h,eye,at):
     z=np.subtract(at,eye);z=z/np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
     s.setObjectMatrix(h,W,np.column_stack([x,np.cross(z,x),z,eye]).flatten().tolist())
    cam=s.getObject('/DefaultCamera')
    look(cam,[1.05,-2.68,2.02],[-.04,0,.87])
    s.setFloatProperty(cam,'viewAngle',math.radians(53))

    eye=np.array([-.87,-.83,1.31])
    z=np.array([-.345,-.225,.79])-eye
    z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z)
    x/=np.linalg.norm(x)
    R=np.column_stack([x,np.cross(z,x),z])
    rig=s.createDummy(.012)
    s.setObjectAlias(rig,'StereoRig')
    s.setObjectMatrix(rig,W,np.column_stack([R,eye-.06*x]).flatten().tolist())
    for side,t in [('Left',.06),('Right',-.06)]:
        h=s.createVisionSensor(6,[1280,960,0,0],[.035,4.,np.deg2rad(48.),.028]+[0.]*7)
        s.setObjectAlias(h,side)
        s.setObjectParent(h,rig,False)
        s.setObjectPose(h,rig,[t,0,0,0,0,0,1])
    scene.write_bytes(s.saveScene())
    print("Saved",scene)
finally:
    s.quitSimulator()
    proc.wait(timeout=20)
