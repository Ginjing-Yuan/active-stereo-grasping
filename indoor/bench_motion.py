"""Robot controller. Inputs: stereo estimate, robot encoders and fixed drop waypoint."""
import numpy as np
from pathlib import Path
import json
D=Path(__file__).resolve().parent
out=D/'pick'
out.mkdir(exist_ok=True)
def rot(a):
    c,t=np.cos(a),np.sin(a)
    return np.array([[c,-t,0,0],[t,c,0,0],[0,0,1,0],[0,0,0,1]])
def run(s,estimate,out):
    if estimate['source']!='YOLO' or estimate['confidence']<.4:raise ValueError('Uncertain apple')
    pick=np.array(estimate['xyz_m'])
    if not (-.65<pick[0]<-.04 and -.42<pick[1]<.08 and .78<pick[2]<.82):raise ValueError('Outside pickup area')
    drop=np.array([.22,-.09,pick[2]+.006])
    obj=lambda n:s.getObject('/Franka/'+n)
    def pose(h):return np.vstack([np.array(s.getObjectMatrix(h,s.handle_world)).reshape(3,4),[0,0,0,1]])
    joints=s.getObjectsInTree(s.getObject('/Franka'),s.object_joint_type,0)
    arm=joints[:7]
    center,jaw=obj('centerJoint'),obj('openCloseJoint')
    pads=[obj(n) for n in ('leftPad','rightPad')]
    tip=lambda:np.mean([pose(h)[:3,3] for h in pads],axis=0)
    q0=np.array([s.getJointPosition(j) for j in arm])
    lo,span=np.array([s.getJointInterval(j)[1] for j in arm]).T
    frames=[pose(j) for j in arm]
    tcp=pose(obj('connection'));tcp[:3,3]=tip()
    links=[np.linalg.inv(a)@b for a,b in zip(frames,frames[1:]+[tcp])]
    def ik(q,xyz,yaw):
        R=rot(yaw)[:3,:3]@np.diag([1,-1,-1])
        for _ in range(120):
            T=frames[0];axes=[];orig=[]
            for a,l in zip(q-q0,links):
                axes.append(T[:3,2]);orig.append(T[:3,3])
                T=T@rot(a)@l
            p=T[:3,3]
            e=np.r_[xyz-p,np.cross(T[:3,:3].T,R.T).sum(0)/2]
            if np.linalg.norm(e)<.00004 and np.trace(T[:3,:3].T@R)>2.99:return q
            J=np.c_[np.cross(axes,p-orig),axes].T
            dq=J.T@np.linalg.solve(J@J.T+.0004*np.eye(6),e)
            q=np.clip(q+dq/max(1,np.max(abs(dq))/.14),lo+.012,lo+span-.012)
        raise ValueError(('IK',xyz,q,e))
    q=q0.copy();path=[]
    def move(tag,target,yaw,steps):
        nonlocal q
        end=ik(q,target,yaw)
        if np.max(abs(end-q))>2.2:raise ValueError('Joint discontinuity')
        for t in np.linspace(0,1,steps+1)[1:]:
            path.append((tag,q+(end-q)*t*t*(3-2*t)))
        q=end
    up=np.array([0.,0.,1.])
    move('approach',pick+.18*up,-1.55,55)
    move('above',pick+.07*up,-1.55,18)
    move('lower',pick-.002*up,-1.55,21)
    move('close',pick-.002*up,-1.55,23)
    move('lift',pick+.145*up,-1.55,32)
    for i in range(1,8):
        t=i/7
        target=pick*(1-t)+drop*t+up*.145
        target[1]-=.085*np.sin(t*np.pi)
        move('carry',target,-1.55+.75*t,9)
    move('place',drop,-.8,32)
    move('release',drop,-.8,19)
    move('retreat',drop+up*.17,-.8,32)
    print('planned',len(path),flush=True)
    # Replace flat tips with a shallow cradle and toe for round fruit.
    for i,old in enumerate(pads):
        parent=s.getObjectParent(old)
        name=s.getObjectAlias(old)
        flange=obj('connection')
        sign=(-1,1)[i]
        parts=[]
        for dx,dy,dz,y,z in [(.034,.009,.032,.0455,.112),(.034,.016,.005,.042,.130),(.005,.013,.028,.0435,.112),(.005,.013,.028,.0435,.112)]:
            h=s.createPrimitiveShape(s.primitiveshape_cuboid,[dx,dy,dz],0)
            offset=0 if dx>.01 else (-.015 if len(parts)==2 else .015)
            s.setObjectPose(h,flange,[offset,sign*y,z,0,0,0,1])
            s.setShapeColor(h,None,s.colorcomponent_ambient_diffuse,[.13,.18,.19])
            parts.append(h)
        h=s.groupShapes(parts[::-1])
        s.removeObjects(s.getObjectsInTree(old,s.handle_all,0))
        s.setObjectAlias(h,name)
        s.setObjectParent(h,parent,True)
        s.setObjectInt32Param(h,s.shapeintparam_static,0)
        s.setObjectInt32Param(h,s.shapeintparam_respondable,1)
        s.setObjectInt32Param(h,s.shapeintparam_respondable_mask,65520)
        s.computeMassAndInertia(h,1200)
        s.setShapeMass(h,.09)
        pads[i]=h
    s.setObjectInt32Param(center,s.jointintparam_dynctrlmode,s.jointdynctrl_position)
    s.setJointTargetPosition(center,.041)
    s.setObjectInt32Param(jaw,s.jointintparam_dynctrlmode,s.jointdynctrl_position)
    s.setJointTargetForce(jaw,10.)
    s.setEngineInt32Param(s.mujoco_global_cone,-1,1)
    s.setEngineFloatParam(s.mujoco_global_impratio,-1,100.)
    for h in pads:
        s.setIntProperty(h,'mujoco.condim',6)
        s.setFloatArrayProperty(h,'mujoco.friction',[1.6,.015,.003])
    for n in ('Left','Right'):s.setExplicitHandling(s.getObject('/StereoRig/'+n),1)
    cam=s.createVisionSensor(7,[960,640,0,0],[.03,5.,np.deg2rad(49),.01]+[0.]*7)
    eye=np.array([.13,-1.42,1.59]);z=np.array([-.035,-.10,.97])-eye;z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    s.setObjectMatrix(cam,s.handle_world,np.column_stack([x,np.cross(z,x),z,eye]).flatten().tolist())
    log=[]
    import cv2
    s.setStepping(True)
    s.startSimulation()
    for i,(tag,q) in enumerate(path):
        for j,a in zip(arm,q):s.setJointTargetPosition(j,float(a))
        width=s.getJointPosition(jaw)
        s.setJointTargetPosition(center,width/2)
        closing=tag in ('close','lift','carry','place')
        s.setJointTargetPosition(jaw,max(.055,width-.003) if closing else min(.082,width+.004))
        s.step()
        end=i==len(path)-1 or path[i+1][0]!=tag
        if end:
            s.handleVisionSensor(cam)
            raw,res=s.getVisionSensorImg(cam)
        if end:
            width=s.getJointPosition(jaw)
            pt=tip()
            log.append(dict(stage=tag,tcp=pt.tolist(),width=width))
            (out/(tag+'.png')).write_bytes(s.saveImage(raw,res,0,'.png',100))
            (out/'stages.json').write_text(json.dumps(log,indent=2))
            if tag in ('close','lift','carry') and not .058<width<.079:
                raise RuntimeError('Gripper opening inconsistent with apple')
    for _ in range(15):s.step()
    (out/'motion.json').write_text(json.dumps(dict(target=pick.tolist(),drop=drop.tolist(),stages=log),indent=2))
    return drop
