"""Prespecified 30 trials. No retry on task failures."""
from pathlib import Path
import time,json,numpy as np,sys,shutil
D=Path(__file__).resolve().parent
root=D/('apple30' if len(sys.argv)==1 else 'apple30_'+str(time.time_ns()))
root.mkdir(exist_ok=True)
rng=np.random.default_rng(20261219)
plan=[]
while len(plan)<30:
    x,y=rng.uniform([-.44,-.31],[-.21,-.08])
    if np.hypot(x+.51,y+.105)<.12 or (x<-.33 and y<-.225) or (x>-.26 and y<-.20):continue
    plan.append([float(x),float(y)])
def save(p,obj):p.write_text(json.dumps(obj,indent=2))
save(root/'plan.json',plan)
for file in [*D.glob('bench_*.py'),Path(__file__)]:shutil.copy(file,root/file.name)
import bench_session as session
s=session.s
def stop():
    if s.getSimulationState()!=0:
        s.stopSimulation()
        s.setStepping(False)
        for _ in range(200):
            if s.getSimulationState()==0:return
            time.sleep(.03)
        raise RuntimeError('Simulator timeout')
def trial(i,xy):
    folder=root/f'{i:02}'
    folder.mkdir(exist_ok=True)
    if (folder/'record.json').exists():return
    s.loadScene(session.data)
    h=s.getObject('/Apple')
    pos=s.getObjectPosition(h,s.handle_world)
    s.setObjectPosition(h,s.handle_world,[*xy,pos[2]])
    start=s.getObjectPosition(h,s.handle_world)
    session.out=folder
    t=time.perf_counter()
    session.capture()
    est,raw=session.predict(folder)
    v=time.perf_counter()
    status='completed'
    detail=''
    if est is None:status='no_xyz' if any(n=='apple' for n,c in raw) else 'no_detection'
    elif est['confidence']<.4:status='low_confidence'
    else:
        try:session.run(s,est,folder)
        except (ValueError,RuntimeError) as e:
            detail=str(e)
            status='grip_abort' if 'Gripper opening' in detail else 'planning_failure'
    end=time.perf_counter()
    # Evaluation only after commands have ended. No feedback to the controller.
    sim_t=s.getSimulationTime() if s.getSimulationState()!=0 else 0
    final=s.getObjectPosition(h,s.handle_world)
    speed=float(np.linalg.norm(s.getObjectVelocity(h)[0])) if sim_t else None
    err=float(np.linalg.norm(np.subtract(final[:2],[.22,-.09]))*1000)
    ok=status=='completed' and err<30 and .785<final[2]<.81 and speed<.01
    if status=='completed' and not ok:status='placement_failure'
    rec=dict(id=i,status=status,detail=detail,initial=start,estimate=est,final=final,success=ok,
        loc_mm=float(1000*np.linalg.norm(np.subtract(start,est['xyz_m']))) if est else None,
        release_xy_mm=err if (folder/'release.png').exists() else None,
        speed=speed,sim_s=sim_t,vision_s=v-t,action_wall_s=end-v if sim_t else None,wall_s=end-t)
    save(folder/'record.json',rec)
    print('RESULT',i,status,rec['loc_mm'],rec['release_xy_mm'],round(end-t,2),flush=True)
    stop()
try:
    for i,xy in enumerate(plan,1):trial(i,xy)
finally:
    stop()
    s.quitSimulator()
    session.proc.wait(timeout=20)
