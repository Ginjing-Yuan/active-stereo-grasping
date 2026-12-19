"""Active stereo search. Inputs are RGB pairs and rig poses, never object handles."""
import numpy as np,cv2,json,time
import bench_vision as v
from bench_match import stereo
APPLE=next(i for i,n in v.model.names.items() if n=='apple')
def move(session,eye):
    s=session.s
    z=np.array([-.325,-.19,.79])-eye
    z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    s.setObjectMatrix(s.getObject('/StereoRig'),session.W,np.column_stack([x,np.cross(z,x),z,eye]).flatten().tolist())
def search(session,folder):
    trace=[];best=None;raw=[]
    for view,eye in enumerate([None,[-.32,-1.02,1.34],[-.85,-.49,1.48]]):
        if eye:move(session,eye)
        out=folder/f'view{view}'
        out.mkdir(exist_ok=True)
        session.out=out;session.capture()
        cal=json.loads((out/'calibration.json').read_text())
        M=np.array(cal['left_to_world']);f=cal['fx']
        left,right=[np.load(out/(n+'.npy')) for n in ['Left','Right']]
        h,w=left.shape[:2]
        depth,v.cloud=stereo(out,M,f,cal['baseline_m'],left,right)
        img=left[:,:,::-1].copy()
        # Local crop from the largest compact red component on the table.
        b,g,r=cv2.split(img.astype(np.float32))
        seed=((r>60)&(r>g*1.8)&(r>b*1.6)).astype('uint8')
        num,_,stats,cent=cv2.connectedComponentsWithStats(seed)
        candidates=[j for j in range(1,num) if 300<stats[j,4]<60000]
        cx,cy=cent[max(candidates,key=lambda j:stats[j,4])] if candidates else (w/2,h/2)
        x=int(np.clip(cx-256,0,w-512));y=int(np.clip(cy-256,0,h-512))
        for stage,size in [('first',800),('multi',512),('multi',640),('crop',640)]:
            a,b,c,d=(x,y,x+512,y+512) if stage=='crop' else (0,0,w,h)
            res=v.model.predict(img[b:d,a:c].copy(),classes=[APPLE],imgsz=size,conf=.25,retina_masks=True,verbose=False,device='cpu')[0]
            tag=stage+str(size)
            v.save(out/(tag+'.png'),res.plot())
            attempt=dict(view=view,stage=stage,size=size,roi=[a,b,c,d],candidates=[])
            trace.append(attempt)
            for j,box in enumerate(res.boxes):
                conf=round(box.conf.item(),4);raw.append(['apple',conf])
                mask=np.zeros((h,w),bool);mask[b:d,a:c]=res.masks.data[j].numpy()>0
                pt=v.estimate(mask,'Apple')
                item=dict(source='YOLO',confidence=conf,view=view,stage=stage,size=size,xyz_m=None if pt is None else pt.tolist())
                attempt['candidates'].append(item)
                if pt is None:continue
                if best is None or conf>best['confidence']:
                    best=item
                    np.save(folder/'Apple.npy',mask)
                    v.img=img.copy();v.M=M;v.f=f;v.h=h;v.w=w
                    v.draw(mask,f'Apple {conf:.2f}',pt,(127,255,146))
                    v.save(folder/'located.png',v.img)
                if conf>=.4:break
            (folder/'search.json').write_text(json.dumps(trace,indent=2))
            if best and best['confidence']>=.4:break
        if best and best['confidence']>=.4:break
    (folder/'raw.json').write_text(json.dumps(raw))
    return best,raw
