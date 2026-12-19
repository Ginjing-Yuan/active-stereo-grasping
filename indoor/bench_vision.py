"""Left masks + two-view SGBM. The support plane is at world Z=0.760 m."""
from pathlib import Path
import os,json
D=Path(__file__).resolve().parent
out=D/'stereo'
os.environ['YOLO_CONFIG_DIR']=str(D/'vision/config')
os.environ['YOLO_OFFLINE']='true'
import numpy as np,cv2,torch
from ultralytics import YOLO
torch.set_num_threads(4)
weights=D/'models/yolo26n-seg.pt'
if not weights.is_file(): raise FileNotFoundError('Install indoor/models/yolo26n-seg.pt first (see README)')
model=YOLO(weights)
print(torch.__version__,model.task,'pen' in model.names.values())
names={'cup':'Mug','banana':'Banana','apple':'Apple'}
def save(path,bgr):cv2.imencode('.png',bgr)[1].tofile(str(path))
def estimate(mask,key):
    q=cloud[mask]
    q=q[(q[:,2]>.762)&(q[:,2]<.90)]
    if len(q)<80:return
    if key=='Mug':
        q=q[q[:,2]>np.percentile(q[:,2],80)]
    if len(q)<30:return
    if key=='Apple':
        # Robust tangent sphere fit. Radius = center height above the table.
        q=q[q[:,2]>.765]
        if len(q)<30:return
        center=np.r_[np.median(q[:,:2],axis=0),(.76+np.percentile(q[:,2],97))/2]
        for _ in range(10):
            d=center-q
            dist=np.maximum(np.linalg.norm(d,axis=1),1e-8)
            err=dist-(center[2]-.76)
            J=d/dist[:,None]-[0,0,1]
            weights=(1+(err/.006)**2)**(-.5)
            center-=np.linalg.lstsq(J*weights[:,None],err*weights,rcond=None)[0]
        if .775<center[2]<.84:return center
        return
    xy=q[:,:2]
    pt=np.percentile(xy,[2,98],axis=0).mean(axis=0)
    if key in ('Banana','Pen'):
        axis=np.linalg.eigh(np.cov(xy.T))[1][:,-1]
        t=xy@axis
        mid=np.percentile(t,[1,99]).mean()
        band=q[abs(t-mid)<.009]
        if len(band)<5:return
        pt=np.median(band[band[:,2]>=np.percentile(band[:,2],80),:2],axis=0)
        if key=='Banana':
            pt=np.percentile(band[:,:2],[5,95],axis=0).mean(axis=0)
    if not np.isfinite(pt).all():return
    return np.r_[pt,(.76+np.percentile(q[:,2],98))/2]
def draw(mask,label,point,color):
    img[mask]=(.66*img[mask]+.34*np.array(color)).astype('uint8')
    cv2.drawContours(img,cv2.findContours(mask.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0],-1,color,2)
    x,y,z=(point-M[:,3])@M[:,:3]
    u,v=round((w-1)/2-f*x/z),round((h-1)/2-f*y/z)
    cv2.drawMarker(img,(u,v),(255,255,255),cv2.MARKER_CROSS,25,3)
    a,b=np.where(mask)
    size=cv2.getTextSize(label,0,.72,2)[0][0]
    l=min(w-size-16,max(0,int(b.mean()-size/2)))
    top=max(1,int(a.min()-41))
    cv2.rectangle(img,(l,top),(l+size+16,top+34),(36,31,25),-1)
    cv2.putText(img,label,(l+8,top+24),0,.72,color,2,cv2.LINE_AA)

from bench_match import stereo
def predict(folder):
    global out,M,f,h,w,depth,cloud,img
    out=folder
    cal=json.loads((out/'calibration.json').read_text())
    M=np.array(cal['left_to_world'])
    f=cal['fx']
    left,right=[np.load(out/(n+'.npy')) for n in ['Left','Right']]
    h,w=left.shape[:2]
    depth,cloud=stereo(out,M,f,cal['baseline_m'],left,right)
    img=left[:,:,::-1].copy()
    r=model.predict(img,imgsz=800,conf=.25,retina_masks=True,verbose=False,device='cpu')[0]
    raw=[(r.names[int(b.cls.item())],round(b.conf.item(),4)) for b in r.boxes]
    print('left',raw,round(r.speed['inference'],1))
    save(out/'left_yolo.png',r.plot())
    result={}
    blue=cv2.inRange(cv2.cvtColor(img,cv2.COLOR_BGR2HSV),(103,85,40),(133,255,255))
    candidates=[(names[n],r.masks.data[i].numpy()>0,c) for i,(n,c) in enumerate(raw) if n in names]
    contours=cv2.findContours(blue,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if contours:
        cnt=max(contours,key=cv2.contourArea)
        a,b=sorted(cv2.minAreaRect(cnt)[1])
        if b>3*a and a>3:
            seed=cv2.drawContours(np.zeros_like(blue),[cnt],-1,1,-1)>0
            height=cloud[:,:,2]
            _,labels=cv2.connectedComponents(((height>.762)&(height<.783)).astype('uint8'))
            ids=labels[seed & (labels>0)]
            if len(ids):candidates.append(('Pen',labels==np.bincount(ids).argmax(),None))
    for key,mask,c in candidates:
        if key in result:continue
        np.save(out/(key+'.npy'),mask)
        pt=estimate(mask,key)
        if pt is None:continue
        result[key]={'source':'YOLO' if c else 'blue HSV','confidence':c,'xyz_m':pt.tolist()}
        draw(mask,key+(f' {c:.2f}' if c else ' (blue HSV)'),pt,(127,255,146) if c else (255,212,101))
    save(out/'located.png',img)
    (out/'predictions.json').write_text(json.dumps(result,indent=2))

    (out/'raw.json').write_text(json.dumps(raw))
    return result.get('Apple'),raw
