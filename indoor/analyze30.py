"""Post-trial audit. Read-only with respect to the controller."""
from pathlib import Path
import json,csv,sys
import cv2,numpy as np
root=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'apple30'
def read(p):return json.loads(p.read_text())
def image(p):return cv2.imdecode(np.fromfile(p,np.uint8),1)
def red(p,pix=None):
    b,g,r=cv2.split(image(p).astype(float))
    mask=((r>60)&(r>g*1.8)&(r>b*1.6)).astype('uint8')
    if pix is not None:
        y,x=np.ogrid[:mask.shape[0],:mask.shape[1]]
        mask[(x-pix[0])**2+(y-pix[1])**2>60**2]=0
    n,lab,stats,cent=cv2.connectedComponentsWithStats(mask)
    if n<2:return 0,np.zeros(2)
    j=1+np.argmax(stats[1:,4])
    return int(stats[j,4]),cent[j]
def lifted(d,L):
    if 'lift' not in L:return None
    eye=np.array([.13,-1.42,1.59]);z=np.array([-.035,-.10,.97])-eye;z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x)
    q=np.array(L['lift']['tcp'])-eye
    pix=np.array([479.5,319.5])-480/np.tan(np.deg2rad(24.5))*np.array([x@q,np.cross(z,x)@q])/(z@q)
    a,c=red(d/'lift.png',pix)
    return round(float(np.linalg.norm(c-pix)),1) if a>60 else 999
rows=[]
for p in sorted(root.glob('??/record.json')):
    d=p.parent;r=read(p);e=r['estimate'];raw=read(d/'raw.json')
    L={a['stage']:a for a in read(d/'stages.json')} if (d/'stages.json').exists() else {}
    dist=lifted(d,L)
    lift=dist!=None and dist<40 and .058<L['lift']['width']<.079
    a,c=red(d/'left.png')
    def xyz(t):return [round(x*1000,3) for x in t] if t else ['']*3
    def mm(n):return round(n,3) if n!=None else ''
    def opening(k):return mm(L[k]['width']*1000) if k in L else ''
    reason={'no_detection':'未检出苹果','low_confidence':'低于置信度门槛','no_xyz':'未形成三维估计','planning_failure':'规划拒绝','completed':'完成','grip_abort':'开度异常','placement_failure':'放置未达标'}[r['status']]
    row=[r['id'],reason,e['confidence'] if e else '',*xyz(r['initial']),*xyz(e['xyz_m'] if e else None),mm(r['loc_mm']),int(bool(r['sim_s'])),int(lift),int(r['success']),*xyz(r['final']),mm(r['release_xy_mm']),mm(r['vision_s']),mm(r['action_wall_s']),mm(r['wall_s']),mm(r['sim_s']) if r['sim_s'] else '',opening('close'),opening('lift'),opening('carry'),dist,a,','.join(n for n,v in raw),r['detail']]
    rows.append(row)
    print(*row[:3],row[9:13],row[16],dist,a)
head='轮次 结果 苹果置信度 初始X 初始Y 初始Z 估计X 估计Y 估计Z 三维误差mm 出手 抬升成功 任务成功 终点X 终点Y 终点Z 放置XY误差mm 视觉秒 动作墙钟秒 总墙钟秒 仿真秒 闭合mm 抬升mm 搬运mm 抬升投影偏差px 左图红区像素 原始类别 异常'.split()
with (root/'trials.csv').open('w',encoding='utf-8-sig',newline='') as fp:
    w=csv.writer(fp);w.writerow(head);w.writerows(rows)
for k in [9,16,17,18,19,20]:
    for subset in [rows,[r for r in rows if r[12]]]:
        vals=[r[k] for r in subset if r[k]!='']
        if vals:print(head[k],len(vals),np.round([np.mean(vals),np.median(vals),np.std(vals),np.min(vals),np.max(vals)],3))
