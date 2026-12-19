"""Parallel pinhole stereo. Only RGB and calibration are inputs."""
from pathlib import Path
import numpy as np, cv2, json
def match(a,b,minimum):
    m=cv2.StereoSGBM_create(minDisparity=minimum,numDisparities=192,blockSize=5,
        P1=8*3*25,P2=32*3*25,disp12MaxDiff=1,preFilterCap=31,
        uniquenessRatio=7,speckleWindowSize=60,speckleRange=2,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    return m.compute(a,b).astype(np.float32)/16
def stereo(out,M,f,B,left,right):
    h,w=left.shape[:2]
    def save(name,img):cv2.imencode(".png",img)[1].tofile(str(out/name))
    # Working distances 0.63-2.16 m. Check both directions.
    d=match(left,right,80)
    reverse=match(right,left,-271)
    v,u=np.indices((h,w))
    xr=np.rint(u-d).astype(int)
    dr=reverse[v,xr.clip(0,w-1)]
    good=(d>=80)&(xr>=0)&(dr>=-271)&(abs(d+dr)<=1.)
    d[~good]=np.nan
    depth=(f*B/d).astype(np.float32)
    np.save(out/'disparity_px.npy',d)
    np.save(out/'depth_m.npy',depth)
    cloud=np.stack([((w-1)/2-u)*depth/f,((h-1)/2-v)*depth/f,depth],axis=-1)@M[:,:3].T+M[:,3]
    np.save(out/'world_xyz_m.npy',cloud.astype('float32'))
    heat=cv2.applyColorMap(np.nan_to_num((d-115)*2).clip(0,255).astype('uint8'),cv2.COLORMAP_TURBO)
    heat[~good]=[28,25,22]
    save('disparity.png',heat)
    for side,rgb in [('left',left),('right',right)]:save(side+'.png',rgb[:,:,::-1])
    return depth,cloud
