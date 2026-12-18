"""ROS-free RGB-D geometry. No simulator/model object IDs or world coordinates."""
import itertools
import numpy as np
from scipy import ndimage
from scipy.optimize import least_squares


def cloud(depth,k):
    fx,fy,cx,cy=k;v,u=np.indices(depth.shape)
    return np.stack(((u-cx)*depth/fx,(v-cy)*depth/fy,depth),-1)


def fit_floor(depth,k,expected_up,height_hint):
    xyz=cloud(depth,k);valid=np.isfinite(depth)&(depth>.35)&(depth<9.)
    points=xyz[valid][::25]
    if len(points)<100:return None
    rng=np.random.default_rng(7);prior=np.asarray(expected_up)/np.linalg.norm(expected_up);best=None
    for _ in range(100):
        a,b,c=points[rng.choice(len(points),3,replace=False)];n=np.cross(b-a,c-a);norm=np.linalg.norm(n)
        if norm<1e-7:continue
        n/=norm
        if n@prior<0:n=-n
        if n@prior<.86:continue
        offset=-n@a
        if not .65<offset<2.:continue
        errors=np.abs(points@n+offset);count=int((errors<.010).sum())
        if best is None or count>best[0]:best=(count,n,offset,errors<.010)
    if best is None or best[0]<80:return None
    selected=points[best[3]];center=selected.mean(axis=0);_,_,vt=np.linalg.svd(selected-center,full_matrices=False);n=vt[-1]
    if n@prior<0:n=-n
    return n,-float(n@center)


def spheres(rgb,depth,k,camera_up,camera_height,radius=.11,floor_model=None):
    xyz=cloud(depth,k);good=np.isfinite(depth)&(depth>.20)&(depth<8.)
    floor_model=floor_model if floor_model is not None else fit_floor(depth,k,camera_up,camera_height)
    if floor_model is None:return []
    n,offset=floor_model;projected=xyz@n
    height=projected+offset
    mask=good&(height>.022)&(height<.24)
    mask=ndimage.binary_closing(mask,iterations=1)
    labels,_=ndimage.label(mask);out=[]
    for index,slices in enumerate(ndimage.find_objects(labels),1):
        if slices is None:continue
        valid=(labels[slices]==index)&good[slices]
        count=int(valid.sum())
        if count<60:continue
        points=xyz[slices][valid];colors=rgb[slices][valid]
        if np.linalg.norm(np.ptp(points,axis=0))>.44:continue
        if len(points)>800:points=points[::max(1,len(points)//800)]
        initial=np.median(points,axis=0);initial+=radius*initial/np.linalg.norm(initial)
        initial+=n*(radius-(n@initial+offset))
        def residual(center):return np.r_[np.linalg.norm(points-center,axis=1)-radius,(n@center+offset-radius)*2]
        fit=least_squares(residual,initial,loss='soft_l1',f_scale=.005,max_nfev=40)
        err=np.abs(np.linalg.norm(points-fit.x,axis=1)-radius)
        rmse=float(np.sqrt(np.minimum(err,.03).dot(np.minimum(err,.03))/len(err)))
        fraction=float((err<.010).mean())
        brightness=colors.mean(axis=-1);contrast=float(np.percentile(brightness,90)-np.percentile(brightness,10))
        if rmse>.006 or fraction<.80 or contrast<70:continue
        score=fraction/(rmse+.002)*min(count/150,1.)
        out.append(dict(center=fit.x.tolist(),rmse=rmse,pixels=count,score=score,contrast=contrast))
    return sorted(out,key=lambda x:-x['score'])


def goal_posts(rgb,depth,k,camera_rotation,camera_position):
    """Thin bright depth discontinuities -> vertical posts -> 5m goal frame."""
    import cv2
    good=np.isfinite(depth)&(depth>.5)&(depth<10.)
    white=(rgb.min(axis=-1)>155)&(np.ptp(rgb.astype(float),axis=-1)<45)
    near=np.zeros(depth.shape,bool)
    for shift in [3,5,9,14]:
        left=np.roll(depth,shift,axis=1);right=np.roll(depth,-shift,axis=1)
        near|=((left-depth)>.07)&((right-depth)>.07)
    mask=(white&good&near).astype('uint8')*255
    mask[:,:15]=0;mask[:,-15:]=0
    lines=cv2.HoughLinesP(mask,1,np.pi/180,threshold=12,minLineLength=18,maxLineGap=12)
    points=[]
    candidates=[]
    if lines is not None:
      for x1,y1,x2,y2 in lines[:,0]:
        if abs(y2-y1)<2.5*abs(x2-x1):continue
        vs=np.linspace(y1,y2,30).astype(int);us=np.linspace(x1,x2,30).astype(int);zs=depth[vs,us]
        valid=np.isfinite(zs)&(zs>.5)&(zs<10)
        if valid.sum()<18:continue
        vs,us,zs=vs[valid],us[valid],zs[valid]
        fx,fy,cx,cy=k;xyz=np.c_[(us-cx)*zs/fx,(vs-cy)*zs/fy,zs]
        world=xyz@camera_rotation.T+camera_position
        if np.ptp(world[:,2])<.45 or np.linalg.norm(np.ptp(world[:,:2],axis=0))>.35:continue
        if np.median(world[:,2])<.25 or np.median(world[:,2])>2.:continue
        center=np.median(world[:,:2],axis=0)
        candidates.append(dict(xy=center,height=float(np.ptp(world[:,2])),pixels=len(zs)))
    for candidate in sorted(candidates,key=lambda p:-p['height']):
        if not any(np.linalg.norm(candidate['xy']-p['xy'])<.22 for p in points):points.append(candidate)
    xyz=cloud(depth,k);selected=good&white
    white_world=xyz[selected]@camera_rotation.T+camera_position
    pairs=[]
    for a,b in itertools.combinations(points,2):
        width=np.linalg.norm(a['xy']-b['xy'])
        if not 4.55<width<5.45:continue
        center=(a['xy']+b['xy'])/2;axis=(b['xy']-a['xy'])/width
        normal=np.array([-axis[1],axis[0]])
        if normal@(camera_position[:2]-center)<0:normal=-normal
        axis=np.array([-normal[1],normal[0]])
        # A real front frame has a continuous crossbar in the same vertical
        # plane. This rejects a front post paired with a rear net support.
        delta=white_world[:,:2]-center;across=delta@axis;ahead=delta@normal
        selected=(abs(ahead)<.075)&(abs(across)<width*.48)&(white_world[:,2]>1.35)&(white_world[:,2]<2.5)
        bar=white_world[selected];x=across[selected];coverage=0.
        if len(bar):
            for height in np.arange(1.40,2.5,.025):
                bins=np.floor((x[abs(bar[:,2]-height)<.04]/width+.5)*30).astype(int)
                coverage=max(coverage,len(np.unique(bins))/30.)
        if coverage<.60:continue
        pairs.append(dict(crossbar_coverage=coverage,distance=float(np.linalg.norm(center-camera_position[:2])),center=center.tolist(),axis=axis.tolist(),normal=normal.tolist(),width=float(width),
            posts=[a['xy'].tolist(),b['xy'].tolist()],score=a['height']+b['height']))
    return sorted(pairs,key=lambda x:x['distance']),mask


def keeper(rgb,depth,k,camera_rotation,camera_position,goal):
    xyz=cloud(depth,k);world=xyz@camera_rotation.T+camera_position
    delta=world[:,:,:2]-np.asarray(goal['center']);axis=np.asarray(goal['axis']);normal=np.asarray(goal['normal'])
    across=delta@axis;ahead=delta@normal
    mask=np.isfinite(depth)&(depth>.6)&(depth<7)&(world[:,:,2]>.35)&(world[:,:,2]<1.85)
    mask&=(np.abs(across)<goal['width']/2-.20)&(ahead>-.05)&(ahead<1.15)
    labels,_=ndimage.label(ndimage.binary_closing(mask,iterations=2));counts=np.bincount(labels.ravel());counts[0]=0
    if len(counts)<2 or counts.max()<45:return None
    index=counts.argmax();chosen=(labels==index)&mask;points=world[chosen]
    if len(points)<45:return None
    if np.ptp(points[:,2])<.35:return None
    return dict(center=np.median(points,axis=0).tolist(),
                lateral=float(np.median(across[chosen])),
                ahead=float(np.median(ahead[chosen])), pixels=len(points))
