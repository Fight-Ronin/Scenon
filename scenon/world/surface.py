"""Decorative extrusion from a rectified photographic region and palette patterns."""
import cv2
import numpy as np
import trimesh as tm

def trace(spec, root):
    path=(root/spec['image']).resolve()
    if root.resolve() not in path.parents: raise ValueError('Invalid evidence path')
    img=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
    if img is None: raise ValueError('Unreadable evidence')
    quad=np.float32(spec['quad'])
    if quad.shape!=(4,2) or not cv2.isContourConvex(quad): raise ValueError('Invalid image quad')
    size=512
    H=cv2.getPerspectiveTransform(quad,np.float32([[0,0],[size,0],[size,size],[0,size]]))
    crop=cv2.warpPerspective(img,H,(size,size))
    mask=np.uint8(crop<spec['threshold'])*255
    border=int(size*spec.get('inset',.035))
    if border>0:mask[:border,:]=mask[-border:,:]=mask[:,:border]=mask[:,-border:]=0
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    contours=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    items=[]
    for c in contours:
        if cv2.contourArea(c)<size**2*spec.get('area',.002): continue
        shape=cv2.approxPolyDP(c,size*.004,True).reshape(-1,2)
        if len(shape)<3:continue
        p=(shape/size-.5)*np.array([1,-1])*spec['size']
        items.append(dict(op='extrude',points=p.tolist(),depth=spec['depth'],at=spec['at'],color=spec['color']))
    if not items:raise ValueError('No foreground in evidence')
    return items

def pattern(spec,voxel):
    """Tessellate a rectangular XZ surface with normalized triangular motifs."""
    rng=np.random.default_rng(spec['seed'])
    palette=spec['palette']
    nx,nz=spec['grid']
    if not (0<nx<=64 and 0<nz<=64 and 2<=len(palette)<=64):raise ValueError('Invalid pattern')
    polygons=np.asarray(spec['triangles'],float)
    if polygons.shape[1:]!=(3,2) or not np.isfinite(polygons).all():raise ValueError('Invalid triangle')
    colors=np.arange(len(polygons))
    if voxel:
        n=spec['resolution']
        if not 1<=n<=16:raise ValueError('Invalid cell count')
        cells=np.indices((n,n)).reshape(2,-1).T
        labels=np.full(len(cells),-1)
        for k,p in enumerate(polygons):
            u,v=np.linalg.solve((p[1:]-p[:1]).T,((cells+.5)/n-p[0]).T)
            labels[(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)]=k
        if (labels<0).any():raise ValueError('Incomplete tile')
        polygons=((cells[:,None]+[[0,0],[0,1],[1,1],[0,0],[1,1],[1,0]])/n).reshape(-1,3,2)
        colors=np.repeat(labels,2)
    p=[];idx=[]
    for i in range(nx):
        for j in range(nz):
            p.append(((polygons+[i,j])/[nx,nz]-.5)*spec['size'])
            idx.append(rng.choice(len(palette),max(colors)+1,replace=False)[colors])
    tri=np.insert(np.concatenate(p),1,0,axis=2)
    flip=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,1]<0
    tri[flip]=tri[flip,::-1]
    out=[]
    for i,c in enumerate(palette):
        pts=tri[np.concatenate(idx)==i].reshape(-1,3)
        if len(pts):out.append(('patch',tm.Trimesh(pts,np.arange(len(pts)).reshape(-1,3),process=False),c))
    return out
