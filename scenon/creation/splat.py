"""Optional static Gaussian reference fitted to calibrated RGB-D views.

Linear RGB; projection columns act on homogeneous world points. Pixel centres
have integer coordinates. The reference field never enters the game geometry.
"""
import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from scenon.style.color import srgb_u8_to_linear_f32
from .depth import reproject, surface_samples
from .verify import View, validated_views


MIN_SUPPORT = .35


def projection(k, pose):
    """World to homogeneous pixel coordinates with axial Z in the last row."""
    return k @ np.linalg.inv(pose)[:3]


def fit_views(views, images, *, budget=50_000):
    """Fit only the supplied source views and registered uint8 sRGB images."""
    points, normals, colors, cameras = [], [], [], []
    sources = list(validated_views(views))
    for view, rgb in zip(sources, images, strict=True):
        rgb = np.asarray(rgb)
        if rgb.dtype != np.uint8 or rgb.shape != (*view.depth.shape, 3):
            raise ValueError("Expected registered uint8 RGB for each source view")
        camera = projection(view.K, view.cam_to_world)
        if any(np.allclose(camera, p, rtol=0, atol=1e-8) for p in cameras):
            raise ValueError("Repeated source camera")
        xyz, normal = surface_samples(view)
        points.append(xyz)
        normals.append(normal)
        color = srgb_u8_to_linear_f32(rgb)
        color[view.depth <= 0] = np.nan
        colors.append(color)
        cameras.append(camera)
    if len(cameras) < 2:
        raise ValueError("Use at least two distinct source views")
    field = fit(np.concatenate(points), np.concatenate(normals), colors, cameras, budget)
    field["sources"] = sources
    return field


def reference(field, name, k, pose, shape):
    """Predict a View from calibration alone, retaining per-pixel provenance."""
    depth = reproject(field["sources"], k, pose, shape)
    evidence = render(field, projection(k, pose), shape)
    filled = (depth == 0) & (evidence["support"] > MIN_SUPPORT)
    depth[filled] = evidence["depth"][filled]
    evidence["filled"] = filled
    return View(f"gs:{name}", k, pose, depth, depth > 0), evidence


def query(field, capture, frame, uv, *, stride=1):
    """Evaluate a single ray without loading the target image or depth."""
    capture._check(frame, uv)
    k = capture.K[frame].copy()
    k[:2, 2] -= uv
    k[:2] /= stride
    view, result = reference(field, frame, k, capture.poses[frame], (1, 1))
    z = float(view.depth[0, 0]) or None
    method = "gs" if result["filled"][0, 0] else "reprojection" if z else None
    return dict(frame=frame, pixel=list(uv), depth_m=z, method=method,
                gs_support=float(result["support"][0, 0]), gs_alpha=float(result["alpha"][0, 0]),
                gs_disagreement=float(result["disagreement"][0, 0]),
                xyz=capture.unproject(frame, uv, z).tolist() if z is not None else None)


def _unit(a):
    return a / np.maximum(1.e-18, np.linalg.norm(a, axis=-1, keepdims=True))


def _geometry(xyz, normals, budget):
    x, n = np.asarray(xyz), np.asarray(normals)
    if x.ndim!=2 or x.shape!=n.shape or x.shape[1]!=3 or budget<3:
        raise ValueError("Expected matching Nx3 points and normals")
    keep = np.flatnonzero(np.isfinite(x).all(1)&np.isfinite(n).all(1))
    if len(keep)>budget:
        keep = np.sort(np.random.default_rng(53).choice(keep,budget,replace=False))
    x, n = x[keep].astype(float), _unit(n[keep].astype(float))
    x, ix = np.unique(x,axis=0,return_index=True)
    n = n[ix]
    if len(x)<3:
        raise ValueError("At least three distinct points required")
    d, idx = cKDTree(x).query(x,k=min(8,len(x)))
    # Local area per sample from the seventh neighbour. Keep isolated
    # points from making enormous discs across an unobserved gap.
    radius = d[:,-1]*np.sqrt(np.pi/(d.shape[1]-1))*.83
    mid = np.median(radius)
    radius = np.clip(radius,.25*mid,3*mid)
    invalid = np.linalg.norm(n,axis=1)<.5
    if invalid.any():
        a = x[idx[invalid]]-x[invalid,None,:]
        n[invalid] = np.linalg.eigh(a.transpose(0,2,1)@a)[1][:,:,0]
    covariance = np.eye(3)-.952*n[:,:,None]*n[:,None,:]
    covariance *= radius[:,None,None]**2
    return dict(center=x, normal=n, cov=covariance, opacity=np.full(len(x),.83))


def project(field, projection, shape):
    h,w=shape
    p=np.asarray(projection,dtype=float)
    if p.shape!=(3,4) or not np.isfinite(p).all() or min(h,w)<1:
        raise ValueError("Invalid camera")
    q = field["center"]@p[:,:3].T+p[:,3]
    z = q[:,2]
    ids = np.flatnonzero(z>0)
    ids = ids[np.argsort(z[ids],kind="stable")]
    uv=q[ids,:2]/z[ids,None]
    # Full pinhole Jacobian, including skew and arbitrary principal point.
    J=(p[:2,:3]-uv[:,:,None]*p[2,:3])/z[ids,None,None]
    cov = J@field["cov"][ids]@J.transpose(0,2,1)
    # Limit collapsed near-camera footprints to bound work per splat.
    large=np.maximum(1.,np.maximum(cov[:,0,0],cov[:,1,1])/36.)
    cov=cov/large[:,None,None]+.16*np.eye(2)
    good=(uv[:,0]>=-18)&(uv[:,0]<w+18)&(uv[:,1]>=-18)&(uv[:,1]<h+18)
    return ids[good],z,uv[good],cov[good]


def composite(field,projection,shape):
    """Sparse exact color Jacobian, sorted front-to-back at each pixel."""
    h,w=shape
    ids,z,uv,cov=project(field,projection,shape)
    size=(h*w,len(z))
    if not len(ids):
        return csr_matrix(size,dtype=np.float32),z
    extent=2.8*np.sqrt(cov.diagonal(axis1=1,axis2=2))
    lo=np.maximum(np.ceil(uv-extent),0).astype(np.int32)
    hi=np.minimum(np.floor(uv+extent),[w-1,h-1]).astype(np.int32)
    dx,dy=np.maximum(hi-lo+1,0).T
    counts=dx*dy
    prefix=counts.cumsum()
    chunks=np.unique(np.r_[0,np.searchsorted(prefix,np.arange(1000000,prefix[-1],1000000)),len(ids)])
    trans=np.ones(h*w)
    pieces=[]
    for start,stop in zip(chunks,chunks[1:]):
        ix=np.repeat(np.arange(start,stop,dtype=np.int32),counts[start:stop])
        offset=(np.arange(len(ix),dtype=np.int32)
                -(prefix[ix]-counts[ix]-(prefix[start]-counts[start])).astype(np.int32))
        x=lo[ix,0]+offset%dx[ix]
        y=lo[ix,1]+offset//dx[ix]
        u,v=x-uv[ix,0],y-uv[ix,1]
        a,b,c=cov[:,0,0],cov[:,0,1],cov[:,1,1]
        r2=(c[ix]*u*u-2*b[ix]*u*v+a[ix]*v*v)/(a*c-b*b)[ix]
        keep=r2<=2.8**2
        p=y[keep]*w+x[keep]
        order=p.argsort(kind="stable")
        p=p[order]
        g=ids[ix[keep][order]]
        alpha=field["opacity"][g]*np.exp(-.5*r2[keep][order])
        # A_i = alpha_i * product_{k<i} (1-alpha_k) in depth order.
        offsets=np.r_[0,np.cumsum(np.bincount(p,minlength=h*w))]
        logs=np.r_[0.,np.cumsum(np.log1p(-alpha))]
        weight=trans[p]*alpha*np.exp(logs[:-1]-logs[offsets[p]])
        trans*=np.exp(np.diff(logs[offsets]))
        good=weight>1.e-5
        pieces.append((weight[good].astype("f"),p[good],g[good].astype(np.int32)))
    vals,rows,cols=(np.concatenate(items) for items in zip(*pieces))
    return csr_matrix((vals,(rows,cols)),shape=size),z


def _training(field, image, P):
    h,w=image.shape[:2]
    scale=min(1., np.sqrt(250000./(h*w)))
    if scale<1:
        H,W=max(1,round(h*scale)),max(1,round(w*scale))
        image=cv2.resize(image,(W,H),interpolation=cv2.INTER_AREA)
        sy,sx=H/h,W/w
        P=np.array([[sx,0,(sx-1)*.5],[0,sy,(sy-1)*.5],[0,0,1.]])@P
    A,_=composite(field,P,image.shape[:2])
    alpha=np.asarray(A.sum(1)).ravel()
    valid=(alpha>.25)&np.isfinite(image.reshape(-1,3)).all(1)
    target=np.nan_to_num(image.reshape(-1,3),nan=0.)*alpha[:,None]
    mass=A.T@(alpha*valid)
    return A,target,valid,mass


def fit(xyz,normals,images,projections,budget=100000):
    """Learn view-independent radiance by robust fusion and a damped RGB update."""
    images = [np.asarray(image, dtype=np.float32) for image in images]
    projections=np.asarray(projections,dtype=float)
    if not images or projections.shape != (len(images), 3, 4):
        raise ValueError("Expected one 3x4 projection per image")
    for image in images:
        if image.ndim != 3 or image.shape[2] != 3 or min(image.shape) < 1:
            raise ValueError("Expected HxWx3 linear RGB")
        if np.any((image < 0) | (image > 1.000001)):
            raise ValueError("Expected [0,1] linear RGB, NaN allowed as missing data")
    field=_geometry(xyz,normals,budget)
    cache,colors,weights=[],[],[]
    cost=0
    for img,P in zip(images,projections):
        item=_training(field,img,P)
        A,target,valid,mass=item
        cost+=A.nnz*8+target.nbytes+A.indptr.nbytes+mass.nbytes+valid.nbytes
        cache.append(item if cost<220000000 else None)
        colors.append((A.T@(target*valid[:,None]))/np.maximum(mass[:,None],1.e-8))
        weights.append(np.clip(mass/.35,0.,1.))
    colors=np.asarray(colors)
    weights=np.asarray(weights)
    def average(value,wt):
        return (value*wt[:,:,None]).sum(0)/np.maximum(wt.sum(0)[:,None],1.e-8)
    rgb=average(colors,weights)
    for _ in range(3):
        err=np.sqrt(np.mean((colors-rgb)**2,axis=-1))
        robust=weights/np.maximum(1.,err/.047)
        rgb=average(colors,robust)
    variability=np.sqrt(average((colors-rgb)**2,weights).mean(1))
    # Optimize the actual composed color. A^TWA row sums majorize its
    # positive-entry Hessian. The weights stay fixed in this update.
    grad=np.zeros_like(rgb)
    bound=np.zeros(len(rgb))
    loss=0.
    for item,img,P in zip(cache,images,projections):
        A,target,valid,mass=item if item is not None else _training(field,img,P)
        residual=A@rgb-target
        wt=valid/np.maximum(1.,np.sqrt(np.mean(residual**2,axis=1))/.055)
        grad+=A.T@(wt[:,None]*residual)
        bound+=A.T@(wt*np.asarray(A.sum(1)).ravel())
        loss+=float((wt[:,None]*residual**2).sum())
    updated=np.clip(rgb-.85*grad/(bound[:,None]+.04),0,1)
    update=updated-rgb
    upper=loss+float((2*update*grad+bound[:,None]*update**2).sum())
    field.update(rgb=updated.astype("f"),views=weights.sum(0),spread=variability,
                 loss=loss,loss_upper=upper)
    return field


def render(field,projection,shape):
    """Straight linear color and surface evidence, all zero outside the footprint."""
    h,w=shape
    A,z=composite(field,projection,shape)
    alpha=np.asarray(A.sum(1)).ravel().clip(0,1)
    mass=np.maximum(alpha,1.e-8)
    depth=A@z/mass
    depth_cv=np.sqrt(np.maximum(0,(A@(z*z))/mass-depth**2))/np.maximum(depth,1.e-10)
    rgb=(A@field["rgb"])/mass[:,None]
    spread=(A@field["spread"])/mass
    disagreement=np.clip(spread/.16,0,1)
    views=(A@np.minimum(field["views"]/3.,1.))/mass
    support=alpha*views*np.exp(-np.minimum(25.,(depth_cv/.035)**2))*(1.-.78*disagreement)
    normal=_unit(A@field["normal"]).reshape(h,w,3)
    image=rgb.reshape(h,w,3)
    # Contrast, occlusion and a repeatable normal change each support a line.
    edge=np.zeros((h,w))
    mask=(alpha.reshape(h,w)>.3)&(views.reshape(h,w)>.1)
    for axis in (0,1):
        a,b=(np.s_[:-1,:],np.s_[1:,:]) if axis==0 else (np.s_[:,:-1],np.s_[:,1:])
        dc=np.max(abs(image[a]-image[b]),axis=-1)
        da=1.-np.sum(normal[a]*normal[b],axis=-1)
        Z=depth.reshape(h,w)
        dz=abs(Z[a]-Z[b])/np.maximum(np.maximum(Z[a],Z[b]),1.e-10)
        score=np.maximum.reduce((dc/.15,da/.24,dz/.036))*(mask[a]&mask[b])
        edge[a]=np.maximum(edge[a],score)
        edge[b]=np.maximum(edge[b],score)
    def scalar(x):
        return x.reshape(h,w).clip(0,1).astype("f")
    return dict(rgb=image.clip(0,1).astype("f"),depth=depth.reshape(h,w).astype("f"),
                alpha=scalar(alpha),support=scalar(support),disagreement=scalar(disagreement),
                edge=scalar(edge))
