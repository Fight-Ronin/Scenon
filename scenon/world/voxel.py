"""Solid, supersampled local-grid voxels. No camera-space or object-class rules."""
from __future__ import annotations

import numpy as np
import trimesh as tm
from scenon.style.voxel import _greedy


def _intersections(triangles,sx,sy):
    """Yield centre ray hits in cell coordinates, projected along the last axis."""
    a,b,c = (triangles - [.50000139,.50000271,0.]).transpose(1,0,2)
    u,v = b-a,c-a
    det = u[:,0]*v[:,1]-u[:,1]*v[:,0]
    top = np.minimum(np.floor(np.maximum(np.maximum(a,b),c)[:,:2]).astype(int),[sx-1,sy-1])
    bot = np.maximum(np.ceil(np.minimum(np.minimum(a,b),c)[:,:2]).astype(int),0)
    counts = np.maximum(top-bot+1,0)
    lengths = counts.prod(axis=1) * (np.abs(det)>1e-14)
    stops = np.cumsum(lengths)
    for offset in range(0,stops[-1],180_000):
        n = np.arange(offset,min(offset+180_000,stops[-1]))
        i = np.searchsorted(stops,n,side='right')
        idx = n - stops[i] + lengths[i]
        x = bot[i,0]+idx%counts[i,0]
        y = bot[i,1]+idx//counts[i,0]
        dx,dy = x-a[i,0],y-a[i,1]
        l = (dx*v[i,1]-dy*v[i,0])/det[i]
        m = (dy*u[i,0]-dx*u[i,1])/det[i]
        inside = (l>=0) & (m>=0) & (l+m<=1)
        z = a[i,2] + l*u[i,2]+m*v[i,2]
        yield x[inside],y[inside],z[inside],i[inside]


def _coverage(triangles, shape):
    """Count interior subcell centres along the best projected scan direction.

    Crossing parity is accumulated at the first sample beyond each triangle.
    Use the largest projected area for sloping thin shells. Subpixel ray bias
    avoids double hits at coplanar triangulation edges.
    """
    edge_a, edge_b = triangles[:,1]-triangles[:,0], triangles[:,2]-triangles[:,0]
    axis = np.abs(np.cross(edge_a,edge_b)).sum(axis=0).argmax()
    order = [(axis+1)%3, (axis+2)%3, axis]
    sx,sy,sz = 3*shape[order]
    hits = np.zeros((sx,sy,sz+1),np.uint8)
    for x,y,z,_ in _intersections(triangles[:,:,order]*3,sx,sy):
        np.bitwise_xor.at(hits,(x,y,np.ceil(z-.50000123).clip(0,sz).astype(int)),1)
    np.bitwise_xor.accumulate(hits,axis=2,out=hits)
    # A stray unmatched hit must not fill a column to the edge of the grid.
    hits[hits[:,:,-1]!=0] = 0
    n = hits[:,:,:sz].reshape(sx//3,3,sy//3,3,sz//3,3).sum(axis=(1,3,5),dtype=np.uint8)
    return n.transpose(np.argsort(order))


def _grid(parts,pitch,recover=False):
    if not np.isfinite(pitch) or pitch<=0:
        raise ValueError('Expected positive finite voxel pitch')
    b = np.array([m.bounds for _,m,_ in parts])/pitch
    # Put cells directly on support planes, centre the remaining axes.
    lower = np.floor(b[:,0].min(axis=0)+1e-9)
    upper = np.ceil(b[:,1].max(axis=0)-1e-9)
    if not np.isfinite(b).all() or np.any(upper-lower>8192) or np.prod(upper-lower)>8e6:
        raise ValueError('Excessive grid size, increase block pitch')
    origin = lower.copy()
    size = (upper-lower).astype(int)
    for k in [0,2]:
        if lower[k]<0<upper[k] and abs(lower[k]+upper[k])<1e-8:
            origin[k] += .5
            size[k] -= 1
    labels = np.zeros(size,dtype=np.int32)
    for i,(_,m,_) in enumerate(parts):
        lo = np.clip(np.floor(b[i,0]-origin+1e-9).astype(int),0,size-1)
        hi = np.clip(np.ceil(b[i,1]-origin-1e-9).astype(int),lo+1,size)
        n = _coverage(m.triangles/pitch-origin-lo,hi-lo)
        if recover and not n.any():
            # Retry a missed filament with one ray centred on its thin axes.
            extent = b[i,1]-b[i,0]
            center = b[i].mean(axis=0)-origin
            shift = np.where(extent<1,np.floor(center)+.5-center,0.)
            n = _coverage(m.triangles/pitch-origin-lo+shift,hi-lo)
        # Keep sub-cell skins by adapting the cutoff to their effective
        # thickness. Wide flat pieces still get a full majority vote.
        thickness = 2*abs(m.volume)/(pitch*m.area)
        cutoff = max(1,min(12,round(7*thickness),int(n.max())))
        target = labels[tuple(slice(a,b) for a,b in zip(lo,hi))]
        target[n>=cutoff] = i+1
    return labels,origin


def blocks(parts, pitch):
    """Return (name, mesh, hex) patches. Later solids win overlap; no internal faces."""
    if not parts:
        return []
    grid,origin = _grid(parts,pitch)
    return _mesh(parts,pitch,grid,origin)


def _mesh(parts,pitch,grid,origin,skins=None):
    padded = np.pad(grid,1)
    quads,owners=[],[]
    for axis in range(3):
        for sign in (-1,1):
            u,v = (axis+sign)%3,(axis-sign)%3
            adjacent = [slice(1,-1)]*3
            adjacent[axis]=slice(2,None) if sign==1 else slice(None,-2)
            xyz = np.argwhere((grid>0)&(padded[tuple(adjacent)]==0))
            if not len(xyz):
                continue
            ids = grid[tuple(xyz.T)]
            if skins and (axis,sign) in skins:
                key,owner = skins[axis,sign]
                order = [(axis+1)%3,(axis-1)%3,axis]
                exposed = np.ravel_multi_index(xyz[:,order].T,np.array(grid.shape)[order])
                _,i,j = np.intersect1d(exposed,key,assume_unique=True,return_indices=True)
                ids[i] = owner[j]
            starts,w,h = _greedy(xyz[:,axis],xyz[:,u],xyz[:,v],ids)
            q = np.repeat(xyz[starts,None,:],4,axis=1)
            q[:,:,axis] += int(sign>0)
            q[:,1:3,u] += w[:,None]
            q[:,2:4,v] += h[:,None]
            quads.append(q)
            owners.append(ids[starts])
    if not quads:
        raise ValueError('No occupied cells; try a smaller pitch')
    vertices = (np.vstack(quads)+origin)*pitch
    ids = np.concatenate(owners)
    result = []
    for i,(name,_,color) in enumerate(parts):
        p = vertices[ids==i+1]
        if len(p):
            f = (np.arange(len(p))[:,None]*4+[0,1,2,0,2,3]).reshape(-1,3)
            result.append((name,tm.Trimesh(p.reshape(-1,3),f,process=False),color))
    return result
