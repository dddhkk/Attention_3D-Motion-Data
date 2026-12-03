"""Local spherical cubic transitions: keep limbs from collapsing during handoffs."""
import numpy as np
from unify_body import CHAINS
from course_method import create_height_corrected_target


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def sphere_log(a, b):
    dot=np.clip(np.sum(a*b,axis=-1,keepdims=True),-1.,1.)
    theta=np.arccos(dot)
    tangent=b-dot*a
    # Deterministic great-circle direction for opposite vectors.
    basis=np.eye(3)[np.argmin(np.abs(a),axis=-1)]
    fallback=unit(basis-np.sum(basis*a,axis=-1,keepdims=True)*a)
    tangent=np.where(np.linalg.norm(tangent,axis=-1,keepdims=True)>1e-8,unit(tangent),fallback)
    return tangent*theta


def sphere_exp(a, tangent):
    theta=np.linalg.norm(tangent,axis=-1,keepdims=True)
    return unit(np.cos(theta)*a+np.sin(theta)*unit(tangent))


def slerp(a, b, t):
    return sphere_exp(a, sphere_log(a,b)*t)


def vectors(q):
    hip=(q[...,23,:]+q[...,24,:])/2
    chest=(q[...,11,:]+q[...,12,:])/2
    v=[q[...,24,:]-q[...,23,:],chest-hip,q[...,12,:]-q[...,11,:],q[...,0,:]-chest]
    v += [q[...,b,:]-q[...,a,:] for a,b in CHAINS]
    v += [q[...,j,:]-q[...,0,:] for j in range(1,11)]
    return np.stack(v,axis=-2)


def reconstruct(v):
    q=np.zeros((len(v),33,3),float)
    q[:,23]=-v[:,0]/2;q[:,24]=v[:,0]/2
    q[:,11]=v[:,1]-v[:,2]/2;q[:,12]=v[:,1]+v[:,2]/2
    q[:,0]=v[:,1]+v[:,3]
    for k,(a,b) in enumerate(CHAINS,4):q[:,b]=q[:,a]+v[:,k]
    for k,j in enumerate(range(1,11),4+len(CHAINS)):q[:,j]=q[:,0]+v[:,k]
    return q


def smooth_handoffs(points,cuts,fps):
    """Only replace local transition windows; cluster overlaps once, not in-place."""
    source=np.asarray(points,dtype=float);n=len(source);windows=[]
    for cut in np.unique(cuts):
        # 0.60–0.80s for ordinary transitions; larger pose mismatch gets more time.
        lo=max(0,int(cut)-7);hi=min(n-1,int(cut)+7)
        distance=np.sqrt(np.mean(np.sum((source[hi]-source[lo])**2,axis=-1)))
        radius=int(round(fps*np.clip(.30+.22*distance,.30,.40)))
        lo=max(2,int(cut)-radius);hi=min(n-3,int(cut)+radius)
        if hi<=lo:continue
        if windows and lo<=windows[-1][1]:windows[-1][1]=max(windows[-1][1],hi)
        else:windows.append([lo,hi])
    out=source.copy();mask=np.zeros(n,bool);records=[]
    all_v=vectors(source);lengths=np.linalg.norm(all_v,axis=-1,keepdims=True);directions=unit(all_v)
    for lo,hi in windows:
        duration=hi-lo;t=np.linspace(0,1,duration+1)[:,None,None]
        a,b=directions[lo],directions[hi]
        velocity_a=-sphere_log(a,directions[lo-2])/2
        velocity_b=sphere_log(b,directions[hi+2])/2
        control_a=velocity_a*duration/3;control_b=-velocity_b*duration/3
        # Limit excessive extrapolation from noisy angular velocities.
        norm_a=np.linalg.norm(control_a,axis=-1,keepdims=True);norm_b=np.linalg.norm(control_b,axis=-1,keepdims=True)
        control_a*=np.minimum(1,1.2/np.maximum(norm_a,1e-10));control_b*=np.minimum(1,1.2/np.maximum(norm_b,1e-10))
        c1=sphere_exp(a,control_a);c2=sphere_exp(b,control_b)
        ab=slerp(a,c1,t);bc=slerp(c1,c2,t);cd=slerp(c2,b,t)
        direction=slerp(slerp(ab,bc,t),slerp(bc,cd,t),t)
        ease=t*t*t*(10-15*t+6*t*t)
        length=(1-ease)*lengths[lo]+ease*lengths[hi]
        # Fade into the original motion with zero first/second derivatives at
        # window edges, so bounded control tangents cannot create a new seam.
        edge=np.minimum(np.arange(duration+1),np.arange(duration,-1,-1))/8
        edge=np.clip(edge,0,1)[:,None,None]
        blend=edge**3*(10-15*edge+6*edge**2)
        direction=slerp(directions[lo:hi+1],direction,blend)
        length=(1-blend)*lengths[lo:hi+1]+blend*length
        blended=create_height_corrected_target(reconstruct(direction*length)).astype(points.dtype)
        # Preserve exact endpoint samples and every frame outside these windows.
        blended[0]=points[lo];blended[-1]=points[hi]
        out[lo:hi+1]=blended;mask[lo+1:hi]=True
        records.append({'start_frame':lo,'stop_frame_inclusive':hi,'duration_s':duration/fps,
                        'limited_tangents':int((norm_a>1.2).sum()+(norm_b>1.2).sum())})
    return out.astype(points.dtype),mask,records
