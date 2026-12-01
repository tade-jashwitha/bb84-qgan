"""Small explicit vector-Jacobian products and norm clipping."""
import numpy as np


def linear_backward(x, weight, upstream):
    x, w, g = np.asarray(x), np.asarray(weight), np.asarray(upstream)
    if x.ndim != 2 or w.ndim != 2 or g.shape != (x.shape[0], w.shape[0]) or w.shape[1] != x.shape[1]:
        raise ValueError("linear backward shapes do not match")
    return g @ w, g.T @ x, g.sum(axis=0)


def layer_norm_backward(x, weight, upstream, eps=1e-5):
    x, gamma, g = np.asarray(x), np.asarray(weight), np.asarray(upstream)
    if x.ndim != 2 or gamma.shape != (x.shape[1],) or g.shape != x.shape:
        raise ValueError("layer normalization backward shapes do not match")
    mean=x.mean(axis=1,keepdims=True); centered=x-mean
    inv=1.0/np.sqrt(np.mean(centered*centered,axis=1,keepdims=True)+eps)
    xhat=centered*inv; dxhat=g*gamma
    dx=inv/x.shape[1]*(x.shape[1]*dxhat-dxhat.sum(axis=1,keepdims=True)-xhat*(dxhat*xhat).sum(axis=1,keepdims=True))
    return dx, (g*xhat).sum(axis=0), g.sum(axis=0)


def softmax_backward(probabilities, upstream, axis=-1):
    p,g=np.asarray(probabilities),np.asarray(upstream)
    if p.shape != g.shape: raise ValueError("softmax backward shapes do not match")
    return p*(g-np.sum(g*p,axis=axis,keepdims=True))


def spectral_norm_backward(weight, u, v, sigma, effective_weight_gradient):
    """VJP for W/sigma with detached u,v and sigma=u.T W v."""
    w,u,v,g=map(np.asarray,(weight,u,v,effective_weight_gradient))
    if w.ndim!=2 or u.shape!=(w.shape[0],) or v.shape!=(w.shape[1],) or g.shape!=w.shape or not np.isfinite(sigma) or sigma==0:
        raise ValueError("spectral normalization backward shapes or sigma are invalid")
    return g/sigma-(np.sum(g*w)/(sigma*sigma))*np.outer(u,v)


def clip_grad_norm(gradients, max_norm, *, norm_type=2.0, eps=1e-6):
    """In-place-independent PyTorch-compatible global norm clipping; return (grads,norm)."""
    if max_norm <= 0 or norm_type <= 0: raise ValueError("max_norm and norm_type must be positive")
    gs={k:np.asarray(v) for k,v in gradients.items()}
    if any(not np.all(np.isfinite(g)) for g in gs.values()): raise ValueError("gradients must be finite")
    norm=float(sum(np.sum(np.abs(g)**norm_type) for g in gs.values())**(1.0/norm_type))
    factor=min(1.0,float(max_norm)/(norm+eps))
    return {k:g*factor for k,g in gs.items()},norm
