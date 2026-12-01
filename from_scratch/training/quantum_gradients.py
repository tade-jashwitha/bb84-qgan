"""Parameter-shift VJPs for the V4 two-qubit rotation circuit."""
import numpy as np


def parameter_shift_vjp(circuit, z_angles, condition_angles, weights, probability_upstream, *, shift=np.pi/2):
    """Differentiate a scalar VJP through each independent rotation occurrence.

    The V4 circuit applies every stored weight once and both encoded angle
    vectors once. All rotations use generators with eigenvalues +/-1/2, so
    dL/dphi = (L(phi+pi/2)-L(phi-pi/2))/2.
    """
    z=np.asarray(z_angles);c=np.asarray(condition_angles);w=np.asarray(weights);g=np.asarray(probability_upstream)
    base=circuit.run_batch(z,c,w)["probabilities"]
    if g.shape!=base.shape: raise ValueError("probability cotangent shape mismatch")
    def scalar(zz,cc,ww):return float(np.sum(circuit.run_batch(zz,cc,ww)["probabilities"]*g))
    def derivative(zz,cc,ww,where,index):
        plus=[zz.copy(),cc.copy(),ww.copy()];minus=[zz.copy(),cc.copy(),ww.copy()]
        plus[where][index]+=shift;minus[where][index]-=shift
        return .5*(scalar(*plus)-scalar(*minus))
    gw=np.empty_like(w,dtype=np.result_type(w,float))
    for ix in np.ndindex(w.shape):gw[ix]=derivative(z,c,w,2,ix)
    gz=np.empty_like(z,dtype=np.result_type(z,float));gc=np.empty_like(c,dtype=np.result_type(c,float))
    for ix in np.ndindex(z.shape):gz[ix]=derivative(z,c,w,0,ix)
    for ix in np.ndindex(c.shape):gc[ix]=derivative(z,c,w,1,ix)
    return {"weights":gw,"z_angles":gz,"condition_angles":gc}
