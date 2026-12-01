import numpy as np

from from_scratch.models.layers import LayerNorm
from from_scratch.models.classical_conditional_generator import ConditionalGenerator
from from_scratch.training.gradient_utilities import layer_norm_backward, linear_backward, softmax_backward, clip_grad_norm
from from_scratch.training.losses import binary_cross_entropy_with_logits, mean_squared_error, physical_objective_v5
from from_scratch.training.adam_optimizer import AdamOptimizer


def test_linear_and_layernorm_vjps_finite_difference():
    rng=np.random.default_rng(31);x=rng.normal(size=(3,4));w=rng.normal(size=(2,4));g=rng.normal(size=(3,2))
    dx,dw,db=linear_backward(x,w,g);eps=1e-6
    f=lambda xx,ww:float(np.sum((xx@ww.T)*g))
    for step in (1e-4,1e-5,1e-6):
        xx=x.copy();xx[0,1]+=step;xp=f(xx,w);xx[0,1]-=2*step;xm=f(xx,w)
        assert np.isclose(dx[0,1],(xp-xm)/(2*step),atol=2e-8)
    ww=w.copy();ww[1,2]+=eps;xp=f(x,ww);ww[1,2]-=2*eps;xm=f(x,ww)
    assert np.isclose(dw[1,2],(xp-xm)/(2*eps),atol=1e-7)
    ln=LayerNorm(4,dtype=np.float64);y=ln(x);gx,gg,gb=layer_norm_backward(x,ln.weight,g if g.shape==x.shape else rng.normal(size=x.shape),ln.eps)
    cot=rng.normal(size=x.shape);gx,gg,gb=layer_norm_backward(x,ln.weight,cot,ln.eps)
    for step in (1e-4,1e-5,1e-6):
        xx=x.copy();xx[2,1]+=step;yp=LayerNorm(4,weight=ln.weight,bias=ln.bias,eps=ln.eps,dtype=np.float64)(xx)
        xx[2,1]-=2*step;ym=LayerNorm(4,weight=ln.weight,bias=ln.bias,eps=ln.eps,dtype=np.float64)(xx)
        assert np.isclose(gx[2,1],np.sum((yp-ym)*cot)/(2*step),atol=3e-7)


def test_losses_and_softmax_vjp():
    x=np.array([[-2.,.3],[1.2,-.8]]);y=np.array([[0.,1.],[1.,0.]])
    loss,g=binary_cross_entropy_with_logits(x,y,return_gradient=True)
    for step in (1e-4,1e-5,1e-6):
        xp=x.copy();xp[0,0]+=step;lp=binary_cross_entropy_with_logits(xp,y)
        xp[0,0]-=2*step;lm=binary_cross_entropy_with_logits(xp,y)
        assert np.isclose(g[0,0],(lp-lm)/(2*step),atol=2e-8)
    _,gm=mean_squared_error(x,y,return_gradient=True);assert gm.shape==x.shape
    step=1e-5;xp=x.copy();xp[1,1]+=step;lp=mean_squared_error(xp,y);xp[1,1]-=2*step;lm=mean_squared_error(xp,y)
    assert np.isclose(gm[1,1],(lp-lm)/(2*step),atol=1e-8)
    p=np.array([[.2,.8]]);v=np.array([[2.,-1.]])
    assert np.allclose(softmax_backward(p,v),p*(v-(v*p).sum(axis=1,keepdims=True)))


def test_adam_and_clipping():
    p=np.array([1.,-2.]);opt=AdamOptimizer({"p":p},lr=.01)
    opt.step({"p":np.array([.5,-.25])});assert opt.step_count==1 and not np.array_equal(p,[1.,-2.])
    clipped,norm=clip_grad_norm({"p":np.array([3.,4.])},1.0)
    assert np.isclose(norm,5) and np.linalg.norm(clipped["p"])<1


def test_v5_physical_gradients_finite_difference():
    out={"family_weights":np.array([[.7,.3]]),"alpha":np.array([[.4]]),"theta_E_rad":np.array([[.8]])}
    cond=np.array([[.08,.025]]);target=np.array([[.04]])
    val,g=physical_objective_v5(out,cond,target,return_gradients=True)
    assert val["feasibility_penalty"]>=0 and np.all(np.isfinite(g["alpha_penalty"]))
    for eps in (1e-4,1e-5,1e-6):
        op={k:v.copy() for k,v in out.items()};op["alpha"][0,0]+=eps
        vp=physical_objective_v5(op,cond,target)["feasibility_penalty"]
        op["alpha"][0,0]-=2*eps;vm=physical_objective_v5(op,cond,target)["feasibility_penalty"]
        assert np.isclose(g["alpha_penalty"][0,0],(vp-vm)/(2*eps),rtol=1e-5,atol=1e-7)


def test_generator_backward_returns_all_parameters():
    model=ConditionalGenerator(latent_dim=2,condition_dim=2,hidden_dims=(4,3),dropout=0,dtype=np.float64,seed=2)
    z=np.ones((2,2));c=np.zeros((2,2));o=model(z,c)
    grad=model_backward(model,z,c,o)
    assert set(grad)==set(model.parameters)
    assert all(np.all(np.isfinite(v)) for v in grad.values())


def test_hybrid_qgan_parameter_shift_matches_finite_difference():
    from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
    from from_scratch.training.manual_backpropagation import conditional_quantum_generator_backward
    model=ConditionalQuantumGenerator(latent_dim=3,dtype=np.float64,seed=5)
    z=np.array([[.2,-.4,.7]]);c=np.array([[.08,.025]]);out=model(z,c)
    grads,_=conditional_quantum_generator_backward(model,z,c,{"family_weights":np.array([[.3,-.2]])})
    original=model.weights[0,0,0];eps=1e-6
    model.weights[0,0,0]=original+eps;plus=float(np.sum(model(z,c)["family_weights"]*np.array([[.3,-.2]])))
    model.weights[0,0,0]=original-eps;minus=float(np.sum(model(z,c)["family_weights"]*np.array([[.3,-.2]])))
    model.weights[0,0,0]=original
    assert np.isclose(grads["weights"][0,0,0],(plus-minus)/(2*eps),rtol=2e-5,atol=2e-7)


def model_backward(model,z,c,o):
    from from_scratch.training.manual_backpropagation import conditional_generator_backward
    return conditional_generator_backward(model,z,c,{"masked_policy":np.ones_like(o["masked_policy"])})
