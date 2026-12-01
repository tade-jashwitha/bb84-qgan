"""Guarded, small synthetic example of the manual Phase 7 training math.

Run from repository root with: python -m from_scratch.training.manual_training_demo
No project datasets, checkpoints, or experiment scripts are read.
"""
import numpy as np
from from_scratch.models.classical_conditional_generator import ConditionalGenerator
from from_scratch.models.conditional_discriminator import ConditionalDiscriminator
from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
from from_scratch.models.gumbel import gumbel_softmax
from from_scratch.training.adam_optimizer import AdamOptimizer
from from_scratch.training.synthetic_training_step import direct_parameters,controlled_v5_step
from from_scratch.training.parameter_shift_gradients import parameter_shift_vjp


def _run(label,generator,real,condition,latent,target):
    disc=ConditionalDiscriminator(policy_dim=5,condition_dim=2,hidden_dims=(5,3),dropout=0,dtype=np.float64,seed=17)
    gp=direct_parameters(generator,"generator");dp=direct_parameters(disc,"discriminator")
    og=AdamOptimizer(gp,lr=2e-4);od=AdamOptimizer(dp,lr=2e-4)
    before={k:v.copy() for k,v in gp.items()}
    genout=generator(latent,condition,uniform=np.array([[.2,.7],[.8,.3]])) if hasattr(generator,"heads") else generator(latent,condition)
    dlogit=disc(genout["masked_policy"],condition)
    print(f"\n{label}: synthetic forward")
    print("z[0] =",latent[0]);print("c[0] =",condition[0]);print("masked policy[0] =",genout["masked_policy"][0]);print("D logit[0] =",dlogit[0,0])
    if hasattr(generator,"heads"):
        x0=np.concatenate((latent[:1],condition[:1]),axis=1);linear0,norm0,_=generator.layers[0]
        pre=linear0(x0);normalized=norm0(pre);activated=np.where(normalized>=0,normalized,.2*normalized)
        print("G trunk: x[0] =",x0[0],"Linear[0] =",pre[0],"LayerNorm[0] =",normalized[0],"LeakyReLU[0] =",activated[0])
    before_weight=generator.weights.copy() if hasattr(generator,"weights") else None
    if before_weight is not None:
        qf=generator.quantum_features(latent,condition);prob_cot=np.array([[.2,-.1,.3,-.2],[.1,.2,-.3,.4]])
        qv=parameter_shift_vjp(generator.circuit,qf["z_angles"],qf["condition_angles"],generator.weights,prob_cot)
        print("quantum circuit probability[0] =",qf["quantum_probabilities"][0])
        shift=np.pi/2;wp=generator.weights.copy();wm=generator.weights.copy();wp[0,0,0]+=shift;wm[0,0,0]-=shift
        lp=float(np.sum(generator.circuit.run_batch(qf["z_angles"],qf["condition_angles"],wp)["probabilities"]*prob_cot))
        lm=float(np.sum(generator.circuit.run_batch(qf["z_angles"],qf["condition_angles"],wm)["probabilities"]*prob_cot))
        print("parameter-shift L+ =",lp,"L- =",lm,"dL/dweights[0,0,0] =",qv["weights"][0,0,0],"check =",(lp-lm)/2)
    result=controlled_v5_step(generator,disc,og,od,real,condition,latent,qber_target=target,
        uniform=np.array([[.2,.7],[.8,.3]]),max_grad_norm=1.0)
    changed={k:float(np.max(np.abs(gp[k]-before[k]))) for k in gp}
    print("L_D =",result["loss_d"],"L_G =",result["loss_g"])
    print("generator global gradient norm before clipping =",result["grad_norm_g"])
    dfirst=next(iter(result["d_gradients"]));gfirst=next(iter(result["g_gradients"]))
    print("discriminator gradient",dfirst,"[0] =",result["d_gradients"][dfirst].reshape(-1)[0])
    print("clipped generator gradient",gfirst,"[0] =",result["g_gradients"][gfirst].reshape(-1)[0])
    first=next(iter(gp));print("generator parameter",first,"[0] before/after =",before[first].reshape(-1)[0],gp[first].reshape(-1)[0])
    state=og.state_dict();print("Adam m[parameter][0] =",state["m"][first].reshape(-1)[0],"v[parameter][0] =",state["v"][first].reshape(-1)[0])
    if before_weight is not None:print("quantum weight[0,0,0] before/after =",before_weight[0,0,0],generator.weights[0,0,0])


def main():
    np.set_printoptions(precision=6,suppress=True)
    rng=np.random.default_rng(2026);real=rng.uniform(.05,.95,(2,5));condition=np.array([[.08,.02],[.09,.025]],np.float64);latent=rng.normal(size=(2,3));target=np.array([[.05],[.06]],np.float64)
    print("Manual Phase 7 synthetic GAN demonstration")
    print("Equations: Linear y=xW^T+b; BCE dlogit=sigmoid(logit)-target; spectral dW=G/sigma-<G,W>uv^T/sigma^2;")
    print("Gumbel ST dlogit=p*(g-sum(g*p))/tau; quantum dL/dphi=[L(phi+pi/2)-L(phi-pi/2)]/2;")
    print("clip scale=min(1,max_norm/(||g||+1e-6)); Adam m=beta1*m+(1-beta1)g, v=beta2*v+(1-beta2)g^2.")
    logits=np.array([[.4,-.2]],np.float64);uniform=np.array([[.25,.75]],np.float64);hard,cache=gumbel_softmax(logits,.7,uniform=uniform,hard=True,return_intermediates=True)
    print("hard Gumbel forward =",hard[0],"soft surrogate =",cache["soft"][0])
    _run("Classical CGAN",ConditionalGenerator(latent_dim=3,condition_dim=2,hidden_dims=(5,4),dropout=0,dtype=np.float64,seed=11),real,condition,latent,target)
    _run("Hybrid QGAN",ConditionalQuantumGenerator(latent_dim=3,dtype=np.float64,seed=12),real,condition,latent,target)


if __name__=="__main__":main()
