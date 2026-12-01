import unittest
import numpy as np
import torch
import torch.nn.functional as F

from from_scratch.models.classical_conditional_generator import ConditionalGenerator
from from_scratch.models.conditional_discriminator import ConditionalDiscriminator
from from_scratch.training.manual_backpropagation import conditional_discriminator_backward, conditional_generator_backward
from from_scratch.training.gradient_utilities import spectral_norm_backward, clip_grad_norm, linear_backward
from from_scratch.training.adam_optimizer import AdamOptimizer
from from_scratch.training.synthetic_training_step import direct_parameters, controlled_v5_step


class Phase7BReferenceTests(unittest.TestCase):
    metrics={}
    def setUp(self):torch.set_num_threads(1)
    def record(self,key,a,b):
        a=np.asarray(a);b=np.asarray(b);delta=np.abs(a-b);valid=np.abs(b)>1e-12
        self.__class__.metrics[key]={"max_abs":float(delta.max(initial=0)),"max_relative":float((delta[valid]/np.abs(b[valid])).max(initial=0)),"rmse":float(np.sqrt(np.mean(delta**2))),"dtype":str(a.dtype)}

    def test_spectral_norm_vjp_against_torch_detached_vectors(self):
        rng=np.random.default_rng(41);w=rng.normal(size=(4,3));u=rng.normal(size=4);u/=np.linalg.norm(u);v=rng.normal(size=3);v/=np.linalg.norm(v);g=rng.normal(size=w.shape)
        sigma=float(u@w@v);manual=spectral_norm_backward(w,u,v,sigma,g)
        tw=torch.tensor(w,dtype=torch.float64,requires_grad=True);tu=torch.tensor(u);tv=torch.tensor(v);tg=torch.tensor(g)
        loss=((tw/(tu@tw@tv))*tg).sum();loss.backward()
        np.testing.assert_allclose(manual,tw.grad.numpy(),rtol=1e-12,atol=1e-12)
        self.record("spectral detached-vector weight gradient",manual,tw.grad.numpy())
        from torch.nn.utils.parametrizations import spectral_norm as torch_spectral_norm
        from from_scratch.models.layers import SpectralNormLinear
        sl=SpectralNormLinear(3,4,weight=w,bias=np.zeros(4),u=u,v=v,dtype=np.float64)
        tl=torch_spectral_norm(torch.nn.Linear(3,4,bias=False,dtype=torch.float64),n_power_iterations=1,eps=1e-12).eval()
        with torch.no_grad():
            tl.parametrizations.weight.original.copy_(torch.tensor(w));tl.parametrizations.weight[0]._u.copy_(torch.tensor(u));tl.parametrizations.weight[0]._v.copy_(torch.tensor(v))
        xin=rng.normal(size=(2,3));cot=rng.normal(size=(2,4));tout=tl(torch.tensor(xin));(tout*torch.tensor(cot)).sum().backward()
        eff=sl.effective_weight(training=False);_,g_eff,_=linear_backward(xin,eff,cot);g_manual=spectral_norm_backward(w,u,v,float(u@w@v),g_eff)
        np.testing.assert_allclose(tl(torch.tensor(xin)).detach().numpy(),xin@eff.T,rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(g_manual,tl.parametrizations.weight.original.grad.numpy(),rtol=1e-12,atol=1e-12)
        self.record("spectral actual parametrization weight gradient",g_manual,tl.parametrizations.weight.original.grad.numpy())
        sl=SpectralNormLinear(3,4,weight=w,bias=np.zeros(4),u=u,v=v,dtype=np.float64)
        with torch.no_grad():tl.parametrizations.weight.original.copy_(torch.tensor(w));tl.parametrizations.weight[0]._u.copy_(torch.tensor(u));tl.parametrizations.weight[0]._v.copy_(torch.tensor(v))
        sl_eff=sl.effective_weight(training=True);tl.train();ty=tl(torch.tensor(xin))
        np.testing.assert_allclose(sl_eff,tl.parametrizations.weight.original.detach().numpy()/float(tl.parametrizations.weight[0]._u@tl.parametrizations.weight.original@tl.parametrizations.weight[0]._v),rtol=1e-12,atol=1e-12)
        np.testing.assert_allclose(sl.u,tl.parametrizations.weight[0]._u.detach().numpy(),rtol=1e-12,atol=1e-12);np.testing.assert_allclose(sl.v,tl.parametrizations.weight[0]._v.detach().numpy(),rtol=1e-12,atol=1e-12)

    def test_discriminator_parameter_input_and_frozen_parity(self):
        rng=np.random.default_rng(12);model=ConditionalDiscriminator(policy_dim=3,condition_dim=2,hidden_dims=(5,4),dropout=.25,dtype=np.float64,seed=9)
        model.train();x=rng.normal(size=(3,3));c=rng.normal(size=(3,2));masks={0:np.array([[1,0,1,1,0],[1,1,0,1,1],[0,1,1,0,1]],bool),1:np.array([[1,0,1,1],[1,1,0,1],[0,1,1,0]],bool)}
        y,cache=model.forward(x,c,dropout_masks=masks,return_intermediates=True);up=rng.normal(size=y.shape)
        gm,im=conditional_discriminator_backward(model,x,c,up,forward_result=(y,cache))
        tx=torch.tensor(x,dtype=torch.float64,requires_grad=True);tc=torch.tensor(c,dtype=torch.float64,requires_grad=True);tup=torch.tensor(up)
        h=torch.cat((tx,tc),1);refs={}
        for i,(layer,drop) in enumerate(model.layers):
            base=3*i;tw=torch.tensor(layer.weight,dtype=torch.float64,requires_grad=True);tb=torch.tensor(layer.bias,dtype=torch.float64,requires_grad=True)
            if hasattr(layer,'effective_weight'):
                u=torch.tensor(cache['spectral'][i]['u']);v=torch.tensor(cache['spectral'][i]['v']);eff=tw/(u@tw@v)
                refs[f'net.{base}.parametrizations.weight.original']=tw
            else:eff=tw;refs[f'net.{base}.weight']=tw
            refs[f'net.{base}.bias']=tb;h=F.linear(h,eff,tb)
            if i<len(model.layers)-1:
                h=F.leaky_relu(h,.2)
                h=h*torch.tensor(masks[i],dtype=torch.float64)/(1-drop.probability)
        (h*tup).sum().backward()
        np.testing.assert_allclose(im['policy'],tx.grad.numpy()[:,:3],rtol=1e-10,atol=1e-10)
        np.testing.assert_allclose(im['condition'],tc.grad.numpy(),rtol=1e-10,atol=1e-10)
        for key,ref in refs.items():np.testing.assert_allclose(gm[key],ref.grad.numpy(),rtol=1e-10,atol=1e-10,err_msg=key)
        self.record("discriminator input gradient",np.concatenate((im['policy'],im['condition']),axis=1),torch.cat((tx.grad,tc.grad),dim=1).numpy())
        self.record("discriminator all parameter gradients",np.concatenate([gm[k].ravel() for k in sorted(refs)]),np.concatenate([refs[k].grad.numpy().ravel() for k in sorted(refs)]))
        frozen,inputs=conditional_discriminator_backward(model,x,c,up,forward_result=(y,cache),compute_parameter_grads=False)
        self.assertEqual(frozen,{})
        np.testing.assert_allclose(inputs['policy'],im['policy'],rtol=0,atol=0)

    def test_classical_generator_all_parameter_gradients_against_torch(self):
        rng=np.random.default_rng(22);m=ConditionalGenerator(latent_dim=3,condition_dim=2,hidden_dims=(5,4),dropout=.2,dtype=np.float64,seed=3).train()
        z=rng.normal(size=(3,3));c=rng.normal(size=(3,2));masks={0:rng.random((3,5))>.3,1:rng.random((3,4))>.3};u=rng.uniform(.05,.95,(3,2));co={k:rng.normal(size=(3,5 if k=='masked_policy' else 2 if k=='family_weights' else 1)) for k in ('masked_policy','family_weights','alpha','beta','theta_norm')}
        out,cache=m.forward(z,c,tau=.7,uniform=u,dropout_masks=masks,return_intermediates=True)
        manual,mi=conditional_generator_backward(m,z,c,co,tau=.7,uniform=u,forward_result=(out,cache),return_input_gradient=True)
        params={k:torch.tensor(v,dtype=torch.float64,requires_grad=True) for k,v in direct_parameters(m,'generator').items()}
        tz=torch.tensor(z,dtype=torch.float64,requires_grad=True);tc=torch.tensor(c,dtype=torch.float64,requires_grad=True);h=torch.cat((tz,tc),1)
        for i in range(len(m.layers)):
            base=4*i;h=F.linear(h,params[f'trunk.{base}.weight'],params[f'trunk.{base}.bias']);h=F.layer_norm(h,(h.shape[1],),params[f'trunk.{base+1}.weight'],params[f'trunk.{base+1}.bias'],1e-5);h=F.leaky_relu(h,.2);h=h*torch.tensor(masks[i],dtype=torch.float64)/(1-m.layers[i][2].probability)
        logits=F.linear(h,params['family_head.weight'],params['family_head.bias']);g=-torch.log(-torch.log(torch.tensor(u,dtype=torch.float64)));fw=torch.softmax((logits+g)/.7,dim=1)
        pir=torch.sigmoid(F.linear(h,params['pir_head.weight'],params['pir_head.bias']));theta=torch.sigmoid(F.linear(h,params['probe_head.weight'],params['probe_head.bias']))
        outs={'family_weights':fw,'alpha':pir[:,:1],'beta':pir[:,1:2],'theta_norm':theta,'masked_policy':torch.cat((fw[:,:1],fw[:,1:2],fw[:,:1]*pir[:,:1],fw[:,:1]*pir[:,1:2],fw[:,1:2]*theta),1)}
        loss=sum((outs[k]*torch.tensor(v,dtype=torch.float64)).sum() for k,v in co.items());loss.backward()
        for k,p in params.items():np.testing.assert_allclose(manual[k],p.grad.numpy(),rtol=2e-9,atol=2e-9,err_msg=k)
        self.record("classical generator all parameter gradients",np.concatenate([manual[k].ravel() for k in sorted(params)]),np.concatenate([params[k].grad.numpy().ravel() for k in sorted(params)]))
        np.testing.assert_allclose(mi['latent'],tz.grad.numpy(),rtol=2e-9,atol=2e-9);np.testing.assert_allclose(mi['condition'],tc.grad.numpy(),rtol=2e-9,atol=2e-9)
        self.record("classical generator input gradients",np.concatenate((mi['latent'],mi['condition']),axis=1),torch.cat((tz.grad,tc.grad),dim=1).numpy())

    def test_hard_gumbel_surrogate_through_generator_masking(self):
        rng=np.random.default_rng(2027);m=ConditionalGenerator(latent_dim=2,condition_dim=2,hidden_dims=(3,),dropout=0,dtype=np.float64,seed=15).train()
        z=rng.normal(size=(2,2));c=rng.normal(size=(2,2));u=np.array([[.15,.65],[.82,.35]]);cot={'masked_policy':rng.normal(size=(2,5)),'family_weights':rng.normal(size=(2,2))}
        out,cache=m.forward(z,c,tau=.55,uniform=u,hard=True,return_intermediates=True);self.assertTrue(np.all(np.sum(out['family_weights'],axis=1)==1))
        manual=conditional_generator_backward(m,z,c,cot,tau=.55,uniform=u,hard=True,forward_result=(out,cache))
        ps={k:torch.tensor(v,requires_grad=True,dtype=torch.float64) for k,v in direct_parameters(m,'generator').items()};tz=torch.tensor(z,dtype=torch.float64);tc=torch.tensor(c,dtype=torch.float64);h=torch.cat((tz,tc),1)
        h=F.linear(h,ps['trunk.0.weight'],ps['trunk.0.bias']);h=F.layer_norm(h,(3,),ps['trunk.1.weight'],ps['trunk.1.bias'],1e-5);h=F.leaky_relu(h,.2)
        logits=F.linear(h,ps['family_head.weight'],ps['family_head.bias']);gu=-torch.log(-torch.log(torch.tensor(u)));soft=torch.softmax((logits+gu)/.55,dim=1);one=F.one_hot(soft.argmax(dim=1),2).double();fw=one.detach()-soft.detach()+soft
        pp=torch.sigmoid(F.linear(h,ps['pir_head.weight'],ps['pir_head.bias']));theta=torch.sigmoid(F.linear(h,ps['probe_head.weight'],ps['probe_head.bias']))
        mask=torch.cat((fw[:,:1],fw[:,1:2],fw[:,:1]*pp[:,:1],fw[:,:1]*pp[:,1:2],fw[:,1:2]*theta),1)
        ((mask*torch.tensor(cot['masked_policy'])).sum()+(fw*torch.tensor(cot['family_weights'])).sum()).backward()
        for k,p in ps.items():np.testing.assert_allclose(manual[k],p.grad.numpy(),rtol=2e-9,atol=2e-9,err_msg=k)

    def test_adam_and_clipping_parity_multiple_steps(self):
        p0=np.array([.2,-1.3,2.],dtype=np.float64);q0=np.array([[.4,-.2]],dtype=np.float64)
        p=p0.copy();q=q0.copy();manual=AdamOptimizer([{'params':{'p':p},'lr':.004,'betas':(.8,.97),'eps':1e-8},{'params':{'q':q},'lr':.007,'betas':(.8,.97),'eps':1e-8}])
        tp=torch.tensor(p0,requires_grad=True);tq=torch.tensor(q0,requires_grad=True);ref=torch.optim.Adam([{'params':[tp],'lr':.004,'betas':(.8,.97)},{'params':[tq],'lr':.007,'betas':(.8,.97)}])
        for k in range(6):
            gp=np.array([.2+k*.03,-.5,.1-k*.01]);gq=np.array([[.3,-.2+k*.02]])
            manual.step({'p':gp,'q':gq});tp.grad=torch.tensor(gp);tq.grad=torch.tensor(gq);ref.step();ref.zero_grad(set_to_none=True)
            np.testing.assert_allclose(p,tp.detach().numpy(),rtol=2e-14,atol=2e-14);np.testing.assert_allclose(q,tq.detach().numpy(),rtol=2e-14,atol=2e-14)
            st=ref.state[tp];np.testing.assert_allclose(manual.m['p'],st['exp_avg'].numpy(),rtol=1e-15,atol=1e-15);np.testing.assert_allclose(manual.v['p'],st['exp_avg_sq'].numpy(),rtol=1e-15,atol=1e-15)
            self.record("Adam p update",p,tp.detach().numpy());self.record("Adam q update",q,tq.detach().numpy())
        # A missing gradient skips that parameter's moments and per-parameter step, as in torch Adam.
        oldp=p.copy();oldm=manual.m['p'].copy();step_p=manual.steps['p'];manual.step({'q':np.ones_like(q)});tp.grad=None;tq.grad=torch.ones_like(tq);ref.step();ref.zero_grad(set_to_none=True)
        np.testing.assert_array_equal(p,oldp);np.testing.assert_array_equal(manual.m['p'],oldm);self.assertEqual(manual.steps['p'],step_p)
        np.testing.assert_allclose(q,tq.detach().numpy(),rtol=2e-14,atol=2e-14);self.assertEqual(manual.steps['p'],int(ref.state[tp]['step'].item()))
        wd=np.array([.5,-.7],dtype=np.float64);ow=AdamOptimizer({'wd':wd},lr=.01,weight_decay=.2);tw=torch.nn.Parameter(torch.tensor([.5,-.7],dtype=torch.float64));to=torch.optim.Adam([tw],lr=.01,weight_decay=.2)
        for grad in (np.array([.2,.3]),np.array([-.1,.4])):ow.step({'wd':grad});tw.grad=torch.tensor(grad);to.step();to.zero_grad(set_to_none=True)
        np.testing.assert_allclose(wd,tw.detach().numpy(),rtol=2e-14,atol=2e-14)
        g={'p':np.array([3.,4.])};mg,n=clip_grad_norm(g,1.0);tp=torch.nn.Parameter(torch.zeros(2,dtype=torch.float64));tp.grad=torch.tensor([3.,4.],dtype=torch.float64);tn=torch.nn.utils.clip_grad_norm_([tp],1.0)
        np.testing.assert_allclose(n,tn.item(),rtol=0,atol=0);np.testing.assert_allclose(mg['p'],tp.grad.numpy(),rtol=1e-15,atol=1e-15)

    def test_loss_values_gradients_and_quantum_family_gate_against_references(self):
        from from_scratch.training.losses import binary_cross_entropy_with_logits,mean_squared_error,physical_objective_v5,feasibility_loss_v3,_binary_entropy_and_derivative
        x=np.array([[-2.2,.4],[1.3,-.7]],dtype=np.float64);y=np.array([[0.,1.],[1.,0.]],dtype=np.float64)
        lv,lg=binary_cross_entropy_with_logits(x,y,return_gradient=True)
        tx=torch.tensor(x,requires_grad=True);tl=F.binary_cross_entropy_with_logits(tx,torch.tensor(y));tl.backward()
        self.assertAlmostEqual(lv,float(tl.detach()),places=14);np.testing.assert_allclose(lg,tx.grad.numpy(),rtol=1e-14,atol=1e-14)
        self.record("BCE gradient",lg,tx.grad.numpy())
        mv,mg=mean_squared_error(x,y,return_gradient=True);tm=torch.tensor(x,requires_grad=True);tmm=F.mse_loss(tm,torch.tensor(y));tmm.backward()
        self.assertAlmostEqual(mv,float(tmm.detach()),places=14);np.testing.assert_allclose(mg,tm.grad.numpy(),rtol=1e-14,atol=1e-14)
        self.record("MSE gradient",mg,tm.grad.numpy())
        out={'family_weights':np.array([[.7,.3],[.2,.8]],dtype=np.float64),'alpha':np.array([[.4],[.7]],dtype=np.float64),'theta_E_rad':np.array([[.8],[.5]],dtype=np.float64)}
        c=np.array([[.08,.025],[.11,.01]],dtype=np.float64);target=np.array([[.04],[.08]],dtype=np.float64)
        v3,gv3=feasibility_loss_v3(out,c,return_gradients=True)
        tw=torch.tensor(out['family_weights'],requires_grad=True);ta=torch.tensor(out['alpha'],requires_grad=True);tt=torch.tensor(out['theta_E_rad'],requires_grad=True);tc=torch.tensor(c)
        dp=ta/4;dq=torch.sin(tt)**2;noise=tc[:,1:2];safe=torch.clamp(tc[:,:1]-.015,min=0);vp=torch.relu(noise+dp-2*noise*dp-safe);vq=torch.relu(noise+dq-2*noise*dq-safe);tv3=(tw[:,:1]*(vp/.05)**2+tw[:,1:2]*(vq/.05)**2).mean();tv3.backward()
        np.testing.assert_allclose(v3,float(tv3.detach()),rtol=1e-14,atol=1e-14);np.testing.assert_allclose(gv3['family_weights'],tw.grad.numpy(),rtol=1e-13,atol=1e-13);np.testing.assert_allclose(gv3['alpha'],ta.grad.numpy(),rtol=1e-13,atol=1e-13);np.testing.assert_allclose(gv3['theta_E_rad'],tt.grad.numpy(),rtol=1e-13,atol=1e-13)
        probs=np.array([1e-8,1e-7,.5,1-1e-7,1-1e-8],dtype=np.float64);eh,ed=_binary_entropy_and_derivative(probs);tpv=torch.tensor(probs,requires_grad=True);tcl=torch.clamp(tpv,1e-7,1-1e-7);th=-(tcl*torch.log2(tcl)+(1-tcl)*torch.log2(1-tcl));th.sum().backward()
        np.testing.assert_allclose(eh,th.detach().numpy(),rtol=1e-14,atol=1e-14);np.testing.assert_allclose(ed,tpv.grad.numpy(),rtol=1e-13,atol=1e-13)
        # V5 objective: hard-selected forward, straight-through family derivative.
        from src.qgan.physical_objective_v5 import physical_objective
        to={k:torch.tensor(v,requires_grad=(k!='family_weights')) for k,v in out.items()}
        to['family_weights']=torch.tensor(out['family_weights'],requires_grad=True);tcond=torch.tensor(c);ttarget=torch.tensor(target)
        tr=physical_objective(to,tcond,ttarget);tloss=2*tr['feasibility_penalty']-2*tr['information'];tloss.backward()
        nm=physical_objective_v5(out,c,target,return_gradients=True)
        nloss=2*nm[0]['feasibility_penalty']-2*nm[0]['information']
        self.assertAlmostEqual(nloss,float(tloss.detach()),places=13)
        self.record("V5 physical composite objective value",nloss,tloss.detach().numpy())
        np.testing.assert_allclose(2*nm[1]['family_weights_penalty']-2*nm[1]['family_weights'],to['family_weights'].grad.numpy(),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(2*nm[1]['alpha_penalty']-2*nm[1]['alpha'],to['alpha'].grad.numpy(),rtol=2e-12,atol=2e-12)
        np.testing.assert_allclose(2*nm[1]['theta_E_rad_penalty']-2*nm[1]['theta_E_rad'],to['theta_E_rad'].grad.numpy(),rtol=2e-12,atol=2e-12)

    def test_gumbel_hard_forward_soft_surrogate_vjp(self):
        from from_scratch.models.gumbel import gumbel_softmax
        from from_scratch.training.gradient_utilities import softmax_backward
        logits=np.array([[.2,-.5],[1.1,.3]],dtype=np.float64);uniform=np.array([[.1,.7],[.8,.2]],dtype=np.float64);tau=.63;up=np.array([[.3,-.9],[.5,.2]])
        hard,cache=gumbel_softmax(logits,tau,uniform=uniform,hard=True,return_intermediates=True)
        soft=cache['soft'];manual=softmax_backward(soft,up)/tau
        tx=torch.tensor(logits,requires_grad=True);g=-torch.log(-torch.log(torch.tensor(uniform)));s=torch.softmax((tx+g)/tau,dim=-1);one=F.one_hot(torch.argmax(s,dim=-1),2).double();st=one.detach()-s.detach()+s;(st*torch.tensor(up)).sum().backward()
        np.testing.assert_array_equal(hard,one.detach().numpy());np.testing.assert_allclose(manual,tx.grad.numpy(),rtol=1e-14,atol=1e-14)
        self.record("straight-through Gumbel gradient",manual,tx.grad.numpy())

    def test_pennylane_rotation_probability_and_hybrid_gradients_entangled_and_noent(self):
        import pennylane as qml
        from pennylane import numpy as pnp
        from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
        from from_scratch.training.parameter_shift_gradients import parameter_shift_vjp
        from from_scratch.training.manual_backpropagation import conditional_quantum_generator_backward
        from src.qgan.quantum_generator_v4 import ConditionalQuantumGeneratorV4
        from src.qgan.quantum_generator_v4_no_entanglement import ConditionalQuantumGeneratorV4NoEntanglement
        rng=np.random.default_rng(13);z=np.array([[.2,-.3,.1]],np.float64);c=np.array([[.087,.026]],np.float64)
        for ent,ref_cls in ((True,ConditionalQuantumGeneratorV4),(False,ConditionalQuantumGeneratorV4NoEntanglement)):
            torch.manual_seed(71);ref=ref_cls(latent_dim=3).double().eval();state={k:v.detach().numpy() for k,v in ref.state_dict().items()}
            manual=ConditionalQuantumGenerator(latent_dim=3,parameters=state,dtype=np.float64,entanglement=ent).eval()
            out,cache=manual.forward(z,c,return_intermediates=True);upstream=np.array([[.3,-.4,.8,-.2]])
            qg=parameter_shift_vjp(manual.circuit,cache['z_angles'],cache['condition_angles'],manual.weights,upstream)
            dev=qml.device('default.qubit',wires=2)
            @qml.qnode(dev,interface='autograd',diff_method='parameter-shift')
            def qnode(za,ca,w):
                for wire in range(2):qml.RY(za[wire],wires=wire);qml.RX(ca[wire],wires=wire)
                for li in range(w.shape[0]):
                    for wire in range(2):qml.RY(w[li,wire,0],wires=wire);qml.RZ(w[li,wire,1],wires=wire)
                    if ent:qml.CNOT(wires=[0,1])
                return qml.probs(wires=[0,1])
            za=pnp.array(cache['z_angles'][0],requires_grad=True);ca=pnp.array(cache['condition_angles'][0],requires_grad=True);w=pnp.array(manual.weights,requires_grad=True);up=pnp.array(upstream[0])
            grads=qml.grad(lambda a,b,ww:pnp.sum(qnode(a,b,ww)*up),argnums=[0,1,2])(za,ca,w)
            np.testing.assert_allclose(qg['z_angles'][0],grads[0],rtol=2e-8,atol=2e-8);np.testing.assert_allclose(qg['condition_angles'][0],grads[1],rtol=2e-8,atol=2e-8);np.testing.assert_allclose(qg['weights'],grads[2],rtol=2e-8,atol=2e-8)
            self.record(f"PennyLane quantum weight gradients entangled={ent}",qg['weights'],grads[2]);self.record(f"PennyLane encoded angle gradients entangled={ent}",np.concatenate((qg['z_angles'][0],qg['condition_angles'][0])),np.concatenate((grads[0],grads[1])))
            cot={'masked_policy':rng.normal(size=(1,5))};mg,mi=conditional_quantum_generator_backward(manual,z,c,cot)
            tz=torch.tensor(z,requires_grad=True,dtype=torch.float64);tc=torch.tensor(c,requires_grad=True,dtype=torch.float64);tout=ref(tz,tc)
            tloss=sum((tout[k]*torch.tensor(v,dtype=torch.float64)).sum() for k,v in cot.items());tloss.backward()
            ref_params=dict(ref.named_parameters())
            for k,v in mg.items():np.testing.assert_allclose(v,ref_params[k].grad.numpy(),rtol=8e-7,atol=8e-8,err_msg=f'{ent=}, {k}')
            np.testing.assert_allclose(mi['latent'],tz.grad.numpy(),rtol=8e-7,atol=8e-8);np.testing.assert_allclose(mi['condition'],tc.grad.numpy(),rtol=8e-7,atol=8e-8)
            self.record(f"hybrid QGAN all parameter gradients entangled={ent}",np.concatenate([mg[k].ravel() for k in sorted(mg)]),np.concatenate([ref_params[k].grad.numpy().ravel() for k in sorted(mg)]))
            self.record(f"hybrid QGAN input gradients entangled={ent}",np.concatenate((mi['latent'],mi['condition']),axis=1),torch.cat((tz.grad,tc.grad),dim=1).numpy())

    def test_controlled_synthetic_update_and_frozen_discriminator_generator_step(self):
        rng=np.random.default_rng(7);g=ConditionalGenerator(latent_dim=2,condition_dim=2,hidden_dims=(4,3),dropout=.2,dtype=np.float64,seed=8)
        d=ConditionalDiscriminator(policy_dim=5,condition_dim=2,hidden_dims=(4,3),dropout=.2,dtype=np.float64,seed=9)
        pg=direct_parameters(g,'generator');pd=direct_parameters(d,'discriminator');og=AdamOptimizer(pg,lr=1e-3);od=AdamOptimizer(pd,lr=1e-3)
        real=rng.uniform(size=(2,5));condition=np.array([[.08,.02],[.09,.03]]);z=rng.normal(size=(2,2));before_d={k:v.copy() for k,v in pd.items()}
        d_masks={0:np.array([[1,0,1,1],[1,1,0,1]],bool),1:np.array([[1,0,1],[1,1,0]],bool)};g_masks={0:np.array([[1,0,1,1],[1,1,0,1]],bool),1:np.array([[1,0,1],[1,1,0]],bool)}
        result=controlled_v5_step(g,d,og,od,real,condition,z,qber_target=np.array([[.05],[.06]]),uniform=np.array([[.2,.7],[.8,.3]]),dropout_masks=d_masks,generator_dropout_masks=g_masks)
        self.assertTrue(np.isfinite(result['loss_d']) and np.isfinite(result['loss_g']))
        self.assertGreater(result['grad_norm_g'],0);self.assertTrue(any(not np.array_equal(v,before_d[k]) for k,v in pd.items()))
        self.assertTrue(result['discriminator_parameters_unchanged_during_g_step'])
        self.assertFalse(any(np.shares_memory(v,p) for v in result['d_gradients'].values() for p in pg.values()))
        from from_scratch.models.hybrid_quantum_generator import ConditionalQuantumGenerator
        qg=ConditionalQuantumGenerator(latent_dim=2,dtype=np.float64,seed=12);qd=ConditionalDiscriminator(policy_dim=5,condition_dim=2,hidden_dims=(4,3),dropout=0,dtype=np.float64,seed=13)
        qpg=direct_parameters(qg,'generator');qpd=direct_parameters(qd,'discriminator');qog=AdamOptimizer(qpg,lr=1e-3);qod=AdamOptimizer(qpd,lr=1e-3);oldw=qg.weights.copy()
        qr=controlled_v5_step(qg,qd,qog,qod,real,condition,z[:,:2],qber_target=np.array([[.05],[.06]]))
        self.assertTrue(np.isfinite(qr['loss_g']));self.assertGreater(qr['grad_norm_g'],0);self.assertFalse(np.array_equal(oldw,qg.weights))
        self.assertTrue(qr['discriminator_parameters_unchanged_during_g_step'])


if __name__=='__main__':unittest.main()
