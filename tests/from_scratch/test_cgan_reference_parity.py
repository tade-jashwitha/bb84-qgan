"""Checkpoint and layer parity checks; PyTorch is reference-only in this test."""
import unittest
from pathlib import Path
import numpy as np
import torch
from src.cgan.models import ConditionalGenerator as TorchGenerator, ConditionalDiscriminator as TorchDiscriminator
from from_scratch.models.layers import Dropout
from from_scratch.models.activations import relu,leaky_relu,sigmoid,tanh,softmax
from from_scratch.models import ConditionalGenerator, ConditionalDiscriminator

ROOT=Path(__file__).resolve().parents[2]
CHECKPOINT=ROOT/'checkpoints/cgan_v5_matched_run1/cgan_v5_matched_epoch_010.pt'


def numpy_state(state):
    return {key:value.detach().cpu().numpy() for key,value in state.items()}


class CheckpointReferenceParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt=torch.load(CHECKPOINT,map_location='cpu',weights_only=True)
        cls.tg=TorchGenerator(latent_dim=16,condition_dim=2,hidden_dims=[128,128],dropout=.1).eval()
        cls.td=TorchDiscriminator(policy_dim=5,condition_dim=2,hidden_dims=[128,64],dropout=.1,use_spectral_norm=True).eval()
        cls.tg.load_state_dict(cls.ckpt['generator_state_dict'],strict=True)
        cls.td.load_state_dict(cls.ckpt['discriminator_state_dict'],strict=True)
        cls.ng=ConditionalGenerator(parameters=numpy_state(cls.ckpt['generator_state_dict']))
        cls.nd=ConditionalDiscriminator(parameters=numpy_state(cls.ckpt['discriminator_state_dict']))
        cls.ng.eval();cls.nd.eval()

    def test_activation_and_fixed_dropout_reference_equations(self):
        x=np.array([[-3.,-.2,0.,.4,4.]],np.float32);tx=torch.from_numpy(x)
        pairs=((relu(x),torch.relu(tx).numpy()),(leaky_relu(x,.2),torch.nn.functional.leaky_relu(tx,.2).numpy()),
               (sigmoid(x),torch.sigmoid(tx).numpy()),(tanh(x),torch.tanh(tx).numpy()),
               (softmax(x),torch.softmax(tx,dim=-1).numpy()))
        for actual,reference in pairs:np.testing.assert_allclose(actual,reference,rtol=1e-6,atol=1e-7)
        mask=np.array([[1,0,1,0,1]],bool);p=.1
        actual=Dropout(p)(x,training=True,mask=mask)
        reference=tx*torch.from_numpy(mask.astype(np.float32))/(1-p)
        np.testing.assert_allclose(actual,reference.numpy(),rtol=0,atol=1e-7)

    def test_generator_checkpoint_mapping_and_every_intermediate(self):
        state=numpy_state(self.ckpt['generator_state_dict'])
        self.assertEqual(set(state),set(self.ng.parameters))
        z=np.random.default_rng(17).normal(size=(5,16)).astype(np.float32)
        c=np.array([[.05,.01],[.07,.012],[.08,.018],[.1,.025],[.11,.03]],np.float32)
        tout={};h=torch.cat((torch.from_numpy(z),torch.from_numpy(c)),dim=-1)
        for i,module in enumerate(self.tg.trunk):
            h=module(h);tout[f'trunk.{i}']=h.detach().numpy().copy()
        logits=self.tg.family_head(h);pir=self.tg.pir_head(h);probe=self.tg.probe_head(h)
        ref=self.tg(torch.from_numpy(z),torch.from_numpy(c),use_gumbel=False)
        out,mid=self.ng(z,c,use_gumbel=False,return_intermediates=True)
        errors=[]
        pairs=[]
        for key,value in tout.items():errors.append(float(np.max(np.abs(mid[key]-value))));pairs.append((mid[key],value))
        for key,value in (("family_logits",logits.detach().numpy()),("pir_logits",pir.detach().numpy()),("probe_logits",probe.detach().numpy())):
            errors.append(float(np.max(np.abs(mid[key]-value))));pairs.append((mid[key],value))
        for key in ('masked_policy','family_weights','alpha','beta','theta_norm','theta_E_rad','family_logits'):
            reference=ref[key].detach().numpy();errors.append(float(np.max(np.abs(out[key]-reference))));pairs.append((out[key],reference))
        self.__class__.generator_max_abs_error=max(errors)
        actual=np.concatenate([x.ravel() for x,_ in pairs]);reference=np.concatenate([y.ravel() for _,y in pairs]);delta=actual-reference
        valid=np.abs(reference)>1e-6
        self.__class__.generator_max_relative_error=float(np.max(np.abs(delta[valid]/reference[valid])))
        self.__class__.generator_rmse=float(np.sqrt(np.mean(delta*delta)))
        self.assertLessEqual(self.__class__.generator_max_abs_error,2e-6)
        self.assertEqual(self.ng.parameter_count,20101)

    def test_discriminator_checkpoint_spectral_state_and_every_intermediate(self):
        state=numpy_state(self.ckpt['discriminator_state_dict'])
        self.assertEqual(set(state),set(self.nd.parameters))
        a=np.array([[1,0,.3,.5,0],[0,1,0,0,.4],[1,0,.2,.7,0]],np.float32)
        c=np.array([[.08,.013],[.09,.02],[.06,.01]],np.float32)
        h=torch.cat((torch.from_numpy(a),torch.from_numpy(c)),dim=-1);ref_inter={}
        for i,module in enumerate(self.td.net):
            h=module(h);ref_inter[f'net.{i}']=h.detach().numpy().copy()
        ref=self.td(torch.from_numpy(a),torch.from_numpy(c)).detach().numpy()
        out,mid=self.nd(a,c,return_intermediates=True)
        errors=[float(np.max(np.abs(mid[key]-value))) for key,value in ref_inter.items()]
        errors.append(float(np.max(np.abs(out-ref))))
        pairs=[(mid[key],value) for key,value in ref_inter.items()]+[(out,ref)]
        self.__class__.discriminator_max_abs_error=max(errors)
        actual=np.concatenate([x.ravel() for x,_ in pairs]);reference=np.concatenate([y.ravel() for _,y in pairs]);delta=actual-reference
        valid=np.abs(reference)>1e-6
        self.__class__.discriminator_max_relative_error=float(np.max(np.abs(delta[valid]/reference[valid])))
        self.__class__.discriminator_rmse=float(np.sqrt(np.mean(delta*delta)))
        self.assertLessEqual(self.__class__.discriminator_max_abs_error,3e-6)
        self.assertEqual(out.shape,(3,1))
        self.assertEqual(self.nd.parameter_count,sum(parameter.numel() for parameter in self.td.parameters()))

    def test_spectral_power_iteration_training_update_matches_reference(self):
        key='net.0.'
        layer=self.nd.layers[0][0]
        source=self.td.net[0]
        x=np.array([[.2,-.1,.4,.3,-.2,.1,.5],[-.3,.2,0.,.7,.1,-.2,.4]],np.float32)
        self.td.train();self.nd.train()
        reference=source(torch.from_numpy(x)).detach().numpy()
        actual=layer(x,training=True)
        self.assertLessEqual(float(np.max(np.abs(actual-reference))),2e-6)
        self.assertLessEqual(float(np.max(np.abs(layer.u-source.parametrizations.weight[0]._u.detach().numpy()))),1e-7)
        self.assertLessEqual(float(np.max(np.abs(layer.v-source.parametrizations.weight[0]._v.detach().numpy()))),1e-7)
        weight=source.parametrizations.weight.original.detach().numpy()
        u=source.parametrizations.weight[0]._u.detach().numpy();v=source.parametrizations.weight[0]._v.detach().numpy()
        sigma=float(u @ weight @ v);effective=weight/sigma
        self.assertLessEqual(float(np.max(np.abs(layer.effective_weight()-effective))),2e-6)


if __name__=='__main__':unittest.main()
