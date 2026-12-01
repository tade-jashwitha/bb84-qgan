"""PennyLane/PyTorch reference tests; these frameworks stay test-only."""
import unittest
from pathlib import Path
import numpy as np
import torch
import pennylane as qml
from src.qgan.quantum_generator_v4 import ConditionalQuantumGeneratorV4
from src.qgan.quantum_generator_v4_no_entanglement import ConditionalQuantumGeneratorV4NoEntanglement
from src.cgan.models import ConditionalDiscriminator as TorchDiscriminator
from from_scratch.models import ConditionalQuantumGenerator,ConditionalDiscriminator

ROOT=Path(__file__).resolve().parents[2]
CKPT=ROOT/'checkpoints/qgan_v5_physical_run1/qgan_v5_epoch_008.pt'

def arrays(state):return {k:v.detach().cpu().numpy() for k,v in state.items()}

def qml_state(z,c,w,entanglement=True):
    dev=qml.device('default.qubit',wires=2)
    @qml.qnode(dev)
    def circuit(za,ca,weights):
        for wire in range(2):
            qml.RY(za[wire],wires=wire);qml.RX(ca[wire],wires=wire)
        for layer in range(weights.shape[0]):
            for wire in range(2):
                qml.RY(weights[layer,wire,0],wires=wire);qml.RZ(weights[layer,wire,1],wires=wire)
            if entanglement:qml.CNOT(wires=[0,1])
        return qml.state(),qml.probs(wires=[0,1])
    return circuit(z,c,w)

def phase_aligned_error(actual,reference):
    overlap=np.vdot(reference,actual)
    if abs(overlap)==0:return float(np.max(np.abs(actual-reference)))
    return float(np.max(np.abs(actual-reference*(overlap/abs(overlap)))))

def error_metrics(actual,reference):
    a=np.asarray(actual);r=np.asarray(reference);delta=np.abs(a-r);valid=np.abs(r)>1e-6
    rel=float(np.max(delta[valid]/np.abs(r[valid]))) if np.any(valid) else float('nan')
    return {"max_abs":float(np.max(delta)),"max_relative_above_1e-6":rel,"rmse":float(np.sqrt(np.mean(delta**2)))}

class QGANReferenceParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ckpt=torch.load(CKPT,map_location='cpu',weights_only=True)
        cls.source=ConditionalQuantumGeneratorV4(latent_dim=16,n_qubits=2,n_layers=2).eval()
        cls.source.load_state_dict(cls.ckpt['generator_state_dict'],strict=True)
        cls.manual=ConditionalQuantumGenerator(parameters=arrays(cls.ckpt['generator_state_dict'])).eval()

    def test_checkpoint_parameter_mapping_encoder_circuit_readout_and_policy(self):
        source_state=arrays(self.ckpt['generator_state_dict']);manual=self.manual
        self.assertEqual(set(source_state),set(manual.parameters))
        for key,value in source_state.items():
            self.assertEqual(value.shape,manual.parameters[key].shape,key)
            self.assertEqual(value.dtype,manual.parameters[key].dtype,key)
            np.testing.assert_array_equal(value,manual.parameters[key])
        rng=np.random.default_rng(2026)
        z=np.concatenate((rng.normal(size=(3,16)),np.zeros((1,16))),axis=0).astype(np.float32)
        c=np.array([[.05,.008],[.08,.02],[.11,.04],[.08,.02]],np.float32)
        actual,mid=manual(z,c,return_intermediates=True,return_trace=True)
        with torch.no_grad():
            tz=torch.from_numpy(z);tc=torch.from_numpy(c);tscaled=self.source.normalized_conditions(tc)
            zangles=np.pi*torch.tanh(self.source.latent_encoder(tz));cangles=np.pi*torch.tanh(self.source.condition_encoder(tscaled))
            ref=self.source(tz,tc)
        self.assertLessEqual(float(np.max(np.abs(mid['condition_scaled']-tscaled.numpy()))),1e-7)
        self.assertLessEqual(float(np.max(np.abs(mid['z_angles']-zangles.numpy()))),5e-7)
        self.assertLessEqual(float(np.max(np.abs(mid['condition_angles']-cangles.numpy()))),5e-7)
        pairs={"condition_scaled":(mid['condition_scaled'],tscaled.numpy()),"latent_angles":(mid['z_angles'],zangles.numpy()),"condition_angles":(mid['condition_angles'],cangles.numpy())}
        state_errors=[];prob_errors=[];aligned_states=[];reference_states=[];reference_probs=[]
        for i in range(len(z)):
            # Feed identical encoded angles and weights to isolate the circuit arithmetic.
            state,p=qml_state(mid['z_angles'][i].astype(np.float64),mid['condition_angles'][i].astype(np.float64),arrays(self.ckpt['generator_state_dict'])['weights'].astype(np.float64))
            state_errors.append(phase_aligned_error(mid['quantum_states'][i],state))
            prob_errors.append(float(np.max(np.abs(mid['quantum_probabilities'][i]-p))))
            overlap=np.vdot(state,mid['quantum_states'][i]);aligned_states.append(mid['quantum_states'][i]/(overlap/abs(overlap)))
            reference_states.append(state);reference_probs.append(p)
        self.__class__.checkpoint_state_error=max(state_errors);self.__class__.checkpoint_probability_error=max(prob_errors)
        self.assertLessEqual(self.__class__.checkpoint_state_error,1e-7)
        self.assertLessEqual(self.__class__.checkpoint_probability_error,1e-7)
        pairs['quantum_state_phase_aligned']=(np.stack(aligned_states),np.stack(reference_states))
        pairs['quantum_probabilities']=(mid['quantum_probabilities'],np.stack(reference_probs))
        self.assertEqual(mid['quantum_probabilities'].shape,(4,4))
        for key in ('family_weights','alpha','beta','theta_norm','theta_E_rad','masked_policy'):
            error=float(np.max(np.abs(actual[key]-ref[key].detach().numpy())))
            setattr(self.__class__,f'checkpoint_{key}_error',error)
            self.assertLessEqual(error,1e-6,key)
            pairs[key]=(actual[key],ref[key].detach().numpy())
        with torch.no_grad():
            reference_probabilities,_=self.source.quantum_features(tz,tc)
            rfeatures=torch.cat((reference_probabilities,tscaled),dim=1)
            rhidden=self.source.readout[1](self.source.readout[0](rfeatures))
            rlogits=self.source.readout[2](rhidden)
        for key,reference in (("readout_features",rfeatures),("readout_hidden",rhidden),("readout_logits",rlogits)):
            error=float(np.max(np.abs(mid[key]-reference.numpy())))
            setattr(self.__class__,f'checkpoint_{key}_error',error)
            self.assertLessEqual(error,1e-6,key)
            pairs[key]=(mid[key],reference.numpy())
        self.__class__.phase6_metrics={key:error_metrics(*value) for key,value in pairs.items()}
        self.assertEqual((manual.parameter_count,manual.quantum_parameter_count,manual.classical_parameter_count),(437,8,429))

    def test_frozen_checkpoint_discriminator_compatibility(self):
        td=TorchDiscriminator(policy_dim=5,condition_dim=2,hidden_dims=[128,64],dropout=.1,use_spectral_norm=True).eval()
        td.load_state_dict(self.ckpt['discriminator_state_dict'],strict=True)
        nd=ConditionalDiscriminator(parameters=arrays(self.ckpt['discriminator_state_dict'])).eval()
        result=self.manual(np.array([[.1]*16],np.float32),np.array([[.08,.02]],np.float32))
        c=np.array([[.08,.02]],np.float32)
        with torch.no_grad():ref=td(torch.from_numpy(result['masked_policy']),torch.from_numpy(c)).numpy()
        out=nd(result['masked_policy'],c)
        self.assertLessEqual(float(np.max(np.abs(out-ref))),3e-6)
        self.__class__.discriminator_metrics=error_metrics(out,ref)

    def test_independent_initialization_and_no_entanglement_variant(self):
        torch.manual_seed(183);source=ConditionalQuantumGeneratorV4().eval()
        params=arrays(source.state_dict());manual=ConditionalQuantumGenerator(parameters=params).eval()
        z=np.random.default_rng(8).normal(size=(2,16)).astype(np.float32);c=np.array([[.05,.01],[.1,.03]],np.float32)
        with torch.no_grad():ref=source(torch.from_numpy(z),torch.from_numpy(c))
        actual=manual(z,c)
        self.assertLessEqual(float(np.max(np.abs(actual['masked_policy']-ref['masked_policy'].numpy()))),1e-6)

        torch.manual_seed(274);noent_source=ConditionalQuantumGeneratorV4NoEntanglement().eval()
        noent=ConditionalQuantumGenerator(entanglement=False,parameters=arrays(noent_source.state_dict())).eval()
        with torch.no_grad():nref=noent_source(torch.from_numpy(z),torch.from_numpy(c))
        nout,nmid=noent(z,c,return_intermediates=True)
        self.assertLessEqual(float(np.max(np.abs(nout['masked_policy']-nref['masked_policy'].numpy()))),1e-6)
        self.assertEqual([op[0] for op in nmid['gate_operations']].count('CNOT'),0)

if __name__=='__main__':unittest.main()
