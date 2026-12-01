"""Framework-independent QGAN demonstration using fixed synthetic inputs."""
import numpy as np
from from_scratch.models import ConditionalQuantumGenerator,ConditionalDiscriminator


def main():
    z=np.array([[.1,-.2,.3,0.,.2,-.1,.1,.2,-.2,.1,0.,.1,.2,-.1,.3,0.]],np.float32)
    c=np.array([[.08,.013625]],np.float32)
    model=ConditionalQuantumGenerator(seed=61).eval()
    output,mid=model(z,c,return_intermediates=True,return_trace=True)
    print("Latent z:",z);print("Observable condition c=[QBER budget, estimated noise]:",c)
    print("Condition normalization:",(c-model.encoder.condition_center)/model.encoder.condition_scale,"-> clipped:",mid['condition_scaled'])
    print("Classical latent encoder output:",mid['latent_linear'])
    print("Classical condition encoder output:",mid['condition_linear'])
    print("Circuit rotation angles: latent",mid['z_angles'],"condition",mid['condition_angles'])
    print("Initial state |00>:",output['initial_quantum_states'][0])
    print("Ordered PennyLane-equivalent circuit operations and states:")
    for item in mid['gate_traces'][0]:
        if item['operation']=="CNOT":print("  CNOT control=wire0 target=wire1 ->",item['state'])
        else:print(f"  {item['operation']}({item['angle']:.7f}) on wire {item['wire']} ->",item['state'])
    print("Final quantum state:",output['quantum_states'][0])
    print("Analytic computational-basis probabilities [00,01,10,11]:",output['quantum_probabilities'][0])
    print("Probability sum:",float(output['quantum_probabilities'][0].sum()))
    print("Readout feature vector [4 probabilities, 2 scaled conditions]:",mid['readout_features'])
    print("Readout hidden tanh values:",mid['readout_hidden'])
    print("Readout output logits:",mid['readout_logits'])
    print("Masked canonical policy:",output['masked_policy'],"shape:",output['masked_policy'].shape)
    discriminator=ConditionalDiscriminator(seed=62).eval()
    logit=discriminator(output['masked_policy'],c)
    print("Compatible Phase 5 discriminator logit:",logit,"shape:",logit.shape)
    print("Quantum engine: explicit RY/RX/RZ/CNOT matrices and statevector updates; no PennyLane or sampling.")
    print("Classical layers: NumPy Linear/tanh/softmax/sigmoid; no PyTorch or autodiff.")


if __name__=="__main__":main()
