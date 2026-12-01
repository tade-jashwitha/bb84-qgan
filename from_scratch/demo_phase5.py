"""Dynamically demonstrate NumPy linear, activation, normalization, and cGAN forwards."""
import numpy as np
from from_scratch.models import ConditionalGenerator, ConditionalDiscriminator
from from_scratch.models.layers import Linear, LayerNorm
from from_scratch.models.activations import leaky_relu


def main():
    x=np.array([[.2,-.1]],dtype=np.float32)
    w=np.array([[.5,-.25],[.1,.4]],dtype=np.float32)
    b=np.array([.05,-.02],dtype=np.float32)
    linear=Linear(2,2,weight=w,bias=b)
    y=linear(x)
    activated=leaky_relu(y,.2)
    normalized=LayerNorm(2)(activated)
    print("Linear equation: Y = X @ W.T + b")
    print("Input:",x,"\nWeight:",w,"\nBias:",b,"\nLinear output:",y)
    print("LeakyReLU output:",activated,"\nLayerNorm output:",normalized)

    z=np.array([[.1,-.2,.3,0.,.2,-.1,.1,.2,-.2,.1,0.,.1,.2,-.1,.3,0.]],dtype=np.float32)
    c=np.array([[.08,.013625]],dtype=np.float32)
    gen=ConditionalGenerator(seed=2025).eval()
    generated,intermediates=gen(z,c,use_gumbel=False,return_intermediates=True)
    policy=generated["masked_policy"]
    disc=ConditionalDiscriminator(seed=2026).eval()
    logits,d_intermediates=disc(policy,c,return_intermediates=True)
    print("Generator: concat(z,c) -> [Linear, LayerNorm, LeakyReLU, Dropout] x 2 -> family/PIR/probe heads")
    print("Generator intermediate shapes:",{k:v.shape for k,v in intermediates.items() if k.startswith('trunk.')})
    print("Masked policy:",policy,"shape:",policy.shape)
    print("Discriminator: concat(policy,c) -> [spectral Linear, LeakyReLU, Dropout] x 2 -> spectral Linear logit")
    print("Discriminator intermediate shapes:",{k:v.shape for k,v in d_intermediates.items() if k.startswith('net.')})
    print("Discriminator logit:",logits,"shape:",logits.shape)


if __name__=="__main__":main()
