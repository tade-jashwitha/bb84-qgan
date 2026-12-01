"""Deterministic and weighted NumPy minibatches with PyTorch loader semantics."""
from __future__ import annotations
import numpy as np
from from_scratch.dataset.partitioning import partition_records
from from_scratch.dataset.sampling import PolicyDataset,sample_indices


class BatchIterator:
    def __init__(self,dataset:PolicyDataset,batch_size:int,*,shuffle=False,weighted=False,
                 seed=None,num_samples=None,replacement=None,drop_last=False):
        if isinstance(batch_size,bool) or not isinstance(batch_size,(int,np.integer)) or batch_size<1:
            raise ValueError("batch_size must be a positive integer")
        if weighted and len(dataset)==0:raise ValueError("cannot weighted-sample an empty dataset")
        if num_samples is None:num_samples=len(dataset)
        if isinstance(num_samples,bool) or not isinstance(num_samples,(int,np.integer)) or num_samples<0:
            raise ValueError("num_samples must be a nonnegative integer")
        if weighted and not replacement and num_samples>len(dataset):raise ValueError("sample size exceeds dataset without replacement")
        if replacement is None:replacement=bool(weighted)
        self.dataset=dataset;self.batch_size=int(batch_size);self.shuffle=bool(shuffle)
        self.weighted=bool(weighted);self.rng=np.random.default_rng(seed);self.num_samples=int(num_samples)
        self.replacement=bool(replacement);self.drop_last=bool(drop_last)

    def __len__(self):
        n=self.num_samples
        return n//self.batch_size if self.drop_last else (n+self.batch_size-1)//self.batch_size

    def indices(self):
        n=len(self.dataset)
        if self.weighted:return sample_indices(self.dataset.sample_weights,self.num_samples,self.rng,self.replacement)
        if self.shuffle:
            if self.num_samples>n and not self.replacement:raise ValueError("sample size exceeds dataset")
            if self.replacement:return self.rng.integers(0,n,size=self.num_samples,dtype=np.int64)
            return self.rng.permutation(n)[:self.num_samples]
        if self.num_samples>n:raise ValueError("sequential iteration cannot exceed dataset length")
        return np.arange(self.num_samples,dtype=np.int64)

    def __iter__(self):
        idx=self.indices()
        for start in range(0,len(idx),self.batch_size):
            batch_idx=idx[start:start+self.batch_size]
            if self.drop_last and len(batch_idx)<self.batch_size:break
            yield {"indices":batch_idx,"condition":self.dataset.conditions[batch_idx],
              "policy":self.dataset.policies[batch_idx],"info_gain":self.dataset.info_gains[batch_idx],
              "weight":self.dataset.sample_weights[batch_idx]}


def create_policy_datasets(records,*,tau_I=0.10,include_null=False,normalizer=None,
                           filter_feasible=True):
    return {p:PolicyDataset.from_records(records,partition=p,filter_feasible=filter_feasible,
       tau_I=tau_I,include_null=include_null,normalizer=normalizer) for p in ("train","val","test")}
