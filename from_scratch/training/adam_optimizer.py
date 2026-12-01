"""Named-parameter Adam optimizer implemented directly with NumPy."""
import numpy as np


class AdamOptimizer:
    def __init__(self, parameters, lr=1e-3, betas=(0.9,0.999), eps=1e-8, weight_decay=0.0):
        if lr <= 0 or eps <= 0 or weight_decay < 0 or len(betas)!=2 or not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("invalid Adam hyperparameters")
        if isinstance(parameters,(list,tuple)):
            self.groups=[];self.parameters={}
            for group in parameters:
                if "params" not in group:raise ValueError("parameter group requires params mapping")
                gp=dict(group["params"]);opts={k:v for k,v in group.items() if k!="params"}
                for k,v in gp.items():
                    if k in self.parameters:raise ValueError(f"duplicate parameter name: {k}")
                    self.parameters[k]=v
                self.groups.append({"names":tuple(gp),"lr":float(opts.get("lr",lr)),"betas":tuple(opts.get("betas",betas)),"eps":float(opts.get("eps",eps)),"weight_decay":float(opts.get("weight_decay",weight_decay))})
        else:
            self.parameters=dict(parameters);self.groups=[{"names":tuple(self.parameters),"lr":float(lr),"betas":tuple(betas),"eps":float(eps),"weight_decay":float(weight_decay)}]
        if not self.parameters or any(not isinstance(v,np.ndarray) or not np.issubdtype(v.dtype,np.floating) for v in self.parameters.values()):
            raise TypeError("parameters must be a nonempty mapping of floating NumPy arrays")
        for group in self.groups:
            b=group["betas"]
            if group["lr"]<=0 or group["eps"]<=0 or group["weight_decay"]<0 or len(b)!=2 or not 0<=b[0]<1 or not 0<=b[1]<1:
                raise ValueError("invalid Adam parameter-group hyperparameters")
        self.lr=float(lr);self.beta1,self.beta2=map(float,betas);self.eps=float(eps);self.weight_decay=float(weight_decay)
        self.step_count=0;self.steps={k:0 for k in self.parameters}
        self.m={k:np.zeros_like(v) for k,v in self.parameters.items()};self.v={k:np.zeros_like(v) for k,v in self.parameters.items()}

    def step(self, gradients):
        if not set(gradients).issubset(self.parameters):raise ValueError("gradient keys must be a subset of parameter keys")
        for k,p in self.parameters.items():
            if k not in gradients:continue
            g=np.asarray(gradients[k])
            if g.shape!=p.shape or not np.all(np.isfinite(g)):raise ValueError(f"invalid gradient for {k}")
        self.step_count+=1
        group_by_name={name:group for group in self.groups for name in group["names"]}
        for k,p in self.parameters.items():
            if k not in gradients:continue
            group=group_by_name[k];b1,b2=group["betas"]
            g=np.asarray(gradients[k],dtype=p.dtype)
            if group["weight_decay"]:g=g+group["weight_decay"]*p
            self.steps[k]+=1;t=self.steps[k]
            self.m[k]*=b1;self.m[k]+=(1-b1)*g
            self.v[k]*=b2;self.v[k]+=(1-b2)*g*g
            # Match torch.optim.Adam's non-capturable denominator and epsilon placement.
            step_size=group["lr"]/(1-b1**t)
            denom=np.sqrt(self.v[k])/np.sqrt(1-b2**t)+group["eps"]
            p-=step_size*self.m[k]/denom

    def state_dict(self):
        return {"step":self.step_count,"steps":dict(self.steps),"m":{k:v.copy() for k,v in self.m.items()},"v":{k:v.copy() for k,v in self.v.items()}}

    def load_state_dict(self,state):
        if set(state.get("m",{}))!=set(self.parameters) or set(state.get("v",{}))!=set(self.parameters):raise ValueError("optimizer state keys mismatch")
        for store,name in ((self.m,"m"),(self.v,"v")):
            for k,p in self.parameters.items():
                a=np.asarray(state[name][k]);
                if a.shape!=p.shape or not np.all(np.isfinite(a)):raise ValueError(f"invalid optimizer state for {k}")
                store[k][...]=a
        self.step_count=int(state["step"])
        self.steps={k:int(v) for k,v in state.get("steps",{k:self.step_count for k in self.parameters}).items()}
        if set(self.steps)!=set(self.parameters) or any(v<0 for v in self.steps.values()):raise ValueError("optimizer per-parameter steps are invalid")
        if self.step_count<0:raise ValueError("optimizer step must be nonnegative")
