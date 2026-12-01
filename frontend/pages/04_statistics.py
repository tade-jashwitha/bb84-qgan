import math
import numpy as np
import streamlit as st
from frontend.components.common import header,disclaimer
from frontend.adapters.core import defensive_assessment
from from_scratch.math.probability import binary_entropy
from from_scratch.statistics.hypothesis_tests import student_t_two_sided_pvalue,wilcoxon_signed_rank
from from_scratch.bb84.protocol_metrics import conditional_mutual_information

header("STATISTICAL MATHEMATICS", "Finite samples & descriptive statistics", "Interactive count-based calculations using project-owned entropy and Wilson functions, with explicit statistical—not cryptographic—interpretation.")
k,n=st.columns(2)
with k: errors=st.number_input("Observed error count k",min_value=0,max_value=1_000_000,value=6,step=1)
with n: bits=st.number_input("Compared bit count n",min_value=1,max_value=1_000_000,value=200,step=1)
if errors<=bits:
    confidence=st.select_slider("Wilson confidence",[.90,.95,.99,.999],value=.95)
    report=defensive_assessment(transmitted=int(bits),sifted=int(bits),compared=int(bits),errors=int(errors),confidence=float(confidence),limit=None)
    metric=report["metrics"];q=metric["observed_qber"]["value"];interval=metric["wilson_interval"]
    a,b,c=st.columns(3);a.metric("Observed QBER k/n",f"{q:.4%}");b.metric("Wilson lower",f"{interval['lower']:.4%}");c.metric("Wilson upper",f"{interval['upper']:.4%}")
    st.write(f"Interval width: **{interval['width']:.4%}** · descriptive plug-in standard error: **{metric['descriptive_standard_error']['value']:.4%}**")
    st.latex(r"\hat q=\frac{k}{n},\qquad \mathrm{SE}_{plug-in}=\sqrt{\frac{\hat q(1-\hat q)}{n}}")
else: st.error("Errors cannot exceed compared bits.")
st.divider()
st.subheader("Binary Shannon entropy")
p=st.slider("Binary probability p",0.,1.,.2,.01)
st.latex(r"H_2(p)=-p\log_2 p-(1-p)\log_2(1-p),\quad H_2(0)=H_2(1)=0")
st.metric("H₂(p)",f"{binary_entropy(float(p)):.6f} bits / binary symbol")
st.markdown("**Entropy** measures uncertainty in a random variable. For binary variables, the project’s `binary_entropy` function calculates H₂. The BB84 metric module also provides an empirical plug-in conditional mutual information `I(A;E|B)` for equal-length categorical samples; it is uncorrected for finite-sample bias and is not a security proof.")
st.subheader("Mutual information: empirical joint-table example")
st.write("For a 2×2 joint table, `I(X;Y)=H(X)+H(Y)−H(X,Y)`. Values below are calculated from the editable counts; this is a descriptive plug-in estimate.")
defaults=[[45,5],[10,40]]; cells=[]
for i,row in enumerate(defaults):
    cols=st.columns(2)
    cells.append([int(cols[j].number_input(f"Count X={i}, Y={j}",0,100000,row[j],key=f"joint{i}{j}")) for j in range(2)])
table=np.asarray(cells,dtype=float); total=table.sum()
if total:
    joint=table/total; px=joint.sum(1);py=joint.sum(0)
    def H(prob): return float(-sum(v*math.log2(v) for v in prob.ravel() if v>0))
    mi=H(px)+H(py)-H(joint)
    st.metric("Empirical I(X;Y)",f"{mi:.6f} bits / sample")
    st.caption(f"H(X)={H(px):.4f}, H(Y)={H(py):.4f}, H(X,Y)={H(joint):.4f}")
else: st.info("Enter at least one observation to calculate mutual information.")
st.write("A project-owned empirical conditional mutual information example (fixed synthetic categorical table):")
mi=conditional_mutual_information([0,0,1,1,0,1,0,1],
    [0,0,1,1,1,0,0,1],["Z","Z","Z","Z","X","X","X","X"])
st.metric("I(A;E|B), plug-in",f"{mi:.6f} bits")
st.caption("The second categorical label is a fixed toy variable, not an adversary or attack simulation. This function computes the empirical plug-in statistic without bias correction; it is not a security proof.")
st.subheader("Supported paired-test demonstrations")
diff=np.array([.03,.01,-.01,.02,.00,.02,.01,-.02],float)
t=float(diff.mean()/(diff.std(ddof=1)/math.sqrt(len(diff)))) if diff.std(ddof=1)>0 else 0.
st.write(f"Fixed synthetic paired differences (n={len(diff)}): mean={diff.mean():.4f}; two-sided Student t p-value={student_t_two_sided_pvalue(t,len(diff)-1):.4f}; Wilcoxon signed-rank statistic and p-value={wilcoxon_signed_rank(diff)}.")
disclaimer("Wilson intervals quantify uncertainty under a binomial sampling description. They are not composable security bounds. This page never infers adversary presence or secret-key security.")
