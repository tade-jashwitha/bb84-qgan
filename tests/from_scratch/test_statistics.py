"""Mathematical statistics tests and isolated SciPy/reference comparisons."""
import unittest
import numpy as np
from scipy.special import ndtr,ndtri,gammaincc,gammaln
from scipy.stats import t as scipy_t, wilcoxon
from src.dataset.statistics import (get_standard_normal_quantile as ref_z,
    compute_wilson_score_interval as ref_wilson,classify_feasibility as ref_classify)
from experiments.benchmark_baselines import compute_paired_statistical_comparison as ref_paired
from from_scratch.statistics import (normal_cdf,normal_quantile,standard_normal_critical,
    wilson_interval,classify_feasibility,empirical_outcome_stats,student_t_cdf,
    student_t_quantile,wilcoxon_signed_rank,paired_statistical_comparison)
from from_scratch.statistics import (protocol_aborted,student_t_two_sided_pvalue,
    evaluate_binomial_qber)
from from_scratch.statistics.special_functions import (complementary_error_function,
    log_gamma_positive,regularized_gamma_q)


class DistributionTests(unittest.TestCase):
    def test_project_owned_special_functions_against_scipy(self):
        for a in (.1,.5,1.,2.5,20.):
            self.assertAlmostEqual(log_gamma_positive(a),float(gammaln(a)),delta=3e-14)
            for x in (0.,.001,.2,.9,1.5,5.,50.,1000.):
                self.assertAlmostEqual(regularized_gamma_q(a,x),float(gammaincc(a,x)),delta=3e-14)
        for x in (-8.,-2.,-.1,0.,.1,2.,8.):
            self.assertAlmostEqual(complementary_error_function(x),float(2*(1-ndtr(x*2**.5))),delta=3e-15)
        for args in ((0.,1.),(1.,-1.),(-1.,2.)):
            with self.assertRaises(ValueError):regularized_gamma_q(*args)
        with self.assertRaises(ValueError):log_gamma_positive(0.)

    def test_normal_cdf_and_inverse_extremes(self):
        xs=[-9,-5,-2,-1,0,1,2,5,9]
        for x in xs:self.assertAlmostEqual(normal_cdf(x),float(ndtr(x)),delta=2e-15)
        ps=[1e-14,1e-10,1e-6,.001,.025,.1,.5,.9,.975,.999999,1-1e-10,1-1e-14]
        for p in ps:self.assertAlmostEqual(normal_quantile(p),float(ndtri(p)),delta=2e-12)

    def test_normal_invalid_and_critical_confidence(self):
        for p in (0,1,-.1,1.1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):normal_quantile(p)
        for conf in (0,1,float("nan")):
            with self.assertRaises(ValueError):standard_normal_critical(conf)
        for c in (.9,.95,.99):self.assertAlmostEqual(standard_normal_critical(c),ref_z(c),delta=2e-12)

    def test_wilson_matches_original_all_boundaries(self):
        maxerr=0.0
        for n in (1,2,5,10,37,500,1000):
            for k in sorted({0,n,min(n,1),n//4,n//2,3*n//4,n}):
                for conf in (.9,.95,.99):
                    a=wilson_interval(int(k),int(n),conf);b=ref_wilson(int(k),int(n),conf)
                    for name in ("center","lcb","ucb","margin"):
                        err=abs(getattr(a,name)-getattr(b,name));maxerr=max(maxerr,err)
                        self.assertLessEqual(err,2e-12)
        self.__class__.max_wilson_error=maxerr

    def test_wilson_validation_and_feasibility_boundaries(self):
        for k,n in ((0,0),(-1,10),(11,10)):
            with self.assertRaises((ValueError,TypeError)):wilson_interval(k,n)
        with self.assertRaises(ValueError):wilson_interval(1,2,1.0)
        cases=[(.02,.05,.05),(.02,.0500001,.05),(.0500001,.08,.05),(.05,.08,.05)]
        for lo,hi,b in cases:
            self.assertEqual(classify_feasibility(lo,hi,b).lower(),ref_classify(lo,hi,b).value.lower())
        self.assertEqual(classify_feasibility(.01,.05,.05),"Feasible")
        self.assertEqual(classify_feasibility(.05,.05,.05),"Feasible")
        self.assertEqual(classify_feasibility(.05000001,.06,.05),"Infeasible")
        self.assertEqual(classify_feasibility(.05,.05000001,.05),"Indeterminate")
        self.assertFalse(protocol_aborted(.05,.05))
        self.assertTrue(protocol_aborted(.05000001,.05))
        analysis=evaluate_binomial_qber(5,100,.1,.95)
        self.assertEqual(analysis["qber"],.05)
        self.assertFalse(analysis["protocol_abort"])

    def test_empirical_pass_abort_empty_and_boundaries(self):
        x=empirical_outcome_stats([False]*8+[True]*2)
        self.assertEqual((x.n_trials,x.n_pass,x.n_abort),(10,8,2))
        self.assertAlmostEqual(x.abort_frequency,.2)
        self.assertLessEqual(x.pass_lcb,.8);self.assertGreaterEqual(x.pass_ucb,.8)
        with self.assertRaises(ValueError):empirical_outcome_stats([])


class StudentAndPairedTests(unittest.TestCase):
    def test_student_t_cdf_and_quantile_scipy_parity(self):
        for df in (1,2,5,10,19,100):
            for x in (-10,-2,-.1,0,.1,2,10):
                self.assertAlmostEqual(student_t_cdf(x,df),float(scipy_t.cdf(x,df)),delta=2e-12)
            for p in (.025,.05,.5,.95,.975):
                self.assertAlmostEqual(student_t_quantile(p,df),float(scipy_t.ppf(p,df)),delta=2e-10)
        for df,tval in ((1,1.2),(5,4.7),(19,2.31),(100,12.0)):
            self.assertAlmostEqual(student_t_two_sided_pvalue(tval,df),float(2*scipy_t.sf(tval,df)),delta=2e-13)

    def test_wilcoxon_exact_tied_zero_and_all_zero(self):
        for d in ([1,-2,3,-4,5], [1,1,-2,-3,0,0], [0,0,0,0]):
            stat,p=wilcoxon_signed_rank(d)
            nonzero=np.asarray(d)[np.asarray(d)!=0]
            if len(nonzero):
                ref=wilcoxon(nonzero,zero_method="wilcox",alternative="two-sided",method="auto")
                self.assertAlmostEqual(stat,float(ref.statistic),delta=1e-12)
                self.assertAlmostEqual(p,float(ref.pvalue),delta=1e-12)
            else:self.assertEqual((stat,p),(0.0,1.0))

    def test_wilcoxon_large_tied_asymptotic_reference(self):
        rng=np.random.default_rng(1001);diff=np.round(rng.normal(size=80),1)
        stat,p=wilcoxon_signed_rank(diff)
        ref=wilcoxon(diff,zero_method="wilcox",alternative="two-sided",method="auto")
        self.assertAlmostEqual(stat,float(ref.statistic),delta=1e-12)
        self.assertAlmostEqual(p,float(ref.pvalue),delta=2e-12)

    def test_paired_benchmark_matches_scipy(self):
        a=np.array([.17,.21,.26,.20,.31,.23,.25,.19,.28,.24])
        b=np.array([.15,.24,.22,.21,.29,.25,.26,.17,.27,.23])
        def rows(values):return [{"selection_metrics":{"eve_info_gain":v},"confirmation_metrics":{
            "abort_rate":v/2,"feasibility_rate":1-v/2,"mean_qber":v/3}} for v in values]
        out=paired_statistical_comparison(rows(a),rows(b))["eve_info_gain"]
        all_out=paired_statistical_comparison(rows(a),rows(b))
        all_ref=ref_paired(rows(a),rows(b))
        self.assertEqual(set(all_out),set(all_ref))
        for metric in all_out:
            self.assertEqual(set(all_out[metric]),set(all_ref[metric]))
            for key,value in all_out[metric].items():
                reference=all_ref[metric][key]
                if isinstance(value,list):
                    np.testing.assert_allclose(value,reference,rtol=0,atol=1e-12)
                elif isinstance(value,(int,float)) and value is not None:
                    self.assertAlmostEqual(value,reference,delta=1e-12)
                else:
                    self.assertEqual(value,reference)
        tstat,p=__import__("scipy.stats",fromlist=["ttest_rel"]).ttest_rel(a,b)
        diff=a-b;crit=scipy_t.ppf(.975,len(a)-1);ci=(np.mean(diff)-crit*np.std(diff,ddof=1)/np.sqrt(len(a)),np.mean(diff)+crit*np.std(diff,ddof=1)/np.sqrt(len(a)))
        wr=wilcoxon(diff,zero_method="wilcox",alternative="two-sided",method="auto")
        self.assertAlmostEqual(out["paired_t_statistic"],tstat,places=4)
        self.assertAlmostEqual(out["paired_t_pvalue"],p,delta=2e-12)
        np.testing.assert_allclose(out["ci_95"],np.round(ci,5),atol=1e-10)
        self.assertAlmostEqual(out["wilcoxon_w_statistic"],wr.statistic,delta=1e-12)
        self.assertAlmostEqual(out["wilcoxon_pvalue"],wr.pvalue,delta=1e-12)


if __name__=="__main__":unittest.main()
