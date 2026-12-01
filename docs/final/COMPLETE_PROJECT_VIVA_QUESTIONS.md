# Viva questions and concise answers

1. **What is the research problem?** The original study evaluates simulated learned policies in a BB84 model; the later defensive task estimates benign-channel expected QBER. These are separate questions.
2. **Is this real QKD?** No. It is a simulator and local research UI; it has no real device/network.
3. **What is BB84?** Alice encodes random bits in one of two conjugate bases; Bob measures in a random basis; matching bases are sifted and sampled for disturbance.
4. **What is QBER?** Errors divided by compared sifted bits when the denominator is positive. It is an empirical statistic.
5. **Why use NumPy?** It provides array/matrix arithmetic and random-number infrastructure. Source algorithms such as gate evolution, channel application, model forward/backward, parameter shifts, clipping and Adam are explicitly implemented for the supported architecture.
6. **Is the software library-free?** No; NumPy is a fundamental dependency. Reference tests and original research use additional frameworks.
7. **What does parameter shift mean?** For a supported single-occurrence Pauli rotation and expectation, the derivative is half the difference at ±π/2 shifts. It is not universal for arbitrary nonlinear losses or repeated gates.
8. **What is the QGAN size?** A two-qubit variational circuit surrounded by classical encoders/readout, classically simulated. This size demonstrates formulas, not advantage.
9. **Was quantum advantage shown?** No. No quantum hardware or fair scalable advantage evidence exists.
10. **What does a Wilson interval provide?** An approximate binomial proportion interval under sampling assumptions; it is not a QKD composable security bound.
11. **What did Phase 11 find?** Direct observed QBER MAE was 0.00605 on test and 0.00550 on held-out conditions, below ridge and MLP. The conditions remain within the designed simulator support.
12. **Why keep a neural baseline that performs poorly?** To report the predeclared comparison honestly; the direct statistic is the stronger baseline for this target.
13. **What is the target?** Simulator-expected mean benign-channel QBER, not an attacker label or secret key.
14. **What is a phase error?** A proof quantity associated with complementary-basis disagreement and key-bit uncertainty; not automatically equal to total observed QBER.
15. **What is smooth min-entropy?** A composable measure of worst-case unpredictability of a key conditioned on Eve, allowing a bounded smoothing distance. Here it appears only in the selected paper's proof, not as an empirically measured project quantity.
16. **Why subtract reconciliation leakage?** Public error-correction messages reveal information; a proof must bound the total leakage.
17. **What does privacy amplification do?** A suitable universal hash compresses a reconciled raw key to reduce Eve's information under the theorem's bound.
18. **Does the Phase 14 evaluator make a key?** No; it computes illustrative conditional theorem arithmetic from synthetic values and always reports uncertified.
19. **Why select TLGR?** Its asymmetric BB84 theorem explicitly separates an X key, Z sampling, finite-size phase-error margin, leakage and security budgets. Its required protocol is not implemented here.
20. **What is the main Phase 11 limitation?** Entirely simulator-generated; held-out-condition data is not external hardware or a new physical distribution.
21. **Were original model results retrained?** No; frozen artifacts and reported research outputs are preserved.
22. **Can the historical training be exactly replayed?** Not established. Some checkpoint/selection lineage and the trained CNOT-free checkpoint are unavailable.
23. **What does a passing test suite establish?** The tested software behavior on those test cases; it does not validate a scientific hypothesis or cryptographic security.
24. **What remains before publication?** Human manuscript authorship/metadata, expert review, claim-by-claim scrutiny, external reproducibility where possible, and a coherent scope decision separating the generative and defensive studies.

## Detailed follow-up answers

### Why is NumPy used if the project implements the mathematics manually?

NumPy supplies basic numerical infrastructure: arrays, matrix multiplication, elementwise operations, reductions and pseudorandom sampling. It is not an autodifferentiation or quantum simulator fallback in the `from_scratch` production path. The supported algorithmic routines—gate/state evolution, Kraus application, BB84 sampling logic, Wilson/statistical calculations, the specified network forward and backward operations, quantum parameter-shift calls, gradient clipping and Adam updates—are implemented in project code and tested against reference fixtures. “From scratch” therefore means the defined operations are explicitly implemented on top of NumPy, not that the project has no dependencies. Reference frameworks remain in research code and validation tests.

### What exactly does the Phase 11 result say?

The task predicts a simulator-computed expected mean QBER for benign channel configurations from sixteen observed count/QBER/Wilson features. The split assigns whole scenario groups. On 54 test records the direct observed error fraction had MAE 0.00605, compared with ridge 0.00704 and a three-seed MLP mean 0.04297. On 36 held-out-condition records the corresponding errors were 0.00550, 0.00604 and 0.03676. MAE is measured in QBER probability units. The held-out groups are new configurations inside the designed simulator support. This does not show device generalization, attack detection, QKD security, or a general law that classical estimators always win.

### Why can’t the Wilson interval be used as a QKD key-security bound?

Wilson quantifies uncertainty for a binomial proportion under its sampling model. A composable QKD proof must bound an adversary's information conditioned on the full public transcript, account for complementary-basis phase errors and finite sampling according to a precise protocol, subtract bounded reconciliation leakage, apply privacy amplification and correctness verification, and compose the authentication failure budget. The Phase 14 evaluator follows one published theorem's conditional arithmetic, but the project's symmetric simulator does not collect the required asymmetric protocol transcript or validate the source and measurement assumptions. It therefore reports no certified key.

### Does the parameter-shift result differentiate the entire QGAN training objective?

The exact shift rule is used for supported single-occurrence Pauli rotations in the project circuit. The resulting probability/observable derivatives are chained through the classical encoder/readout according to the implemented model. The rule is not a universal derivative of an arbitrary nonlinear scalar loss, nor is the simple two-evaluation identity automatically valid for a parameter reused across multiple gates. Controlled gradient tests establish parity for the documented circuit/objective fixtures only.

### Why are the two research tracks separated in the proposed paper plan?

The original generative track asks whether simulated conditional generators can select policy outputs under a simulated trade-off. The defensive track asks whether observed benign-channel counts can estimate expected channel QBER. They use different targets, datasets, baselines and evaluation protocols. A combined manuscript risks implying that the Phase 11 statistical result validates the QGAN or that policy feasibility constitutes defense/security. Separate submissions permit each result and limitation to be stated accurately; a software-artifact overview may cross-reference both without conflating evidence.
