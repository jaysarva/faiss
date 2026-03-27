Below is a clean rewrite of the theory section with the remaining fixes folded in: Assumption 2 now makes centeredness/unbiasedness explicit, the notation distinguishes stage-level (\delta_0) from query-level (\delta), the cumulative envelope is stated as non-empty only on the joint good event, the cost-aware frontier is strengthened with a strict interior-dominance corollary, and the isotropic crossover is quantified. Panorama’s paper motivates the prefix/tail decomposition and reports transforms that compact over 90% of signal energy into the first half of dimensions; RaBitQ gives an unbiased inner-product estimator with (O(D^{-1/2})) high-probability error in the 1-bit case, while the multi-bit extension keeps the unbiased-estimator viewpoint, proves asymptotically optimal bit–error tradeoffs, and reports an empirical (c_\varepsilon 2^{-B}/\sqrt{D}) law with (c_\varepsilon=5.75) measured experimentally. ([arXiv][1])

## 3. Joint Bounds for Two-Dimensional Refinement

Let (q,v\in\mathbb R^D) be a query and a database vector. Let (T\in O(D)) be the orthogonal transform that defines the refinement order, and write
[
y:=Tq,\qquad x:=Tv.
]
In Panorama mode, (T) is the learned energy-compacting transform; in prefix-native mode, (T=I). For a stage (s=(\ell,B)), define the prefix and tail index sets
[
P_\ell:={1,\dots,\ell},\qquad U_\ell:={\ell+1,\dots,D}.
]

### 3.1 Compatible stages and prefix-local quantization

The first requirement is structural.

**Assumption 1 (prefix-compatible quantization).**
At stage (s=(\ell,B)), quantization acts only on the prefix subspace after applying (T). Equivalently, the stage rotation has block form
[
\widetilde R_{\ell,B}=\operatorname{diag}(R_{\ell,B},I_{D-\ell}),
\qquad R_{\ell,B}\in O(\ell).
]

This assumption is what makes the two prior mechanisms composable. A fresh full-(D) random rotation would mix prefix and tail coordinates and destroy the meaning of “seen” and “unseen” dimensions. Under Assumption 1, prefix distances are preserved inside the first (\ell) transformed coordinates and the residual tail energies remain exactly the same, so the RaBitQ estimator can be applied to the prefix while the Panorama tail bound continues to apply to the suffix.

A small but important consequence is that the RaBitQ guarantee now lives in dimension (\ell), not dimension (D). Standard 1-bit RaBitQ gives a prefix-estimation radius of order (O(\ell^{-1/2})); compared with full-(D) RaBitQ, the stage-((\ell,1)) radius is inflated by
[
\frac{\eta_{\ell,1}}{\eta_{D,1}}=\sqrt{\frac{D}{\ell}}.
]
Thus at (\ell=D/8), the early-stage 1-bit radius is wider by a factor (\sqrt 8\approx 2.83). This is not a defect in the proof; it is the actual price paid for prefix compatibility. RaBitQ’s bound is worst-case over unit vectors, so the anisotropy introduced by energy compaction does not threaten validity. It only means the worst-case prefix bound may be conservative, leaving room for tighter data-dependent constants later. ([arXiv][2])

### 3.2 Centered prefix estimator

Write
[
\alpha_q(\ell):=|y_{P_\ell}|,\qquad
\alpha_v(\ell):=|x_{P_\ell}|,
]
[
r_q(\ell):=|y_{U_\ell}|^2,\qquad
r_v(\ell):=|x_{U_\ell}|^2.
]
If (\alpha_q(\ell)\alpha_v(\ell)=0), then the prefix term is exact and the quantization radius is zero; below assume (\alpha_q(\ell)\alpha_v(\ell)>0). Define unit prefix vectors
[
u_q:=\frac{y_{P_\ell}}{\alpha_q(\ell)},\qquad
u_v:=\frac{x_{P_\ell}}{\alpha_v(\ell)}.
]

The second requirement concerns the estimator itself.

**Assumption 2 (centered stage estimator).**
For every stage (s=(\ell,B)), there exists a centered estimator (\widetilde s_{\ell,B}) of (\langle u_q,u_v\rangle) such that
[
\mathbb E[\widetilde s_{\ell,B}]=\langle u_q,u_v\rangle
]
and, for every stage-level failure budget (\delta_0\in(0,1)),
[
\Pr!\left(
\big|\widetilde s_{\ell,B}-\langle u_q,u_v\rangle\big|
\le \eta_{\ell,B}(\delta_0)
\right)\ge 1-\delta_0.
]

For RaBitQ and its multi-bit extension, the native estimator is already unbiased, so (\widetilde s_{\ell,B}) is just the estimator returned by the quantizer. This centeredness is what justifies the symmetric (\pm\eta_{\ell,B}) interval used below. A biased surrogate, such as a raw PQ distance estimator, would require an explicit bias correction or an asymmetric interval and is therefore outside the scope of the theorem as stated. In practice, Theorem 1 below uses a single-evaluation budget (\delta_0); Section 3.4 then instantiates (\delta_0) by an anytime schedule (\delta_t) to obtain a query-level guarantee. ([arXiv][3])

Scale the centered estimator back to the unnormalized prefix:
[
\widetilde p_{\ell,B}:=\alpha_q(\ell)\alpha_v(\ell)\widetilde s_{\ell,B},
\qquad
p_\ell:=\langle y_{P_\ell},x_{P_\ell}\rangle.
]
Then
[
\Pr!\left(
\big|\widetilde p_{\ell,B}-p_\ell\big|
\le \beta_{\ell,B}(\delta_0)
\right)\ge 1-\delta_0,
\qquad
\beta_{\ell,B}(\delta_0):=\alpha_q(\ell)\alpha_v(\ell)\eta_{\ell,B}(\delta_0).
]

Define the centered estimate of the prefix squared distance,
[
\widetilde d_{\ell,B}:=
\alpha_q(\ell)^2+\alpha_v(\ell)^2-2\widetilde p_{\ell,B},
]
and the exact prefix squared distance,
[
d_{P_\ell}^2:=|y_{P_\ell}-x_{P_\ell}|^2
=\alpha_q(\ell)^2+\alpha_v(\ell)^2-2p_\ell.
]
Therefore,
[
\Pr!\left(
\big|\widetilde d_{\ell,B}-d_{P_\ell}^2\big|
\le \varepsilon_{\ell,B}(\delta_0)
\right)\ge 1-\delta_0,
\qquad
\varepsilon_{\ell,B}(\delta_0):=2\beta_{\ell,B}(\delta_0).
]

For the original 1-bit method, (\eta_{\ell,1}(\delta_0)=\Theta(\sqrt{\log(1/\delta_0)}/\sqrt{\ell})). For the multi-bit extension, the theory gives asymptotically optimal bit–error tradeoffs, while the practical error is well fit by (c_\varepsilon 2^{-B}/\sqrt{m}) on (m)-dimensional unit vectors. In 2DRC, the relevant dimension is the prefix dimension (\ell), so the full-dimensional empirical constant (c_\varepsilon=5.75) should be treated as an initialization, not as a constant that automatically transfers unchanged to prefix-restricted stages. ([arXiv][2])

### 3.3 The joint interval

Because (T) is orthogonal,
[
|q-v|^2=|y-x|^2=d_{P_\ell}^2+d_{U_\ell}^2,
]
where
[
d_{U_\ell}^2:=|y_{U_\ell}-x_{U_\ell}|^2
=r_q(\ell)+r_v(\ell)-2\langle y_{U_\ell},x_{U_\ell}\rangle.
]
By Cauchy–Schwarz,
[
|\langle y_{U_\ell},x_{U_\ell}\rangle|
\le \sqrt{r_q(\ell)r_v(\ell)},
]
so
[
(\sqrt{r_q(\ell)}-\sqrt{r_v(\ell)})^2
\le d_{U_\ell}^2
\le
(\sqrt{r_q(\ell)}+\sqrt{r_v(\ell)})^2.
]

**Theorem 1 (joint 2DRC interval).**
Fix a stage (s=(\ell,B)) and a stage-level failure budget (\delta_0). With probability at least (1-\delta_0),
[
LB_{\ell,B}
===========

\widetilde d_{\ell,B}
-\varepsilon_{\ell,B}(\delta_0)
+(\sqrt{r_q(\ell)}-\sqrt{r_v(\ell)})^2,
]
[
UB_{\ell,B}
===========

\widetilde d_{\ell,B}
+\varepsilon_{\ell,B}(\delta_0)
+(\sqrt{r_q(\ell)}+\sqrt{r_v(\ell)})^2,
]
and
[
LB_{\ell,B}\le |q-v|^2\le UB_{\ell,B}.
]

*Proof.* On the event
[
|\widetilde d_{\ell,B}-d_{P_\ell}^2|\le \varepsilon_{\ell,B}(\delta_0),
]
the exact prefix contribution lies in
[
d_{P_\ell}^2\in
[\widetilde d_{\ell,B}-\varepsilon_{\ell,B},\
\widetilde d_{\ell,B}+\varepsilon_{\ell,B}].
]
The tail contribution lies in
[
d_{U_\ell}^2\in
[(\sqrt{r_q}-\sqrt{r_v})^2,\
(\sqrt{r_q}+\sqrt{r_v})^2].
]
Adding the two intervals yields the result. ∎

This is the desired fusion. The quantizer resolves uncertainty on the seen prefix, while the Cauchy–Schwarz term resolves uncertainty on the unseen suffix. Setting (\varepsilon_{\ell,B}=0) recovers Panorama’s full-precision prefix bound; setting (\ell=D) makes (r_q=r_v=0) and recovers a pure quantized interval.

### 3.4 Query-level correctness and cumulative envelopes

Theorem 1 is a single-evaluation statement. Search invokes many such evaluations adaptively, so we convert it into a query-level guarantee.

Let (t=1,2,\dots) index joint-bound evaluations during a query, and choose
[
\delta_t:=\frac{6\delta}{\pi^2 t^2},
\qquad
\sum_{t=1}^\infty \delta_t\le \delta,
]
where (\delta) is the total query-level failure budget. At evaluation (t), instantiate Theorem 1 with (\delta_0=\delta_t). If the underlying quantizer has a concentration form (\Pr(\text{failure})\le e^{-c\lambda^2}), then choosing
[
\lambda_t=
\sqrt{\frac{1}{c}\log\frac{\pi^2 t^2}{6\delta}}
]
achieves the required (\delta_t), so the extra stage radius grows only like (\sqrt{\log t}).

Define the good event
[
E:=\bigcap_{t\ge 1} E_t,
]
where (E_t) is the event that the (t)-th invoked stage interval is valid. Then
[
\Pr(E)\ge 1-\delta.
]

Because raw stage centers can move, stage intervals need not be nested by themselves. Define cumulative envelopes
[
\underline d_s:=\max_{j\le s} LB_j,\qquad
\overline d_s:=\min_{j\le s} UB_j.
]
On the good event (E), every individual interval contains (|q-v|^2), so the cumulative envelope is both nested and non-empty:
[
\underline d_s\le |q-v|^2\le \overline d_s
\qquad\text{for all }s.
]
Outside (E), which happens with probability at most (\delta), the envelope may invert or become empty, and the guarantee is lost. That edge case is therefore not ignored; it is precisely the query-level failure event already accounted for by the anytime schedule.

**Theorem 2 (safe pruning).**
Condition on the good event (E). Let (\tau_k) be the current exact (k)-th best confirmed distance in the search heap. If
[
\underline d_s>\tau_k,
]
then
[
|q-v|^2>\tau_k.
]
Hence a candidate pruned at stage (s) would also be pruned by an oracle exact verifier under the same threshold.

*Proof.* On (E), (\underline d_s\le |q-v|^2). Therefore (\underline d_s>\tau_k) implies (|q-v|^2>\tau_k). ∎

This is a verification theorem. It says 2DRC adds no extra false negatives beyond the stagewise failure probability already budgeted into (\delta). It does not claim that approximate graph exploration exposes exactly the same candidate set as exact graph exploration.

### 3.5 Tightness and strict dominance under a byte budget

Introduce a general compaction profile. Assume there exist monotone functions
[
g_q,g_v:[0,1]\to[0,1],
\qquad
g_q(0)=g_v(0)=1,\qquad g_q(1)=g_v(1)=0,
]
such that
[
r_q(\ell)\le |q|^2,g_q(\ell/D),\qquad
r_v(\ell)\le |v|^2,g_v(\ell/D).
]
No parametric form is required. Exponential decay, power-law spectra, and directly measured residual-energy curves are all allowed.

The single-stage width is
[
W_{\ell,B}:=UB_{\ell,B}-LB_{\ell,B}
=2\varepsilon_{\ell,B}(\delta_0)+4\sqrt{r_q(\ell)r_v(\ell)},
]
so under the compaction profile,
[
W_{\ell,B}
\le
Q_{\ell,B}(\delta_0)+T_\ell,
]
where
[
Q_{\ell,B}(\delta_0):=2\varepsilon_{\ell,B}(\delta_0),\qquad
T_\ell:=4|q|,|v|\sqrt{g_q(\ell/D)g_v(\ell/D)}.
]

This decomposition is the key tightness statement: unresolved uncertainty is the sum of a prefix-quantization term and an unseen-tail term.

Now impose a byte budget. In a continuous relaxation, let the stage cost be
[
C(\ell,B)=\frac{\ell B}{8},
]
with the convention that (B=32) denotes the exact full-precision endpoint and (Q_{\ell,32}=0). For a fixed budget (C\le 4D), the exact-cost curve is
[
B_C(\ell)=\frac{8C}{\ell},
\qquad
\ell\in\Big[\frac{C}{4},,D\Big].
]
Define the relaxed width objective
[
f_C(\ell):=Q_{\ell,B_C(\ell)}(\delta_0)+T_\ell.
]
The left endpoint (\ell=C/4) is the dimension-only boundary, and the right endpoint (\ell=D) is the bit-only boundary:
[
f_C(C/4)=\mathcal W_{\mathrm{dim}}(C),\qquad
f_C(D)=\mathcal W_{\mathrm{bit}}(C).
]

Weak dominance is immediate: optimizing over both (\ell) and (B) cannot be worse than optimizing over either axis alone. The more useful statement is when the optimum is strictly interior.

**Corollary 1 (strict interior dominance).**
Assume (f_C) is continuous on ([C/4,D]) and differentiable on ((C/4,D)). If
[
f_C'(C/4^+)<0
\qquad\text{and}\qquad
f_C'(D^-) >0,
]
then (f_C) attains a strict minimizer at some
[
\ell^\star\in(C/4,D),
]
and therefore
[
f_C(\ell^\star)<\min{f_C(C/4),,f_C(D)}.
]
So, at budget (C), the 2D optimum is strictly better than both axis-only baselines.

*Proof.* The derivative conditions imply that neither endpoint is a minimizer: the function decreases immediately to the right of (C/4) and increases immediately to the right near (D), equivalently decreases when moving left from (D). By continuity on a compact interval, a minimizer exists; since neither endpoint can minimize, at least one minimizer is interior, and an interior minimum is strictly below both endpoint values. ∎

The derivative has an informative decomposition:
[
f_C'(\ell)
==========

\partial_\ell Q_{\ell,B_C(\ell)}
-\frac{8C}{\ell^2},\partial_B Q_{\ell,B_C(\ell)}
+
T_\ell'.
]
The first and third terms are the gains from seeing more dimensions; the middle term is the penalty for being forced to use fewer bits at fixed byte budget. An interior optimum appears exactly when these effects balance. This is the formal version of the earlier “cost-aware frontier” intuition: strict 2D dominance occurs when both sources of uncertainty matter simultaneously.

### 3.6 Expected pruning and the isotropic crossover

Correctness does not by itself predict speedup. For that, define the margin of an exposed candidate (V) by
[
G:=|q-V|^2-\tau_k,
]
where (\tau_k) is the current exact (k)-NN threshold and the distribution is taken over the candidates actually exposed by the graph search, not over the database as a whole.

Condition on the good event (E). Let
[
W_s(q,V):=\overline d_s-\underline d_s
]
be the cumulative envelope width for candidate (V) at stage (s). Since (\underline d_s\le |q-V|^2\le \overline d_s),
[
\underline d_s \ge |q-V|^2-W_s(q,V).
]
Therefore a candidate is certainly pruned by stage (s) whenever
[
G>W_s(q,V).
]
Hence
[
\Pr(\text{prune by stage }s\mid q,E)
\ge
\Pr!\big(G>W_s(q,V)\mid q\big).
]

This is the exact conservative pruning model. It already shows what controls speedup: pruning improves as the candidate margins move away from zero and as stage widths shrink.

A simpler approximation is useful when widths are concentrated. Let (H_q) be the CDF of margins (G) over graph-exposed candidates. If database vectors have similar norm and energy profiles, which is common for normalized embeddings from a single model, then (W_s(q,V)) is often tightly concentrated around a representative value (w_s(q)). In that case,
[
\Pr(\text{prune by stage }s\mid q,E)
\approx
1-H_q(w_s(q)).
]
For heterogeneous collections, however, width variability matters because (W_s(q,V)) depends on candidate-specific prefix norm and tail energy. In that regime one should retain candidate-specific widths and estimate the joint quantity
[
\Pr!\big(G>W_s(q,V)\mid q\big)
]
directly from logged search traces.

A second caveat is that (H_q) is not a database-wide margin distribution. Graph search preferentially exposes near-query points, so (H_q) is typically concentrated near zero and is often right-skewed. A Gaussian model,
[
G\approx \mathcal N(\mu_q,\sigma_q^2),
]
is therefore only a first-order fit. Under that approximation,
[
\Pr(\text{prune by stage }s\mid q,E)
\approx
1-\Phi!\left(\frac{w_s(q)-\mu_q}{\sigma_q}\right),
]
which gives a practical rule for schedule design: choose stages so that the representative width (w_s(q)) crosses successive quantiles of the exposed-candidate margin distribution.

The isotropic crossover makes the role of compaction explicit. Suppose, for simplicity, that embeddings are norm-normalized and that query and data share a common profile (g). In an isotropic space,
[
g(\rho)=1-\rho,\qquad \rho:=\ell/D,
]
so the tail term becomes
[
T_\rho^{\mathrm{iso}}=4(1-\rho).
]
At half dimension, (\rho=1/2), this gives
[
T_{1/2}^{\mathrm{iso}}=2.
]
Thus even before accounting for quantization error, a half-prefix stage in an isotropic space still carries tail uncertainty of size (2), which is large relative to the small margins typically encountered among graph-exposed candidates.

Now compare this with a compacted space. If (g(1/2)=\gamma), then
[
T_{1/2}^{\mathrm{comp}}=4\gamma.
]
Panorama reports transforms that place over 90% of signal energy in the first half of the dimensions, corresponding to (\gamma\le 0.1). In that case,
[
T_{1/2}^{\mathrm{comp}}\le 0.4,
]
a fivefold reduction relative to the isotropic value (2). That is the crossover in concrete form: with weak compaction, half-prefix pruning is rarely informative; with strong compaction, the same half-prefix stage can already have uncertainty on the same scale as graph-exposed candidate margins. ([arXiv][1])

More generally, let (m_{q,p}) be the ((1-p))-quantile of the exposed-candidate margin distribution (H_q). Early-stage pruning at prefix fraction (\rho) becomes useful when the stage width drops below that quantile:
[
Q_{\rho,B}(\delta_0)+4\sqrt{g_q(\rho)g_v(\rho)},|q|,|v|
;\lesssim;
m_{q,p}.
]
Under isotropy this becomes
[
Q_{\rho,B}(\delta_0)+4(1-\rho)|q|,|v|
;\lesssim;
m_{q,p},
]
which forces (\rho) close to (1) unless the target quantile (m_{q,p}) is unusually large. Under strong compaction, the same crossover happens much earlier because (g(\rho)\ll 1-\rho). This is the regime where a 2D cascade is most effective: the prefix is already informative enough that a modest number of dimensions and a modest number of bits can jointly bring the uncertainty width below the relevant margin quantiles.

That is the theoretical contribution in its final form. The joint interval is valid because the prefix estimator is centered and the quantizer is prefix-compatible; safe pruning holds on the joint good event with probability at least (1-\delta); strict 2D dominance over either axis alone emerges when the fixed-budget objective has an interior optimum; and the benefit is largest in high-dimensional embedding spaces whose signal is front-loaded into early coordinates.

[1]: https://arxiv.org/pdf/2510.00566 "https://arxiv.org/pdf/2510.00566"
[2]: https://arxiv.org/pdf/2409.09913 "https://arxiv.org/pdf/2409.09913"
[3]: https://arxiv.org/html/2405.12497v1 "https://arxiv.org/html/2405.12497v1"

