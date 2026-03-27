# 2DRC: Unifying Progressive Dimensions and Quantized Precision for Graph-Based Vector Search
## Project & Implementation Plan — Updated After Theory Validation

---

## Status Summary

The theory section (§3) has been through three review iterations and is validated:
- **Theorem 1** (joint 2DRC interval): correct, combining prefix-local RaBitQ with Cauchy-Schwarz tail bound
- **Theorem 2** (safe pruning): correct, with anytime confidence schedule
- **Corollary 1** (strict interior dominance): correct, with derivative conditions for the byte-budget frontier
- **Pruning rate model** (§3.6): correct approximation with documented limitations
- **Key assumptions** identified: prefix-compatible quantization (Assumption 1), centered estimator (Assumption 2)
- **Known cost**: prefix-local RaBitQ inflates error by √(D/ℓ) vs. full-D — quantified, not a blocker
- **Remaining theory polish** (can be done in parallel with implementation):
  - One sentence on discrete B rounding in Corollary 1
  - Restore explicit tail-invariance bridge remark
  - Crisp compaction crossover threshold (g(1/2) ≲ c)
  - Worked example for Corollary 1's derivative conditions

**We are now in the implementation phase.**

---

## 1. Papers to Reference

### Already read in depth (theory phase)
1. **Panorama** — Ramani et al., arXiv 2510.00566, Oct 2025. Now in FAISS as `IndexHNSWFlatPanorama`. Dimension-axis parent: learned energy-compacting transform, Cauchy-Schwarz bounds, up to 4× speedup on HNSW.
2. **RaBitQ** — Gao & Long, SIGMOD 2024. Precision-axis parent: 1-bit quantization with unbiased estimator and O(D^{-1/2}) error bound.
3. **Extended RaBitQ** — Gao et al., SIGMOD 2025. Multi-bit extension, asymptotically optimal bit-error tradeoff, empirical c_ε·2^{-B}/√D law.
4. **SymphonyQG** — Gou et al., SIGMOD 2025. RaBitQ + graph integration via FastScan + implicit reranking. Key baseline.
5. **SAQ** — Li et al., Sep 2025. Dimension segmentation + multi-stage estimation. IVF-only, but related work.
6. **RaBitQ Library** — VecDB@ICML 2025. Incremental distance estimation (binary → ex-code). Implementation reference.

### To read during implementation
7. **HNSW** — Malkov & Yashunin, IEEE TPAMI 2020. Reference for search loop modification.
8. **ADSampling** — Gao & Long, SIGMOD 2023. Baseline: random dim subsets in graph search.
9. **MRQ** — "Quantization Meets Projection," Nov 2024. Related work: projection + quantization for IVF.
10. **FaTRQ** — Jan 2026. Related work: progressive residual refinement for far-memory.
11. **Matryoshka Representation Learning** — Kusupati et al., NeurIPS 2022. For Mode B (prefix-native) validation.

---

## 2. Architecture Overview

### What we're building

A modified HNSW search that evaluates each candidate through a 2D refinement cascade, varying both the number of dimensions and the quantization precision simultaneously. The search maintains a priority queue with bounds-aware ordering, and candidates are progressively refined or pruned based on the joint LB/UB from Theorem 1.

### Two modes

**Mode A (general embeddings):** Apply Panorama's learned energy-compacting transform T, then prefix-local RaBitQ at each stage. Requires training T on the dataset.

**Mode B (MRL-native embeddings):** Set T = I, exploit the native prefix structure of Matryoshka-trained models. Zero training cost. This is the primary story.

### Storage per vector

```
┌──────────────────────────────────────────────────────────┐
│ Neighbor IDs                    (M × 4 bytes)            │
├──────────────────────────────────────────────────────────┤
│ 1-bit RaBitQ code, all D dims   (D/8 bytes)             │
│  — prefix sliceable: first ℓ bits = stage-0,1 code      │
├──────────────────────────────────────────────────────────┤
│ RaBitQ scalars: α_v(ℓ) per stage, d_c, d_s  (~32 bytes)│
├──────────────────────────────────────────────────────────┤
│ Cumulative energy sums r_v(ℓ)   ((S+1) × 4 bytes)       │
├──────────────────────────────────────────────────────────┤
│ 4-bit ex-codes, all D dims      (D/2 bytes)             │
│  — prefix sliceable: first ℓ×4 bits = stage-2 code      │
├──────────────────────────────────────────────────────────┤
│ Raw float32 vector               (D × 4 bytes)          │
└──────────────────────────────────────────────────────────┘
```

### Default refinement schedule (D=1536)

```
Stage 0: ℓ=192  (D/8),  B=1   →  24 bytes accessed  (popcount)
Stage 1: ℓ=384  (D/4),  B=1   →  48 bytes accessed  (popcount)
Stage 2: ℓ=768  (D/2),  B=4   → 384 bytes accessed  (SIMD int8)
Stage 3: ℓ=1536 (D),    B=32  →6144 bytes accessed  (float32)
```

Theoretical average bytes/candidate (at 70/20/8/2% pruning split): ~180 bytes vs. 6144 baseline = **34× bandwidth reduction**.

### Critical implementation detail: prefix-compatible quantization

Per Assumption 1, each stage's RaBitQ rotation must be block-diagonal: R_{ℓ,B} ∈ O(ℓ) on the prefix, identity on the tail. In practice, this means:

- Generate a single random orthogonal matrix R ∈ O(D)
- For stage (ℓ, B), use only the top-left ℓ×ℓ block of R as the prefix rotation
- OR (simpler): generate independent R_ℓ ∈ O(ℓ) per stage prefix length

The simpler approach (independent per-stage rotations) is easier to implement but means the 1-bit code at ℓ=192 is not a prefix of the 1-bit code at ℓ=384. If prefix-sliceability is desired (stage 1 reuses stage 0's bits plus new ones), the rotations must be nested — use the same R ∈ O(D) and slice. This is a design choice to resolve in Phase 1.

---

## 3. Implementation Plan

### Phase 1: Core Prototype (Week 1-2)

**Goal:** Working 2DRC search in a FAISS fork, single-threaded, correctness verified on SIFT1M.

**Tasks:**

1. **Fork FAISS.** Clone, build, verify `IndexHNSWFlat` works on SIFT1M.

2. **Implement staged storage.** Create `IndexHNSW2DRC` that, on `add()`:
   - Applies transform T (identity for Mode B, learned for Mode A)
   - Computes and stores 1-bit RaBitQ codes for the full vector (prefix-sliceable)
   - Computes and stores 4-bit Extended RaBitQ ex-codes
   - Computes and stores cumulative energy sums r_v(ℓ) for each stage prefix length
   - Computes and stores RaBitQ correction scalars (α_v, d_c, d_s) per stage

3. **Implement `compute_joint_bound()`.** Given query prefix representations and a candidate's staged codes + energy sums, compute LB_{ℓ,B} and UB_{ℓ,B} per Theorem 1. Both the full bound (with tail lower bound term) and the simplified LB' = d̂ - ε.

4. **Implement `BeamWithBounds` priority queue.** This is the key new data structure:
   - Each entry: (node_id, LB, UB, current_stage, is_confirmed)
   - Pop by lowest LB (optimistic ordering, matching Panorama's (LB+UB)/2 heuristic)
   - Support re-insertion at higher stage after refinement
   - Support confirmed/unconfirmed distinction (confirmed = exact distance computed)
   - Track τ_k (k-th best confirmed distance) for pruning decisions
   - Maintain cumulative envelopes d̲_s, d̄_s per candidate

5. **Implement modified `search()`.** The 2DRC search loop from the project plan §3.2, using the anytime confidence schedule δ_t = 6δ/(π²t²).

6. **Correctness test:** Run 2DRC with schedule [(D, 32)] (single stage, full dims, full precision). Verify identical recall to vanilla HNSW. Then run with the default 4-stage schedule and verify recall ≥ 0.99 at reasonable ef.

7. **Resolve the rotation nesting question.** Benchmark both approaches (shared R sliced vs. independent per-stage R) on SIFT1M. Measure: recall difference, code complexity, and whether prefix-sliceability matters for cache performance.

**Key files to create/modify in FAISS:**
- New: `faiss/IndexHNSW2DRC.h` / `.cpp` — index class, add(), search()
- New: `faiss/impl/RefinementCascade.h` / `.cpp` — joint bound computation, stage management
- New: `faiss/impl/BeamWithBounds.h` / `.cpp` — staged priority queue
- Modify: `faiss/impl/HNSW.cpp` — may need hooks for custom search loop
- Reuse: `faiss/impl/Panorama.h` — energy sum computation infrastructure

**Integration with RaBitQ library:**
- Link against the [RaBitQ-Library](https://github.com/VectorDB-NTU/RaBitQ-Library) (MIT licensed)
- Use its `Rotator` class for generating orthogonal rotations
- Use its `Quantizer` class for code computation
- Use its SIMD distance estimation kernels as building blocks
- Key question: does the library support prefix-restricted rotation out of the box, or do we need to patch it? Check this first.

**Development environment:** Local M4 Max MacBook. hnswlib and FAISS both compile on ARM/macOS. SIFT1M is 512MB — no memory issues. Use NEON intrinsics for local development; port to AVX-512 later.

### Phase 2: SIMD Optimization (Week 3)

**Goal:** Production-quality distance computation at each stage.

**Tasks:**

1. **Stage 0 (1-bit, ℓ=D/8):** Popcount on ℓ/8 bytes.
   - ARM NEON: `vcntq_u8` on 24 bytes (for D=1536, ℓ=192)
   - x86 AVX-512: `VPOPCNTDQ` — 3 × 64-bit popcount
   - Target: < 50ns per candidate

2. **Stage 1 (1-bit, ℓ=D/4):** Extend popcount.
   - If prefix-sliceable: add popcount of the new 24 bytes to stage-0 result
   - If independent rotation: full 48-byte popcount
   - Target: < 100ns per candidate

3. **Stage 2 (4-bit, ℓ=D/2):** 4-bit × 8-bit dot product.
   - Use SymphonyQG's FastScan approach: AVX-512 VNNI (`VPDPBUSD`)
   - ARM NEON: `vmull_u8` + pairwise add
   - Target: < 500ns per candidate

4. **Stage 3 (full precision):** Standard L2/IP on raw float32.
   - Use FAISS's existing optimized distance functions
   - Target: ~2000ns per candidate (D=1536)

5. **Micro-benchmark:** Measure cycles-per-candidate at each stage on both ARM (local) and x86 (remote). Verify that stage-0 is truly "almost free" relative to stage-3.

6. **Joint bound computation overhead:** Measure the cost of computing LB/UB (square roots for tail bound, scaling by α_q·α_v, etc.) separately from the distance estimation itself. This overhead must be small relative to the distance computation savings.

### Phase 3: Embedding Datasets & Validation (Week 4)

**Goal:** Generate evaluation datasets, validate theoretical predictions.

**Tasks:**

1. **Generate MRL-native embeddings:**
   - MSMARCO passages → OpenAI `text-embedding-3-large` (3072-dim, native MRL)
   - Wikipedia-en (22M passages) → Nomic `nomic-embed-text-v1.5` (768-dim, native MRL)
   - arXiv abstracts (2.2M) → OpenAI `text-embedding-3-large` (3072-dim)
   - Cost estimate: ~$200-400 for OpenAI embeddings. Nomic is free/self-hosted.

2. **Measure prefix energy concentration g(ℓ/D) on each dataset.**
   - For each dataset, compute the fraction of L2 energy in the first ℓ dimensions for ℓ/D ∈ {1/16, 1/8, 1/4, 1/2, 3/4}
   - Compare MRL-native vs. non-MRL embeddings (SIFT, GIST)
   - Verify Panorama's >90% energy in first half claim on these specific embeddings
   - **This directly validates the theory's compaction profile g(ℓ/D)**

3. **Measure prefix-local RaBitQ error vs. the √(D/ℓ) inflation prediction.**
   - For each dataset and each prefix length ℓ, compute actual RaBitQ estimation error on the ℓ-dimensional prefix
   - Compare with the predicted η_{ℓ,1} = η_{D,1} · √(D/ℓ)
   - Calibrate the empirical constant c_ε for prefix-restricted stages (the theory notes c_ε = 5.75 is full-D and may not transfer)
   - **This validates Assumption 1's cost and calibrates the implementation**

4. **Measure exposed-candidate margin distribution H_q.**
   - Run vanilla HNSW search, log the exact distances of all visited candidates
   - Compute the margin G = |q-v|² - τ_k for each
   - Fit the distribution: check Gaussian approximation quality, measure μ_q, σ_q
   - **This validates the pruning model from §3.6 and informs schedule design**

5. **Compute the isotropic crossover.**
   - For each dataset, compute T_{1/2} = 4·g(1/2) and compare with the median candidate margin
   - Identify which datasets are in the "favorable regime" (T_{1/2} ≲ median margin)
   - **This produces the concrete crossover threshold missing from the theory**

### Phase 4: Full Benchmarks — 2DRC vs. Baselines (Week 5-6)

**Goal:** The main results table and Pareto curves.

**Methods to compare:**

| Method | Category | Source |
|--------|----------|--------|
| Vanilla HNSW | Baseline | FAISS `IndexHNSWFlat` |
| Panorama-HNSW | Dimension axis only | FAISS `IndexHNSWFlatPanorama` |
| SymphonyQG | Precision axis only | RaBitQ library |
| HNSW + RaBitQ rerank | Two-stage precision | FAISS HNSW + RaBitQ post-hoc |
| ADSampling | Random dim subsets | Author's code (SIGMOD '23) |
| Two-stage Matryoshka AR | Shortlist d/8 → rerank d | Custom implementation |
| **2DRC Mode A** | Ours, learned transform | Our implementation |
| **2DRC Mode B** | Ours, MRL native | Our implementation |

**Experiment 1: QPS vs. Recall Pareto curves (the main result)**

For each dataset × method, sweep search parameters and plot QPS vs. Recall@10. Report QPS at recall = {0.90, 0.95, 0.99}.

Datasets: SIFT1M (128d), GIST1M (960d), MSMARCO (1536d/3072d), Wikipedia (768d), arXiv (3072d).

**Experiment 2: Pruning effectiveness by stage**

For 2DRC on each dataset, measure:
- % of candidates pruned at each stage
- Average bytes accessed per candidate
- Compare predicted pruning rates (from §3.6 model + calibrated H_q) against actual

Present as stacked bar chart. This is the theory-to-experiment bridge.

**Experiment 3: Axis decomposition (super-additivity test)**

The critical experiment for the incrementality concern. Compare four configurations on the same dataset:
1. Full dims, full precision (vanilla HNSW)
2. Progressive dims, full precision (Panorama only)
3. Full dims, progressive precision (RaBitQ cascade only)
4. Progressive dims + progressive precision (2DRC)

Show that QPS(2DRC) > max(QPS(Panorama), QPS(RaBitQ cascade)) at the same recall. If the improvement is merely additive, the novelty argument weakens. If it's super-additive (the 2D frontier bends inward), the argument is strong.

**Experiment 4: Scaling with dimensionality**

Fix dataset size (~5M). Vary D: 256, 512, 768, 1024, 1536, 3072 (using MRL truncation to get different D from the same model). Plot QPS at 0.95 recall vs. D.

Hypothesis: 2DRC's advantage grows with D. This validates §3.6's prediction.

**Experiment 5: Mode A vs. Mode B**

On MRL-native embeddings, compare 2DRC with learned transform vs. raw prefix structure. Measure QPS, recall, and index build time. On non-MRL embeddings, show Mode A still works.

**Experiment 6: Memory footprint**

Table comparing total index memory at 0.95 recall for each method. 2DRC stores more per vector (codes + energy sums + raw vectors) than SymphonyQG (codes only) but may need less graph density.

**Experiment 7: Schedule sensitivity**

Fix MSMARCO-1536. Compare 2-stage through 5-stage schedules. Show the default 4-stage is within 10% of oracle. Also test the balance-curve heuristic from §3.5 (choose stages where 2ε ≈ 4√(r_q·r_v)).

**Experiment 8: Tail latency**

Report P50/P95/P99 per-query latency. 2DRC has variable per-query cost; verify tails are controlled.

### Phase 5: RaBitQ Combination Refinement (Week 7, if time)

**Goal:** Optimize the integration between prefix-local RaBitQ and the cascade.

**Tasks:**
- Test whether SymphonyQG's FastScan packing can be adapted for prefix-restricted codes
- Test incremental distance estimation: reuse stage-0's 1-bit result as the MSB when computing stage-2's 4-bit estimate (if using the same rotation)
- Explore adaptive per-query scheduling: use the first stage's LB/UB spread to decide how aggressively to escalate

### Phase 6: Paper Writing (Week 7-9)

**Outline:**

1. **Introduction** (1.5 pages)
   - Distance computation is 75-99% of HNSW query time (cite Panorama)
   - Prior work attacks from one axis: dimension (Panorama) or precision (RaBitQ/SymphonyQG)
   - We unify both with a 2D cascade, joint bounds, and a byte-budget dominance result
   - On high-dim MRL embeddings: X× over Panorama, Y× over SymphonyQG at 0.95 recall

2. **Background & Motivation** (1.5 pages)
   - HNSW search algorithm
   - Panorama: partial-dimension bounds + energy-compacting transforms
   - RaBitQ: quantized distance estimation with error bounds
   - Profiling: where time goes in HNSW search (distance computation dominates)

3. **Joint Bound Theory** (2.5 pages)
   - §3.1-3.6 from the validated theory draft
   - Include the remaining polish items: discrete-B remark, tail-invariance bridge, worked Corollary 1 example, crisp crossover threshold

4. **2DRC Algorithm** (2 pages)
   - Modified search with BeamWithBounds
   - Refinement schedule design and the balance-curve heuristic
   - Storage layout and prefix-compatible rotation

5. **Implementation** (1 page)
   - SIMD kernels for each stage
   - Integration with FAISS and RaBitQ library
   - Practical rotation nesting decision

6. **Evaluation** (3 pages)
   - Experiments 1-8
   - Theory validation: predicted vs. actual pruning rates, prefix-local error inflation, compaction profiles

7. **Related Work** (1 page)
   - Panorama, RaBitQ/Extended RaBitQ/SymphonyQG, SAQ, MRQ, FaTRQ, ADSampling, FINGER
   - Clear differentiation: "Panorama = dimension axis only; SymphonyQG = precision axis only; SAQ/MRQ = IVF only; FaTRQ = hardware-focused; 2DRC = joint dimension + precision on graphs"

8. **Conclusion** (0.5 pages)

---

## 4. Hardware Plan

**Weeks 1-4 (prototype + SIMD + dataset generation): M4 Max MacBook**
- FAISS compiles on ARM/macOS
- SIFT1M: 512MB, GIST1M: 3.8GB — both fit easily
- MSMARCO at 3072d, float32: ~108GB — tight on 128GB config, use float16 or mmap
- Write SIMD with `#ifdef __ARM_NEON` / `#ifdef __AVX512F__` from the start

**Weeks 5-8 (full benchmarks): Remote x86 instance**
- Target: AWS `c7i.8xlarge` (32 vCPU, Ice Lake, AVX-512) or equivalent Databricks cluster
- 64GB RAM for million-scale, `r7i.16xlarge` (512GB) for Wikipedia-22M and scaling experiments
- All final published numbers must come from x86 with AVX-512 (reviewer expectations)
- Spot instances at ~$1.30/hr for the c7i

**Embedding generation: API calls + local**
- OpenAI embeddings: budget ~$200-400 for MSMARCO + arXiv
- Nomic embeddings: self-hosted, run locally or on a GPU instance
- SIFT/GIST/Deep: pre-existing, download from ANN-benchmarks

---

## 5. Week-by-Week Timeline

| Week | Phase | Milestone | Deliverable |
|------|-------|-----------|-------------|
| 1 | Impl 1 | FAISS fork compiling; staged storage layout; basic joint bound computation | `IndexHNSW2DRC::add()` working |
| 2 | Impl 1 | `BeamWithBounds` queue; modified search loop; correctness tests | First QPS/recall on SIFT1M; correctness verified |
| 3 | Impl 2 | SIMD-optimized stage kernels; micro-benchmarks | Cycles-per-candidate at each stage measured |
| 4 | Impl 3 | Generate embedding datasets; measure g(ℓ/D), prefix-local RaBitQ error, H_q | Theory validation data; crossover threshold identified |
| 5 | Bench | Run all baselines (Panorama, SymphonyQG, ADSampling); Experiments 1-3 | Main Pareto curves; super-additivity test |
| 6 | Bench | Experiments 4-8 (scaling, Mode A/B, memory, schedule, latency) | Complete experimental section |
| 7 | Write | Paper draft: intro, background, theory (polished), algorithm, implementation | Full draft v1 |
| 8 | Write | Evaluation section; figures; related work | Full draft v2 |
| 9 | Polish | Internal review; revise framing; finalize figures | Submit to VLDB |

---

## 6. Risk Register (Updated)

| Risk | Likelihood | Impact | Mitigation | Status |
|------|-----------|--------|------------|--------|
| Joint bound not significantly tighter than individual bounds | Medium | High | Experiment 3 (super-additivity) is the make-or-break test. If gains are only additive, reframe as "systems co-design" contribution. | **Monitor in week 5** |
| Prefix-local RaBitQ error too large at ℓ=D/8 | Medium | Medium | Theory predicts 2.83× inflation, which is manageable. Stage 0 only needs to prune obvious non-neighbors. Validate in week 4. | **Predicted, validate** |
| `BeamWithBounds` queue overhead too high | Medium | Medium | Profile in week 2. If overhead dominates at low ef, add bypass mode. Cascade helps most at high-ef/high-recall. | **Monitor in week 2** |
| Panorama's learned transform conflicts with prefix-local RaBitQ rotation | Low | Medium | Mode B (T=I, MRL embeddings) avoids the issue entirely. Mode A composes transforms. | **Resolved by design** |
| Gains only for D ≥ 1024 | High | Low | Expected and fine — frame as "designed for modern high-dim embeddings." Experiment 4 (scaling) shows the trend. | **Accepted** |
| "Incremental combination" reviewer objection | Medium | High | Theory section has: (a) non-trivial compatibility condition, (b) √(D/ℓ) cost quantification, (c) strict dominance corollary, (d) pruning model. Experiment 3 shows super-additivity. SymphonyQG (SIGMOD '25) is direct precedent for "careful integration" papers. | **Mitigated by theory + precedent** |
| RaBitQ library doesn't support prefix-restricted rotation | Medium | Low | Patch it — the rotation is just a matrix multiply on the prefix, trivial to implement. | **Check in week 1** |
| c_ε = 5.75 doesn't transfer to prefix dimensions | Medium | Low | Calibrate empirically in week 4. Theory already flags this. | **Planned** |

---

## 7. Definition of Done

**Minimum viable paper (VLDB submission):**
- [ ] Theory section polished with remaining items
- [ ] Working FAISS-based implementation with SIMD-optimized stages
- [ ] Pareto curves on ≥ 4 datasets showing 2DRC dominates the frontier
- [ ] Super-additivity demonstrated (Experiment 3)
- [ ] Theory validation: predicted vs. actual pruning rates, prefix error, compaction profiles
- [ ] Comparison against ≥ 4 baselines (vanilla HNSW, Panorama, SymphonyQG, ADSampling)

**Stretch goals (strengthen submission):**
- [ ] Mode A vs. Mode B comparison on MRL and non-MRL embeddings
- [ ] Billion-scale experiment (Deep1B or equivalent)
- [ ] Adaptive per-query scheduling using balance-curve heuristic
- [ ] Open-source release with Python bindings
