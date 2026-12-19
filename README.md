# AI Culture Mind

**Research author:** Hayden Austin

**Current repository review:** 2026-08-26

**Licence:** [Apache-2.0](LICENSE)

AI Culture Mind is a claim-separated mathematical and machine-learning
research workspace. It is not one model, one theorem, or one umbrella claim.
The repository preserves exact mathematics, empirical model work, negative
results, preregistered failures, compilers, benchmarks, and historical
prototypes under different evidence contracts.

Start with the [research-programme index](research-programs/README.md). Use the
[repository map](REPOSITORY_MAP.md) to find code, artifacts, current status,
and historical evidence. The repository-wide author and citation rules are in
[AUTHORSHIP.md](AUTHORSHIP.md) and [CITATION.md](CITATION.md).

## Current position

The strongest repository-wide conclusion is methodological:

> Shared machinery may cross programme boundaries; claims do not.

Exact scan closure is not a retrieval result. A representation theorem is not
a language-model result. A synthetic supplied-coordinate win is not generic
model superiority. A fast isolated kernel is not an end-to-end systems win.
Failed frozen gates remain evidence and are not rewritten as successes.

### Mathematical results

- Associative affine and two-sided scan laws, Schur/isotypic factorizations,
  Clifford/triality actions, and multiple exact finite-group compilers are
  implemented with explicit domains and replay contracts.
- The Spin(8) archive contains exact triality, center, probe-identifiability,
  finite-group closure, and a fixed-generator dense-
  \(SO(8)\) closure theorem. These do not establish model quality.
- Spin(8) and Spin(9) information-geometry programmes contain exact, local,
  and constrained theorems. The unrestricted Spin(8) Dirac--Gram positivity
  problem and unrestricted global Spin(9) design problem remain open.
- The Collatz inverse-frontier programme is independent. Its bounded scanners
  and finite checks are not a proof of the Collatz conjecture.

The canonical theorem and certificate navigation lives in
[Spin-Space-Research](Spin-Space-Research/README.md); current claim ownership
lives in [research-programs](research-programs/README.md).

### Model and memory results

The maintained model inventory and its exact evidence links are in
[SSM-Models/MODEL_STATUS.md](SSM-Models/MODEL_STATUS.md).

| Family | Current status | Supported conclusion |
|---|---|---|
| [Recurrent Tiny Shakespeare](SSM-Models/shakespeare_recurrent/README.md) | Independent recurrent language model | [Three-seed test](SSM-Models/shakespeare_recurrent/RESULTS.md) reached 2.1921 bits/byte at 256 bytes against 2.2276 for Duet and 2.2254 for Mamba-3 with the same teachers and targets. Greedy decoding was faster on SM75. |
| [Learned Shakespeare retrieval](SSM-Models/shakespeare_recurrent/dialogue/README.md) | Dialogue experiment | [Three-seed results](SSM-Models/shakespeare_recurrent/dialogue/RESULTS.md) improve 4K loss from 1.9960 to 1.8809 bits/byte over exact retrieval. Most of the gain comes from speaker labels. Greedy decoding costs 30% more at a 4,032-byte prefix. |
| [Selective retrieval](SSM-Models/shakespeare_recurrent/dialogue/trust/README.md) | Calibrated dialogue experiment | [Tests on three outside plays](SSM-Models/shakespeare_recurrent/dialogue/trust/RESULTS.md) reduce 4K loss from 1.9488 to 1.9188 bits/byte using additional Tiny Shakespeare validation data for calibration. Dialogue discrimination remains inconclusive. |
| [Whole-turn Shakespeare planner](SSM-Models/shakespeare_recurrent/dialogue/plan/README.md) | JEPA and recurrent refinement | [Three comedies and generated scenes](SSM-Models/shakespeare_recurrent/dialogue/plan/RESULTS.md) show a small improvement in reply prediction. Fluent excerpts came from editing training lines. |
| [Dialogue architecture audit](SSM-Models/shakespeare_recurrent/dialogue/architecture/README.md) | Five additional plays | [Matched controls and memory interventions](SSM-Models/shakespeare_recurrent/dialogue/architecture/RESULTS.md) showed that a constant plan recovered the gain in byte loss. Adaptive reading helped mainly inside words. |
| [Learned relational state](SSM-Models/shakespeare_recurrent/dialogue/relations/README.md) | Controlled paths and eleven plays | [Recovering a shared rule](SSM-Models/shakespeare_recurrent/dialogue/relations/RESULTS.md) repaired missing synthetic combinations. [Speaker prediction](SSM-Models/shakespeare_recurrent/dialogue/relations/SPEAKERS.md) tests whether a changing query helps in real dialogue. |
| [Learned memory addresses](SSM-Models/memory_structure/README.md) | Synthetic retrieval experiment | [Local read supervision](SSM-Models/memory_structure/PATH_RESULTS.md) enabled exact compiled traversal on new maps. [Spin versus one view](SSM-Models/memory_structure/RESULTS.md#what-to-take-from-shakespeare) gave no reliable advantage for prose. |
| Pure Rotor v2.1 | Maintained | Exact bounded affine rotor recurrence and reproducible checkpoints; rotor transport was active but lost the registered memory and measured-compute gates, and simpler structured transports were competitive or better |
| Pure Spin(8) v1.1 | Maintained, task-bounded | Strong supplied/latent/continuous synthetic Spin(8) tracking and exact center-sensitive mechanisms; no natural-language or generic modern-SSM superiority |
| Pure Spin v1.2 | Implemented frontier model | Current CUDA contracts pass, but fused Mamba-2 wins all three matched Tiny Shakespeare quality seeds; throughput ordering is unresolved at local measurement precision |
| [Trefoil and Duet](SSM-Models/pure_f4_delta_ssm_v1_3/TREFOIL_RESULTS.md) | Shakespeare-only experiment | Duet averages 2.2276 held-out bits/byte versus 2.2755 for Mamba-3 SISO and 2.2254 with the same teachers. Fused Duet runs 1.81× faster for batch-one greedy generation on SM75. |
| [Pure Exceptional Delta v1.3.2](SSM-Models/pure_f4_delta_ssm_v1_3/README.md) | Experimental | The [SM75 transport study](SSM-Models/pure_f4_delta_ssm_v1_3/LEAN_E6_RESULTS.md) finds scalar decay beats full E6. The [four-layer dynamic-key follow-up](SSM-Models/pure_f4_delta_ssm_v1_3/DYNAMIC_RESULTS.md) disables transport and beats Mamba-2 on three held-out Tiny Shakespeare seeds, 2.4094 versus 2.4514 bits/byte with the same selector. Mamba-2 is faster. |
| Hybrid Memory v1.4/v1.4.5 | Active research workspace | Validated small hybrid causal learning and commissioned synthetic memory; G14 supports decoupled edits only on a constructed task. G15A supports supplied-coordinate shared vector/positive-Spin lift; G15A-L rejects cosine-map attribution; G15A-F restores full-frame comparator separation but misses absolute precision. G15A-R repairs precision, and G15A-S separately passes fresh-seed signed 28-generator transfer to unseen full-rank frame banks and global center words under oracle edit timing. G15B then fails its exact-SM75 three-seed commissioned-controller gate: identity learns MQAR and selective recall well but remains only 0.768--0.833 on overwrite, while `C` is worse and `S` is inferior to identity in every MQAR/overwrite/selective mean cell. G15B-R0 proves the collision label is locally unobservable; R1 and R2 reject scalar symmetric erase even with the learned write continuation and perfect collision timing. G15B-R3 then gives each commissioned key an oracle replaceable component: ordinary overwrite rises 12.2--12.8 points over learned erase and the constructed guard reaches 1.0, but the frozen gate fails on saturated-baseline improvement and FP32 replay tolerance. G15B-R4 resolves that ambiguity prospectively: only the value-plus-tail arms pass; value-only overwrite remains below learned at every length and collapses for seed 2311. Removing shared background does not hurt the passing tail arms, localizing the useful association to the ambiguous `t+1` ownership rather than background. G15B-R5 then isolates the tail source: background-free strict-history replacement passes every frozen performance and bias-separation check, reaching 0.9424--0.9466 mean overwrite and 1.0 constructed-guard accuracy, but the formal exact-SM75 adjudication fails the prospectively frozen replay/runtime numeric gates. R5-S subsequently fails its prospective scaled-logit gate in all 135 source/cells despite exact categorical behavior, tiny BPQ drift, bounded state/read residuals, bit-exact transitions, and exact FP64 algebra. The retained-checkpoint repair route is closed. The fresh G15B-T transactional architecture passes exact clean-SM75 Phase-0 implementation qualification, but its completed three-seed Phase-1 quality cohort rejects the learning law. G15B-E then passes implementation qualification but fails its matched product/logit-additive quality screen. G15B-D passes exact clean-SM75 Phase-0 implementation qualification, then completes a four-update/3,840-token-per-arm Phase-1 smoke with every execution boundary passing but formal adjudication and promotion eligibility intentionally false. Semantic `D` is not compute- or temporary-memory-matched to `P`; the quality cohort remains unexecuted and no learning or efficiency evidence follows. Spin transport remains specialized to supplied/coherent-frame tasks. In the completed one-seed G16 SM75 development shootout, official fused Mamba-2 wins every context and beats v1.4.5 by `0.09764` BPRB at L4096; local GDN2 and OLMo Hybrid lose, and all four fail learned recall. This is not learned topology, generic-association success, language-family promotion, full triality, or a scaling law. |
| Dense SO(8) Cayley scan | Experimental control | Exact 28-direction construction, scan contracts, and CUDA feasibility smoke; no training or model-quality result |
| SpinorDeltaLM benchmark | Historical isolated benchmark | Preserved controlled short-run evidence; it is not the maintained Pure Rotor or Pure Spin successor |
| SpinorModel | Historical prototype | Preserved tensor-GA lineage and a separately labelled overhaul |

The active [`hybrid_memory_v1_4`](SSM-Models/hybrid_memory_v1_4/) directory is
an independent live research workspace. Its local preregistrations, results,
and artifacts control its claims. Root status pages summarize that work but do
not replace or silently rewrite its frozen records.

Its newest completed identity-memory step is
[`G15B-E`](SSM-Models/hybrid_memory_v1_4/G15BE_EFFECTIVE_EDIT_PROTOCOL_2026-08-26.md):
matched full-view product versus logit-additive effective edits. Exact SM75
Phase 0 passes implementation qualification, but the
[`Phase-1 quality result`](SSM-Models/hybrid_memory_v1_4/G15BE_PHASE1_RESULTS.md)
rejects both trained arms. Additive control never reaches its frozen margin
and fails causal-use sufficiency; the next residual-delta write law is only a
prospective recommendation, and Spin transport remains blocked. See the
[`exact artifact`](SSM-Models/hybrid_memory_v1_4/artifacts/g15be_phase1_quality_sm75_2026-08-26.json).

Its next prospective training step is
[`G15B-D`](SSM-Models/hybrid_memory_v1_4/G15BD_RESIDUAL_DELTA_PROTOCOL_2026-08-26.md),
a matched coupled residual-delta law. The implementation and
[`Phase-0 result`](SSM-Models/hybrid_memory_v1_4/G15BD_PHASE0_QUALIFICATION_RESULTS.md)
pass exact clean-SM75 implementation qualification from clean commit
`549e6d98d0bebc35fad32daa498486fd075aa906`. `P/D` are matched at 22,161
active parameters and 1,408 FP32 state bytes, direct transition/injection and
coupling residuals are zero, and all declared gradients pass. See the
[`artifact`](SSM-Models/hybrid_memory_v1_4/artifacts/g15bd_phase0_qualification_sm75_2026-08-26.json),
SHA-256
`44a8556b60db7cb8c5e1edc239255dc510b62f03960e4514a49b645e79123921`.
This authorizes only prospective Phase-1 constructed training. No G15B-D
learning result or geometry authorization exists. Its clean exact-SM75
[`Phase-1 smoke`](SSM-Models/hybrid_memory_v1_4/G15BD_PHASE1_RESULTS.md)
subsequently completed all preflight and numerical checks from commit
`644330c61bf894ed8ff379872d97d5c591c8555c`, but intentionally records
`passed=false` and `eligible_for_promotion=false`: four updates and 3,840
tokens per arm are execution/profiling evidence only. Semantic `D` is not
compute- or temporary-memory-matched to `P`; the frozen quality cohort remains
unexecuted. See the
[`smoke artifact`](SSM-Models/hybrid_memory_v1_4/artifacts/g15bd_phase1_smoke_sm75_2026-08-26.json),
SHA-256
`b96e8e0cf936af6c828c5ec643484c677a556c6e9f687bc453a70ab653e6464e`.

## Active research programmes

| Programme | Object | Current boundary |
|---|---|---|
| [01 — Associative scan algebra and compilers](research-programs/01-associative-scan-algebra-and-compilers/README.md) | Affine/semidirect composition, Schur blocks, exact scalar layers, ordered scans, and compiler lowerings | Exact closure and bounded implementation results; no automatic memory or model-quality claim |
| [02 — Equivariant identification](research-programs/02-equivariant-intertwiner-identification/README.md) | Intertwiners, structured priors, action/frame identification, and matched controls | Controlled identification results; raw-frame and noisy general discovery remain open |
| [03 — Structured memory and retrieval](research-programs/03-structured-memory-and-retrieval/README.md) | Addressing, write/erase laws, selected blocks, hierarchical routing, and fused memory kernels | Memory-core and bounded model evidence; no universal retrieval or long-context winner |
| [04 — Triality and Clifford dynamics](research-programs/04-triality-clifford-representation-dynamics/README.md) | Spin(8) triality, Clifford actions, finite subgroups, exceptional chains, and representation dynamics | Exact representation results; no extra same-state capacity or generic model advantage |
| [05 — Information geometry and Dirac--Gram sensing](research-programs/05-information-geometry-and-dirac-gram-sensing/README.md) | Probe design, determinant inequalities, Cayley spectra, and Spin(9) sensing | Exact/local/constrained results; stated global problems remain open |
| [06 — Rotor and noncommutative SSMs](research-programs/06-rotor-noncommutative-state-space-models/README.md) | Persistent group-transported recurrent models and matched ablations | Maintained and experimental implementations with task-specific evidence only |
| [07 — Collatz inverse-frontier dynamics](research-programs/07-collatz-inverse-frontier-dynamics/README.md) | Standalone inverse odd-Collatz cylinders and finite frontier computation | Exact bounded computation; no asymptotic theorem |
| [08 — Spin--Dirac branching and finite lifts](research-programs/08-spin-dirac-a5-branching/README.md) | Spin(3)-to-Spin(12) branching, `2.A5`, cohomology, and finite-group spinors | Exact finite representation results; no geometric Dirac operator without new manifold data |

Legacy numbered directories remain provenance routes only and are identified in
[supporting tracks](research-programs/SUPPORTING_TRACKS.md). They do not compete
with the eight canonical programme names.

## Repository layout

| Path | Purpose |
|---|---|
| [research-programs](research-programs/README.md) | Current claim charters, evidence routing, open claims, and nonclaims |
| [Spin-Space-Research](Spin-Space-Research/README.md) | Exact mathematics, certificates, manuscripts, tests, and published artifacts |
| [SSM-Models](SSM-Models/README.md) | Maintained and experimental state-space implementations and model evidence |
| [Spin8-SSM-Benchmark](Spin8-SSM-Benchmark/README.md) | Isolated model and systems comparisons |
| [SpinorModel](SpinorModel/README.md) | Historical prototype and overhaul lineage |
| [PUBLICATION_SCOPE.md](PUBLICATION_SCOPE.md) | Public-release and evidence boundary |
| [REPOSITORY_MAP.md](REPOSITORY_MAP.md) | Canonical ownership, provenance, and validation map |

The former nested `Spin8-Triality-Research` repository was flattened and
renamed `Spin-Space-Research` on 2026-08-11. Historical remote names remain in
provenance records; current relative links use the flattened path.

## Evidence vocabulary

- **Exact theorem:** conclusion proved on the stated domain.
- **Computer-assisted theorem:** proof reduced to explicit finite obligations
  with a declared trust boundary.
- **Exact reduction:** reversible reformulation; remaining inequalities or
  classifications may still be open.
- **Empirical result:** completed protocol under recorded seeds, data, budget,
  software, and hardware.
- **Falsification evidence:** bounded search or adversarial test that can find
  failures but cannot prove their absence.
- **Negative result / failed gate:** a completed test that rejected its frozen
  promotion rule.
- **Historical:** preserved statement of what was known at that date; consult
  the maintained index for current interpretation.
- **Open:** no complete theorem or decisive empirical gate settles the claim.

## Reproduction and documentation checks

There is no single root training command because the repository contains
independent programmes with different environments. Follow the component
README and the controlling result document.

Run the repository-wide documentation checks with:

```powershell
python tools/check_repository_docs.py
```

For exact theorem artifacts:

```powershell
Set-Location Spin-Space-Research
$env:PYTHONPATH = "src"
python tools/verify_artifact_manifest.py
python tools/audit_math_docs.py
```

Expensive certificate and GPU campaigns have narrower commands and hardware
contracts in their own result documents. A smoke test, OOM trace, or partial
log is never a completed result.

## Authorship, citation, and licence

Research author: **Hayden Austin**. Historical Solum/Solus/xSolumx names refer
to the same research lineage; new citations use Hayden Austin. See
[AUTHORSHIP.md](AUTHORSHIP.md), [CITATION.cff](CITATION.cff), and
[CITATION.md](CITATION.md).

Copyright (C) 2026 Hayden Austin. The repository is licensed under the
[Apache License 2.0](LICENSE); attribution, patent, historical-release, and
third-party boundaries are recorded in [NOTICE](NOTICE).
