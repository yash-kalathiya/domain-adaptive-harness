# One-change FinQA refinement results (#28)

Run `fd4e3d1137f24202a898981a5d0b223b` compared the hand-written A3 adapter `finqa-3` with `finqa-3+refine.feae2a04772bfd79`. The proposal added guidance to check the input's reliability before using it. It changed only `skill`; tools, verifier, policy, model and execution budgets were unchanged.

The pinned local Qwen3-4B Q4_K_M proposer saw the baseline adapter and aggregate failures from development Run `416d4a80e02f45b980ddd2fa0d0ef4a1`. An initial development-only smoke produced the original skill unchanged, which was rejected before evaluation. After clarifying the proposal instruction, a single call produced the accepted candidate. No holdout was used to choose the proposal. The archived smoke-era source accepted two JSON exports; both were independently checked against all six results of the same Run ID in SQLite. The final CLI now loads the complete record and results directly from SQLite.

Freeze digest: `bb8fcdc0e5f912bd3f636f9fcad9dfa452ffc1f374742832e022042a6c3d6bea`. Both arms used Python A3, seed 42, temperature 0, and the same locally served model. Pair order alternated across four cases (two addition and two subtraction, four distinct reports), with no reports shared with the earlier paired study. All four reference programs were checked against the pinned upstream FinQA evaluator.

| Variant | Correct | Grounded | Unresolved | Mean task seconds | Total reported tokens |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hand-written A3 | 2/4 | 2/4 | 1 | 77.16 | 8,007 |
| Refined A3 | 2/4 | 2/4 | 1 | 76.55 | 8,248 |

All four correctness pairs tied. The candidate added tokens with no accuracy or grounding gain. Do not promote it. This is an end-to-end proof of the refinement protocol, not evidence about automatic refinement in general. Latencies were measured while another local study also used CPU; the small difference should not be interpreted as a speed gain.

The private artifacts are `data/completion/refinement-frozen-v2.json`, `data/completion/refinement-holdout.json`, and `data/completion/refinement-report.json`. See [the experiment protocol](refinement-experiment.md) for reproduction.
