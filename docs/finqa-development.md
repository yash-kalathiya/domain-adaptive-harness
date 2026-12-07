# FinQA evidence selection: six-case development study (#22)

Compare Python A3 with the pinned local Qwen3-4B model, seed 42, temperature 0, and the same six development cases. The change normalizes punctuated abbreviations for the FinQA A3 retriever (Adapter `finqa-2` to `finqa-3`). The synthetic HTTP regression checks that this makes the numeric source cell available, not that the model always uses it correctly.

| Variant | Run ID | Correct | Grounded | Terminal outcomes |
| --- | --- | ---: | ---: | --- |
| Before | `64f647358df14ef7bfce1b4a13c3371c` | 3/6 | 4/6 | 5 answered, 1 exhausted |
| After | `416d4a80e02f45b980ddd2fa0d0ef4a1` | 3/6 | 4/6 | 5 answered, 1 unresolved |

## Failure classification

- PNC: both expected numeric operands were cited, but the model subtracted when the question asked for a total. Correct evidence and scale did not imply the correct operation.
- MRO: the calculation cited the African operand but not the expected US operand; it also subtracted instead of adding. The declared scale (thousands) was consistent with the question. This is a source-cell/operand selection and operation error, not an established scale error.
- RSG: the lookup returned narrative text without numeric values; two calculation attempts used narrative evidence IDs. The reference uses two numeric table cells and adds a signed operand. After the retrieval change, this case still had no accepted answer. No correct operands or scale were established for the attempted calculation.
- AES recovered from an initial operand-order rejection and was correct in both runs. No score loss was attributable solely to a unit or scale mismatch in this cohort.

These results establish a targeted retrieval regression, not an accuracy improvement. Retain the paired artifacts under the ignored `data/finqa-evidence-selection/` directory. Reproduce by serving the same pinned model and six-case cohort using separate databases on each side of the normalization commit (`e834e79`, versus its parent), submitting `workflow=finqa`, `split=development`, `arm=A3`, `harness=python`, `model_profile=local`, `seed=42`, `temperature=0`, `task_limit=6`, and saving status, results, and traces by run ID. Do not use held-out outcomes to choose a follow-up fix.
