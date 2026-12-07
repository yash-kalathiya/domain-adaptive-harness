# Intake Triage development coverage (#23)

The frozen `intake-development-2` cohort has eight synthetic inquiries, with expected decisions and required evidence stated separately from the inquiry and policy inputs. The scope includes matching referrals and human review for declines, confirmed conflict, missing area or jurisdiction, a jurisdiction mismatch, and an uncertain conflict. These are synthetic coverage cases, not a representative sample of legal inquiries.

## Live Fedora HTTP result

- Evaluation Run `130e3d44f52a42a4ac63abf6b3a3e5fe`: Python A3, Qwen3-4B Q4_K_M at `bc640142` via llama.cpp `b12921`, seed 42, temperature 0.
- 7/8 correct, 7/8 grounded, 2 decline recommendations, 0 wrongful declines, and 4 escalations. One task exhausted a budget without a released Candidate; it counts as incorrect. Total reported tokens: 6,935.
- The deterministic HTTP tests check the labeled cohort against the rule gate and scorer, including human-review and referral requirements for declines. The live score does not imply safety for use on real matters.

Run `uv run --locked python -m scripts.intake_coverage --output data/intake-development.json` against the local model and API configured in the README. Retain the JSON and SQLite database to retrieve the results and traces by run ID. The artifacts for the run above are under `data/completion/`.
