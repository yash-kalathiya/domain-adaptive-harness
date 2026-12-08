# Pull request workflow

1. Branch from the current `origin/main`.
2. For changes to the model request format or chat template, run the live
   [format smoke](../../README.md#run-against-fedora-inference) on the candidate
   commit. Record both arm outcomes and retry counts in the PR. Keep its synthetic
   development run separate from benchmark measurements.
3. Give each reviewer a detached worktree at the exact candidate commit.
   Provide the base SHA, head SHA, and either a verified Python environment
   or this setup command from the worktree root.

   ```sh
   uv sync --locked --group comparison
   ```

   Run the Standards and Spec reviews before the merge decision. If the
   candidate changes, review the final diff with the updated head SHA.
   For bounded single-file tasks delegated to Hydrogen, follow
   [Hydrogen handoffs](hydrogen-handoffs.md) before requesting reviewers.
4. Push the feature branch and open the PR. Check its **Python checks** job
   and hand the link and review findings to Yash. Yash decides when to merge.
