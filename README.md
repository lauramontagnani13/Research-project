# cells-pivots

Pivot experiments for the rate-matched local Dirichlet built from cell counts (`docs/proposal.pdf`).

## Setup
1. Install Claude Code: see https://code.claude.com/docs/en/quickstart
2. Unzip this folder, make it a git repo (`git init && git add . && git commit -m start`), then run
   `claude` inside it.
3. First message:
   > Read CLAUDE.md, PLAN.md and docs/proposal.pdf (Steps A–F). Install the package, run the tests, then
   > run P1 with `--reps 500`. Report the numbers as a table, append them to results/LOG.md, and tell me
   > whether the predictions in PLAN.md hold. Do not start P2.
4. For each new pivot, start in plan mode (Shift+Tab) and ask for a plan first:
   > Plan P2 from PLAN.md. Show me the files you will create and the exact settings. Don't write code yet.
