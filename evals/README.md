# Private coding eval

Tasks here are **your own** repos, graded by their own test command. Nothing in this
directory ships with the app — the panel reads a manifest from
`~/.local/share/inference-console/evals/tasks.json` (or whatever `eval_tasks` points at)
and clones each repo next to its own work tree.

Why bother: public coding benchmarks are contaminated in both directions. A suite can
over-reward models trained near it (an open-weight model that "beats" a frontier model on
a saturated bench) or over-punish a harness tuned to one prompt shape. A task built from a
merged PR in your repo cannot be memorised, and the grade is an exit code rather than a
judge model's opinion.

## How a task is built

1. Check out the repo at a commit that already contains the tests for the fix.
2. Reverse-apply the production hunks, so the tests stay and the implementation regresses.
3. Verify that the verifier **fails** in that state. A task with no signal is rejected.
4. Hand the model the failing verifier output. It reads files and emits edits.
5. Re-run the verifier. Exit 0 is a pass, and the run is recorded with the model's name.

## Record shape

```json
{
  "tasks": [
    {
      "id": "ic-strata-timeout",
      "repo": "inference-console",
      "url": "https://github.com/you/inference-console.git",
      "sha": "<merge commit — contains the new tests>",
      "language": "python",
      "domain": "engine CLI supervisor",
      "type": "fix",
      "setup": ["uv venv -q .venv && uv pip install -q --python .venv/bin/python -r requirements.txt pytest"],
      "verifier": [".venv/bin/python -m pytest -q tests/test_x.py -k the_new_test"],
      "break": {"patch": "patches/ic-strata-timeout.patch", "reverse": true},
      "test_paths": ["tests/test_x.py"],
      "prompt": "ic-strata-timeout.prompt.md"
    }
  ]
}
```

| field | meaning |
|---|---|
| `url` / `sha` | cloned and checked out per task; `local_path` works instead of `url` |
| `subdir` | run setup and the verifier inside a subdirectory (monorepos) |
| `setup` | runs once per workspace, then cached behind a sentinel |
| `verifier` | every command must exit 0; the first failure is fed back to the model |
| `break.patch` | `reverse: true` reverts a fix, `reverse: false` injects a bug (`bug-hunt`) |
| `test_paths` | writes to these are refused — the tests are the specification |
| `prompt` | optional brief; without it the runner generates one |

## Running one

Load a model in the panel, open **Server**, find *Private coding eval & pass rate*, pick a
task and press **Run task**. Progress streams into the card, results land in
`~/.local/share/inference-console/evals/results.json` next to the throughput benchmarks, so
a model's pass rate and its tok/s sit in the same place.

The model talks in three directives, which is all a small local model needs to do:

```
<<<READ path/to/file>>>
<<<EDIT path/to/file>>>
<<<<<<< OLD
<exact existing lines, unique in the file>
=======
<replacement>
>>>>>>> NEW
<<<END>>>
<<<FILE path/to/small_file>>>
<complete contents>
<<<END>>>
```

An `EDIT` whose `OLD` block does not match exactly once is rejected, as is any write to a
test path or outside the repo. `GIVE_UP` ends the run.

## Caveats worth knowing

- The workspace needs that task's toolchain on the box (python/uv, node, cargo, swift).
  A missing toolchain fails the setup step, which fails the task — check the log.
- Whole-file `FILE` blocks are only sane for small files; prefer `EDIT` on anything big.
- Private repos need git credentials for the user the panel runs as.
- Encode one thing per task. Two unrelated bugs in one verifier make the score unreadable.