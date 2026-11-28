# Phase 17 source review

Registered 923 TACO train candidates in ascending task-ID order, excluding
every task and family in the previous 400-task A0 lock. Bank/lock and prompt
hashes are checked. This registers review order, not scientific eligibility.
Registry: `../data/source_registry_v1.json`.

| Task | Callable | First-batch result |
|---|---|---|
| `taco_train_00008` | `is_anagram` | ASCII-letter multiplicities: counting versus sorting agree. |
| `taco_train_00042` | `solve_for_x` | Hold: expression grammar and non-unique/unsatisfiable equation behavior need clarification. |
| `taco_train_00043` | `total` | Iterative adjacent sums versus binomial coefficients agree on bounded integer arrays. |
| `taco_train_00044` | `faro_cycles` | Shuffling versus permutation-cycle periods agree on sampled even sizes including the upper boundary. |
| `taco_train_00062` | `likes` | Explicit branches versus templates agree on bounded name arrays. |

Oracle pairs were authored from the displayed contracts, not published
solutions/tests. Task-specific mutants are caught in unit checks. Finite
verification scopes and hashes: `../results/source_review_batch1_v1.json`.

Development/held-out splits, fresh semantic/history review, sandbox evidence
and final eligibility remain pending. These checks are development evidence,
not sealed evaluation. Old family keys require semantic review. No task is
admitted for scientific generation yet.

Next unreviewed candidate: `taco_train_00134` (`power_law`). Maintain registered
order, recording holds and rejects without using model outcomes for selection.
