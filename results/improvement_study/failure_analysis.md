# Top-1 failure counts

These counts describe completed records only. The full-cohort flag is in the manifest.
Candidate survival covers attempted queries. An unexecuted or timed-out query has unknown correctness.

| Dataset | Configuration | Completed | Failure category | Questions |
| --- | --- | ---: | --- | ---: |
| fkgqa | improved_v1 | 800 | correct at rank 2 or 3 | 60 |
| fkgqa | improved_v1 | 800 | correct executed but below top 3 | 8 |
| fkgqa | improved_v1 | 800 | execution error | 9 |
| fkgqa | improved_v1 | 800 | execution timeout | 1 |
| fkgqa | improved_v1 | 800 | no feasible assignment or compile | 49 |
| fkgqa | improved_v1 | 800 | unsupported plan | 6 |
| fkgqa | improved_v1 | 800 | valid empty | 15 |
| fkgqa | improved_v1 | 800 | wrong nonempty | 264 |
| fkgqa | improved_without_soft_parent | 800 | correct at rank 2 or 3 | 59 |
| fkgqa | improved_without_soft_parent | 800 | correct executed but below top 3 | 8 |
| fkgqa | improved_without_soft_parent | 800 | execution error | 9 |
| fkgqa | improved_without_soft_parent | 800 | execution timeout | 1 |
| fkgqa | improved_without_soft_parent | 800 | no feasible assignment or compile | 49 |
| fkgqa | improved_without_soft_parent | 800 | unsupported plan | 6 |
| fkgqa | improved_without_soft_parent | 800 | valid empty | 15 |
| fkgqa | improved_without_soft_parent | 800 | wrong nonempty | 264 |
| fkgqa | improved_without_soft_parent_matched | 25 | correct at rank 2 or 3 | 3 |
| fkgqa | improved_without_soft_parent_matched | 25 | valid empty | 1 |
| fkgqa | improved_without_soft_parent_matched | 25 | wrong nonempty | 8 |
| spider | improved_v1 | 155 | correct at rank 2 or 3 | 13 |
| spider | improved_v1 | 155 | correct executed but below top 3 | 5 |
| spider | improved_v1 | 155 | execution error | 3 |
| spider | improved_v1 | 155 | no feasible assignment or compile | 9 |
| spider | improved_v1 | 155 | valid empty | 8 |
| spider | improved_v1 | 155 | wrong nonempty | 44 |
| spider | improved_without_soft_parent | 1420 | correct at rank 2 or 3 | 125 |
| spider | improved_without_soft_parent | 1420 | correct executed but below top 3 | 47 |
| spider | improved_without_soft_parent | 1420 | execution error | 36 |
| spider | improved_without_soft_parent | 1420 | execution timeout | 8 |
| spider | improved_without_soft_parent | 1420 | no feasible assignment or compile | 78 |
| spider | improved_without_soft_parent | 1420 | unsupported plan | 8 |
| spider | improved_without_soft_parent | 1420 | valid empty | 61 |
| spider | improved_without_soft_parent | 1420 | wrong nonempty | 472 |
| spider | improved_without_soft_parent_matched | 25 | correct at rank 2 or 3 | 3 |
| spider | improved_without_soft_parent_matched | 25 | no feasible assignment or compile | 2 |
| spider | improved_without_soft_parent_matched | 25 | wrong nonempty | 11 |
