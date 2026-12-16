# Reference audit

FKGQA `flight_2_q107_v1` asks how many flights depart from Aberdeen and arrive in Ashley. The shipped query binds only the destination airport and requires its city to equal both Ashley and Aberdeen. Its reference is a one-row numeric count of zero. The parent-free run matched this count with a query that also applies both city filters to a single destination. This match is counted under the released execution-answer protocol. It does not demonstrate that the departure and destination roles were grounded correctly. The frozen reference is in [the FKGQA answer archive](../../study/data/fkgqa/references.jsonl.gz).

No benchmark question, reference answer, or cohort was changed for this study.
