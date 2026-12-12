# StreamingRVOS Table 4, MeViS Valᵘ

The reference metadata comes from the original MeViS release, member
`MeViS_release/valid_u/meta_expressions.json`. The archive is published at
https://huggingface.co/datasets/FudanCVL/MeViS and has SHA-256
`1f699dfa95db52daaaa38d26d4c3659544a9529fb833e71e994886f287fe8fd3`
(Hugging Face LFS identifier). Use the dataset under its publisher's terms.

The original manifest contains 50 videos, 793 expressions and 3,440 unique frames.
The v2 release has 907 expressions. For the 793 common IDs the text and
annotation IDs match. The object-ID field differs for 25. Scoring follows
the author's annotation IDs. The original mask dictionary SHA-256 matches
the v2 publisher's LFS identifier. The frame manifest contains SHA-256 hashes
of the original JPEG members, for checking an unpacked installation.

The paper's public MEVIS_U loader and evaluator are at
https://github.com/wkzhang636/StreamingRVOS/tree/295825bd417d30af3da5d24bf3455ccd06038371 .
The file scripts/streamingrvos_metrics.py is an unmodified copy of its
third_parts/revos/utils/metrics.py. Our driver streams frames through
db_eval_iou and db_eval_boundary and averages frames within each expression,
then averages expressions equally, matching tools/eval/eval_mevis.py.

Run `bash scripts/run_mevis_table4.sh` from the project checkout. It checks
the installed inputs before creating a separate symlink view, then runs
phrase extraction, SAM tracking, Qwen selection and scoring. No GPU work
is required for the initial standalone `python scripts/table4_verify.py`.

The original JPEGImages.tar has SHA-256
`bcb641213c9b6b09a73503e143f3aa57898320872bf1626207e68d6ed6464c21`,
identical to the v2 publisher's image archive. The authors' public 4b.zip
at https://huggingface.co/winking636/StreamingRVOS/tree/main/eval_results
contains 4b/MEVIS_U/results.json (793 matching expression IDs) and
4b/MEVIS_U/mevis_valu.json (J 56.11, F 64.28, J&F 60.20).

The current runner uses the Qwen3.5-9B environment and the same checkpoint
for first-frame phrase extraction and all subsequent selection and memory calls.
Its default output is /root/autodl-tmp/rvos/mevis_table4_793_qwen35.
