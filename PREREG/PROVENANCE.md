# Pre-registration provenance

These are copies of the lab's pre-registrations. They were edited only to remove personal names, account details, local paths, and references to internal files and private review notes. Everything else is unchanged, including the analysis rules, thresholds and amendments.

The originals live in the lab's private git repository. Each was committed before any of its outcomes were generated. One reported outcome was not registered: the Qwen refusal-opening count in R3c, which was chosen after that run.

| Experiment | First committed (prereg) | Last amendment | Frozen picks / predictions | Results |
|---|---|---|---|---|
| R2 | 3774149, 2026-12-13 11:10 PT | (none) | (no selection) | 1795ce7, 2026-12-13 23:46 PT |
| R3 | e227259, 2026-12-14 01:38 PT | e4fbc4a, 2026-12-14 09:15 PT | predictions frozen 41280e5, 2026-12-14 06:04 PT | badbf5f, 2026-12-14 15:10 PT |
| R3b | 830f831, 2026-12-14 19:23 PT | fa2636c, 2026-12-14 19:26 PT | selection 1019e76, 2026-12-14 20:46 PT | f3abb13, 2026-12-15 05:31 PT |
| R3c, arm 1 | 0f32921, 2026-12-16 11:53 PT | 7248272, 2026-12-16 12:02 PT (amendments 2-4 concern arm 2 only) | selection 29b7af4, 2026-12-16 16:01 PT | 54a15c3, 2026-12-20 14:18 PT |
| R3d | 1705d00, 2026-12-15 05:42 PT | 3b86ca4, 2026-12-15 05:48 PT | selection 6ed56b6, 2026-12-15 08:14 PT | 97a8b50, 2026-12-16 10:59 PT |
| R3g (Granite) | cb499a4, 2026-12-21 15:50 PT | 69ed094, 2026-12-21 15:58 PT (review changes; ea7718c 20:11 and b15534f 20:31 changed only the cooling pauses) | (none: stopped at gate 1) | 64f73dd, 2026-12-21 21:38 PT |
| R3h (OLMo 2 1B) | 335674d, 2026-12-23 17:42 PT | d047bab, 2026-12-23 18:23 PT | selection 114e216, 2026-12-24 08:24 PT | c4786da, 2026-12-25 03:46 PT |

The wider-list count on OLMo (`R3h_wide.md`) is exploratory. Its plan and code were committed after the main result and before counting (d58761b, 2026-12-25 03:57 PT).

The private repository is not shared. On request we can provide a redacted commit log of the pre-registration files (commit hashes, times and messages, with local paths removed).
