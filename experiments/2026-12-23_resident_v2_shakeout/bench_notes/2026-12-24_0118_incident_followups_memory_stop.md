# 2026-12-24 01:18 · incident: the follow-up queue was stopped for low memory

What happened: the follow-up queue (a8_p8k, a9_p24k, a10_p16k_inline;
started 01:14:39) was stopped by Claude Code's background-shell memory
check during a8's assembly. The watchdog's last row is 01:17:37, with
5.87 GB free; the log ends at 01:17:17 (teacher tables). The watchdog's
3 GB floor was not reached. Earlier arms went down to 4.5-5.3 GB free
without being stopped, so the check seems to fire on how memory looks
when the session is idle, not at a fixed level the runs pass. At 01:17:44:
19.25 GB free, no Python process left.

Classed as: memory stop (3 tonight; the first two were in the check
step). Not a fault of the run.

Action: the lab rule. Wait ~20 min, retry the three arms once (a8's
partial directory kept as `a8_p8k_try1/`). A second stop skips them.

Note on Log times: some Log and bench-note times between 01:05 and
01:20 were written a few minutes ahead of the clock (e.g. the a6b note
is dated 01:18 but was written at ~01:15). The run times inside the
notes are from the logs and are exact.
