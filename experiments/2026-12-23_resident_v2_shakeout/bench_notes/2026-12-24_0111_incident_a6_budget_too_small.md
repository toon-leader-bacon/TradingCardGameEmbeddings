# 2026-12-24 01:11 · incident: a6 refused, its budget was below the fixed part

What happened: a6_tight (00:44:35-00:47:48, exit 1;
`logs/a6_tight_try1.log`) was refused at the start of its phase:
"training ['decks.mtg'] beside held-out [] alone needs 852,729,036
bytes of units beside 3,312,583,424 fixed, over the 3,984,588,800 byte
budget". **The 3800 MiB budget set at 00:30 was my estimate's error.**
I took the ~1.1 GiB allocated before the probe for the fixed part; the
StageManager's fixed part is 3.09 GiB. The refusal itself is the code
working: it names the dojo, its bytes, the fixed part and the budget.

Classed as: small issue (2 of 5), a setup mistake.

Action: back to the design's 7000 MiB (3.09 GiB fixed leaves ~3.75 GiB
for 5.29 GiB of units, so rotation is still forced, and the largest
unit, 0.79 GiB, fits). The failed try is kept as `a6_tight_try1/`.
Retried once at 01:05.
