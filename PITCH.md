# Team: Misconception Miner

## Problem
A 12-year-old who keeps failing fractions isn't making random errors — they hold
*one* hidden misconception (e.g. "a bigger denominator means a bigger fraction")
that breaks every related problem. Ordinary tutors fix the symptom ("wrong, try
again") so the learner stays stuck and loses confidence. We diagnose and fix the
root cause.

## Approach
A tutor agent that, on every mistake, calls a `diagnose` tool to infer the
underlying misconception from a known taxonomy, `remember`s it to a persistent
learner model, and `make_problem`s a targeted next step. Memory carries the
diagnosis across turns and sessions; tool descriptions tell the model *when* to
escalate.

## Why it scales
The chat runs on **Haiku**; only the hard root-cause reasoning escalates to
**Opus**, and the misconception taxonomy is **prompt-cached** — so cost per
learner stays cents, not dollars, across a million students. Diagnosis only gets
sharper as models improve.
