# 96-hour paired receiver study (Windows / WSL2)

Run under Ubuntu/WSL, not PowerShell. Use Python 3.10+ with NumPy (reference:
Python 3.12 / NumPy 2.3.5). No Mac native library, source archive, or Docker
is required. The launcher looks for ~/work/TDMR_TSHI/.venv/bin/python; set
TDMR_PYTHON to another executable if needed.

```bash
bash campaigns/iti96/wsl.sh check
tmux new-session -d -s iti96 'bash campaigns/iti96/wsl.sh start'
bash campaigns/iti96/wsl.sh status
```

The check compares all 4 matrices x 3 reception schedules against packed
bit digests and iteration/syndrome counts from the original Mac detector and
LDPC implementation. 60 synthetic 4 KiB messages were previously encoded by
the boundary-guaranteed transmitter. Only their legal LDPC words, cell map and
four sparse check graphs are distributed; the bank contains no user files or
message bytes. It is not 60 fresh message draws on each pass.

12.25 dB, true ITI .30/.35/.40/half-sector .30-to-.40, NLTS .20T; same
unit Gaussian noise across paired cells, conditions and matrices for each
draw. Same transmitted word and received wave for each within-matrix
schedule comparison. MMM=.35/.35/.35, LMM=.30/.35/.35, LLL=.30/.30/.30.
Finite-state row detector, known guards; normalized min-sum, alpha .75,
damping .5, 20 iterations before feedback, up to 40 after re-detection.
Uniform deterministic cycling of the 60 messages, new PCG64 noise for each
draw (IDs and domain separated from the fresh-message Mac full-sector study).
Retain incomplete final cycles in counts, and stratify by word for analysis.

Primary diagnostic: per matrix and true ITI, for the same positions compare
first-pass .30 versus .35 reversals (fixed and newly wrong), and residual
mean-square against noiseless downtrack signal. Stratify on the smaller
absolute reference first-pass LLR of adjacent in-band rows: [0,2), [2,6),
[6,infinity). Known guard confidence is infinite; no outside track is
invented. This is an after-the-fact diagnostic, not a switching rule.
Ground truth is used to synthesize and grade, not inside receive().

Also report final-pass detector BER, bit errors and whole-word FER after
the second LDPC pass, wrong words with zero syndrome, and paired gains and
losses relative to MMM and LLL. These outcomes **do not** include legal-word
inverse/return checks. They are not 4 KiB FSR, information BER, or proof of
very-low BER. Mac tests the complete receiver independently; do not pool runs.

One process, numerical threads limited to one. Each draw commits all 48
matrix/channel/schedule scores together in SQLite. Uncommitted work rolls
back. Status reads one consistent database snapshot. An auxiliary JSON
summary is refreshed every ten draws and at stop. The **original wall
deadline** is persisted; restarting the same command resumes without adding
another 96 hours. Finish the current draw if the deadline falls during it.
Stop early with Ctrl-C in the tmux session; if WSL restarts, repeat start.
Allow at least 2 GiB free and keep Windows awake and on AC power. A full
database, power loss, network outage, or OS sleep does not create new draws.
Do not git-add outputs or rerun with a changed NumPy version in the same
directory. A new checkout keeps the finished long Phase 2D run untouched.
