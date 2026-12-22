# Logs of the hand-made circuit (see `../../wires/README.md`)

| file | from | what |
|---|---|---|
| `census.log`, `clock.log`, `fault.log`, `room.log` | same name `.py` | diagnosis of the base model and G50 |
| `connect.log`, `score.log`, `hard.log`, `wired_hard.jsonl` | `connect.py`, `score.py`, `hard.py` | first circuit |
| `cut.log`, `cut.jsonl` | `cut.py` | cut wires of the first circuit |
| `wide.log`, `hard_wide.log`, `wide_hard.jsonl`, `leak.log`, `export_wide.log` | `wide.py`, `hard.py`, `leak.py`, `export.py` | wide circuit, **final** |
| `score_wide.log`, `hard_wide_full_stop.log` | `score.py`, `hard.py` | the build before the final one: ends with a full stop and then goes on with decimals. Stopped before the `hard` set |
| `leak_before.log`, `leak_fix.log` | `leak.py` | the build before that, which leaked into ordinary text, and the one-weight fix |

The final checkpoint is the full-stop build with only the answer heads of layer 22 written again (`push()` in `wide.py`).
