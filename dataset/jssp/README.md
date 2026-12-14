# Job shop benchmark instances

From JSPLIB (https://github.com/tamy0612/JSPLIB), copied unchanged except for the `.txt` suffix.
Format: OR-Library (`n m`, then one line per job of `machine time` pairs, machines from 0; lines starting with `#` are comments).

- `taillard/`: ta01-ta80 (Taillard 1993).
- `classic/`: ft, la, abz, orb, swv and yn instances.

`BestObj.json` in each folder gives, per instance, the best known makespan (`cost`), the best lower bound (`lower`) and whether the instance is solved to optimality. These are the values listed in JSPLIB's `instances.json`; newer upper bounds for open Taillard instances may be lower.

JSPLIB lists no values for ta71-ta80. For those, `cost` is null and `lower` is the trivial bound (longest job or most loaded machine) computed from the instance.
