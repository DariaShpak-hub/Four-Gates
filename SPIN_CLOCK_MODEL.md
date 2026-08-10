# Spin-Clock Model — reconstructing temporal phenomena without time

`spin_clock_model.py` is the **clock + record** half of the timeless-reconstruction
programme. Its companion `m1.py` is the **constraint** half: the graph rewrite whose
four gates (`close · open · split · merge`) generate an *unoriented* causal geometry.
Together they walk the whole chain the essay asks for, with every link a finite
linear-algebra fact checked to machine precision — no fitting, no narration:

```
   constraint   ──▶   unoriented geometry   ──▶   record orientation   ──▶   clock comparisons
   (m1.py)             (m1.py cones)               (Section 2)                (Section 3)
```

Run either file directly; each ends in `PASS` only if every assertion holds.

```bash
python3 m1.py                 # constraint-level four-gate rewrite + exact counts
python3 spin_clock_model.py   # separation, orientation, Dirac clock comparison
```

## What each section proves

**Section 1 — Separation (essay Fig. 1).**
The history state `|Ψ⟩ = (1/√N) Σ_n |n⟩_C |ψ_n⟩_S |r_n⟩_R` is built in full and
projected the honest way. Conditioning on a clock reading `n` and tracing out the
clock **and** the record returns `|ψ_n⟩⟨ψ_n|` for *every* record sector —
cumulative (orthonormal), uniform (uninformative), or partial-overlap. The
clock-conditioned family of the system does not depend on what the record
remembers. Trace distances come back at `~1e-16`.

**Section 2 — Record orientation is clock-neutral.**
A *cumulative* record (each reading stores the growing set `{0,…,n}`) induces a
strict **total** order by content inclusion alone — an arrow — with no reference
to any clock. Two clocks over the same coincidences, one uniform-rate and one
wildly non-uniform, yield the *identical* arrow: orientation is carried by
records, not clocks. A *uniform* record induces no order at all. This is the
finite realisation of the essay's orientation theorem (records select a single
cone lobe consistently).

**Section 3 — Clock comparison is a Dirac observable.**
Two clocks `A, B` locked at integer rate ratio `p:q`. The constraint
`Ĉ = q Â − p B̂` annihilates the physical state (`‖Ĉ|Ψ⟩‖ = 0`). The comparison
`Q̂ = Â − B̂` (Δ-N) commutes with `Ĉ` and keeps `Q̂|Ψ⟩` inside the physical
subspace, so it is a genuine Dirac observable. Its expectation is
**frame-independent**: computed frame-neutrally, from clock-A conditioning, and
from clock-B conditioning it agrees exactly. The **twin effect** is the invariant
count difference at the reunion coincidence (`N_A, N_B = 15, 10` at `p:q = 3:2`);
the **gravitational-redshift** ratio is the invariant `N_A/N_B = p/q`. No
fundamental temporal parameter appears anywhere.

## Mapping to the essay's boxed chain

| Essay arrow | Where it becomes a checked fact |
| --- | --- |
| constraint response → unoriented cones | `m1.py` (four gates, exact match counts) |
| records → orientation | `section2_orientation` (strict total order, clock-neutral) |
| clock-conditioned family independent of record | `section1_separation` (trace distance `~1e-16`) |
| Dirac correlations → clock comparisons | `section3_comparison` (`[Ĉ,Q̂]=0`, frame-independent) |
| metric process length → clock comparison | twin counts + `N_A/N_B = p/q` invariant |

## Honest scope

The finite model *demonstrates* each link; it does not by itself supply the two
results the essay flags as genuinely new — that the **same** constraint generates
both the record order and the cone structure, and that diverse physical
oscillators share one universal phase-per-process-length coupling (the
clock-hypothesis input). Those remain to be proved at the constraint level. What
is settled here: given records and locked clocks, orientation and clock
comparison are objective, clock-neutral, and require no time.
