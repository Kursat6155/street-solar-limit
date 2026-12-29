# Method: how the street solar limit is calculated

This document teaches the model from the beginning. It starts with the plain
idea and a two-home hand example, then gives the equations, the optimisation
algorithms, the measures, and the limitations. It assumes only basic complex
arithmetic and Ohm's law; the advanced sections use linear algebra and mixed
integer linear programming.

Inline symbols are written as `code`. Display equations are in `math` blocks.

## 1. The idea in plain words

A low-voltage street has three phases and a shared neutral. A solar roof
exports power into one phase of one home. That current raises the voltage at
its own home, but because the phases share the neutral and mutual impedance,
it can lower or raise the voltage on the other two phases. When many roofs sit
on the same phase near the end of the feeder, their voltage rises add up and
one home can pass the 253 V limit. When roofs are spread over the phases, the
effects partly cancel. That is the whole question: not only how many roofs,
but which homes get them and which phase each home uses.

Small hand example. Take a two-home feeder with one line segment of
`z_s = 0.02 + j 0.004` ohm and a second segment with the same impedance, and
suppose the mutual impedance between phases is `z_m = 0.006 + j 0.001` ohm.
Home 1 is at the first bus and home 2 at the end of the second segment. If
home 1 exports 1,000 W at unity power factor on phase A, then to first order:

* on the same phase, both homes rise by about 0.0833 V;
* if home 2 is on phase B, its voltage falls by about 0.0161 V, because the
  phase difference is 120 degrees and the mutual impedance rotates the
  voltage rise.

The exact fixed-point solution for the same example gives `+0.083304 V` at
home 1 and `-0.016103 V` on phase B at home 2. A roof on phase A
therefore gives a phase B home a little more room below the limit. On the full
street about 66 % of the linear coefficients are negative in this way.

## 2. Feeder data and the phase impedance matrix

The packaged data are a copy of the IEEE PES European Low Voltage Test Feeder
as distributed with pandapower 3.5.6 (`ieee_european_lv_asymmetric`,
BSD-3-Clause). The original files remain in `data/`; the package copy is in
`src/streetsolar/data/`. The feeder has 55 single-phase homes on 55 buses, 905
line segments, and one busbar source. The data give each segment's length
`L`, positive-sequence impedance per km `r_1 + j x_1`, and zero-sequence
impedance per km `r_0 + j x_0`.

For one segment:

```math
z_1 = (r_1 + j x_1) L, \qquad z_0 = (r_0 + j x_0) L
```

```math
Z_{\mathrm{self}} = \frac{z_0 + 2 z_1}{3}, \qquad
Z_{\mathrm{mul}} = \frac{z_0 - z_1}{3}
```

The 3 by 3 phase matrix has `Z_self` on the diagonal and `Z_mul` on every
off-diagonal entry. The neutral is folded into these sequence values. In the
code this is `line_phase_matrix` in `src/streetsolar/feeder.py`.

For line types in `data/feeder.json`, `r_0` is much larger than `r_1`, so
`Z_mul` is a substantial fraction of `Z_self`. That mutual term is the reason
phase choice matters.

## 3. Transfer impedance between homes

The network is a tree rooted at the busbar. For home `i` on phase `p_i`, the
path is the set of segments from the busbar to its bus. Let `S_ij` be the set
of segments shared by the paths of homes `i` and `j`. The transfer impedance
between homes is

```math
M_{ij} = \sum_{e \in S_{ij}} Z_{\mathrm{seg},e}[p_i, p_j]
```

For `i \lt j`, the entry is the shared-path sum over the phase pair. For
`i = j`, the sum runs over the whole path. The matrix is complex and symmetric
(`M_ij = M_ji`). It is precomputed once in `build_network` as
`Network.transfer`.

For the three-phase inverter measure the model uses 165 nodes: three phases at
each of the 55 home buses. A node is ordered home-major as `3 i + p`, and the
matrix `Network.transfer_three_phase` contains the same shared-path sums for
every phase pair.

## 4. Stiff busbar source and fixed-point power flow

The busbar is a stiff balanced source at phase-to-neutral magnitude `V_0`.
The nominal phase units are

```math
e_A = 1, \qquad e_B = \exp(-j 2\pi/3), \qquad e_C = \exp(+j 2\pi/3)
```

The source vector for the 55 homes is `E_i = V_0 e_{p_i}`. The net injection
at home `j`, in volt-amperes, is

```math
S_j = P_{\mathrm{PV},j} - P_{\mathrm{load},j} + j Q_j
```

where positive `S` means export into the network. A home is a constant-power
element, so its current depends on its own voltage. With the transfer matrix
the node voltages satisfy

```math
V_i = E_i + \sum_{j=1}^{55} M_{ij} \frac{\overline{S_j}}{\overline{V_j}}
```

The solver starts at `V = E` and iterates

```math
V^{(k+1)}_i = E_i + \sum_{j=1}^{55} M_{ij} \frac{\overline{S_j}}{\overline{V^{(k)}_j}}
```

until the largest change over all nodes is at most `1e-9 V`. This is
`solve_fixed_point` and its batched form `solve_fixed_point_batch`. For a
three-phase inverter, each roof's complex power is split equally over the
three phases of its home bus, while the 300 W load stays on the home's own
phase; the flow is solved on the 165-node matrix and the maximum magnitude is
checked over all three phases at every home bus.

## 5. Base case assumptions

Every base-case number in the results uses these assumed parameters, not
measurements:

| Symbol | Meaning | Value |
| --- | --- | --- |
| `V_0` | busbar phase-to-neutral voltage | 240.18 V (416 V line to line) |
| `P_PV` | export per solar roof at unity power factor | 3,680 W (16 A at 230 V) |
| `P_load` | daytime load per home | 300 W |
| `V_limit` | voltage limit checked at all 55 homes | 253 V (230 V + 10 %, Great Britain) |
| transformer | impedance and tap | none, stiff busbar |
| line model | charging and cable ratings | no line charging, no current limit checked |

The reference result is: no PV maximum 239.859 V; all 55 roofs 256.334 V;
worst seven homes 38, 40, 41, 44, 45, 50, 53 at 253.884 V. The complete list
is generated by `examples/run_study.py`, not typed here by hand. (Home numbers
are 1-based in data order.)

## 6. Linear screen and `safe_anywhere`

Solving the exact flow for all `2^55` roof choices is impossible, so the
search is screened with a first-order model around the exact no-PV solution.
Let `b_i` be the exact no-PV voltage magnitude at node `i`, and let
`V_ref = min_i b_i` be the lowest no-PV voltage in the case. For a roof at home
`j`, with complex injection change `Delta S` (3,680 W at unity power factor
in the base case), the linear magnitude coefficient at node `i` is

```math
c_{ij} = \frac{1}{V_{\mathrm{ref}}} \mathrm{Re}\left( \overline{e_i} M_{ij} e_j \overline{\Delta S} \right)
```

In the two-home example this formula gives `+0.08333 V` for the same-phase
entry and `-0.01611 V` for the phase-A-to-phase-B entry. Across the 55-home
base case, 66.05 % of the 3,025 entries are negative because of the shared
neutral and mutual impedance. A roof set `R` is screened by

```math
\widehat{V}_i(R) = b_i + \sum_{j \in R} c_{ij}
```

The code calls a set a candidate if `\widehat{V}_i(R) \gt V_limit` for any
node `i`. To find the largest `N` for which every `N`-roof choice stays within
the limit, `safe_anywhere()` walks through `N = 1, 2, ...`, enumerates the
candidate sets for that `N` (working on the small non-solar complement when
`N` is near 55), and solves every candidate with the exact fixed point. If any
exact candidate exceeds the limit, the answer is `N - 1`. In the base case
`N = 6` has one candidate (worst six, 252.438 V), which passes, and `N = 7`
has 433 candidates whose worst is homes 38, 40, 41, 44, 45, 50, 53 at
253.884 V. Hence the answer is 6. For three-phase inverters, whose balanced
injections have all-positive linear coefficients, the screen uses a reference
near the limit (`V_limit - 5 V`) and checks the highest linear sets directly.
That screen is not conservative by construction, so the base-case result of 52
was also checked by solving all 26,235 choices of 52 three-phase roofs: the
highest voltage is 252.934 V. Every coefficient is positive in this case, so
removing roofs from such a choice does not raise the voltage.

## 7. `best_choice`: MILP followed by exact local search

The linear model gives a mixed integer linear program. With binary
`x_j = 1` when home `j` has a roof, maximise the number of roofs subject to
the linear screen:

```math
\max_{x \in \lbrace 0, 1 \rbrace^{55}} \sum_{j=1}^{55} x_j
```

```math
b_i + \sum_{j=1}^{55} c_{ij} x_j \le V_{\mathrm{limit}} \quad \text{for every node } i
```

This is solved with `scipy.optimize.milp` (HiGHS) with a small node limit,
because it is only a seed. The exact flow then checks the seed. If the seed
violates the limit, roofs are removed one at a time until it is feasible.
Next the code tries to improve it with the exact flow:

* add any missing roof that keeps every exact voltage within the limit,
  choosing the feasible addition with the lowest resulting maximum voltage;
* try a one-for-two exchange (remove one roof, add two), which is a swap plus
  an add;
* follow single swaps that open room for an addition, avoiding repeats;
* with the count fixed, take swaps that lower the maximum voltage greedily.

The returned count is `at least N`: the local search is a heuristic, not a
proof that no better choice exists. In the base case it returns 51 roofs. A
separate exhaustive check proves that 51 is the true maximum.

## 8. `prove_maximum`: exhaustive enumeration by complement

If a feasible set with 51 roofs is known, proving that no 52-roof set fits
only requires checking the choices with 55, 54, 53, and 52 roofs. A choice with
52 roofs is a complement of 3 non-solar homes, so the count is
`C(55, 3) = 26,235`; checking 55 down to 52 uses only
`1 + 55 + 1,485 + 26,235 = 27,776` exact flows. `prove_maximum(..., lower_bound=51)`
does exactly this and is fast. The study also enumerates all
`C(55, 51) = 341,055` choices with 51 roofs to find the lowest possible
maximum voltage among them; that full enumeration runs only in the study, not
in the test suite. In the base case 358 of the 341,055 choices fit, the
lowest maximum is 252.890 V, the lowest maximum for 52 roofs is 253.261 V, and
none of the 52, 53, 54, or 55 roof choices fits.

## 9. Random adoption and violation probability

The study reports two complementary views. For probability, 2,000 roof sets
are drawn uniformly without replacement at each count from 0 to 55 (seed 55)
and each set is solved exactly; the reported value is the fraction whose
largest voltage exceeds 253 V. The curve is a step-like rise, reaching about
6 % at 25 roofs and about 99 % at 50 roofs.

For random adoption, 1,000 random permutations of the 55 homes are drawn
(seed 55). Roofs are added in order and the exact flow is solved after every
addition; the statistic is the number of roofs present before the first
violation (55 if no violation occurs). Note that the maximum voltage is not
monotone in the roof set: an unbalanced early subset can exceed the limit even
when a larger balanced set is safe. The study therefore finds the first
violation along each order rather than using a binary search.

## 10. Measures

The study evaluates five measures at busbar voltages 240.18 V and 245 V:

* **Nothing**: the base model.
* **Busbar 2.5 % lower**: one tap step, so `V_0` is multiplied by 0.975;
  voltage limits are absolute magnitudes, so the limit stays 253 V.
* **PV power factor 0.95 absorbing**: the roof still exports 3,680 W real
  power but absorbs reactive power, so the injection is
  `3,680 - j 3,680 tan(arccos 0.95)` var. Absorbing reactive power lowers the
  voltage rise slightly; the model does not impose an inverter current limit.
* **Three-phase inverters**: each roof splits its power equally over the three
  phases of its home bus, the 300 W load stays on the home's own phase, and the
  maximum is checked over all 165 home-bus phase nodes.
* **Phases alternating A, B, C by distance**: homes are reconnected so that
  their phases follow the order of cumulative path length from the busbar,
  starting with A on the nearest home. The data coordinates are not changed.

For each measure the study reports `safe_anywhere`, `best_choice` (at least),
and the 5th, 50th, and 95th percentiles of random adoption.

## 11. Sensitivity cases

The sensitivity runs start from the base case and change one assumption at a
time: PV export 2,500 W and 5,000 W; daytime load 0 W and 600 W; voltage limit
250 V and 253 V. Each row reports the same three numbers. The point is not to
claim a universal street limit but to show which assumptions move the answer
and in which direction.

## 12. Cross-check with OpenDSS

`tools/check_opendss.py` writes the 905 lines and 55 single-phase constant-power
loads as OpenDSS commands through `opendssdirect`. The source is stiff at the
busbar (series impedance 1e-9 ohm), loads use `kV = 0.24018`, `model = 1`,
`vminpu = 0.5`, `vmaxpu = 1.5`, and the solve tolerance is `1e-9`. It compares
all 55 home voltages for no PV, all PV, worst seven, best 51, and the
home-phase voltages (plus all 165 phase nodes) for three-phase inverters. The
stored maximum difference in `results/opendss.json` is below `5e-6 V`. OpenDSS
is optional and is not a dependency or a CI requirement.

## 13. Validation and limitations

The known base-case values (no PV 239.859 V, all PV 256.334 V, safe anywhere 6,
worst six 252.438 V, worst seven 253.884 V, and the 51-roof enumeration) are
reproduced by tests and by `examples/run_study.py`. The linear screen is a
fast mathematical guide, not a substitute for a connection study: it
linearises constant-power behaviour, and its signed coefficients are an
approximation of a nonlinear AC flow. Every candidate set that the screen
flags is solved with the exact fixed point, and the three-phase screen is
checked with exact flows of its extreme sets.

The model covers one feeder, one snapshot, a stiff balanced busbar, identical
roofs, and no transformer impedance or line charging. It does not check cable
current ratings (the published ratings are placeholders), protection,
regulator action, time series, or unbalanced transformer connections. It is a
teaching and screening model, not a connection assessment.

## 14. Exercises with answers

**Exercise 1.** A line segment has `z_0 = 1.505 + j 0.083` ohm/km,
`z_1 = 0.446 + j 0.071` ohm/km, and length `L = 0.1` km. Compute `Z_self` and
`Z_mul`.

Answer: `z_0 = 0.1505 + j 0.0083`, `z_1 = 0.0446 + j 0.0071`,
`Z_self = (z_0 + 2 z_1)/3 = 0.0799 + j 0.0075` ohm, and
`Z_mul = (z_0 - z_1)/3 = 0.0353 + j 0.0004` ohm.

**Exercise 2.** Use the two-home one-phase feeder from Section 1, with
`M = [[z_s, z_s], [z_s, 2 z_s]]`, source 240 V on both homes, and exports
1,000 W at home 1 and 500 W at home 2. Compute the first fixed-point iteration
and the converged magnitudes.

Answer: with `V = E = [240, 240]` the first iteration gives
`|V_1| = 240.125 V` and `|V_2| = 240.167 V`; the converged fixed point is
`240.1249 V` and `240.1666 V`.

**Exercise 3.** For the two-home two-phase example (`z_s = 0.02 + j 0.004`,
`z_m = 0.006 + j 0.001`), compute the linear coefficient at the phase B home
from a 1 kW roof on phase A. Why is it negative?

Answer: the coefficient is `(1/240) Re(z_m exp(j 120 deg)) * 1000`; since
`z_m exp(j 120 deg) = -0.003866 + j 0.001732` ohm, the coefficient is
`-0.01611 V/kW`. The 120 degree phase difference turns the mutual voltage
drop against the phase B reference, so the magnitude falls.

**Exercise 4.** How many roof choices must `prove_maximum(..., lower_bound=51)`
check in total, and why is 341,055 not one of them?

Answer: it checks all choices with 55, 54, 53, and 52 roofs:
`1 + 55 + 1,485 + 26,235 = 27,776`. The 341,055 choices with 51 roofs are not
needed to prove that 51 is the maximum when one feasible 51-roof choice is
already known; they are enumerated only in the study to find the lowest maximum
voltage among 51-roof choices and the number that fit.
