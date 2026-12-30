# 4. What has Lean proved?

[Priority](03-priority.md) · [Chapter index](../../math_details.md) · [Run the proofs](../../proofs/serval_v2_bounds/README.md) · [Next chapter](05-measurements-and-references.md)

Does Tiny recover every set of three losses? The proved statement is more precise. **Three missing bodies are uniquely determined by three matching staircase rows with distinct labels in each family.** It takes a separate argument to establish the packet lengths.

This is a guide to all **29 advertised theorems** in [`ServalV2Bounds`](../../proofs/serval_v2_bounds/). Open [`Challenge.lean`](../../proofs/serval_v2_bounds/Challenge.lean) for the quantified statements. Each section below links to the corresponding proofs. The numbers follow [`comparator.json`](../../proofs/serval_v2_bounds/comparator.json).

| Question | Theorems | What to check before using the result |
| --- | ---: | --- |
| How many repairs can read just a few stored cells? | 1–8 | Fixed read sets and recovery from every subset of a specified size |
| When does a masked Cauchy matrix stay invertible? | 9–16 | Extension degree, visibility and label conditions |
| How does a restricted row family limit rank? | 17–20 | The coefficient rule and schedule defined in the model |
| Why is 128 special for Priority? | 21–23 | Row roles, masks and the support of a nullvector |
| What do buckets and moments preserve? | 24–29 | Which weights are fixed and which the theorem is free to choose |

## 4.1 What can a repair learn from d cells?

Suppose $`K`$ source symbols are encoded in $`M`$ cells of the same symbol size, with $`K\ge1`$ and $`M\ge K-1`$. Each of $`R`$ repairs reads a predetermined set of at most $`d`$ cells. Require **every** set of $`K+t`$ repair indices to determine the message uniquely.

[`RatelessMdsBound.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/RatelessMdsBound.lean) proves

```math
R\binom{K-1}{d}\le (K+t-1)\binom{M}{d}.
```

Choose any $`K-1`$ cells. At most $`K+t-1`$ repair supports can fit entirely inside them. Otherwise those cells alone would determine the message, impossible by dimension for linear codes or by counting for finite alphabets. Count pairs of a repair and a containing set of $`K-1`$ cells to get the inequality.

For $`d\le K-1`$ we can divide and round down. Here are the four formal linear examples at $`t=0`$. They are parameters of this counting problem, independent of Serval's window limits.

| Sources | Stored cells | Reads per repair | Maximum allowed by the bound |
| ---: | ---: | ---: | ---: |
| 1,024 | 1,144 | 6 | 2,003 |
| 4,096 | 4,499 | 5 | 6,556 |
| 16,384 | 18,054 | 5 | 26,626 |
| 65,536 | 74,434 | 5 | 123,871 |

<details>
<summary>Can equality occur? See the eight theorem names.</summary>

Store two bits as $`(a+b,b)`$ over $`\mathbb F_2`$. Emit each stored bit twice. Any three of the four indices reveal both cells and therefore both source bits. With $`K=M=2`$, $`t=d=1`$, the inequality is an equality.

| Number | Declaration |
| ---: | --- |
| 1 | `rateless_constant_read_mds_bound` |
| 2 | `rateless_constant_read_mds_div_bound` |
| 3 | `rateless_constant_read_nonlinear_mds_bound` |
| 4 | `rateless_mds_ceiling_k1024_m1144_d6` |
| 5 | `rateless_mds_ceiling_k4096_m4499_d5` |
| 6 | `rateless_mds_ceiling_k16384_m18054_d5` |
| 7 | `rateless_mds_ceiling_k65536_m74434_d5` |
| 8 | `rateless_constant_read_mds_tight_witness` |

Theorem 3 permits arbitrary encoders and repair maps over a finite alphabet of size greater than one. The read sets are still fixed in advance.

</details>

## 4.2 When is a masked Cauchy matrix invertible?

[`ShiftedCauchy.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/ShiftedCauchy.lean) treats visible entries $`1/(T+x_i+y_j)`$ and zeros elsewhere. Labels are in a base field $`K`$. The shift $`T`$ has minimal polynomial $`m_T`$ over $`K`$ of degree $`D\ge2`$.

Clear the visible denominators to get a polynomial $`P`$ over $`K`$. No denominator vanishes at $`T`$, so $`\det G\ne0`$ exactly when $`P(T)\ne0`$. Here are two ways to conclude.

1. If $`P\ne0`$ and $`\deg P\lt D`$, it cannot have $`T`$ as a root.
2. If $`\deg P=D`$, compare the next-to-leading coefficients. A vanishing polynomial of this degree would be a scalar multiple of $`m_T`$. A mismatch rules that out.

For Tiny, $`D=4`$. The row and source labels are separately injective and belong to an additive subgroup that excludes the cubic coefficient of $`m_T`$. The visible columns in row $`i`$ run from $`L_i`$ through $`R_i`$. Both endpoints are nondecreasing and $`L_i\le i\le R_i`$.

With one through three holes these conditions cover the 30 [staircases in chapter 2](02-general-and-tiny.md#26-how-does-tiny-protect-a-moving-window). Applying the theorem to the program also requires checking the concrete field representation and shift. The [example checker](../../scripts/verify_doc_examples.py) computes the minimal polynomial. The binary flag system has its own rank.

<details>
<summary>Which statements give the result?</summary>

| Number | Declaration | Result |
| ---: | --- | --- |
| 9 | `masked_shifted_cauchy_clearing_identity` | Determinant identity |
| 10 | `masked_shifted_cauchy_det_ne_zero_of_lt_natDegree` | Strict degree bound |
| 11 | `masked_shifted_cauchy_det_ne_zero_of_trace_mismatch` | Leading and subleading coefficient test |
| 12 | `t32_band_three_hole_cleared_poly` | Quartic for the three-hole band |
| 13 | `t32_causal_staircase_nonsingular` | All admissible Tiny staircases up to size three |
| 14 | `t64_four_hole_critical_deg8_cleared_polys` | Coefficients for three degree-eight cases |
| 15 | `t64_four_hole_critical_deg8_nonsingular` | Nonsingularity in those three cases |
| 16 | `nonvacuous_t32_and_t64_trace_mismatch` | Finite-field witnesses for the hypotheses |

The degree-eight results have different hypotheses. Tiny uses a degree-four shift. Theorem 16 establishes existence of suitable fields and labels, leaving the specific packed constants to be checked separately.

</details>

## 4.3 What does a rank ceiling say about the sender?

A family of repair vectors spanning at most $`h`$ dimensions cannot distinguish $`h+1`$ arbitrary unknowns. This is the argument behind the bounds in [`R4RollingBounds.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/R4RollingBounds.lean). Each result has a specific coefficient rule as a hypothesis.

| Number | Declaration | Scope |
| ---: | --- | --- |
| 17 | `r4_single_bank_equal_residue_rank_le` | Single-bank model with stride $`L`$ dividing 65,535 and $`g^{65535}=1`$. The rank is at most $`m+1`$ with $`m`$ moments. |
| 18 | `r4_single_bank_admissible_schedule_singular` | An admissible schedule in that model gives a nonzero nullvector for $`m+2`$ losses. |
| 19 | `r4_w2048_global_rolling_rank_lt_window` | The specified 2,048-column model has rank at most $`2040+m`$, strictly below 2,048 for $`m\le7`$. |
| 20 | `r4_cauchy_overflow_restores_full_rank` | The tail model advances the Cauchy count, leaves the rolling count unchanged and gives full rank for the stated distinct offsets and source coordinates with a shift outside the base field. |

For the running encoder, use the **CRT bounds in section 4.5**. In particular, the 2,048-packet configuration has at most $`63+64+65-2+4=194`$ independent summaries on a fixed window. Theorem 19 uses a separate mathematical model. The public [counter widths and endpoint budgets](../../code_math.md#which-row-number-advances) also matter when applying a statement about unbounded natural numbers.

## 4.4 Why can't a byte code cover 129 positions with the same guarantee?

[`PriorityWidth128.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/PriorityWidth128.lean) lets the designer choose **any** fixed three-row matrix. The first two rows cover all columns. The third may be masked to any subset. Require every square minor that admits a matching to be invertible, for every mask. Over a field of size $`q=2^m`$, $`m\ge2`$, the width is at most $`q/2`$.

<details>
<summary>Where does the factor of two come from?</summary>

Suppose we can choose $`q/2+1`$ columns. Normalize each column so its unmasked third entry is one. Call its top two entries the vector $`u_i`$. The two-row minors force the vectors to point in distinct directions in the projective line, which has $`q+1`$ directions. Exactly $`q/2`$ directions remain.

For a fixed $`i`$, consider the directions of $`u_i+u_j`$ for every other $`j`$. The minors with two visible entries in the third row keep these directions out of the original set. The fully visible three-row minors keep them distinct. They therefore use each remaining direction exactly once.

Pick one remaining direction. Each $`i`$ now has exactly one partner $`j`$ whose sum points that way. Since $`u_i+u_j=u_j+u_i`$, these partners form disjoint pairs. But $`q/2+1`$ is odd. This contradiction proves the bound.

</details>

| Number | Declaration | Result |
| ---: | --- | --- |
| 21 | `priority_gf256_width128_admissible_minors_nonsingular` | A characteristic-two construction and a 128-column example over a field of size 256 |
| 22 | `priority_two_all_one_scoped_width_le_half_card` | The matching upper bound for all fixed matrices with these roles |
| 23 | `promoted_gf32_scoped_tail_row_rank_increment` | One more independent row under the support and extension assumptions below |

For theorem 23 the previous matrix must be over the base field. It must have a nonzero right-nullvector supported on at most four covered positions with distinct base-field coordinates. The new reciprocal row needs a common shift of degree at least four. [Chapter 3](03-priority.md#36-what-does-promotion-preserve) explains the connection with actual packet labels.

## 4.5 Which facts about the buckets are universal?

[`CrtBucketBounds.lean`](../../proofs/serval_v2_bounds/ServalV2Bounds/CrtBucketBounds.lean) starts with group sizes $`2k-1,2k,2k+1`$. Look closely at the last two claims. The existence of good weights and a guarantee for every set of weights are different statements.

| Number | Declaration | Result |
| ---: | --- | --- |
| 24 | `crt_tiered_triple_coprime_and_bijective` | For $`k\ge1`$ the three moduli are pairwise coprime and the residue map is bijective over one period. |
| 25 | `crt_three_bank_rank_le_and_parity_fold` | Three positive group sizes totaling $`M`$ give bucket rank at most $`M-2`$ in characteristic two. Two redundant buckets can be eliminated algebraically. |
| 26 | `crt_best4_kernel_singular_without_moments` | The four specified indices cancel in every bucket. Any four rows formed solely from those buckets are singular on these columns. |
| 27 | `crt_odd_functional_three_bank_nonzero_guard` | If an additive map sends **each** of the three weights to one in characteristic two, their sum is nonzero. |
| 28 | `odd_power_moments_frobenius_trap_and_best4_cure` | A zero sum survives every power of two, while the cubic sum is nonzero for four distinct labels with zero sum. |
| 29 | `crt_odd_moments_cure_best4_and_gf32_cauchy_witness` | For $`k\ge2`$ and distinct coordinates on the four positions, there **exist** bucket and moment weights yielding rank four. A finite-field witness also supplies a family of invertible Cauchy matrices. |

For example, `01 ⊕ 02 ⊕ 04 ⊕ 07 = 00`. Squaring each term preserves zero. Cubing gives a sum of `22`. The identity behind theorem 28, with $`d=a+b+c`$, is

```math
a^3+b^3+c^3+d^3=(a+b)(a+c)(b+c).
```

Theorem 27 requires all three weight conditions. Unselected buckets contribute zero, and the final row also contains moments. Use [the high-byte argument](02-general-and-tiny.md#22-why-can-one-loss-be-easier-at-255-than-at-256) for actual one-loss coverage.

Theorem 29's witness uses field sizes $`2^{16}`$ and $`2^{32}`$, 4,096 distinct nonzero source coordinates and 64 distinct row offsets. With those offsets, every choice of 64 distinct source indices below 4,096 gives an invertible Cauchy matrix. Its bucket example uses indices 0, 120, 136 and 256 as a mathematical configuration. The implementation's 15, 16, 17 groups are selected only up to `W = 255`.

## 4.6 What remains to check in the implementation?

Lean checks the stated mathematical propositions. To apply one, check how the encoder produced the labels and support, which equations arrived, and whether the decoder has room to retain them. Framing, truncation of endpoint fields, SIMD arithmetic, memory handling and measured throughput have separate checks.

- [Build and replay the proofs](../../proofs/serval_v2_bounds/README.md) to check the statements against the solution.
- [Recompute the worked examples](../../scripts/verify_doc_examples.py) to check particular constants and matrices.
- [Run the library tests](../USAGE.md) to test executable behavior.

[Chapter index](../../math_details.md) · [Next, measurements and references](05-measurements-and-references.md)
