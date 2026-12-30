# 1. How can the same bytes belong to three fields?

[Chapter index](../../math_details.md) · [Codec guide](../../codec_details.md) · [SIMD guide](../../simd_details.md) · [Next chapter](02-general-and-tiny.md)

Try multiplying `0x9a12` by `0x7b53`. Serval gets **`0x1b66`**. The low byte of that answer is `66`. We'll calculate it by hand and see how it ends up at the start of an eight-byte packet.

The same construction explains two less obvious facts. A decoder can combine 16-bit rolling rows with 32-bit Cauchy rows, and multiplying by a byte weight never mixes the four bytes of a 32-bit element.

## 1.1 What does the receiver solve?

Number the originals starting at zero. At endpoint $`E`$ the sender has seen packets through $`E-1`$. A full-window repair can involve the indices

```math
I_E=\{s\in\mathbb Z:\max(0,E-W)\le s\lt E\}.
```

Write $`D_s`$ for a framed source and $`c_{rs}`$ for its coefficient in row $`r`$. A packet is a vector of field elements. The same coefficient applies to every element. Positions outside the repair's support have coefficient zero.

```math
\begin{aligned}
R_r&=\sum_s c_{rs}D_s,\\
B_r&=R_r+\sum_{s\text{ known}} c_{rs}D_s\\
   &=\sum_{s\text{ missing}} c_{rs}D_s.
\end{aligned}
```

Why a plus sign when we **remove** a contribution? In characteristic two, $`a+a=0`$. Subtraction and addition are both XOR. This holds in every field below.

If the missing columns form a matrix $`G`$, the receiver solves $`GD=B`$. For consistent equations, all missing symbols are unique precisely when $`G`$ has full column rank. An individual packet can be unique earlier. [Priority](03-priority.md) makes deliberate use of this distinction.

## 1.2 Which byte represents which element?

Read bit $`i`$ as the coefficient of $`x^i`$, starting with the least significant bit. The byte field is

```math
F=\mathbb F_2[x]/(x^8+x^4+x^3+x^2+1).
```

The polynomial is `0x11d` in binary coefficient notation. The byte `02` represents $`x`$. For instance, `9a` has its top bit set, so doubling it gives `134 ⊕ 11d = 29` in hexadecimal. You can check the division rule too. `53 · 8c = 01`, so `8c` is the inverse of `53`.

The powers of `02` run through all 255 nonzero bytes. This is useful when choosing a noncube for [a rolling repair](02-general-and-tiny.md).

<details>
<summary>How can we check that 02 generates the field?</summary>

The factorization is $`255=3\cdot5\cdot17`$. Reduce powers modulo `0x11d`. The power at 255 is one. The powers at 85, 51 and 15 are `d6`, `0a` and `26` respectively. None is one, so the order cannot be a proper divisor of 255.

This also checks the field construction directly. The quotient has 256 elements and the 255 distinct powers are units. That accounts for every nonzero element.

</details>

## 1.3 How do we get from 8 bits to 16?

A pair of bytes becomes $`a_0+a_1u`$. We want to reduce any product back to a pair, so we specify what $`u^2`$ means.

```math
\begin{aligned}
\alpha&=\mathtt{0x20},\\
K&=F[u]/(u^2+u+\alpha),\\
u^2&=u+\alpha.
\end{aligned}
```

The low byte is $`a_0`$, the high byte $`a_1`$. The value `0x0100` is $`u`$. The byte field sits inside $`K`$ as the pairs with high byte zero.

### Why does division work?

If the quadratic had a root in $`F`$, this construction would produce zero divisors. A short test rules that out. For a field with $`2^m`$ elements define its absolute trace by

```math
\mathrm{Tr}(a)=a+a^2+a^{2^2}+\cdots+a^{2^{m-1}}.
```

Squaring this sum gives the same terms in a different order because $`a^{2^m}=a`$. The trace is either zero or one, and $`\mathrm{Tr}(t^2+t)=0`$ for every $`t`$. Repeated squaring in the byte field gives $`\mathrm{Tr}(\alpha)=1`$. Thus $`u^2+u+\alpha`$ has no root in $`F`$ and the quotient is a field.

### Can we multiply the opening pair now?

Expand $`(a_0+a_1u)(w_0+w_1u)`$ and substitute $`u^2=u+\alpha`$. For a fixed weight, prepare $`w_0`$, $`\alpha w_1`$ and $`w_0+w_1`$ once. Three byte multiplications then suffice.

```math
\begin{aligned}
p&=a_0w_0,\\
q&=a_1(\alpha w_1),\\
r&=(a_0+a_1)(w_0+w_1),\\
aw&=(p+q)+(p+r)u.
\end{aligned}
```

For `a = 9a12` and `w = 7b53` the prepared multipliers are `53`, `db` and `28`.

| Term | Byte calculation | Result |
| --- | --- | --- |
| $`p`$ | `12 · 53` | `ff` |
| $`q`$ | `9a · db` | `99` |
| $`r`$ | `88 · 28` | `e4` |

The low byte is `ff ⊕ 99 = 66`. The high byte is `ff ⊕ e4 = 1b`. We have **`1b66`**.

### How do we undo the multiplication?

The other root of the quadratic is $`u+1`$. Conjugation sends $`u`$ to this root, so the conjugate of $`a`$ is $`\bar a=(a_0+a_1)+a_1u`$. Their product is in the smaller field.

```math
\begin{aligned}
N(a)&=a\bar a=a_0(a_0+a_1)+\alpha a_1^2,\\
a^{-1}&=\bar a/N(a)\qquad(a\ne0).
\end{aligned}
```

For `7b53` the norm is `61` and the inverse is `34b0`. Multiplying `1b66` by `34b0` recovers `9a12`.

The [lookup tables](../../src/internal/core/tower_tables.cpp) also support multiplication and division with logarithms. Their generator `0104` has order $`65{,}535=3\cdot5\cdot17\cdot257`$. The table path handles zero separately because zero has no logarithm.

## 1.4 Does the trick work a second time?

Choose $`\beta=\alpha u`$, represented by `0x2000`. Its trace from $`K`$ to $`F`$ is $`\alpha u+\alpha(u+1)=\alpha`$. Following this with the trace to $`\mathbb F_2`$ gives one again.

```math
\begin{aligned}
L&=K[v]/(v^2+v+\beta),\\
A&=A_0+A_1v\\
 &=(b_0+b_1u)+(b_2+b_3u)v.
\end{aligned}
```

The same trace test makes $`L`$ a field with $`2^{32}`$ elements. Repeat the three-product formula over $`K`$, using $`\beta`$ in place of $`\alpha`$. Repeat the norm formula to invert a nonzero element. The [scalar implementation](../../src/internal/core/tower.hpp) also uses $`\log_{\mathtt{0104}}(\beta)=52{,}470`$ when it can combine the factor $`\beta`$ with table-based multiplication.

The inclusions $`F\subset K\subset L`$ are literal zero extensions of packed values. In particular, a Cauchy row over $`L`$ and a rolling row over $`K`$ can enter the same linear system. **Being able to combine them says nothing about whether they are independent.**

## 1.5 Why store planes in the order 0, 2, 1, 3?

Let $`S=4P`$ be the coded body size. For element $`i`$ with $`0\le i\lt P`$, read the components at these offsets.

| Component | $`b_0`$ | $`b_1`$ | $`b_2`$ | $`b_3`$ |
| --- | ---: | ---: | ---: | ---: |
| Offset | $`i`$ | $`2P+i`$ | $`P+i`$ | $`3P+i`$ |
| First element of `12 34 56 78 9a bc de f0` | `12` | `9a` | `56` | `de` |

Thus the first element is $`\mathtt{9a12}+\mathtt{de56}\,v`$. Multiplication by $`w\in K`$ gives $`wA_0+(wA_1)v`$. All low bytes of those pairs are contiguous in the first half and all high bytes in the second half. The product `1b66` from above goes into offsets 0 and 4.

```text
before     12 34   56 78   9a bc   de f0
× 7b53     66 a1   c1 32   1b 5e   33 d4
```

A weight in $`F`$ acts on each byte independently. This is why the decoder can choose a narrower multiply by inspecting the **weights alone**, even with arbitrary payload bytes.

General and Tiny interpret their bodies this way. Priority also has one-plane and two-plane wire formats, and packs the four-plane form from groups of four logical bytes. See [the wire reference](../../code_math.md) for that distinction.

[Check example (f)](../../scripts/verify_doc_examples.py) · [Follow the hardware operations](../../simd_details.md) · [Next, General and Tiny](02-general-and-tiny.md)
