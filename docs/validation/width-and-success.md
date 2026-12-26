# What throughput cannot decide about beam width

The [working-width contract](../../ARCHITECTURE_NEED.md#L467-L481) currently
keeps a larger verified width if it retains at least four fifths of the
smaller width's parents per second. That is an operational requirement.
A decision about solving by a deadline requires different evidence.

## A fixed-degree counterexample

For every integer k ≥ 1 there is a finite permutation graph of degree six
and a fixed state order with the following property. At the same depth limit,
beam k finds a goal missed by beam 2k. A second goal on the same graph gives
the opposite result under that same order. The example uses exact state
deduplication and ordinary global top-k. No hash collision, floating-point
instability, incomplete exchange or capacity failure is involved. Each search
has one goal, first-solution semantics and no extra terminal lookahead.

For k = 1 the construction reads as follows. Two moves append one of the
digits 0 or 1. At depth one, keep 0 before 1. At depth two, order 10
and 11 ahead of 00. The narrower beam keeps 00 because it has no parent 1.
The wider beam keeps 10 and 11. With a depth limit of three, the goal 000
is reached only by the smaller beam and 100 only by the larger one.

### Realizing the words as permutations

Choose t minimal with 2^t ≥ 2k and a terminal suffix length h ≥ 2. Put
L = t + h + 1. Arrange 2L positions as L blocks of two. A state (f, s) has
one offset modulo two per block and a cyclic shift s modulo L. It permutes a position (j, u) to
(j + s, u + f[j + s]), with block and within-block arithmetic modulo L and
two respectively. Multiplication on the right by move r, for r in
{0, 1}, adds r to the offset of the current block s and advances s by
one. Indeed the generator has shift one and offset r only at block zero.
These two moves generate all shifts and offsets. Move 0 gives a pure
shift, and composing move 1 with its inverse shift gives a unit offset,
which shifts can conjugate to every block.

Use four more moves on a disjoint set of m ≥ 4 positions. Take an m-cycle,
its inverse and the transpositions (1 2) and (2 3). They generate the full
symmetric group there and leave the block cursor unchanged. The resulting
orbit has L × 2^L × m! states. The same argument works as m increases.

Start at the identity. At depth i ≤ t + h the cursor can be at i only if
every move advanced it. Call a word consisting of those advances pure.
Such a state records the entire word uniquely in
its first i offsets, including zeros. A goal whose cursor is t + h therefore
has a unique path of length at most t + h if specified by a word of that
length. No detour on the extra positions can reach it in time. A required
identity goal can equivalently be obtained by translating the starting
point, target and order together.

### One ordering, opposite decisions

Let A be the first k lexicographic words of length t, B the next k, and
a and b the first words of A and B respectively. Define one state order
for both widths. Among states visible through depth t + h prefer a larger
cursor. Within each equal-cursor group use the following priorities, with
any fixed total order inside a tier.

1. At cursor i < t, prefer the length-i prefixes of A and B. Their number
   is ceil(2k / 2^(t−i)) ≤ k. Induction from the root shows that both beams
   retain all required prefixes.
2. At cursor t, prefer A, then B, then the rest. The two beams retain A
   and A ∪ B respectively.
3. At cursor t + 1, prefer all words formed from a word of B followed by
   0 or 1. There are exactly 2k of them. Next prefer a followed by 0, then
   the rest. The narrow beam has none of the first tier and retains a0.
   The wide beam fills entirely from that tier, including b0 and excluding a0.
4. At each remaining cursor t + j, with 2 ≤ j ≤ h, put the words a and b
   followed by j zeros first. Only the narrow beam can produce the former.
   Only the wide beam can produce the latter. Each has a unique parent.
   This holds inductively through the last layer. Both beams remain full
   because each retained pure word has two distinct pure successors.

The cursor is part of the state, so the rule uses one fixed ranking
throughout. Its priorities do not depend on the width currently being run.
Ties inside the stated tiers cannot change the conclusion. Alternatively
one can hold the goal a followed by h zeros fixed and reverse the winning
width by preferring B before A at t and putting a0 first at t + 1.

With k = 1,500,000,000 the first sufficient t is 32. Taking h = 7 gives
six complete full layers from the split before the goal appears. L = 40
and m = 70 give exactly 150 positions. The orbit exceeds 10^100 since

    log10(40 × 2^40 × 70!) ≥ log10(40) + 40 log10(2) + (70 ln 70 − 69) / ln 10 > 112.

The bound on the factorial follows by integrating ln(x) from 1 to 70.
This is a mathematical construction. No three-billion-state GPU allocation
was made. It gives no estimate of the frequency on trained scorers.

## Consequence for measurement

All preterminal rankings, expansions and selected states at each width
are the same for the two goals. Even perfectly linear full-layer timings
at both widths would leave the preferred width for solving undetermined.
There can be no universal throughput-only cutoff for that objective.

For maximum usable capacity, report the largest actually verified width
under the selected inference policy, separately from a memory-only bound.
For a time-limited solve, specify a start population, scorer, path criterion
and budget. Record the wall time to a replay-valid answer, counting setup
and unsuccessful searches. Compare both decisions on matched inputs.

For example, with a binary success objective, let n10 count starts solved
only at the larger width by the deadline and n01 those solved only at the
smaller one. For n matched starts the observed difference in success
fractions is (n10 − n01)/n. The denominator includes ties and joint failures.
A posterior model of the paired outcomes can price another experiment when
the deployment distribution and time or monetary value of a success are
specified. Repeating a deterministic search on one start estimates timing
variation, not a population of starts. A path-length objective needs its own
declared utility, including the treatment of misses.

See the [actual hardware comparison](beam-pipeline-audit.md#what-the-working-width-rule-measures)
for the scope of the existing throughput evidence.
