# Keeping the same frontier with one state array

The ordinary per-depth search still scores candidates, deduplicates and
selects winners in exactly the existing order. This change starts after
the last winner is known. With the same input, scores, shard partition,
tie order and logical routes, child rank and ordinal do not depend on
the physical slot. In particular, a later tie still refers to the same
logical parent. A separate birth-placement request can change those
ordinals. The configured identity contract and the limitations of
hash-based equality still apply.

## Choosing storage

Python and Rust negotiate `single_frontier_binding` with the planner.
Without a storage override, the normal planner starts with the double
buffer, including the existing shared receive-slot option. If capacity
fails, the candidate loses useful overlap, or the cohort rejects device
setup as OOM, the planner can try one arena. Each rank votes before the
retry. Previously admitted shard geometry and pre-pressure concurrency
targets survive the retry. Fixed K retains an available fallback. Max
requires useful concurrency. A real setup error other than OOM is fatal.

The physical plan, including its arena count, is carried into execution.
A changed width or batch can reopen the automatic decision. Explicit
options apply at all stages. In particular, on multiple GPUs:

| Python options | State storage | Placement |
| --- | --- | --- |
| omitted | automatic | ordinal |
| `single_frontier=False` | double | ordinal |
| `single_frontier=True, final_birth_placement=False` | single | ordinal |
| `single_frontier=True` alone | single | birth, for compatibility |

A native `BEAM_SINGLE_FRONTIER` pin is independent of
`BEAM_FINAL_BIRTH_PLACEMENT`. The latter defaults to zero. Older runners
without the new binding keep their existing contract.

## Bounded materialization

* Send the selected history to its final ordinal. Group child indices on
  each target by source rank. Let M[r,s] count requests from r to s. The
  common control matrix has W² entries, even with billions of winners.
* When there are enough free slots or the old parents fit the snapshot,
  read directly or snapshot them. Otherwise, send a first pass of
  uint32 parent indices. Their use counts alias the retired donor records.
  Release unused slots, then retire each old slot in a separate kernel
  **after** its last child has been built in the response buffer.
* A request in the second pass contains the parent and move. The source
  and return ranks are implicit. Responses follow the same packet order,
  so the target keeps the local ordinal. Each remote child travels once.
  In this placement a non-local logical target still needs a transfer.
* The map at publication is indexed by the original order. Only temporary
  staged responses carry a target index in padding. Publication zeros
  all padding and keeps history unchanged.

### Why a cycle cannot exhaust the temporary storage

At the start of a round let F be free slots on one rank, L distinct
still-live parents, D incoming states left, and O reads left. Before
parking anything, F = capacity − quota + D − L. As O ≥ L,

    F ≥ max(0, D − O)
    E = Σ(O − L) = Σ(D − L) ≤ Σ min(F, D).

E counts all future non-final reads. In the credit phase each destination
admits at most its F and both endpoints respect the packet bound B.
With C temporary states, continue these rounds while Σ min(F,D) > C − A.
A is W−1 when B ≥ W and 2W−1 otherwise. A nonempty credit round either
saturates an endpoint or spends all available destination credits.
In particular the phase terminates. At its end E ≤ C − A.

For the remaining matrix choose N rounds with each edge advancing
through prefixes floor(t M[r,s] / N). With B ≥ W the sum of incident
ceilings is strictly below the average plus W, so choosing the largest
row/column sum divided by B−W+1 and rounded up suffices. At N equal
to the largest edge count every step is at most one item per edge, so
this is also an upper bound for N. If B < W, split that step into cyclic
matchings of at most B edges per rank. Products t M fit uint64 even
when total reads on a source exceed uint32.

At any complete prefix p=t/N arrivals are at most pD and reads exceed
pO−W. During a split step up to W more reads may still be pending.
Thus arrivals minus reads are at most max(0,D−O) + A. At most E
reads have failed to free a slot. The worst positive deficit over
all prefixes is bounded by A + E ≤ C. Parking only excess arrivals
uses exactly this running maximum. Flush them after the final read,
when all old slots are released. A small frontier fitting entirely in C
takes the direct snapshot path before applying this argument.

### Allocation and measurement

For N local slots and state stride S, the snapshot and two arrays of
parent-group counters have continuous cost SC + 8WN/C bytes. Use
ceil(sqrt(8WN/S)) as the common grouping floor, subject to physical
capacity and the uint32 per-group child count. The reciprocal bound
ceil(sqrt(NS/(8W))) covers the required groups, with extra groups when
the child count binds. The allocated C also covers one configured
donor strip plus the worst matching slack minus one, so nonterminal
credit rounds can process at least a strip unless the physical bounds
bind. Birth placement takes the common minimum across ranks. These
bounds concern storage and progress. They do not prove a time optimum.

`ordinal_exchange_test` covers the scheduling bound, including narrow
matchings at 128 logical ranks. The optional target
`ordinal_exchange_cuda_test` uses two real devices, 32- and 64-bit
history and two consecutive saturated layers. The paired release
experiment in `tools/benchmark_ordinal.py` compares decoded ordered
ancestry at every depth and records full times, traffic, finalization,
history copies and sampled device memory. The public max case verifies
the selected layout in the actual worker logs.

### Direct ordinal packets

A single arena, direct history and a packed donor representation on
every rank permit a shorter exchange. The selected prefix of strict
winners and the selected prefix of ties already use the history word
layout. Their global ordinal intervals are disjoint and exhaustive.
Send each intersection to its final offset, then reuse the donor storage
for read counts. Keep the staged path when these premises do not hold.

A response occupies at least the size and alignment of a request.
Pack requests into the outgoing response slab. Once the exchange has
finished, the same stream builds the responses there. Reading and
retiring the incoming requests finishes before the reverse exchange
overwrites them. Only the target indices survive across both exchanges.
The response has a logical destination even when several donors have
the same source rank.

At most K children are selected and each local parent has at most as
many uses as there are moves. The packet ceiling is the smaller of
these bounds and the unsigned count range. The automatic plan starts
with one transaction for each existing final slot, capped by this bound.
No multiplication by communicator size is needed for this packet.
The exact aligned byte cursor increases monotonically with the number
of responses, with no request-sort workspace. Enlarge the packet only
up to the allocation already required by the other phases, including
the explicitly reusable suffix of retired records. The common minimum
of all physical packet sizes controls the schedule. This changes neither
ring depth nor sort concurrency. Explicit exchange scaling keeps the
requested nominal slots subject to the useful packet ceiling.

In staged modes compute exchange counts with a wide type first. A CUB
request sort has a signed item limit. An oversized candidate can be
rejected independently of other geometries, including the unsorted
direct path. Explicit invalid sizes cannot wrap into a small allocation.
