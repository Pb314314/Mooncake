# Prefix Index

A prefix index lets a client store a chain of results as ordinary objects and
ask, in one call, for the deepest point of a chain it can resume from. The
master keeps the chain structure. It also evicts the objects behind each
resumable point together, so a match never lands on a point whose earlier
objects are already gone.

The prefix index is off by default. Start `mooncake_master` with
`--enable_prefix_index=true` to use it. Without the flag, every prefix index
call returns `PREFIX_INDEX_DISABLED`, the master creates no index state, and
eviction, put, remove and upsert behave exactly as before.

## Problem

Some clients store a long sequence in chunks, one or a few objects per chunk,
keyed by a hash of everything up to that chunk, and later want the longest
stored prefix. Today they ask key by key (`batch_is_exist`: one probe per
chunk, and no answer on whether the earlier chunks are still there), or pin
what they store. Ordinary eviction ranks objects one by one: it may evict the
middle of a chain and keep the useless rest, or evict the one non-prefix
object (a "tail", such as a summary of the sequence at that point) that a
resume point needs.

## Concepts

- **Index.** It has a name, belongs to the caller's tenant, and is created
  with a resume rule and an opaque `compat_token`. Creating it again with
  another rule or token fails with `PREFIX_INDEX_CONFLICT`, so writers with
  different layouts cannot share one by accident.
- **Node.** `{id, parent, keys, tail_keys, aliases, kind}`. The **id** is an opaque
  byte string the client chooses (say, a hash of the prefix); the **parent**
  is the node before it (empty for a root); **keys** are the objects this step
  adds; **tail_keys** are objects needed only to resume exactly here;
  **aliases** are ids of earlier positions this node's keys also cover;
  **kind** is `checkpoint` (the default), a point other chains may fork from,
  or `tip`, the latest end of one chain, which a later commit of the same
  chain extends. Once any commit names a node a checkpoint, it stays one.
  A node has at most 2048 keys, tail keys and aliases, which bounds one lock
  step. A longer step is split by the client: with `node` into a chain of
  nodes; with `tail` (where every node needs a tail) into *segments*, nodes
  with `resumable` false and no tail, followed by one node with the tail, in
  one call. A segment is never a match answer and is evicted with the step's
  last node; one left without a child at the end of the call is dropped.
- **Referencing.** A node references its keys and tail keys while it lives,
  and lives only while it and all its ancestors have their keys. One window:
  when an object is lost underneath, the nodes that reference it go at once,
  their descendants a step at a time, and stay matchable until then. A load
  from such a hit fails, and the client treats it as a miss.
- **Resume rule.** `node`: any live node or alias is an answer. `tail`: a node
  whose tail objects are still there (an empty `tail_keys` counts).
- **Candidates.** The ids of one match, along one chain, shallowest first.
  A candidate need not be a node or an alias: a caller that knows no positions
  (a router with only the token ids and the hash function) sends the id of
  every block. A match scans from the deepest and answers with the first
  resumable one.

## Example

A client stores a document in 4-chunk steps, with ids `H(c1..c4)`,
`H(c1..c8)`, and so on:

```python
store.create_prefix_index("docs", "node", compat_token=b"chunker-v2")

config = ReplicateConfig()
config.prefix_index_pending = True      # protected until committed
store.put_batch(["c1-4", "c5-8"], [v1, v2], config)

store.prefix_commit_batch("docs", [
    {"id": h4, "parent": b"", "keys": ["c1-4"]},
    {"id": h8, "parent": h4, "keys": ["c5-8"]},
])

# A new document that shares the first 10 chunks:
hit = store.prefix_match("docs", h4 + h8, id_len=32)   # deepest_index == 1
```

It then loads `c1-4` and `c5-8` with the ordinary get APIs. Other caches map
the same way: SGLang HiCache's page hashes or LMCache's chained chunk hashes
are node ids, a page's or chunk's per-rank objects its keys, and a hybrid
model's state object a tail.

## Operations

The API is in the [Python reference](../../api-reference/python/mooncake-store.md#prefix-index-api).

- **Create** (`CreatePrefixIndex`) is idempotent for the same rule and token.
  A tenant holds at most 64 indexes.
- **Commit** (`PrefixCommitBatch`) is fail-closed: a node commits only if
  every key is an object of the tenant with a complete replica, else it is
  rejected with `OBJECT_NOT_FOUND` and nothing changes. An unfinished put does
  not count, so a client need not trust its own bookkeeping. Nodes commit in
  order; a rejected node fails the nodes below it with
  `PREFIX_INDEX_PARENT_NOT_FOUND`. Committing an existing node is a use of it
  (ranked as read, not leased; with `tail`, a node without a tail gets one). A
  failed commit leaves its puts pending, so a retry still finds them.
- **Match** (`PrefixMatch`) takes candidate ids packed back to back with their
  length and returns the deepest resumable one's position, in one shared lock
  hold. With `lease=true` (the default) the hit node is protected from index
  eviction for the KV lease TTL, so the load that follows finds it (a node
  lease, not an object lease); `lease=false` is a pure probe. The admin
  HTTP port serves the probe as `POST /api/v1/prefix_index/match` (never a
  lease), for a router that has no store client
  ([HTTP reference](../../api-reference/http/http-service.md#prefix-index-match-endpoint)).

An index lives until the master restarts or a forced `remove_all` of its
tenant: there is no expiry and no removal call. A forced `remove_all` drops
all the tenant's indexes first (all tenants' for the global one) and waits for
their objects' release, then removes the objects; other clients of the tenant
then get `PREFIX_INDEX_NOT_FOUND` and create theirs again.

A client cannot get a wrong answer from an index that was created again under
its name (after a restart or a `remove_all`): commits are fail-closed and
name their parents, and a match only returns nodes whose objects are there.

## Eviction

The index evicts what it references, by node:

- **`node` rule.** A victim is a leaf. It is freed, and its parent may become
  a leaf.
- **`tail` rule.** A victim is a node with a tail, and it loses its tail. A
  node with neither a tail nor children is then freed, and so is each ancestor
  this leaves the same way.

Apart from superseded tails (below), the victim is the unleased node with the
lowest rank. A rank is a *read deadline*: a commit ranks a node at its time; a leasing match, or a commit of
a node that already exists, at its time plus the KV lease TTL; a node that
becomes a leaf keeps the latest rank in its subtree. Only the node used is
touched, so a match is one atomic raise under the shared lock. A leased node
waits apart until its lease ends, so eviction does not scan it again.

The index takes part in the master's eviction rounds, with the same triggers
and watermarks, and a goal in bytes:

- **Pool rounds (`BatchEvict`).** Ordinary eviction runs first. The index
  then frees the rest of one goal for the whole pool: the round's target ratio
  of the memory in use, minus what the objects released, taking victims
  across all tenants' indexes in victim order. Memory earlier rounds let go
  of that is not free yet (below) is subtracted too.
- **Tenant quota rounds (`EvictNamespaceMemory`).** The tenant's objects go
  first, then its own indexes, up to the same byte goal.

Each object a victim lets go of is judged as ordinary eviction judges it, by
the same policy and reclaimer (`Evictor::Reclaim`): a pin, an object lease, a
replica in use or a managed weight keeps it, and `offload_on_evict` queues it
for local disk. Either way it counts toward the goal: its memory is ordinary
eviction's again, and more victims would not free it sooner. A victim whose
objects hold no memory (shared, on disk only, or lost) counts nothing; a
round gives up after 64 of them.

An object kept this way is marked *kept* (a flag in existing metadata
padding, and a master counter of kept bytes) until its last memory replica
goes, it is erased, or a node references it again. Pool rounds subtract the
kept bytes from their goal, so they do not take more victims for memory that
is already on its way out. Superseded tails make this common: a tail
superseded a moment ago is usually still under its object lease. Quota
rounds keep the plain goal: a tenant over its quota needs the bytes now. The index's share of a round is one eviction
run (one report, so the offload cap applies to it whole), and waits only for
its own victims' frees.

### Superseded tails first

With `tail`, a client that resumes a conversation commits each turn as a tip
below the previous one. The previous turn's tail then only serves a request
that resumes exactly there, which the client no longer sends: the chain has
moved past it. The tail of a node committed as a `tip` (never as a
`checkpoint`), with a non-empty tail and exactly one child, is *superseded*.
The unleased superseded tail of lowest rank is the victim before any other,
across all the indexes a round covers; the other victims follow in rank
order. Its eviction drops the tail only: the node's keys and the chain below
stay.

A fork point (two or more children) is not superseded, nor is a checkpoint:
a client marks a shared prefix that others continue (a document many
requests read) as a checkpoint, and its tail keeps its place in rank order.
A node without a `kind` is a checkpoint, so a client that does not send
kinds gets rank order alone. With `node` there are no tails.

Supersession is part of a victim's key: a superseded node's key is its rank
shifted below every rank, and a commit or a drop that changes a node's
children or kind re-keys that node in the same step. Nothing scans.

## Relation to existing primitives

| Primitive | Interaction |
|---|---|
| Objects, puts, gets | Unchanged. Nodes only name existing objects. |
| Eviction index | A referenced object is not filed, so ordinary rounds do not scan it. A pending put is filed but skipped (`SkipReason::kIndexReferenced`). |
| Leases, pins, offload | Unchanged for ordinary eviction. Index eviction leaves a pinned or leased object to ordinary eviction and queues offloads as it does. |
| Remove, upsert | Refused with `OBJECT_REFERENCED`, even with `force`, while a node references the object. |
| Groups | A referenced member stays, as a hard-pinned one does. |
| Tenants | Indexes, ids and keys are per tenant. Without multi-tenancy every client is the default tenant, so the 64-index limit is the master's. |
| Remove all | Without `force`, referenced objects stay. With `force`, the tenant's indexes are dropped first. |
| Drain | Moves referenced objects like any other; the reference keeps its key. |
| Segment or client loss, NoF / DFS eviction | The objects go as before. The index drops exactly the nodes that need an erased object at its next step: as a key, with its subtree; as a tail, the tail. |
| OpLog HA | Not supported yet: the master refuses `--enable_prefix_index` with `--enable_oplog`. Without OpLog, a new leader (or a restarted master) starts with no indexes. |

## Pending puts

Between a put and its commit an object is ordinary and could be evicted, which
would fail the commit. A put with `ReplicateConfig.prefix_index_pending` is
kept from eviction until a commit references it, or until
`--prefix_index_pending_ttl_ms` (at most 10 minutes) has passed since the put
started; only for a tenant with an index. Size the TTL above the client's
commit lag. An expired put is evicted as an ordinary object
(`master_prefix_index_pending_expired_total`).

## Cost

- **Off:** `ObjectMetadata` keeps its size (the three flags fill padding; a
  unit test checks it). Put, remove, upsert, replica removal, the eviction
  filter and the round gain a branch on a null pointer or a flag. No lock, thread or allocation.
- **On:** one `PrefixIndexManager`: a node per committed step, a reverse map
  from each referenced object to its nodes (losses without scanning, and the
  shared-object refcount), a victim order per index, and one counter of kept
  bytes in the master. A tenant's indexes
  hold at most 1,048,576 nodes (`PREFIX_INDEX_LIMIT` past it). With vLLM's
  node sizes (1.5 to 3 KB of master memory per node) that is 1.5 to 3 GB.

### Locks

Matches take the manager's lock shared. Everything else takes it exclusively
and runs in steps until 500 us have passed, so a hold lasts at most 500 us
plus one step. A step commits one node (at most 2048 objects, each under its
key lock), drops one tail, frees one object or child link of a node being
freed, unlinks one node of a dropped index, moves one stale victim entry, or
handles one lost object (every node that references it). The largest step, a
2048-object node, measured 1-5 ms, up to 20 ms under load. A match does one
lookup per candidate it scans, from the deepest to the first hit, and drops
the shared lock after every 4096 candidates (about 0.5 ms with 32-byte ids
on a 200,000-node index), so a long miss delays a waiting writer by one chunk,
not by the whole scan.

The lock prefers writers (with glibc), so matches cannot starve commits. It
comes before `master_state_mutex_` and the object key locks; object erasure
reports losses through a separate leaf lock.

## Configuration

| Flag | Default | Description |
|---|---|---|
| `--enable_prefix_index` | `false` | Serve prefix indexes. Not with `--enable_oplog`. Also `enable_prefix_index` in the config file and `InProcMasterConfigBuilder::set_enable_prefix_index`. |
| `--prefix_index_pending_ttl_ms` | `10000` | How long a put with `prefix_index_pending` is kept from eviction, from its start, while it waits for a commit. At most 600000. |

Leases use `--default_kv_lease_ttl`. The limits are listed in the
[Python reference](../../api-reference/python/mooncake-store.md#prefix-index-api).

## Metrics

| Metric | Type | Meaning |
|---|---|---|
| `master_prefix_index_requests_total{op}` | counter | Requests, by operation |
| `master_prefix_index_failures_total{op}` | counter | Failed requests, by operation |
| `master_prefix_index_commit_nodes_total{code}` | counter | Committed nodes, by outcome (`OK`, `OBJECT_NOT_FOUND`, ...) |
| `master_prefix_index_matches_total` | counter | Matches |
| `master_prefix_index_match_hits_total` | counter | Matches that found a node |
| `master_prefix_index_evicted_nodes_total` | counter | Eviction victims |
| `master_prefix_index_evicted_bytes_total` | counter | Memory of the objects those victims let go of |
| `master_prefix_index_superseded_victims_total` | counter | Eviction victims that were superseded tails |
| `master_prefix_index_kept_bytes` | gauge | Memory eviction let go of that a pin, a lease or a queued offload still holds |
| `master_prefix_index_pending_expired_total` | counter | Pending puts evicted before a commit referenced them |
| `master_prefix_indexes` | gauge | Indexes |
| `master_prefix_index_nodes` | gauge | Nodes held |
| `master_prefix_index_referenced_bytes` | gauge | Bytes of objects referenced |
| `master_prefix_index_backlog` | gauge | Lost objects and released nodes not processed yet |
| `master_prefix_index_hold_us` | histogram | Exclusive lock holds, in microseconds |
