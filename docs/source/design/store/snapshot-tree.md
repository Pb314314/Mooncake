# Snapshot Tree

The snapshot tree lets an inference engine resume a request from the deepest
stored prefix it can load, and lets a router ask the same question without
touching the engine. A snapshot is a resume point: the KV objects of a prefix,
plus, for hybrid (Mamba-style) models, the state objects at its end. The
master keeps one node per snapshot over ordinary store objects and pins those
objects by reference count, so a snapshot is matchable only while everything
it needs is resident.

With no namespace registered the master behaves exactly as without the
feature: puts, eviction and removal take no snapshot path.

## Model

- **Namespace.** A client registers `(model_key, ns)` with a granularity `g`,
  its block-hash identity (`hash_algo`, `hash_block_size`, `none_hash`), a
  `lookahead` and a `resume` mode. `model_key` groups namespaces: a match
  searches every namespace registered under it.
- **Snapshot id.** `id(m) = ns + "/" + hex(block_hashes[m / hash_block_size - 1])`
  for positive multiples `m` of `g`. The block hashes are the client's
  chained prefix hashes, so equal ids mean equal prefixes, and anyone holding
  the prompt's hashes (engine or router) can derive every candidate id.
- **Node.** `parent` (`""` for a root), `keys` (KV objects added since the
  parent), `state_keys`, `position` (tokens), and for `kv_prefix` the
  `aliases`: ids of the inner positions the node's KV covers. A node exists
  only while its own and all ancestors' KV objects are referenced.
- **Resume modes.**
  - `state`: only nodes with state are resume points. Eviction first drops an
    interior node's state (the node stays for its children's KV); a node with
    neither state nor children is freed, cascading up. A commit with empty
    `state_keys` is still a resume point: a client whose resume needs state
    must always send it.
  - `kv_prefix` (full attention): every covered position resumes. Eviction
    frees leaves only, so the resumable positions of a prefix are always one
    run from 0.
- **Eviction.** One LRU over all snapshots, run by the eviction thread under
  memory pressure after ordinary object eviction: the victim is the
  unleased state or `kv_prefix` leaf of lowest rank (see Rank). Freeing a
  node releases its references; the objects then go through normal
  eviction. A freed id leaves a tombstone `id -> parent` for hint walks.
- **Recency.** A use touches the used node: an engine match (`touch=True`)
  its hit, a commit the committed node. A node that is not a victim
  candidate yet (a `kv_prefix` node with children) is ordered, once it
  becomes one, by the highest rank of it or of any descendant. So a
  `kv_prefix` use raises only the used node's rank, and a freed node passes
  its rank to its parent: the same victims, in the same order, as touching
  the whole chain. `--snapshot_state_touch` chooses how a use (engine match
  and commit alike) treats the states on the chain: `node` (default: only
  the used node is touched; a state that later turns only pass through ages
  from its own last use, so superseded states and fork points kept hot only
  by their descendants' uses are evicted earlier, and more conversations
  fit; vLLM's HBM snapshot cache touches the same nodes for hybrid states,
  but ranks a use when its pin is released, as vLLM's block mode does: the
  master holds no pins: a match is protected by its read lease, and under
  the default `read_deadline` it ranks at the match + the lease ttl, a
  commit at its time; see Rank), `chain` (every state on the chain is moved
  at the use, the node newest, so a shared prefix such as a system prompt is
  refreshed by every request that resumes deeper) or `deferred` (the same
  victims and order as `chain`; an engine match takes the clocks in its
  shared hold and queues the states, and the next mutation of the table
  applies the queue first).
- **Rank.** A use raises the rank of each node it touches (see Recency) and
  never lowers it. `--snapshot_rank_mode` says what a use ranks at:
  - `read_deadline` (default): steady-clock milliseconds. A commit ranks at
    its time, an engine match (`touch=True`) at its time +
    `--default_kv_lease_ttl`, the deadline of the read lease it grants. A
    re-commit of a node that has state is a read of that node alone (the
    store leases a key put again, not its prefix); the rest of its touch
    ranks as a commit. This is the order of the store's KV lease index,
    which evicts never-read objects first: a node read at time `t` outlives
    every node only committed before `t + ttl`, so a prefix read again is
    kept over the unread tails committed on it within the ttl, and the tail
    of a conversation nobody resumed goes first. Uses within one millisecond
    rank alike (states that tie go in last-use order).
  - `clock`: a logical clock, commit and match alike: the latest use goes
    last, so a fresh commit outlives an older read. For rollback and A/B.
- **Pending objects.** An object put under a registered `key_prefixes` entry
  is kept from ordinary eviction until a commit references it, or for
  `--snapshot_pending_timeout_ms` after its PutEnd.

## Python API (`MooncakeDistributedStore`)

```python
snapshot_register(model_key, namespace, granularity, hash_block_size,
                  lookahead=0, resume="state", *, hash_algo: str,
                  none_hash: bytes, key_prefixes: list[str] = []) -> int
```

Idempotent. Returns 0, `SNAPSHOT_REGISTRY_CONFLICT` if the namespace exists
with another granularity, lookahead, resume mode, hash identity or set of
`key_prefixes` (a namespace names one key layout: engines storing other keys
under it would match snapshots they cannot load), or if the model key has
another hash identity, or `INVALID_PARAMS` (empty names, a namespace
containing `/`, `granularity` not a multiple of `hash_block_size`, unknown
`resume`, more than 64 key prefixes, a name, hash field or key prefix over
4096 bytes, more than 4096 namespaces).

```python
snapshot_commit_batch(commits: list[dict]) -> list[int]
```

Each dict has `id` (required), `parent`, `keys`, `state_keys`, `aliases`,
`position` (defaults `""`, `[]`, `[]`, `[]`, `0`). Commits apply in order in
one RPC; a commit may name an earlier one as its parent. Each is atomic: every
key must be a readable object of the caller's tenant, else nothing changes.
One code per commit:

| Code | Meaning |
|------|---------|
| 0 | committed; an existing id with state is touched, a KV-only one gets `state_keys` as its state |
| `SNAPSHOT_PARENT_NOT_FOUND` | parent unknown, another tenant's, failed earlier in the batch, or being dropped for a lost object (see Lost objects) |
| `SNAPSHOT_MODEL_NOT_REGISTERED` | the id's namespace is not registered |
| `OBJECT_NOT_FOUND` | a key is missing or not readable, or lost and not drained yet (see Lost objects) |
| `OBJECT_ALREADY_EXISTS` | the id belongs to another tenant |
| `INVALID_PARAMS` | empty id, id equal to parent, state keys on `kv_prefix`, id over 4096 bytes or node over 10 MiB |

`position` 0 means unknown: such a node cannot answer a hint. A `kv_prefix`
node lists as `aliases` the ids of the positions it covers below its own,
oldest first, one granularity apart; a parent may be named by an alias.
The master releases the snapshot lock between commits after
`--snapshot_evict_hold_us`, so a long batch does not block matches.
It references a batch's readable objects before it takes the snapshot lock
(from then on eviction and `remove` leave them alone, as committed ones),
only inserts under the exclusive lock, and drops the references a commit did
not use after it. Readability is checked at that reference: an object not
readable then fails its commit with `OBJECT_NOT_FOUND`, even if it is by the
time the lock is taken. An object erased in between (unmounted segment,
expired client) fails its commit with `OBJECT_NOT_FOUND`; one that has become
unreadable but is not erased yet is dropped from the table once it is, as
for any committed node. A commit that names a key lost earlier and put again
references its objects under the lock, whichever objects its keys hold then,
if the master has drained the loss by then; until it has, the commit fails
with `OBJECT_NOT_FOUND`.

```python
snapshot_clear(namespace) -> int
```

Drops every snapshot the caller's tenant committed under `namespace`, with
any descendants, and releases their references, so `remove_all` (or eviction)
can remove the objects. For an engine's cache reset: `remove_all(force=True)`
alone keeps every object a snapshot references. Returns 0 or
`INVALID_PARAMS` (empty namespace or one containing `/`). Holds the snapshot
lock for the whole namespace.

```python
snapshot_match(model_key, block_hashes, num_tokens, *, hash_algo,
               hash_block_size, none_hash: bytes, hint_position=0,
               hash_offset=0, touch=False) -> dict
```

`block_hashes` is one packed bytes-like buffer (or a list of bytes), at most
131072 hashes. Returns `{error, m_tokens, snapshot_id, namespace, epoch,
hint_used}`:

- `error`: 0, `SNAPSHOT_MODEL_NOT_REGISTERED`, `SNAPSHOT_HASH_MISMATCH` (the
  request's hash identity differs from the registered one) or
  `INVALID_PARAMS` (length not a multiple of the hash size, too many hashes).
- `m_tokens`: the deepest resume point, 0 if none. It is at most
  `top = floor(min(num_tokens - max(1, lookahead), hashed tokens) / g) * g`,
  so the engine always computes at least one token (vLLM's
  `vllm.v1.core.prefix_snapshot.snapshot_top`; the test
  `test_shared_vectors` checks ids and top against vLLM's vectors).
- `snapshot_id`, `namespace`: the hit.
- `epoch`: changes when a master starts or is promoted.
- `touch=True` (engines) touches the hit in the LRU (see Recency) and
  leases the hit for `--default_kv_lease_ttl`, so eviction skips it while it
  is loaded.
  `touch=False` (routers) is read-only. Both search under a shared lock,
  and an engine match leases its hit in that same hold, so LRU eviction
  (exclusive) cannot take a hit before it is leased. With
  `--snapshot_state_touch=node` (default) a `kv_prefix` hit is touched in
  that hold too: the match takes no exclusive lock. With `chain` only a
  `kv_prefix` hit with no state above it is, and with `deferred` any hit
  (while the queue, 4096 states, has room). Otherwise the touch takes the
  exclusive lock (it moves states in the LRU list: under `node` the hit's
  own state), searches again if the hit was freed in between by a lost
  object, a clear or a restore, and leases the hit again from then, since
  the wait for that lock can outlast the lease.

Search: `state` namespaces scan candidates from `top` down and stop at the
first hit; `kv_prefix` namespaces binary search, since their positions are
downward closed.

### Hints

`hint_position` is the position an earlier match of the session returned. The
master derives the anchor id from this request's own hash at block
`hint_position / hash_block_size - 1`, so an edited prompt simply misses. The
hint is used only if `hint_position` is a multiple of the granularity and its
hash was sent (`hash_offset < hint_position / hash_block_size`).

- `resolved`: the anchor is a resume point; the search continues above it.
- `walked`: the anchor is gone; the master followed parents and tombstones
  (up to 256 steps) to the nearest usable ancestor, then searched above it.
  The ancestor must be this request's own id at its position, so its hash
  must have been sent; otherwise the walk stops (a parent named by an alias
  links to a node that may sit on another prompt).
- `deeper`: a resolved or walked hint, and a deeper hit was found.
- `fallback`: the hint was unusable or its chain is broken.
- `""`: no hint sent.

On a `kv_prefix` namespace a missed anchor is also an upper bound: the search
runs between the walked-back ancestor (or 0) and the hint.

`hash_offset` lets a client skip sending the hashes below the hint. Positions
below the first sent hash are then neither searched nor walked to, so
`m_tokens` is the deepest match only when `hint_used` is `resolved` or
`deeper`. Otherwise it may be short: resend with `hash_offset=0`.

### Errors and guarantees

`SNAPSHOT_PARENT_NOT_FOUND` -1800, `SNAPSHOT_MODEL_NOT_REGISTERED` -1801,
`SNAPSHOT_REGISTRY_CONFLICT` -1802, `SNAPSHOT_HASH_MISMATCH` -1803; other
codes are the store's (`INVALID_PARAMS` -600, `OBJECT_NOT_FOUND` -704,
`OBJECT_ALREADY_EXISTS` -705).

A hit's objects can still be lost after the match: an unmounted segment or an
expired client can happen at any time after the reply, and the table drops
what depended on the objects over the drain that follows (see Lost objects).
A failed load of a hit must be treated as a miss.

## HTTP: `POST /snapshot/match`

Served on the master's metrics port for routers. The body is the match
request as one line of JSON (`model_key`, `hash_algo`, `hash_block_size`,
`none_hash` as hex, `num_tokens`, optional `hint_position`, `hash_offset`),
then either:

- `Content-Type: application/octet-stream`: `"\n"` and the raw hashes packed
  back to back, or
- `Content-Type: application/json`: `block_hashes` in the JSON as one hex
  string.

```python
body = json.dumps(meta).encode() + b"\n" + b"".join(hashes)
```

The response is the match result as JSON (namespace key `ns`). The endpoint
never touches or leases: `touch` in the body is ignored.

| Status | Meaning |
|--------|---------|
| 200 | matched (`m_tokens` may be 0) |
| 400 | bad JSON, bad hex, missing newline, hashes not a whole number |
| 404 | model key not registered (`error` -1801) |
| 409 | hash identity mismatch (`error` -1803) |
| 503 | the master's service plane is not active (standby) |

## Locking

One reader-writer lock guards the table of every namespace.

| Path | Lock |
|------|------|
| router match (`touch=False`, HTTP) | shared |
| engine match (`touch=True`) | shared for the search, the lease (an atomic raised to now + `--default_kv_lease_ttl`) and the touch of a `kv_prefix` hit. `node` (default): a `kv_prefix` hit is shared only; a `state` hit takes the exclusive lock to move its one state. `chain`: a `kv_prefix` hit is shared only if no state is above it; moving the chain's states takes the exclusive lock. `deferred`: shared only (queued in the shared hold; exclusive only when the queue is full) |
| commit, commit batch | objects referenced before and released after the lock; exclusive only to insert and touch; a batch lets the lock go every `--snapshot_evict_hold_us` |
| eviction | exclusive in chunks of `--snapshot_evict_hold_us`, only for bytes the table holds (not objects only a commit in flight references); object releases after each chunk |
| lost-object drain | exclusive in holds of `--snapshot_evict_hold_us`: an eviction round runs it for at most 100 ms before it evicts, and a commit hold runs one hold of it first; a clear or export finishes it in one hold (see Lost objects) |
| register, clear, HA export and restore | exclusive (a clear or export first finishes, in this one hold, a drain in progress and the losses noted since) |

A `kv_prefix` touch only raises the node's rank. The leaf index is kept in
the order of the ranks the leaves had when indexed, and the eviction thread
re-sorts a leaf when it reaches one whose rank has moved since. Queued
`deferred` touches are applied in clock order before the next change to the
table or export. The lock prefers readers: routers matching in a tight
loop can hold off commits and eviction.

### Lost objects

When objects that nodes reference are erased (an unmounted segment, an
expired client), the master drops what depended on them, as one hold
would: a node listing a lost object as KV goes with its subtree, one listing
it as state loses its state. It does this in holds of
`--snapshot_evict_hold_us`, so a drain of a large table does not stall the
handler threads that puts and gets share with snapshot RPCs. Clear and
export are the exception: each finishes a drain in progress, and the losses
noted since, in its one exclusive hold, so a clear during a large drain
holds the lock for the rest of that drain. A drain first
scans the nodes the table had when it started, each once, then frees the
nodes it found ("doomed") with their subtrees. It ends after one step per
node it started with, plus one per doomed node and per node found; inserts
can add only nodes put under a doomed node before the scan reached it. At
540k nodes (a GLM-shaped table losing 1/64 of its segments, under load)
the scan took 10-14 s and the drain 59-84 s, with no hold over 25 ms; in
one hold it was 32-40 s, during which puts and gets stalled. While it
runs:

- Commits that name a lost key fail with `OBJECT_NOT_FOUND`, even if the
  key was put again, until it is done; a retry then succeeds.
- A commit under a doomed node fails with `SNAPSHOT_PARENT_NOT_FOUND` once
  the scan has reached that node; a commit under it before that is freed with
  it.
- A re-commit of a doomed node that has state returns 0 (a touch), and the
  node still goes.
- Matches, hint walks included, skip a node once the scan has found it, or
  an ancestor, losing KV, and a `state` node once the scan has found its
  state lost. Until then a match can return a node whose objects are gone.
  A drain works on the losses noted before it started. A loss noted while
  no drain runs is taken by the next eviction round (about every 10 ms) or
  commit, so the window is at most that drain's scan. A loss noted during
  a drain waits for that drain to end and then for the next drain's scan
  to reach the node: up to a whole drain plus the next scan, about 100 s
  at 540k nodes (from the measured 59-84 s drain and 10-14 s scan; this
  case itself was not measured).
- An eviction round drains for at most 100 ms and then evicts as usual, so
  object eviction, and the puts that wait for it, are delayed by at most
  that a round.

A load of a hit whose objects are gone fails. vLLM's `MooncakeStoreConnector`
reports the failed keys as a load error: with
`kv_load_failure_policy="recompute"` the request recomputes those blocks,
with the default `"fail"` it fails.

## Master flags

| Flag | Default | Meaning |
|------|---------|---------|
| `--snapshot_pending_timeout_ms` | 10000 | how long an uncommitted object under a registered key prefix is kept from eviction |
| `--snapshot_tombstone_cap` | 1000000 | freed ids kept for hint walks, oldest dropped first; 0 disables. Each holds its id twice plus its parent id; the first registration reserves this many hash buckets |
| `--snapshot_evict_hold_us` | 500 | snapshot eviction, lost-object drains and batch commits release the lock after about this long |
| `--default_kv_lease_ttl` | 10000 (ms) | the store's read lease, also the lease of a `touch=True` hit |
| `--snapshot_state_touch` | `node` | how a use refreshes the states on its chain: `node` (the used node only), `chain` (every state on the chain) or `deferred` (the same order as `chain`, engine matches off the exclusive lock); see Recency |
| `--snapshot_rank_mode` | `read_deadline` | what a use ranks the nodes it touches at: `read_deadline` (a commit at its time; an engine match, or a re-commit of a node with state for that node alone, at its time + `--default_kv_lease_ttl`) or `clock` (the latest use goes last); see Rank |

## High availability

With the OpLog enabled, node upserts, node erases and namespace registrations
are replicated, and checkpoints carry the table. A promoted master restores
it, re-takes the object references, drops nodes whose objects are missing,
and matches a restored node only once its objects are readable. Leases and
tombstones are soft state and are not replicated: after a failover a stale
hint falls back to a plain search, and LRU order (updated on standbys by
mutations only, not by matches) is approximate. Ranks are not replicated
either: a restore ranks the image's nodes 1, 2, ... in its LRU order, below
any later use, so no read credit outlives a failover. A checkpoint applies
queued `deferred` touches before it exports the order.
