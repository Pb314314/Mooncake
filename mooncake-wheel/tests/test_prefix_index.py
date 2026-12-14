"""Prefix index API against a running master.

PREFIX_INDEX_ENABLED=1: the master runs with --enable_prefix_index (and a
--default_kv_lease_ttl equal to DEFAULT_KV_LEASE_TTL); otherwise every call
must answer PREFIX_INDEX_DISABLED, or NOT_SUPPORTED with
PREFIX_INDEX_OLD_MASTER=1 (a master that predates the prefix index).
"""

import hashlib
import os
import time
import unittest

from mooncake import store as mooncake_store
from mooncake.store import MooncakeDistributedStore, ReplicateConfig
from test_distributed_object_store import get_client

ENABLED = os.getenv("PREFIX_INDEX_ENABLED", "0") == "1"
OLD_MASTER = os.getenv("PREFIX_INDEX_OLD_MASTER", "0") == "1"

INVALID_PARAMS = -600
OBJECT_NOT_FOUND = -704
OBJECT_REFERENCED = -716
PREFIX_INDEX_DISABLED = -1800
PREFIX_INDEX_NOT_FOUND = -1801
PREFIX_INDEX_CONFLICT = -1802
PREFIX_INDEX_PARENT_NOT_FOUND = -1803
NOT_SUPPORTED = -1012


def pending_config():
    config = ReplicateConfig()
    config.prefix_index_pending = True
    return config


class PrefixIndexTestBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = MooncakeDistributedStore()
        get_client(cls.store)

    @classmethod
    def tearDownClass(cls):
        cls.store.close()

    def put(self, *keys, pending=True):
        for key in keys:
            config = pending_config() if pending else ReplicateConfig()
            self.assertEqual(self.store.put(key, b"v" * 1024, config), 0, key)

    def create(self, name, resume="node", token=b""):
        self.assertEqual(self.store.create_prefix_index(name, resume, token), 0)

    def remove_soon(self, key):
        """Nodes dropped outside eviction release their objects in the
        background."""
        deadline = time.monotonic() + 5
        while (rc := self.store.remove(key)) == OBJECT_REFERENCED:
            self.assertLess(time.monotonic(), deadline, key)
            time.sleep(0.01)
        return rc


@unittest.skipIf(ENABLED, "the master runs with --enable_prefix_index")
class TestPrefixIndexDisabled(PrefixIndexTestBase):
    def test_every_call_reports_disabled(self):
        store = self.store
        code = NOT_SUPPORTED if OLD_MASTER else PREFIX_INDEX_DISABLED
        self.assertEqual(store.create_prefix_index("i"), code)
        self.assertEqual(
            store.prefix_commit_batch("i", [{"id": b"a", "keys": []}]), [code]
        )
        self.assertEqual(store.prefix_match("i", b"a", id_len=1)["code"], code)
        # No candidates still asks the master.
        self.assertEqual(store.prefix_match("i", b"")["code"], code)
        # The per-put option is accepted and ignored.
        self.put("disabled-pending")
        self.assertEqual(store.remove("disabled-pending"), 0)


@unittest.skipUnless(ENABLED, "needs a master with --enable_prefix_index")
class TestPrefixIndex(PrefixIndexTestBase):
    def tearDown(self):
        # A forced remove-all drops this tenant's indexes first.
        self.store.remove_all(force=True)

    def test_create_is_idempotent_and_refuses_another_token(self):
        store = self.store
        self.create("chain", "node", b"t1")
        self.create("chain", "node", b"t1")
        self.assertEqual(
            store.create_prefix_index("chain", "node", b"t2"), PREFIX_INDEX_CONFLICT
        )
        self.assertEqual(
            store.create_prefix_index("chain", "tail", b"t1"), PREFIX_INDEX_CONFLICT
        )
        self.assertEqual(store.create_prefix_index("chain2", "other"), INVALID_PARAMS)
        self.assertEqual(
            store.create_prefix_index("chain2", "node", 7), INVALID_PARAMS
        )
        self.assertEqual(
            store.prefix_match("missing", b"a", id_len=1)["code"],
            PREFIX_INDEX_NOT_FOUND,
        )
        self.assertEqual(
            store.prefix_match("missing", b"")["code"], PREFIX_INDEX_NOT_FOUND
        )

    def test_chain_commit_and_match(self):
        store = self.store
        self.create("chain", "node")
        self.put("k0", "k1", "k2")
        codes = store.prefix_commit_batch(
            "chain",
            [
                {"id": b"\x00a", "parent": b"", "keys": ["k0"]},
                {"id": b"\x00b", "parent": b"\x00a", "keys": ["k1"]},
                {
                    "id": b"\x00d",
                    "parent": b"\x00b",
                    "keys": ["k2"],
                    "aliases": [b"\x00c"],
                },
                {"id": b"\x00e", "parent": b"\x00d", "keys": ["absent"]},
                {"id": b"\x00f", "parent": b"\x00e", "keys": []},
            ],
        )
        self.assertEqual(
            codes, [0, 0, 0, OBJECT_NOT_FOUND, PREFIX_INDEX_PARENT_NOT_FOUND]
        )
        hit = store.prefix_match("chain", b"\x00a\x00b\x00c\x00e", id_len=2)
        self.assertEqual(hit, {"code": 0, "deepest_index": 2})
        empty = store.prefix_match("chain", b"")
        self.assertEqual(empty, {"code": 0, "deepest_index": -1})
        probe = store.prefix_match("chain", b"\x00z", lease=False, id_len=2)
        self.assertEqual((probe["code"], probe["deepest_index"]), (0, -1))
        # Candidates must fill the buffer in ids of id_len bytes.
        for candidates, id_len in ((b"abc", 2), (b"ab", 0)):
            self.assertEqual(
                store.prefix_match("chain", candidates, id_len=id_len)["code"],
                INVALID_PARAMS,
            )
        self.assertEqual(store.remove("k1", force=True), OBJECT_REFERENCED)

    def test_limits_are_exposed_and_enforced(self):
        store = self.store
        cap = mooncake_store.PREFIX_INDEX_MAX_NODE_ENTRIES
        self.assertGreater(mooncake_store.PREFIX_INDEX_TAIL_WINDOW, 0)
        self.create("chain", "node")
        self.put("k0")
        aliases = [i.to_bytes(2, "big") for i in range(1, cap + 1)]
        node = {"id": b"\xff\xff", "keys": ["k0"], "aliases": aliases}
        self.assertEqual(store.prefix_commit_batch("chain", [node]), [INVALID_PARAMS])
        node["aliases"].pop()
        self.assertEqual(store.prefix_commit_batch("chain", [node]), [0])
        too_big = b"x" * (mooncake_store.PREFIX_INDEX_MAX_MATCH_BYTES + 1)
        self.assertEqual(
            store.prefix_match("chain", too_big, id_len=1)["code"], INVALID_PARAMS
        )
        too_long = b"y" * 4097  # ids are at most 4096 bytes
        self.assertEqual(
            store.prefix_match("chain", too_long, id_len=len(too_long))["code"],
            INVALID_PARAMS,
        )

    def test_ids_are_bytes_or_str_only(self):
        store = self.store
        self.create("chain", "node")
        self.put("k0")
        bad_nodes = [
            {"id": 1, "keys": ["k0"]},
            {"id": None, "keys": ["k0"]},
            {"id": b"a", "keys": "k0"},
            {"id": b"a", "keys": ["k0"], "tail_key": []},
            {"keys": ["k0"]},
            ["a"],
        ]
        for node in bad_nodes:
            with self.subTest(node=node):
                self.assertEqual(
                    store.prefix_commit_batch("chain", [node]), [INVALID_PARAMS]
                )
        for candidates in ("ab", [b"a", b"b"], None):
            with self.subTest(candidates=candidates):
                self.assertEqual(
                    store.prefix_match("chain", candidates, id_len=1)["code"],
                    INVALID_PARAMS,
                )
        # None parent is a root; bytearray, memoryview and tuples are fine.
        self.assertEqual(
            store.prefix_commit_batch(
                "chain",
                ({"id": bytearray(b"a"), "parent": None, "keys": ("k0",)},),
            ),
            [0],
        )
        for candidates in (bytearray(b"a"), memoryview(b"a")):
            hit = store.prefix_match("chain", candidates, id_len=1)
            self.assertEqual((hit["code"], hit["deepest_index"]), (0, 0))

    def test_long_tail_step_commits_as_segments(self):
        store = self.store
        cap = mooncake_store.PREFIX_INDEX_MAX_NODE_ENTRIES
        self.create("long", "tail")
        keys = [f"long-{i}" for i in range(cap + 1)]
        for i in range(0, len(keys), 512):
            batch = keys[i : i + 512]
            self.assertEqual(
                store.put_batch(batch, [b"v"] * len(batch), pending_config()), 0
            )
        self.put("long-tail")
        whole = {"id": "s1", "keys": keys, "tail_keys": ["long-tail"]}
        self.assertEqual(store.prefix_commit_batch("long", [whole]), [INVALID_PARAMS])
        segment = {"id": "s0", "keys": keys[:cap], "resumable": False}
        last = {"id": "s1", "parent": "s0", "keys": keys[cap:]}
        last["tail_keys"] = ["long-tail"]
        self.assertEqual(store.prefix_commit_batch("long", [segment, last]), [0, 0])
        match = store.prefix_match("long", b"s0s1", id_len=2)
        self.assertEqual(match["deepest_index"], 1)
        match = store.prefix_match("long", b"s0", id_len=2)
        self.assertEqual(match["deepest_index"], -1)
        self.assertEqual(store.remove(keys[0], force=True), OBJECT_REFERENCED)
        # A segment that ends the call without a child is dropped.
        self.put("seg-only")
        alone = {"id": "s2", "keys": ["seg-only"], "resumable": False}
        self.assertEqual(store.prefix_commit_batch("long", [alone]), [0])
        self.assertEqual(self.remove_soon("seg-only"), 0)

    def test_kinds(self):
        store = self.store
        # The binding says it takes kinds: a client checks this, not a call.
        self.assertEqual(mooncake_store.PREFIX_INDEX_NODE_KINDS, ("tip", "checkpoint"))
        self.create("kinds", "tail")
        self.put("kk-a", "kt-a", "kk-b", "kt-b")
        nodes = [
            {"id": "a", "keys": ["kk-a"], "tail_keys": ["kt-a"], "kind": "checkpoint"},
            {
                "id": "b",
                "parent": "a",
                "keys": ["kk-b"],
                "tail_keys": ["kt-b"],
                "kind": "tip",
            },
        ]
        bad = [dict(nodes[0], kind="leaf")]
        self.assertEqual(store.prefix_commit_batch("kinds", bad), [INVALID_PARAMS])
        self.assertEqual(store.prefix_commit_batch("kinds", nodes), [0, 0])
        self.assertEqual(store.prefix_commit_batch("kinds", nodes[::-1]), [0, 0])
        match = store.prefix_match("kinds", b"ab", id_len=1)
        self.assertEqual(match["deepest_index"], 1)

    def test_chunked_cache_client_sequence(self):
        """The call sequence of a client that caches a sequence in chunks
        (as an inference engine's KV cache connector does): create per resume rule,
        pending puts by several writers, chained commits with aliases or
        tails, a commit retried on a parent looked up again, matches over
        candidate ids, and a forced remove_all that drops the index."""
        for resume, name in (("node", "replay-node"), ("tail", "replay-tail")):
            with self.subTest(resume=resume):
                self.replay(resume, name)

    def replay(self, resume, name):
        store = self.store
        # Resume points every 2 chunks; each chunk is one object per writer.
        g, prefixes = 2, ["w0@", "w1@"]
        hashes = [hashlib.sha256(f"{name}-{i}".encode()).digest() for i in range(8)]
        token = hashlib.sha256(repr((name, g, prefixes)).encode()).digest()

        def sid(m):  # "{index}/{hash of chunks 1..m}", "" for no parent
            return "" if m == 0 else f"{name}/{hashes[m - 1].hex()}"

        def chunk_keys(m):
            return [p + hashes[m - 1].hex() for p in prefixes]

        def tail_keys(m):
            return [k + ":tail" for k in chunk_keys(m)]

        def commit(parent, ends):
            nodes = []
            for end in ends:
                keys = [k for m in range(parent + 1, end + 1) for k in chunk_keys(m)]
                node = {"id": sid(end), "parent": sid(parent), "keys": keys}
                if resume == "node":
                    node["aliases"] = [sid(p) for p in range(parent + g, end, g)]
                else:
                    node["tail_keys"] = tail_keys(end)
                    # The connector's kinds: a fork point is a checkpoint.
                    node["kind"] = "checkpoint" if end in junctions else "tip"
                nodes.append(node)
                parent = end
            rcs = store.prefix_commit_batch(name, nodes)
            return next((rc for rc in rcs if rc), 0)

        def lookup(num_chunks, lease=True):
            candidates = [sid(m).encode() for m in range(g, num_chunks + 1, g)]
            if not candidates:
                return 0
            result = store.prefix_match(
                name, b"".join(candidates), lease=lease, id_len=len(candidates[0])
            )
            self.assertEqual(result["code"], 0)
            return (result["deepest_index"] + 1) * g

        junctions = {4}
        self.create(name, resume, token)
        # A writer with another layout is refused.
        self.assertEqual(
            store.create_prefix_index(name, resume, token + b"x"),
            PREFIX_INDEX_CONFLICT,
        )
        for m in range(1, 9):
            self.put(*chunk_keys(m))
            if resume == "tail" and m % g == 0:
                self.put(*tail_keys(m))
        # A save at 4 (node: with an alias at 2), then a request reaching 8.
        self.assertEqual(commit(0, [4]), 0)
        self.assertEqual(lookup(3), 2 if resume == "node" else 0)
        self.assertEqual(lookup(5), 4)
        self.assertEqual(lookup(8), 4)
        # The chain's recorded parent (6) is gone: the retry looks the parent
        # up again without leasing and commits from there.
        self.assertEqual(commit(6, [8]), PREFIX_INDEX_PARENT_NOT_FOUND)
        parent = lookup(7, lease=False)
        self.assertEqual(parent, 4)
        self.assertEqual(commit(parent, [6, 8]), 0)
        self.assertEqual(lookup(8), 8)
        # A position between resume points resolves to the deepest below it.
        self.assertEqual(lookup(7), 6)
        # A store reset: the index goes first, then every object.
        self.assertGreater(store.remove_all(force=True), 0)
        self.assertEqual(
            store.prefix_match(name, sid(2).encode(), id_len=len(sid(2)))["code"],
            PREFIX_INDEX_NOT_FOUND,
        )


if __name__ == "__main__":
    unittest.main()
