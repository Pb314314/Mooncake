"""Snapshot tree bindings against a real master.

Run with MOONCAKE_TEST_MASTER_BINARY pointing to a mooncake_master build.
"""

import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

NONE_HASH = bytes(32)
# Block hashes 0..3: 31 bytes 0xaa, then the index.
HASHES = [b"\xaa" * 31 + bytes([i]) for i in range(4)]
ID_32 = "st/" + HASHES[1].hex()
IDENTITY = dict(hash_algo="sha256_cbor", hash_block_size=16, none_hash=NONE_HASH)


@pytest.fixture
def snapshot_store(tmp_path):
    binary = os.getenv("MOONCAKE_TEST_MASTER_BINARY")
    if not binary:
        pytest.skip("set MOONCAKE_TEST_MASTER_BINARY to run snapshot API tests")
    from mooncake.store import MooncakeDistributedStore

    reservations = [socket.socket() for _ in range(3)]
    for reservation in reservations:
        reservation.bind(("0.0.0.0", 0))
    rpc, metadata, admin = [s.getsockname()[1] for s in reservations]
    for reservation in reservations:
        reservation.close()
    store = MooncakeDistributedStore()
    with (tmp_path / "master.log").open("w") as log:
        master = subprocess.Popen(
            [
                binary,
                f"--port={rpc}",
                f"--metrics_port={admin}",
                "--enable_metric_reporting=false",
                "--enable_http_metadata_server=true",
                f"--http_metadata_server_port={metadata}",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 15
            while True:
                assert master.poll() is None, (tmp_path / "master.log").read_text()
                try:
                    with socket.create_connection(("127.0.0.1", rpc), timeout=0.1):
                        break
                except OSError:
                    assert time.monotonic() < deadline, "Master startup timed out"
                    time.sleep(0.05)
            assert (
                store.setup(
                    "127.0.0.1",
                    f"http://127.0.0.1:{metadata}/metadata",
                    32 * 1024 * 1024,
                    16 * 1024 * 1024,
                    "tcp",
                    "",
                    f"127.0.0.1:{rpc}",
                )
                == 0
            )
            yield store, f"http://127.0.0.1:{admin}"
        finally:
            store.close()
            master.terminate()
            try:
                master.wait(timeout=10)
            except subprocess.TimeoutExpired:
                master.kill()
                master.wait()


def register(store, **overrides):
    args = dict(
        model_key="m",
        namespace="st",
        granularity=32,
        hash_block_size=16,
        resume="state",
        hash_algo="sha256_cbor",
        none_hash=NONE_HASH,
        key_prefixes=["eng@"],
    )
    args.update(overrides)
    return store.snapshot_register(**args)


def test_register_commit_match(snapshot_store):
    store, _ = snapshot_store
    assert register(store) == 0
    assert register(store) == 0  # idempotent
    assert register(store, granularity=64) == -1802  # SNAPSHOT_REGISTRY_CONFLICT
    for key in ("eng@k1", "eng@s1"):
        assert store.put(key, b"x" * 1024) == 0

    # Each commit is atomic; a missing parent fails only that one.
    assert store.snapshot_commit_batch(
        [
            {
                "id": ID_32,
                "keys": ["eng@k1"],
                "state_keys": ["eng@s1"],
                "position": 32,
            },
            {"id": "st/" + HASHES[3].hex(), "parent": "st/none", "keys": []},
        ]
    ) == [0, -1800]  # SNAPSHOT_PARENT_NOT_FOUND

    result = store.snapshot_match("m", b"".join(HASHES), 65, **IDENTITY, touch=True)
    assert result == {
        "error": 0,
        "m_tokens": 32,
        "snapshot_id": ID_32,
        "namespace": "st",
        "epoch": result["epoch"],
        "hint_used": "",
    }
    assert result["epoch"] > 0
    # A list of bytes works too; the hint needs only its own and later hashes.
    hinted = store.snapshot_match(
        "m", HASHES[1:], 65, **IDENTITY, hint_position=32, hash_offset=1
    )
    assert (hinted["m_tokens"], hinted["hint_used"]) == (32, "resolved")

    assert store.snapshot_match("x", HASHES, 65, **IDENTITY)["error"] == -1801
    mismatch = dict(IDENTITY, hash_algo="sha256")
    assert store.snapshot_match("m", HASHES, 65, **mismatch)["error"] == -1803
    assert store.snapshot_match("m", b"\xaa" * 33, 65, **IDENTITY)["error"] == -600
    with pytest.raises(ValueError):  # a strided view is not sent as packed bytes
        strided = memoryview(b"".join(HASHES) * 2)[::2]
        store.snapshot_match("m", strided, 65, **IDENTITY)
    with pytest.raises(TypeError):  # the hash identity is keyword-only
        store.snapshot_match("m", HASHES, 65, "sha256_cbor", 16, NONE_HASH)


def test_http_match_is_the_rpc_answer(snapshot_store):
    store, admin = snapshot_store
    assert register(store) == 0
    for key in ("eng@k1", "eng@s1"):
        assert store.put(key, b"x" * 1024) == 0
    commit = {"id": ID_32, "keys": ["eng@k1"], "state_keys": ["eng@s1"]}
    assert store.snapshot_commit_batch([dict(commit, position=32)]) == [0]

    meta = {
        "model_key": "m",
        "hash_algo": "sha256_cbor",
        "hash_block_size": 16,
        "none_hash": NONE_HASH.hex(),
        "num_tokens": 65,
    }

    def post(meta):
        request = urllib.request.Request(
            admin + "/snapshot/match",
            data=json.dumps(meta).encode() + b"\n" + b"".join(HASHES),
            headers={"Content-Type": "application/octet-stream"},
        )
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    status, body = post(meta)
    assert status == 200
    rpc = store.snapshot_match("m", HASHES, 65, **IDENTITY)
    assert (body["m_tokens"], body["snapshot_id"], body["ns"], body["epoch"]) == (
        rpc["m_tokens"],
        rpc["snapshot_id"],
        rpc["namespace"],
        rpc["epoch"],
    )
    status, body = post(dict(meta, model_key="x"))
    assert (status, body["error"]) == (404, -1801)


# Copy of vLLM's rust/src/engine-core-client/src/tests/prompt_block_hash_vectors.json
# (snapshot_ids from vllm.v1.core.prefix_snapshot.snapshot_candidates).
VECTORS = Path(__file__).with_name("prompt_block_hash_vectors.json")


def test_shared_vectors(snapshot_store):
    """The master finds vLLM's snapshot ids and stops at vLLM's top."""
    store, _ = snapshot_store
    vectors = json.loads(VECTORS.read_text(encoding="utf-8"))
    vllm_ns = vectors["snapshot_namespace"] + "/"
    for i, case in enumerate(vectors["cases"]):
        hashes = [bytes.fromhex(h) for h in case["block_hashes"]]
        num_tokens = len(case["prompt_token_ids"])
        block, g = case["block_size"], case["snapshot_granularity"]
        identity = dict(
            hash_algo=case["hash_algo"],
            hash_block_size=block,
            none_hash=bytes.fromhex(vectors["none_hashes"][case["hash_algo"]]),
        )
        for resume in ("state", "kv_prefix"):
            # A namespace has one layout: one per case, the vectors' ids moved
            # into it.
            ns = f"vllm-test-{i}-{resume}"
            prefix = f"{ns}@"
            expected = {}
            for m, vllm_id in case["snapshot_ids"]:
                assert vllm_id.startswith(vllm_ns)
                expected[m] = ns + "/" + vllm_id.removeprefix(vllm_ns)
            # Also every covered position past top, which a match must not hit.
            ids = {
                m: expected.get(m, f"{ns}/{hashes[m // block - 1].hex()}")
                for m in range(g, len(hashes) * block // g * g + 1, g)
            }
            assert (
                register(
                    store,
                    model_key=ns,
                    namespace=ns,
                    granularity=g,
                    lookahead=case["num_lookahead_tokens"],
                    resume=resume,
                    key_prefixes=[prefix],
                    **identity,
                )
                == 0
            ), case["name"]
            commits, parent = [], ""
            for m, node_id in ids.items():
                keys = [f"{prefix}k{m}"]
                state_keys = [f"{prefix}s{m}"] if resume == "state" else []
                for key in keys + state_keys:
                    assert store.put(key, b"x" * 64) == 0
                commits.append(
                    dict(
                        id=node_id,
                        parent=parent,
                        keys=keys,
                        state_keys=state_keys,
                        position=m,
                    )
                )
                parent = node_id
            if resume == "kv_prefix" and commits:
                # One node covering every position, as vLLM's connector commits.
                deepest = commits[-1]
                commits = [
                    dict(
                        deepest,
                        parent="",
                        keys=[k for c in commits for k in c["keys"]],
                        aliases=[c["id"] for c in commits[:-1]],
                    )
                ]
            assert store.snapshot_commit_batch(commits) == [0] * len(commits)

            top = max(expected, default=0)
            want = (top, expected.get(top, ""))
            result = store.snapshot_match(ns, hashes, num_tokens, **identity)
            assert (result["m_tokens"], result["snapshot_id"]) == want, (
                case["name"],
                resume,
            )
            for m in expected:
                hinted = store.snapshot_match(
                    ns, hashes, num_tokens, **identity, hint_position=m
                )
                assert (
                    hinted["m_tokens"],
                    hinted["snapshot_id"],
                    hinted["hint_used"],
                ) == (*want, "resolved" if m == top else "deeper"), (
                    case["name"],
                    resume,
                    m,
                )
