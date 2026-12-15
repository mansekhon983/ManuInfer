"""Tests that need no GPU: the block manager and prefix
cache bookkeeping, n-gram guessing, the detokenizer and request parsing."""

import pytest

from manuinfer.engine import BLOCK_SCRATCH, BlockManager, SamplingParams, block_hash, ngram_proposal


def test_block_manager_alloc_release():
    bm = BlockManager(8, prefix_caching=False)
    assert bm.num_free == 7  # block 0 is the scratch block
    got = [bm.alloc() for _ in range(7)]
    assert BLOCK_SCRATCH not in got and len(set(got)) == 7
    with pytest.raises(RuntimeError):
        bm.alloc()
    bm.release(got[:3])
    assert bm.num_free == 3


def test_prefix_cache_reuse_and_eviction():
    bm = BlockManager(4)  # 3 usable blocks
    a, b = bm.alloc(), bm.alloc()
    h1 = block_hash(0, [1, 2, 3])
    h2 = block_hash(h1, [4, 5, 6])
    bm.register(a, h1)
    bm.register(b, h2)
    bm.release([a, b])
    assert bm.num_free == 3  # freed but still cached
    # a later request with the same prefix finds both blocks
    assert bm.lookup(h1) == a and bm.lookup(h2) == b
    assert bm.num_free == 1 and bm.hits == 2
    bm.release([a, b])
    # under memory pressure the oldest cached block is reused and forgotten
    c, d, e = bm.alloc(), bm.alloc(), bm.alloc()
    assert {c, d, e} == {1, 2, 3}
    assert bm.lookup(h1) is None


def test_shared_block_needs_both_releases():
    bm = BlockManager(4)
    a = bm.alloc()
    h = block_hash(0, [7] * 16)
    bm.register(a, h)
    assert bm.lookup(h) == a  # a second sequence shares it
    bm.release([a])
    assert bm.num_free == 2  # still held by the other sequence
    bm.release([a])
    assert bm.num_free == 3


def test_block_hash_depends_on_parent():
    assert block_hash(0, [1, 2]) == block_hash(0, [1, 2])
    assert block_hash(0, [1, 2]) != block_hash(block_hash(0, [9]), [1, 2])


def test_ngram_proposal():
    assert ngram_proposal([1, 2, 3, 4, 9, 1, 2, 3], 3) == [4, 9, 1]
    assert ngram_proposal([5, 6, 7], 2) == []
    assert ngram_proposal([1, 1, 1, 1], 2) == [1]  # the latest earlier match, cut at the end


def test_sampling_params_flags():
    assert SamplingParams().greedy and SamplingParams().plain
    assert not SamplingParams(temperature=0.7).greedy
    assert not SamplingParams(repetition_penalty=1.1).plain


class FakeTokenizer:
    """Bytes as tokens, like a byte level BPE: one character can need two tokens."""

    def decode(self, ids, skip_special_tokens=True):
        return bytes(ids).decode("utf-8", errors="replace")


def test_detokenizer_holds_back_partial_characters():
    from manuinfer.server import Detokenizer

    d = Detokenizer(FakeTokenizer())
    e_acute = list("é".encode())  # two bytes
    assert d.add(list(b"caf")) == "caf"
    assert d.add(e_acute[:1]) == ""  # half a character: wait
    assert d.add(e_acute[1:]) == "é"
    assert d.add(list(b" ok"), final=True) == " ok"


def test_request_parsing():
    from manuinfer.server import sampling_from_request

    p = sampling_from_request({"max_tokens": 5, "temperature": 0, "stop": "END", "top_p": 0.5, "seed": 3}, 100)
    assert (p.max_new_tokens, p.temperature, p.stop, p.top_p, p.seed) == (5, 0.0, ("END",), 0.5, 3)
    assert sampling_from_request({}, 100).max_new_tokens == 100
