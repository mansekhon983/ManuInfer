"""A small serving engine: paged KV cache, continuous batching, chunked prefill,
prefix caching, speculative decoding and CUDA graphs.

Every sequence keeps track of how many of its tokens already have keys and
values in the cache (num_cached). Each step feeds every scheduled sequence the
next slice of its tokens:
  - a running sequence feeds its last sampled token (a decode),
    plus a few guessed tokens when speculative decoding is on
  - a new or partly prefilled sequence feeds the next chunk of its prompt

Each call to step():
  1. Schedules the running decodes first, one token each (more with speculation).
     If the cache is full, the newest running sequence is preempted: its blocks
     are freed and it goes back to the front of the queue to be recomputed.
  2. Fills the rest of the token budget (max_num_batched_tokens) with prompt
     chunks: first sequences that are part way through their prompt, then new
     requests. A long prompt is split over several steps (chunked prefill), so
     it never stalls the running decodes for long.
  3. Runs one forward pass. If every row is a plain decode it uses
     model.decode (with CUDA graphs when enabled), otherwise model.extend.
  4. Samples a token for every sequence whose input is now fully in the cache,
     checks speculative guesses, and finishes sequences that hit a stop condition.

Prefix caching: a full block is identified by a hash of its tokens and of every
block before it. When a new request starts with the same tokens as an earlier
one (a shared system prompt, a chat history), those blocks are reused and their
tokens are not computed again. Freed blocks keep their contents and stay
findable until the memory is needed for something else (least recently used
first).
"""

import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field

import numpy as np
import torch
from torch.cuda import nvtx

BLOCK_SCRATCH = 0  # block 0 is never given to a sequence, padding rows write here


@dataclass
class SamplingParams:
    max_new_tokens: int = 64
    temperature: float = 0.0  # 0 means greedy
    top_k: int = 0  # 0 means no top k filter
    top_p: float = 1.0  # nucleus sampling: keep the smallest set of tokens with this much probability
    repetition_penalty: float = 1.0  # Hugging Face style, over prompt and output tokens
    frequency_penalty: float = 0.0  # OpenAI style, over output tokens
    presence_penalty: float = 0.0  # OpenAI style, over output tokens
    stop_token_ids: tuple = ()
    stop: tuple = ()  # stop strings, needs the engine to have a tokenizer
    ignore_eos: bool = False
    seed: int = None

    @property
    def greedy(self):
        return self.temperature == 0

    @property
    def plain(self):
        """True when the logits can be used as they are (no penalties)."""
        return self.repetition_penalty == 1.0 and self.frequency_penalty == 0.0 and self.presence_penalty == 0.0


@dataclass
class Sequence:
    seq_id: int
    tokens: list
    prompt_len: int
    params: SamplingParams
    blocks: list = field(default_factory=list)
    num_cached: int = 0  # tokens whose keys and values are in the cache
    num_hashed: int = 0  # full blocks already registered in the prefix cache
    last_hash: int = 0  # hash of the last registered block (the hash chain)
    num_preemptions: int = 0
    num_cached_prompt: int = 0  # prompt tokens found in the prefix cache at admission
    finish_reason: str = None
    stop_text_len: int = None  # with a stop string: length of the output text before it
    generator: torch.Generator = None
    # Wall clock times (time.perf_counter) for latency stats. t_first is when
    # the first output token was sampled. It is kept if the sequence is
    # preempted and later recomputed.
    t_arrival: float = 0.0
    t_first: float = None
    t_done: float = None

    @property
    def num_generated(self):
        return len(self.tokens) - self.prompt_len

    @property
    def output(self):
        return self.tokens[self.prompt_len:]

    @property
    def prefilling(self):
        """True until every token but the last one is in the cache."""
        return self.num_cached < len(self.tokens) - 1


@dataclass
class StepOutput:
    """What one step produced for one request (for streaming)."""
    seq_id: int
    new_tokens: list
    finished: bool
    finish_reason: str = None


class BlockManager:
    """Hands out cache blocks, with reference counts and an optional prefix cache.

    A block with ref count 0 is free. Free blocks that still hold registered
    prefix-cache contents sit in `evictable`, oldest first, and are only
    reused (and forgotten) when no plain free block is left.
    """

    def __init__(self, num_blocks, prefix_caching=True):
        self.prefix_caching = prefix_caching
        self.ref = [0] * num_blocks
        self.hash_of = [None] * num_blocks
        self.cached = {}  # block hash -> block id
        self.plain = deque(range(num_blocks - 1, BLOCK_SCRATCH, -1))
        self.evictable = OrderedDict()
        self.hits = 0  # prefix cache hits, in blocks

    @property
    def num_free(self):
        return len(self.plain) + len(self.evictable)

    def alloc(self):
        if self.plain:
            b = self.plain.pop()
        elif self.evictable:
            b, _ = self.evictable.popitem(last=False)
            del self.cached[self.hash_of[b]]
            self.hash_of[b] = None
        else:
            raise RuntimeError("out of KV cache blocks")
        self.ref[b] = 1
        return b

    def release(self, blocks):
        for b in blocks:
            self.ref[b] -= 1
            if self.ref[b] == 0:
                if self.hash_of[b] is not None:
                    self.evictable[b] = None
                else:
                    self.plain.append(b)

    def lookup(self, h):
        """Take a reference to the block with hash h, or return None."""
        b = self.cached.get(h)
        if b is None:
            return None
        if self.ref[b] == 0:
            del self.evictable[b]
        self.ref[b] += 1
        self.hits += 1
        return b

    def register(self, block, h):
        if self.prefix_caching and h not in self.cached and self.hash_of[block] is None:
            self.cached[h] = block
            self.hash_of[block] = h


def block_hash(parent, tokens):
    return hash((parent, tuple(tokens)))


class DecodeGraphs:
    """Captures model.decode as a CUDA graph for a few fixed batch sizes.

    At small batch sizes a decode step is a long chain of small kernels and the
    GPU spends much of its time waiting for the CPU to launch the next one. A
    graph launches the whole step with one call. Batches are padded up to the
    next captured size. Padding rows write to the scratch slot and read one
    token from the scratch block, and their output is thrown away.
    """

    def __init__(self, model, kv_caches, max_batch, max_blocks):
        dev = model.device
        self.sizes = sorted({min(1 << i, max_batch) for i in range(max_batch.bit_length() + 1)})
        self.tokens = torch.zeros(max_batch, dtype=torch.long, device=dev)
        self.positions = torch.zeros(max_batch, dtype=torch.long, device=dev)
        self.slots = torch.full((max_batch,), -1, dtype=torch.long, device=dev)
        self.tables = torch.zeros(max_batch, max_blocks, dtype=torch.int32, device=dev)
        self.ctx = torch.ones(max_batch, dtype=torch.int32, device=dev)
        self.graphs = {}

        def run(n):
            return model.decode(self.tokens[:n], self.positions[:n], kv_caches, self.slots[:n],
                                self.tables[:n], self.ctx[:n])

        pool = torch.cuda.graph_pool_handle()
        for n in reversed(self.sizes):  # biggest first so the memory pool is sized once
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    run(n)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool):
                out = run(n)
            self.graphs[n] = (g, out)

    def padded_size(self, S):
        return next(s for s in self.sizes if s >= S)

    def run(self, h_tokens, h_pos, h_slots, h_tables, h_ctx, S):
        """Copy the first n rows of the pinned host buffers into the graph's
        input buffers and replay. The caller has already filled rows S to n
        with padding, so this is 5 copies and one launch."""
        n = self.padded_size(S)
        self.tokens[:n].copy_(h_tokens[:n], non_blocking=True)
        self.positions[:n].copy_(h_pos[:n], non_blocking=True)
        self.slots[:n].copy_(h_slots[:n], non_blocking=True)
        self.tables[:n].copy_(h_tables[:n], non_blocking=True)
        self.ctx[:n].copy_(h_ctx[:n], non_blocking=True)
        g, out = self.graphs[n]
        g.replay()
        return out[:S]


def ngram_proposal(tokens, k, max_n=4, min_n=1):
    """Guess the next k tokens by finding the latest earlier occurrence of the
    last n tokens (n from max_n down to min_n) and copying what followed it.
    Works well when the output repeats the prompt (editing, extraction, code)
    or itself."""
    L = len(tokens)
    arr = np.asarray(tokens)
    for n in range(min(max_n, L - 1), min_n - 1, -1):
        tail = arr[L - n:]
        # windows ending before the tail itself
        win = np.lib.stride_tricks.sliding_window_view(arr[:L - 1], n)
        hits = np.nonzero((win == tail).all(axis=1))[0]
        if len(hits):
            start = hits[-1] + n
            return arr[start:start + k].tolist()
    return []


class Engine:
    def __init__(self, model, num_blocks=1024, block_size=16, max_batch=64, cuda_graphs=False,
                 eos_token_id=None, seed=0, max_num_batched_tokens=2048, kv_dtype=None,
                 enable_prefix_caching=True, chunked_prefill=True, speculative=None, num_spec_tokens=4,
                 tokenizer=None, max_prefill_tokens=None):
        """
        kv_dtype: None to store the cache in the model's dtype, or torch.int8
            (a scale per token and head; halves the cache memory and the bytes
            decode attention reads, at a small cost in accuracy).
        max_num_batched_tokens: token budget of one step (decodes + prompt chunks).
        chunked_prefill: split prompts that do not fit in the budget over several steps.
        speculative: None or "ngram". Speculation is used for greedy requests only.
        tokenizer: needed for stop strings.
        max_prefill_tokens: old name for max_num_batched_tokens.
        """
        cfg = model.cfg
        self.model = model
        self.block_size = block_size
        self.max_batch = max_batch
        self.eos = set([eos_token_id] if eos_token_id is not None else model.eos_token_ids)
        self.max_len = cfg.n_positions
        self.max_blocks = (cfg.n_positions + block_size - 1) // block_size
        self.budget = max_prefill_tokens or max_num_batched_tokens
        self.chunked_prefill = chunked_prefill
        self.speculative = speculative
        self.num_spec_tokens = num_spec_tokens
        self.tokenizer = tokenizer
        shape = (num_blocks, cfg.n_kv_head, block_size, cfg.head_dim)
        kv_dtype = kv_dtype or model.dtype
        quant = kv_dtype == torch.int8
        assert not quant or model.custom, "an int8 KV cache needs the custom kernels"

        def layer_cache():
            kc = torch.zeros(shape, dtype=kv_dtype, device=model.device)
            vc = torch.zeros_like(kc)
            if not quant:
                return (kc, vc, None, None)
            scales = [torch.zeros(shape[:3], dtype=torch.float32, device=model.device) for _ in range(2)]
            return (kc, vc, *scales)

        self.kv_caches = [layer_cache() for _ in range(cfg.n_layer)]
        self.allocator = BlockManager(num_blocks, enable_prefix_caching)
        self.waiting = deque()
        self.running = []
        self.finished = {}
        self.next_id = 0
        self.num_preemptions = 0
        self.spec_proposed = 0  # speculative tokens guessed / accepted, for stats
        self.spec_accepted = 0
        self.gen = torch.Generator(device=model.device).manual_seed(seed)
        # Pinned host buffers for the decode inputs, so they can be filled from
        # numpy and copied to the GPU without a temporary tensor per step.
        self.h_tokens = torch.zeros(max_batch, dtype=torch.long, pin_memory=True)
        self.h_pos = torch.zeros(max_batch, dtype=torch.long, pin_memory=True)
        self.h_slots = torch.zeros(max_batch, dtype=torch.long, pin_memory=True)
        self.h_ctx = torch.zeros(max_batch, dtype=torch.int32, pin_memory=True)
        self.h_tables = torch.zeros(max_batch, self.max_blocks, dtype=torch.int32, pin_memory=True)
        self.graphs = DecodeGraphs(model, self.kv_caches, max_batch, self.max_blocks) if cuda_graphs else None

    # requests

    def add_request(self, prompt_ids, params=None, arrival_time=None):
        """arrival_time (a time.perf_counter value) defaults to now. A benchmark
        that replays arrivals can pass the planned time instead."""
        params = params or SamplingParams()
        assert 0 < len(prompt_ids) < self.max_len, "prompt is empty or longer than the context"
        assert self._blocks_for(len(prompt_ids) + 1) < len(self.allocator.ref) - 1, \
            "prompt does not fit in the KV cache"
        assert not params.stop or self.tokenizer is not None, "stop strings need Engine(tokenizer=...)"
        seq = Sequence(self.next_id, list(prompt_ids), len(prompt_ids), params,
                       t_arrival=time.perf_counter() if arrival_time is None else arrival_time)
        if params.seed is not None and not params.greedy:
            seq.generator = torch.Generator(device=self.model.device).manual_seed(params.seed)
        self.next_id += 1
        self.waiting.append(seq)
        return seq.seq_id

    def abort(self, seq_id):
        """Drop a request (for example when a streaming client disconnects)."""
        for seq in list(self.running):
            if seq.seq_id == seq_id:
                self.running.remove(seq)
                self.allocator.release(seq.blocks)
                seq.blocks = []
        self.waiting = deque(s for s in self.waiting if s.seq_id != seq_id)

    def has_work(self):
        return bool(self.waiting or self.running)

    def generate(self, prompts, params=None):
        """Run a list of prompts to completion. Returns the generated token lists in order."""
        ids = [self.add_request(p, params) for p in prompts]
        while self.has_work():
            self.step()
        return [self.finished.pop(i).output for i in ids]

    # cache blocks

    def _blocks_for(self, n_tokens):
        return (n_tokens + self.block_size - 1) // self.block_size

    def _ensure_blocks(self, seq, n_tokens):
        """Give seq enough blocks for its first n_tokens tokens. False if the
        cache does not have enough free blocks."""
        need = self._blocks_for(n_tokens) - len(seq.blocks)
        if need <= 0:
            return True
        if self.allocator.num_free < need:
            return False
        seq.blocks += [self.allocator.alloc() for _ in range(need)]
        return True

    def _match_prefix(self, seq):
        """Reuse cached blocks for the start of the prompt. At least one token
        is always left to compute, since its logits are needed."""
        if not self.allocator.prefix_caching:
            return
        bs = self.block_size
        h = 0
        for i in range((len(seq.tokens) - 1) // bs):
            h = block_hash(h, seq.tokens[i * bs:(i + 1) * bs])
            b = self.allocator.lookup(h)
            if b is None:
                break
            seq.blocks.append(b)
            seq.num_hashed = i + 1
            seq.num_cached = (i + 1) * bs
            seq.last_hash = h
        seq.num_cached_prompt = seq.num_cached

    def _register_full_blocks(self, seq):
        """Add blocks whose tokens are now all in the cache to the prefix cache."""
        bs = self.block_size
        while (seq.num_hashed + 1) * bs <= seq.num_cached:
            i = seq.num_hashed
            seq.last_hash = block_hash(seq.last_hash, seq.tokens[i * bs:(i + 1) * bs])
            self.allocator.register(seq.blocks[i], seq.last_hash)
            seq.num_hashed += 1

    def _free(self, seq):
        self.allocator.release(seq.blocks)
        seq.blocks = []
        seq.num_cached = seq.num_hashed = 0
        seq.last_hash = 0

    def _preempt(self, seq):
        self.running.remove(seq)
        self._free(seq)
        seq.num_preemptions += 1
        self.num_preemptions += 1
        self.waiting.appendleft(seq)

    # scheduling

    def _propose(self, seq):
        if self.speculative != "ngram" or not seq.params.greedy:
            return []
        room = min(self.num_spec_tokens, seq.params.max_new_tokens - seq.num_generated - 1,
                   self.max_len - len(seq.tokens) - 1)
        if room <= 0:
            return []
        return ngram_proposal(seq.tokens, room)

    def _schedule(self):
        """Returns [(seq, n_new_tokens, proposals)] for this step."""
        budget = self.budget
        plan = []
        preempted = False
        # 1. decodes (and speculative guesses) for running sequences
        for seq in list(self.running):
            if seq not in self.running or seq.prefilling:
                continue
            props = self._propose(seq)
            n = 1 + len(props)
            while not self._ensure_blocks(seq, seq.num_cached + n):
                if props:  # first drop the guesses
                    props, n = [], 1
                    continue
                victim = self.running[-1]
                self._preempt(victim)
                preempted = True
                plan = [p for p in plan if p[0] is not victim]
                if victim is seq:
                    break
            if seq in self.running:
                plan.append((seq, n, props))
                budget -= n
        # 2. prompt chunks: sequences part way through their prompt, then new ones
        candidates = [s for s in self.running if s.prefilling]
        for seq in candidates:
            if budget <= 0:
                break
            n = len(seq.tokens) - seq.num_cached
            if n > budget:
                if not self.chunked_prefill:
                    continue
                n = budget
            if not self._ensure_blocks(seq, seq.num_cached + n):
                continue
            plan.append((seq, n, []))
            budget -= n
        while not preempted and self.waiting and budget > 0 and len(self.running) < self.max_batch:
            seq = self.waiting[0]
            self._match_prefix(seq)
            n = len(seq.tokens) - seq.num_cached
            if n > budget:
                if self.chunked_prefill:
                    n = budget
                elif plan:
                    self._free(seq)  # undo the prefix match, try again next step
                    break
            # keep one spare block so the sequence can take a decode step afterwards
            spare = self.allocator.num_free - (self._blocks_for(seq.num_cached + n) - len(seq.blocks))
            if spare < 1 or not self._ensure_blocks(seq, seq.num_cached + n):
                self._free(seq)
                break
            self.waiting.popleft()
            self.running.append(seq)
            plan.append((seq, n, []))
            budget -= n
        if not plan and self.running:
            # Every running sequence is part way through its prompt and none can
            # get a block. Free the newest one so the others can go on.
            self._preempt(self.running[-1])
            return self._schedule()
        return plan

    # sampling

    def _apply_penalties(self, logits, seqs):
        """Repetition, frequency and presence penalties, row by row (only rows that ask for them)."""
        for i, s in enumerate(seqs):
            p = s.params
            if p.plain:
                continue
            row = logits[i]
            if p.repetition_penalty != 1.0:
                ids = torch.tensor(sorted(set(s.tokens)), device=row.device)
                vals = row[ids]
                row[ids] = torch.where(vals > 0, vals / p.repetition_penalty, vals * p.repetition_penalty)
            if (p.frequency_penalty or p.presence_penalty) and s.num_generated:
                counts = torch.bincount(torch.tensor(s.output, device=row.device), minlength=row.shape[0])
                row -= p.frequency_penalty * counts + p.presence_penalty * (counts > 0)
        return logits

    def _sample(self, logits, seqs):
        """One token per row of logits (row i belongs to seqs[i])."""
        if all(s.params.greedy and s.params.plain for s in seqs):
            return logits.argmax(-1).tolist()  # argmax works on fp16 directly, no need to convert
        logits = self._apply_penalties(logits.float(), seqs)
        out = logits.argmax(-1)
        sample_rows = [i for i, s in enumerate(seqs) if not s.params.greedy]
        if sample_rows:
            rows = torch.tensor(sample_rows, device=logits.device)
            x = logits[rows] / torch.tensor([seqs[i].params.temperature for i in sample_rows],
                                            device=logits.device)[:, None]
            top_k = [seqs[i].params.top_k for i in sample_rows]
            if any(top_k):
                k = torch.tensor([t if t > 0 else x.shape[1] for t in top_k], device=x.device)
                kth = torch.sort(x, dim=-1, descending=True).values.gather(1, (k - 1)[:, None])
                x = x.masked_fill(x < kth, float("-inf"))
            top_p = torch.tensor([seqs[i].params.top_p for i in sample_rows], device=x.device)
            if (top_p < 1).any():
                sorted_x, idx = torch.sort(x, dim=-1, descending=True)
                probs = torch.softmax(sorted_x, dim=-1)
                # drop a token when the tokens before it already reach top_p
                drop = probs.cumsum(-1) - probs >= top_p[:, None]
                sorted_x = sorted_x.masked_fill(drop, float("-inf"))
                x = torch.full_like(x, float("-inf")).scatter(1, idx, sorted_x)
            probs = torch.softmax(x, dim=-1)
            picked = []
            for j, i in enumerate(sample_rows):
                gen = seqs[i].generator or self.gen
                picked.append(torch.multinomial(probs[j], 1, generator=gen))
            out[rows] = torch.cat(picked)
        return out.tolist()

    # finishing

    def _check_stop(self, seq):
        """Set seq.finish_reason if the last token ends the sequence."""
        p = seq.params
        last = seq.tokens[-1]
        if not p.ignore_eos and last in self.eos:
            seq.finish_reason = "stop"
        elif last in p.stop_token_ids:
            seq.finish_reason = "stop"
        elif p.stop and self.tokenizer is not None:
            text = self.tokenizer.decode(seq.output)
            hits = [text.find(s) for s in p.stop if s in text]
            if hits:
                seq.finish_reason = "stop"
                seq.stop_text_len = min(hits)
        if seq.finish_reason is None:
            if seq.num_generated >= p.max_new_tokens or len(seq.tokens) >= self.max_len:
                seq.finish_reason = "length"
        return seq.finish_reason is not None

    def _append(self, seq, new_tokens, outputs, now):
        """Append sampled tokens one at a time until a stop condition."""
        added = []
        for t in new_tokens:
            seq.tokens.append(t)
            added.append(t)
            if seq.t_first is None:
                seq.t_first = now
            if self._check_stop(seq):
                break
        done = seq.finish_reason is not None
        if done:
            self.running.remove(seq)
            self.allocator.release(seq.blocks)
            seq.blocks = []
            seq.t_done = time.perf_counter()
            self.finished[seq.seq_id] = seq
        outputs.append(StepOutput(seq.seq_id, added, done, seq.finish_reason))

    # one step

    def step(self):
        """Run one step. Returns a StepOutput for every request that got new tokens."""
        nvtx.range_push("schedule")
        plan = self._schedule()
        nvtx.range_pop()
        if not plan:
            return []
        outputs = []
        pure_decode = all(n == 1 and not s.prefilling for s, n, _ in plan)
        if pure_decode:
            self._run_decode([s for s, _, _ in plan], outputs)
        else:
            self._run_extend(plan, outputs)
        return outputs

    def _run_decode(self, seqs, outputs):
        dev = self.model.device
        nvtx.range_push("decode_inputs")
        S = len(seqs)
        n = self.graphs.padded_size(S) if self.graphs is not None else S
        width = self._fill_decode_inputs(seqs, n)
        nvtx.range_pop()
        nvtx.range_push("decode")
        if self.graphs is not None:
            logits = self.graphs.run(self.h_tokens, self.h_pos, self.h_slots, self.h_tables, self.h_ctx, S)
        else:
            to_dev = lambda t: t.to(dev, non_blocking=True)
            logits = self.model.decode(to_dev(self.h_tokens[:S]), to_dev(self.h_pos[:S]), self.kv_caches,
                                       to_dev(self.h_slots[:S]), to_dev(self.h_tables[:S, :width]),
                                       to_dev(self.h_ctx[:S]))
        nvtx.range_pop()
        nvtx.range_push("sample")
        sampled = self._sample(logits, seqs)
        now = time.perf_counter()
        for s, t in zip(seqs, sampled):
            s.num_cached += 1
            self._register_full_blocks(s)
            self._append(s, [t], outputs, now)
        nvtx.range_pop()

    def _run_extend(self, plan, outputs):
        """One forward pass for a mix of prompt chunks, decodes and speculative
        verification, all through model.extend."""
        nvtx.range_push("extend_inputs")
        bs = self.block_size
        dev = self.model.device
        tokens, positions, slots, cu, ctx, logit_rows = [], [], [], [0], [], []
        width = max(len(s.blocks) for s, _, _ in plan)
        tables = np.zeros((len(plan), width), dtype=np.int32)
        for b, (seq, n, props) in enumerate(plan):
            start = seq.num_cached
            feed = seq.tokens[start:start + n - len(props)] + props
            pos = np.arange(start, start + n)
            blocks = np.asarray(seq.blocks, dtype=np.int64)
            tokens += feed
            positions.append(pos)
            slots.append(blocks[pos // bs] * bs + pos % bs)
            tables[b, :len(seq.blocks)] = seq.blocks
            ctx.append(start + n)
            row0 = cu[-1]
            cu.append(row0 + n)
            if props:
                logit_rows += range(row0, row0 + n)  # every row, to check each guess
            elif start + n == len(seq.tokens):
                logit_rows.append(row0 + n - 1)  # input complete: sample from the last row
        to_dev = lambda a, dt: torch.as_tensor(a, dtype=dt).to(dev, non_blocking=True)
        nvtx.range_pop()
        nvtx.range_push("extend")
        logits = self.model.extend(
            to_dev(tokens, torch.long), to_dev(np.concatenate(positions), torch.long), self.kv_caches,
            to_dev(np.concatenate(slots), torch.long), to_dev(tables, torch.int32), to_dev(cu, torch.int32),
            to_dev(ctx, torch.int32), max(n for _, n, _ in plan), to_dev(logit_rows, torch.long))
        nvtx.range_pop()

        nvtx.range_push("sample")
        # which sequence each logits row belongs to
        row_seqs = []
        for seq, n, props in plan:
            if props:
                row_seqs += [seq] * n
            elif seq.num_cached + n == len(seq.tokens):
                row_seqs.append(seq)
        sampled = self._sample(logits, row_seqs) if row_seqs else []
        now = time.perf_counter()
        k = 0
        for seq, n, props in plan:
            if props:
                # greedy verification: keep guesses while they match the model's choice
                choice = sampled[k:k + n]
                k += n
                m = 0
                while m < len(props) and props[m] == choice[m]:
                    m += 1
                self.spec_proposed += len(props)
                self.spec_accepted += m
                seq.num_cached += 1 + m  # the fed token and the accepted guesses
                self._register_full_blocks(seq)
                self._append(seq, props[:m] + [choice[m]], outputs, now)
            elif seq.num_cached + n == len(seq.tokens):
                seq.num_cached += n
                self._register_full_blocks(seq)
                self._append(seq, [sampled[k]], outputs, now)
                k += 1
            else:
                seq.num_cached += n  # a prompt chunk, more to come
                self._register_full_blocks(seq)
        nvtx.range_pop()

    def _fill_decode_inputs(self, seqs, n):
        """Fill rows 0 to n - 1 of the pinned host buffers: one row per sequence,
        then padding rows up to n. Returns the widest block table.

        Padding rows feed token 0, write to slot -1 (skipped) and read one token
        from the scratch block. Table entries past a sequence's own blocks may
        hold old block ids. They are never read, because every reader stops at
        the context length.
        """
        bs = self.block_size
        tok, pos, slot, ctx = (b.numpy() for b in (self.h_tokens, self.h_pos, self.h_slots, self.h_ctx))
        tables = self.h_tables.numpy()
        width = 1
        for i, s in enumerate(seqs):
            p = s.num_cached
            nb = len(s.blocks)
            tok[i] = s.tokens[p]
            pos[i] = p
            slot[i] = s.blocks[p // bs] * bs + p % bs
            ctx[i] = p + 1
            tables[i, :nb] = s.blocks
            width = max(width, nb)
        S = len(seqs)
        if n > S:
            tok[S:n] = 0
            pos[S:n] = 0
            slot[S:n] = -1
            ctx[S:n] = 1
            tables[S:n] = 0
        return width
