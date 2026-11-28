"""Synthetic agentic traffic, in which each turn's prompt extends the previous turn's.

An agent re-sends the system prompt, the tool definitions and the whole conversation every turn.
`prefix_sharing_ratio` targets the sharing across sessions (system prompt and tools), which only a
prefix-aware router can exploit, as distinct from a session's own history; the achieved ratio
depends on how sessions run, so `generate()` measures and reports it.
"""

from __future__ import annotations

import heapq
import json
import math
import random
from collections.abc import Iterator

from .hashing import (
    DEFAULT_BLOCK_SIZE,
    chain_hashes,
    cross_session_sharing_ratio,
    sharing_ratio,
)
from .schema import LARGEST_SECONDS, NormalizedRequest

# Token-id namespaces, kept disjoint so a shared token can never collide with a private one and
# create sharing the workload does not have.
_SHARED_BASE = 0
_PREFIX_STRIDE = 100_000  # shared prefix k lives at [k * stride, k * stride + length)
_SESSION_BASE = 10_000_000
_TURN_BASE = 500_000_000
MAX_SHARED_PREFIXES = _SESSION_BASE // _PREFIX_STRIDE  # 100: the namespaces must stay disjoint
MIN_ARRIVAL_RATE = 1e-9  # one session in thirty years; below it, arrival times stop being finite

# The raw ids are far outside any real vocabulary and a live engine rejects them, so by default each
# is mapped into ENGINE_SAFE_IDS: ordinary text tokens in Qwen3 (whose special tokens start at
# 151,643) and in every mainstream tokenizer. The map is applied here so the simulator and the
# engine see identical ids. Accidental sharing would need all 16 ids of a block to collide, about
# (1/99,000)^16 per pair of blocks.
ENGINE_SAFE_IDS = (1000, 100_000)
_MIX_MUL, _MIX_ADD, _MASK64 = 0x9E3779B97F4A7C15, 0x632BE59BD9B4E019, 0xFFFFFFFFFFFFFFFF
# The mix nearly repeats after this many sessions: sessions s and s + 5,899 would get the same
# leading private ids, which is sharing the workload does not have. Each group of 5,899 sessions
# therefore adds its own constant. The first group adds none, so traces up to that size are the
# ones every stored result was made with.
_MIX_NEAR_PERIOD = 5_899
_MIX_GROUP_ADD = 0xD1B54A32D192ED03


def _to_engine_id(raw: int, low: int, high: int, group: int = 0) -> int:
    # A fixed 64-bit multiplicative mix: deterministic across processes, platforms and versions.
    return low + ((raw * _MIX_MUL + _MIX_ADD + group * _MIX_GROUP_ADD) & _MASK64) % (high - low)


class AgenticWorkload:
    """Generates multi-turn agentic traffic with a controllable cross-session sharing ratio.

    A trace is reproduced from its parameters and seed rather than shipped as data. With
    `n_shared_prefixes` = K > 1, each session draws one of K distinct system prompts with Zipf
    popularity (exponent `prefix_zipf_s`).
    """

    def __init__(
        self,
        *,
        n_sessions: int = 200,
        turns_per_session: int = 6,
        prefix_sharing_ratio: float = 0.6,
        session_context_tokens: int = 300,
        user_turn_tokens: int = 60,
        assistant_turn_tokens: int = 120,
        output_tokens: int = 120,
        arrival_rate: float = 10.0,  # sessions per second (Poisson)
        think_time_s: float = 1.5,  # gap between a session's turns
        block_size: int = DEFAULT_BLOCK_SIZE,
        seed: int = 0,
        token_id_range: tuple[int, int] | None = ENGINE_SAFE_IDS,
        n_shared_prefixes: int = 1,
        prefix_zipf_s: float = 1.0,
    ) -> None:
        if n_sessions < 1:
            raise ValueError(f"n_sessions must be >= 1, got {n_sessions}")
        if not 0.0 <= prefix_sharing_ratio < 1.0:
            raise ValueError(f"prefix_sharing_ratio must be in [0, 1), got {prefix_sharing_ratio}")
        if turns_per_session < 1:
            raise ValueError("turns_per_session must be >= 1")
        # NaN would pass a plain `<= 0` and write NaN timestamps. A rate so small that the time
        # between sessions overflows would write infinite ones.
        if not (math.isfinite(arrival_rate) and arrival_rate >= MIN_ARRIVAL_RATE):
            raise ValueError(f"arrival_rate must be a finite number of at least "
                             f"{MIN_ARRIVAL_RATE:g} sessions per second, got {arrival_rate}")
        if not 1 <= n_shared_prefixes <= MAX_SHARED_PREFIXES:
            raise ValueError(
                f"n_shared_prefixes must be in [1, {MAX_SHARED_PREFIXES}], got {n_shared_prefixes}"
            )
        if prefix_zipf_s < 0:
            raise ValueError(f"prefix_zipf_s must be >= 0, got {prefix_zipf_s}")
        # A session's turns are written in turn order, which is time order only if the gap
        # between two turns is not negative.
        if not (math.isfinite(think_time_s) and think_time_s >= 0):
            raise ValueError(f"think_time_s must be a finite number of at least 0, "
                             f"got {think_time_s}")

        self.n_sessions = n_sessions
        self.turns_per_session = turns_per_session
        self.prefix_sharing_ratio = prefix_sharing_ratio
        self.session_context_tokens = session_context_tokens
        self.user_turn_tokens = user_turn_tokens
        self.assistant_turn_tokens = assistant_turn_tokens
        self.output_tokens = output_tokens
        self.arrival_rate = arrival_rate
        self.think_time_s = think_time_s
        self.block_size = block_size
        self.seed = seed
        self.token_id_range = token_id_range
        self.n_shared_prefixes = n_shared_prefixes
        self.prefix_zipf_s = prefix_zipf_s
        self._assignment: list[int] | None = None
        self.shared_prefix_tokens = self._solve_shared_tokens()
        if self.shared_prefix_tokens >= _PREFIX_STRIDE:
            raise ValueError(
                f"a shared prefix of {self.shared_prefix_tokens} tokens would overlap the next "
                f"prefix's namespace ({_PREFIX_STRIDE} ids each)"
            )

    def _solve_shared_tokens(self) -> int:
        """Return the shared-prefix length that hits the target ratio at the mean prompt length.

        A session's prompt grows every turn, so the ratio falls as a conversation runs; solving at
        the mean keeps the parameter stable, and `generate()` reports what was achieved.

            mean_private = session_context + user_turn + mean_history
            shared       = r/(1-r) * mean_private
        """
        turn_growth = self.user_turn_tokens + self.assistant_turn_tokens
        mean_history = turn_growth * (self.turns_per_session - 1) / 2.0
        mean_private = self.session_context_tokens + self.user_turn_tokens + mean_history
        r = self.prefix_sharing_ratio
        if r <= 0.0:
            return 0
        return max(0, round(r / (1.0 - r) * mean_private))

    def _shared_tokens(self, k: int = 0) -> list[int]:
        # Identical for every session that uses prefix k: its system prompt + tool definitions.
        base = _SHARED_BASE + k * _PREFIX_STRIDE
        return [base + i for i in range(self.shared_prefix_tokens)]

    def prefix_assignment(self) -> list[int]:
        """Return which shared prefix each session sends, by session index.

        The draw uses its own random stream and is made only when there is more than one prefix, so
        a single-prefix trace does not depend on it.
        """
        if self.n_shared_prefixes == 1:
            return [0] * self.n_sessions
        rng = random.Random(f"shared-prefix-{self.seed}")
        ks = range(self.n_shared_prefixes)
        weights = [1.0 / (k + 1) ** self.prefix_zipf_s for k in ks]
        return rng.choices(ks, weights=weights, k=self.n_sessions)

    def generate(self) -> tuple[list[NormalizedRequest], dict[str, object]]:
        """Return the trace and a report of what was actually produced."""
        requests = list(self._iter_requests())
        requests.sort(key=lambda r: r.arrival_ts)
        # Two different measures. Cross-session sharing is the one the knob controls and the one
        # routing depends on.
        achieved_cross = cross_session_sharing_ratio(
            (r.block_hashes, r.session_id) for r in requests
        )
        achieved_total = sharing_ratio(r.block_hashes for r in requests)
        duration = requests[-1].arrival_ts if requests else 0.0
        mean_prompt = (sum(r.prompt_tokens for r in requests) / len(requests)
                       if requests else 0.0)
        return requests, self._report(len(requests), achieved_cross, achieved_total, duration,
                                      mean_prompt)

    def _report(self, requests: int, achieved_cross: float, achieved_total: float,
                duration: float, mean_prompt_tokens: float) -> dict[str, object]:
        """The report of a trace, from the five numbers that describe what was produced."""
        report: dict[str, object] = {
            "requested_prefix_sharing_ratio": self.prefix_sharing_ratio,
            "achieved_cross_session_sharing": round(achieved_cross, 6),
            "achieved_total_block_reuse": round(achieved_total, 6),
            "shared_prefix_tokens": self.shared_prefix_tokens,
            "requests": requests,
            "sessions": self.n_sessions,
            "trace_duration_s": round(duration, 3),
            "mean_prompt_tokens": round(mean_prompt_tokens, 1) if requests else 0.0,
            "block_size": self.block_size,
            "seed": self.seed,
        }
        if self.n_shared_prefixes > 1:
            # Only with several prefixes, so a single-prefix report keeps its keys. The working set
            # is what a replica must hold to serve every prefix the trace used.
            used = len(set(self.prefix_assignment()))
            prefix_blocks = self.shared_prefix_tokens // self.block_size
            report.update({
                "n_shared_prefixes": self.n_shared_prefixes,
                "prefix_zipf_s": self.prefix_zipf_s,
                "distinct_prefixes_used": used,
                "shared_prefix_blocks": prefix_blocks,
                "shared_working_set_blocks": used * prefix_blocks,
            })
        return report

    def write_jsonl(self, path: str) -> dict[str, object]:
        """Write the trace as vLLM-style JSONL with the real token ids, and return its report.

        `NormalizedRequest` drops token ids, so writing a trace regenerates them from the same
        loop. They are what a live engine will be sent, so they are engine-safe by default
        (`token_id_range`).

        The trace is written as it is generated. A session is opened when the first of its
        requests is due and dropped after its last, and the report's sharing figures are counted
        along the way. So the memory needed grows with the sessions that overlap in time and with
        the distinct blocks of the trace, not with its requests. The report is the one that
        `generate` gives.

        Raises:
            ValueError: the arrival rate spreads the sessions over so many years that the
                timestamps would be read back as milliseconds.
        """
        last = self._session_starts()[-1] + (self.turns_per_session - 1) * self.think_time_s
        if last >= LARGEST_SECONDS:
            raise ValueError(
                f"at this arrival rate the trace spans {last / 31_557_600:,.0f} years, and "
                "timestamps that large are refused when the trace is read. Use a higher rate "
                "or fewer sessions.")
        # For each block: how often it occurs, and the one session that has it (None once a
        # second session has it too). From these come the two sharing figures of the report.
        occurrences: dict[int, int] = {}
        owner: dict[int, str | None] = {}
        requests = blocks = prompt_tokens = 0
        duration = 0.0
        with open(path, "w", encoding="utf-8") as fh:
            for req, ids in self.iter_with_tokens():
                fh.write(json.dumps({
                    "request_id": req.request_id,
                    "timestamp": req.arrival_ts,
                    "session_id": req.session_id,
                    "num_prompt_tokens": req.prompt_tokens,
                    "num_generated_tokens": req.output_tokens,
                    "prompt_token_ids": ids,
                }) + "\n")
                requests += 1
                prompt_tokens += req.prompt_tokens
                duration = req.arrival_ts
                blocks += len(req.block_hashes)
                for block in req.block_hashes:
                    occurrences[block] = occurrences.get(block, 0) + 1
                    if owner.setdefault(block, req.session_id) != req.session_id:
                        owner[block] = None
        shared = sum(n for block, n in occurrences.items() if owner[block] is None)
        return self._report(
            requests,
            shared / blocks if blocks else 0.0,
            (blocks - len(occurrences)) / blocks if blocks else 0.0,
            duration,
            prompt_tokens / requests if requests else 0.0,
        )

    def iter_with_tokens(self) -> Iterator[tuple[NormalizedRequest, list[int]]]:
        """Return every request with the token ids an engine must be sent, in arrival order.

        The order is that of a stable sort of the whole trace by arrival time: by time, then by
        session, then by turn. Sessions start in rising time, so a session is opened only when
        its first request is due. What is held in memory is one pending request for each session
        that is under way.
        """
        starts = self._session_starts()
        pending: list[tuple] = []  # (arrival time, session, turn, request, ids, the session)
        opened = 0

        def push(session: int, turn: int, turns: Iterator) -> None:
            item = next(turns, None)
            if item is not None:
                heapq.heappush(pending, (item[0].arrival_ts, session, turn, *item, turns))

        while pending or opened < self.n_sessions:
            while opened < self.n_sessions and (
                    not pending or round(starts[opened], 6) <= pending[0][0]):
                push(opened, 0, self._session(opened, starts[opened]))
                opened += 1
            _, session, turn, request, ids, turns = heapq.heappop(pending)
            yield request, ids
            push(session, turn + 1, turns)

    def _session_starts(self) -> list[float]:
        """When each session starts. Poisson arrivals: exponential gaps between the starts."""
        rng = random.Random(self.seed)
        starts, clock = [], 0.0
        for _ in range(self.n_sessions):
            clock += rng.expovariate(self.arrival_rate)
            starts.append(clock)
        return starts

    def _session(self, s: int, start: float) -> Iterator[tuple[NormalizedRequest, list[int]]]:
        """One session's requests in turn order, each with its token ids."""
        shared = self._shared_tokens(self.prefix_assignment_of(s))
        remap = self.token_id_range
        group = s // _MIX_NEAR_PERIOD
        session_id = f"s{s}"
        ctx_base = _SESSION_BASE + s * 100_000
        private = [ctx_base + i for i in range(self.session_context_tokens)]
        history: list[int] = []
        for turn in range(self.turns_per_session):
            turn_base = _TURN_BASE + s * 100_000 + turn * 1_000
            user = [turn_base + i for i in range(self.user_turn_tokens)]
            # Turn N's full prompt is a prefix of turn N+1's.
            raw = shared + private + history + user
            if not remap:
                ids = raw
            elif group:
                # Only the session's own ids take the group's constant: the shared prefix must
                # stay the same for every session that sends it.
                ids = [_to_engine_id(x, *remap, group if x >= _SESSION_BASE else 0) for x in raw]
            else:
                ids = [_to_engine_id(x, *remap) for x in raw]
            yield (
                NormalizedRequest(
                    request_id=f"{session_id}-t{turn}",
                    arrival_ts=round(start + turn * self.think_time_s, 6),
                    block_hashes=chain_hashes(ids, self.block_size),
                    prompt_tokens=len(ids),
                    output_tokens=self.output_tokens,
                    session_id=session_id,
                ),
                ids,
            )
            # What the assistant said becomes part of the next turn's prompt.
            history = history + user + [
                turn_base + 500 + i for i in range(self.assistant_turn_tokens)
            ]

    def prefix_assignment_of(self, s: int) -> int:
        """Which shared prefix session `s` sends."""
        if self._assignment is None:
            self._assignment = self.prefix_assignment()
        return self._assignment[s]

    def _iter_with_tokens(self) -> Iterator[tuple[NormalizedRequest, list[int]]]:
        """The generation loop, session by session. Every other view of the trace comes from it."""
        for s, start in enumerate(self._session_starts()):
            yield from self._session(s, start)

    def _iter_requests(self) -> Iterator[NormalizedRequest]:
        for req, _ in self._iter_with_tokens():
            yield req
