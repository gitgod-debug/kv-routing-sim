"""Turn prompts into chained block hashes, following the engine's hash-chain rule.

A block's hash depends on its contents and on every block before it, so blocks can be reused only as
a prefix, and only full blocks are hashed: two prompts sharing their first 47 tokens at block size
16 share two blocks, not three. Hashes use blake2b rather than the built-in `hash()`, which is
randomised per process, so a sweep gives the same hashes on every run and machine.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence

DEFAULT_BLOCK_SIZE = 16  # vLLM's default


def _h64(data: bytes) -> int:
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "big")


def chain_hashes(
    token_ids: Sequence[int], block_size: int = DEFAULT_BLOCK_SIZE, salt: int = 0
) -> tuple[int, ...]:
    """Hash-chain a token sequence into one hash per full block.

    `salt` separates caches that share token ids but not KV, such as two models or two LoRA
    adapters; vLLM folds comparable things into its block keys.

    >>> a = chain_hashes(list(range(48)), block_size=16)
    >>> b = chain_hashes(list(range(48)) + [999], block_size=16)
    >>> a == b[:len(a)]      # a shared prefix produces identical leading hashes
    True
    >>> len(chain_hashes(list(range(47)), block_size=16))   # 47 tokens -> 2 full blocks, not 3
    2
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")

    n_full = len(token_ids) // block_size
    out: list[int] = []
    parent = _h64(salt.to_bytes(8, "big"))
    for i in range(n_full):
        block = token_ids[i * block_size : (i + 1) * block_size]
        body = b"".join(int(t).to_bytes(8, "big", signed=True) for t in block)
        payload = parent.to_bytes(8, "big") + body
        parent = _h64(payload)
        out.append(parent)
    return tuple(out)


def model_salt(model: str, salt: int = 0) -> int:
    """A salt for the prompts of one model, so that two models do not share cached blocks.

    vLLM keeps the prompts of different LoRA adapters apart, and separate models have separate
    engines. A log that names several models is read with one salt for each.
    """
    return salt ^ _h64(model.encode("utf-8", "backslashreplace"))


LONGEST_WORD = 16
"""A run of characters without a space that is longer than this is cut into pieces."""


def approx_token_ids(text: str, chars_per_token: float = 4.0) -> list[int]:
    """Return deterministic stand-in token ids for a trace that has text but no token ids.

    Real tokenizers do not split on whitespace, so block boundaries will not line up with the
    engine's: shared prefixes are still detected, but the number of shared blocks can be off by one
    at each boundary, which biases the hit rate. Use it only when a trace has no token ids. A real
    tokenizer would pull `transformers` into the core install.

    A word gets one id for each `chars_per_token` characters, all derived from the whole word. A
    run longer than `LONGEST_WORD` characters with no space in it (Chinese or Japanese text, a
    URL, a line of JSON) is cut into pieces of `chars_per_token` characters, each with an id of
    its own. Otherwise a run that grows by one character would change every id in it, and two
    prompts that share its start would share nothing.

    >>> a = approx_token_ids("x" * 40)
    >>> approx_token_ids("x" * 40 + "more")[:len(a)] == a
    True
    """
    piece = max(1, round(chars_per_token))
    ids: list[int] = []
    for w in text.split():
        if len(w) > LONGEST_WORD:
            ids.extend(_h64(w[i:i + piece].encode("utf-8")) % (2**31)
                       for i in range(0, len(w), piece))
            continue
        n = max(1, round(len(w) / chars_per_token))
        base = _h64(w.encode("utf-8"))
        ids.extend((base + i) % (2**31) for i in range(n))
    return ids


def scaled_chain_hashes(
    token_ids: Sequence[int], scale: float, block_size: int = DEFAULT_BLOCK_SIZE, salt: int = 0
) -> tuple[tuple[int, ...], int]:
    """Hash-chain stand-in tokens that each count as `scale` real tokens.

    A log with prompt text and the engine's own token counts says how many real tokens the text
    had. The stand-in tokens of `approx_token_ids` are then too few or too many by one factor for
    the whole log. Block j holds the stand-in tokens from j * block_size / scale to
    (j + 1) * block_size / scale, so two prompts that share leading text still share leading
    blocks, and the prompt has `scale` times as many tokens as stand-ins.

    Returns:
        The hash of each full block, and the prompt's length in real tokens.

    >>> ids = list(range(64))
    >>> scaled_chain_hashes(ids, 1.0) == (chain_hashes(ids), 64)
    True
    >>> hashes, tokens = scaled_chain_hashes(ids, 1.5)
    >>> tokens, len(hashes)
    (96, 6)
    >>> scaled_chain_hashes(ids + [7], 1.5)[0][:5] == hashes[:5]   # shared text, shared blocks
    True
    """
    if block_size <= 0:
        raise ValueError(f"block_size must be > 0, got {block_size}")
    if not scale > 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    if scale == 1.0:
        return chain_hashes(token_ids, block_size, salt), len(token_ids)
    tokens = round(len(token_ids) * scale)
    out: list[int] = []
    parent = _h64(salt.to_bytes(8, "big"))
    per_block = block_size / scale
    for j in range(tokens // block_size):
        block = token_ids[round(j * per_block) : round((j + 1) * per_block)]
        body = b"".join(int(t).to_bytes(8, "big", signed=True) for t in block)
        parent = _h64(parent.to_bytes(8, "big") + body)
        out.append(parent)
    return tuple(out), tokens


def sharing_ratio(requests: Iterable[tuple[int, ...]]) -> float:
    """Return the fraction of all blocks that repeat a block seen earlier in the trace.

    This includes a session re-sending its own history; `cross_session_sharing_ratio` counts only
    blocks shared between sessions.
    """
    seen: set[int] = set()
    total = 0
    repeats = 0
    for blocks in requests:
        for b in blocks:
            total += 1
            if b in seen:
                repeats += 1
            else:
                seen.add(b)
    return repeats / total if total else 0.0


def cross_session_sharing_ratio(
    requests: Iterable[tuple[tuple[int, ...], str | None]],
) -> float:
    """Return the fraction of block occurrences whose block is used by more than one session.

    Unlike `sharing_ratio`, this ignores a session re-sending its own history, which session-sticky
    routing already captures. Blocks shared between sessions, such as a common system prompt, are
    what separate prefix affinity from session stickiness, so this is the sharing measure that
    matters for routing.
    """
    owners: dict[int, str | None] = {}
    multi: set[int] = set()
    occurrences: list[tuple[int, ...]] = []
    for blocks, session in requests:
        occurrences.append(blocks)
        for b in blocks:
            if b not in owners:
                owners[b] = session
            elif owners[b] != session:
                multi.add(b)

    total = sum(len(b) for b in occurrences)
    if not total:
        return 0.0
    shared = sum(1 for blocks in occurrences for b in blocks if b in multi)
    return shared / total
