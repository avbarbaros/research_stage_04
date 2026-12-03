"""
common/batched_generate.py — Batched greedy generation for evaluation (E4.2+).

Same prompt as E4.1's run_inference (one image + question in a single user
turn, chat template with generation prompt, max_new_tokens from config), but
B items per forward pass:

  • left padding, so every row's generated tokens start at the same column
    and Qwen2.5-VL's rope positions are computed from the attention mask
  • items sorted by an estimate of prompt length (image tokens dominate), so a
    batch holds similar lengths and little compute goes to padding
  • on CUDA out-of-memory the batch is split in half and retried
  • resumable JSONL, one line per item id, written after every batch

Each output line has the E4.1 fields (id, question, response, gt_answer,
metadata) plus n_new_tokens, hit_limit (no end-of-sequence token within
max_new_tokens) and batch_size.

An example may carry `assistant_prefix` (E4.5 early-answer probe): text placed
after the chat template's generation prompt, so the model continues an answer
that has already begun. `response` is then only the continuation. Examples
without it are prompted exactly as before.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch

from common.dataset_loaders import load_image

PATCH = 28            # Qwen2.5-VL: one visual token per 28×28 pixels after merging


def _done_ids(out_file: Path) -> set:
    done = set()
    if out_file.exists():
        with open(out_file) as fh:
            for line in fh:
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):
                    pass
    return done


def _messages(image: Any, question: str) -> List[Dict]:
    """Exactly the E4.1 prompt."""
    return [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": question},
    ]}]


def _prompt_cost(image, question: str, max_pixels: Optional[int], prefix: str = "") -> float:
    """Rough prompt length in tokens: visual tokens after the max_pixels cap + text."""
    w, h = image.size
    px = w * h if not max_pixels else min(w * h, max_pixels)
    return px / (PATCH * PATCH) + (len(question) + len(prefix)) / 4


def _eos_ids(model, processor) -> set:
    ids = model.generation_config.eos_token_id
    ids = set(ids if isinstance(ids, (list, tuple)) else [ids] if ids is not None else [])
    if processor.tokenizer.eos_token_id is not None:
        ids.add(processor.tokenizer.eos_token_id)
    return ids


@torch.no_grad()
def _generate(model, processor, batch: List[Dict], gen_kwargs: Dict, eos: set) -> List[Dict]:
    texts = [processor.apply_chat_template(_messages(b["_image"], b["question"]),
                                           tokenize=False, add_generation_prompt=True)
             + b.get("assistant_prefix", "")
             for b in batch]
    inputs = processor(text=texts, images=[b["_image"] for b in batch],
                       padding=True, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, **gen_kwargs)
    new = out[:, inputs["input_ids"].shape[1]:].tolist()
    rows = []
    for b, toks in zip(batch, new):
        stop = next((i for i, t in enumerate(toks) if t in eos), None)
        n_new = (stop + 1) if stop is not None else len(toks)
        rows.append({
            "id": b["id"],
            "question": b["question"],
            "response": processor.decode(toks[:n_new], skip_special_tokens=True).strip(),
            "gt_answer": b["answer"],
            "metadata": b.get("metadata", {}),
            "n_new_tokens": n_new,
            "hit_limit": stop is None and n_new >= gen_kwargs["max_new_tokens"],
            "batch_size": len(batch),
        })
    return rows


def _generate_safe(model, processor, batch, gen_kwargs, eos) -> List[Dict]:
    """Generate; on CUDA OOM split the batch in half and retry each half."""
    try:
        return _generate(model, processor, batch, gen_kwargs, eos)
    except torch.OutOfMemoryError:
        if len(batch) == 1:
            raise
        torch.cuda.empty_cache()
        half = len(batch) // 2
        print(f"  ⚠ OOM at batch {len(batch)} — retrying as {half} + {len(batch) - half}")
        return (_generate_safe(model, processor, batch[:half], gen_kwargs, eos)
                + _generate_safe(model, processor, batch[half:], gen_kwargs, eos))


def generate_batched(
    model: Any,
    processor: Any,
    examples: List[Dict],
    out_file: Path,
    *,
    batch_size: int = 16,
    max_new_tokens: int = 1024,
    max_pixels: Optional[int] = None,
    desc: str = "eval",
    row_hook: Optional[Callable[[Dict], Dict]] = None,
) -> Dict[str, float]:
    """
    Greedy-generate a response for every example not yet in out_file.

    examples: dicts with id, image (undecoded: path / bytes dict / PIL), question,
    answer, metadata — as returned by common.dataset_loaders and the E4.2 splits.
    row_hook(row) -> row may add fields to each output line before it is written.
    Returns timing stats: {"items": n_done_now, "seconds": s, "items_per_min": r}.
    """
    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    done = _done_ids(out_file)
    todo = [ex for ex in examples if ex["id"] not in done]
    print(f"[{desc}] {len(todo)} items to run ({len(examples) - len(todo)} already done) "
          f"· batch {batch_size} · max_new_tokens {max_new_tokens}")
    if not todo:
        return {"items": 0, "seconds": 0.0, "items_per_min": float("nan")}

    model.eval()
    if getattr(model, "is_gradient_checkpointing", False):
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    processor.tokenizer.padding_side = "left"
    tok = processor.tokenizer
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    gen_kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, use_cache=True,
                      pad_token_id=pad_id)
    eos = _eos_ids(model, processor)

    # Decode images once to measure them, then drop the pixels until their batch runs
    costs = []
    for ex in todo:
        img = load_image(ex["image"])
        if img is None:
            print(f"[{desc}] ⚠ could not decode image for {ex['id']} — skipped")
            continue
        costs.append((_prompt_cost(img, ex["question"], max_pixels, ex.get("assistant_prefix", "")), ex))
        img.close()
    costs.sort(key=lambda c: c[0])
    ordered = [ex for _, ex in costs]

    t0 = time.time()
    n_done = 0
    with open(out_file, "a", buffering=1) as fh:
        for start in range(0, len(ordered), batch_size):
            batch = [{**ex, "_image": load_image(ex["image"])} for ex in ordered[start:start + batch_size]]
            for row in _generate_safe(model, processor, batch, gen_kwargs, eos):
                if row_hook is not None:
                    row = row_hook(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_done += len(batch)
            el = time.time() - t0
            rate = n_done / el * 60
            print(f"[{desc}] {n_done}/{len(ordered)}  {rate:.1f} items/min  "
                  f"ETA {(len(ordered) - n_done) / max(rate, 1e-9):.1f} min")
    el = time.time() - t0
    return {"items": n_done, "seconds": el, "items_per_min": n_done / el * 60 if el else float("nan")}
