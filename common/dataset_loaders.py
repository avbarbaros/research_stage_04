"""
common/dataset_loaders.py — Dataset loading for SFT training and evaluation benchmarks.

SFT source  : lmms-lab/LLaVA-CoT-100k  (configurable)
Eval sources: AI4Math/MathVista, MathLLMs/MathVision, MMMU/MMMU;
E4.6 transfer: hiyouga/geometry3k, HuggingFaceM4/ChartQA, lmms-lab-encoder/ai2d, lmms-lab-encoder/POPE
"""

from __future__ import annotations

import ast
import base64
import io
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image


# ── Helpers ───────────────────────────────────────────────────────────────────

def _to_pil(image_field: Any) -> Optional[Image.Image]:
    """Convert whatever the HF dataset gives us into a PIL Image."""
    if image_field is None:
        return None
    if isinstance(image_field, Image.Image):
        return image_field.convert("RGB")
    if isinstance(image_field, bytes):
        return Image.open(io.BytesIO(image_field)).convert("RGB")
    if isinstance(image_field, dict) and ("bytes" in image_field or "path" in image_field):
        try:
            if image_field.get("bytes"):
                return Image.open(io.BytesIO(image_field["bytes"])).convert("RGB")
            if image_field.get("path"):
                return Image.open(image_field["path"]).convert("RGB")
        except Exception:
            return None
        return None
    # Path object (resolved by caller from local_image_dir)
    if isinstance(image_field, Path):
        try:
            return Image.open(image_field).convert("RGB")
        except Exception:
            return None
    if isinstance(image_field, str):
        # Try as a local file path first
        p = Path(image_field)
        if p.exists():
            try:
                return Image.open(p).convert("RGB")
            except Exception:
                pass
        # Try base64 (strip optional data-URL prefix)
        raw = image_field
        if "," in raw and raw.startswith("data:"):
            raw = raw.split(",", 1)[1]
        try:
            return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")
        except Exception:
            pass
    return None


def load_image(image_field: Any) -> Optional[Image.Image]:
    """
    Decode an example's image on demand.

    Loaders store images *undecoded* (a file Path or compressed bytes) so a
    dataset of N examples doesn't hold N full-resolution RGB arrays in RAM;
    call this right before the image is fed to the processor.
    """
    return _to_pil(image_field)


def _has_image(image_field: Any) -> bool:
    """Cheap check that an undecoded image field points at something."""
    if image_field is None:
        return False
    if isinstance(image_field, Path):
        return image_field.is_file()
    if isinstance(image_field, dict):
        return bool(image_field.get("bytes") or image_field.get("path"))
    return True


def _no_decode(ds):
    """Make every datasets.Image column return compressed bytes, not PIL."""
    from datasets import Image as HFImage
    for col, feat in ds.features.items():
        if isinstance(feat, HFImage):
            ds = ds.cast_column(col, HFImage(decode=False))
    return ds


def _select_subset(items: list, max_samples: Optional[int], seed: int) -> list:
    if max_samples is None or max_samples >= len(items):
        return items
    rng = random.Random(seed)
    return rng.sample(items, max_samples)


# ── SFT dataset ───────────────────────────────────────────────────────────────

def load_sft_dataset(
    dataset_id: str,
    max_samples: Optional[int],
    seed: int,
    local_image_dir: Optional[str] = None,
) -> List[Dict]:
    """
    Load a multimodal CoT dataset for supervised fine-tuning.

    Returns a list of dicts with keys:
        id       : str
        image    : undecoded image (Path / bytes dict) — decode with load_image()
        question : str   (user turn, without image placeholder tokens)
        answer   : str   (assistant turn — full CoT trace)

    Supported dataset formats:
      1. LLaVA conversations format  {"conversations": [{"from":"human",...}, {"from":"gpt",...}]}
      2. LLaVA-CoT format            {"problem": ..., "solution": ...}
      3. Generic instruction format  {"question": ..., "answer": ...}

    local_image_dir
        For datasets whose image column contains file-path strings (e.g.
        Xkev/LLaVA-CoT-100k), point this at the directory that contains the
        extracted image files.  See README for the one-time Colab setup command.
    """
    from datasets import load_dataset

    print(f"[dataset] Loading SFT dataset: {dataset_id}")
    ds = _no_decode(load_dataset(dataset_id, split="train"))
    print(f"[dataset] Raw size: {len(ds)}")

    img_root = Path(local_image_dir) if local_image_dir else None
    if img_root:
        print(f"[dataset] Local image dir: {img_root}")

    examples = []
    # Scan enough rows to cover max_samples with some headroom for skipped rows.
    # For a smoke test this avoids iterating all 98k rows; for a full run
    # (max_samples=None) it scans everything.
    scan_limit = None if max_samples is None else max_samples * 10
    for i, row in enumerate(ds):
        if scan_limit and i >= scan_limit:
            break
        ex = _parse_sft_row(row, i, img_root)
        if ex is not None:
            examples.append(ex)
        # Once we have 2× max_samples valid examples we can stop early
        if max_samples and len(examples) >= max_samples * 2:
            break

    if len(examples) == 0 and len(ds) > 0:
        sample = dict(ds[0])
        preview = {k: (str(v)[:80] if not isinstance(v, (int, float, bool)) else v)
                   for k, v in sample.items()}
        print(f"[dataset] WARNING: 0 valid examples parsed.")
        print(f"[dataset] First row keys : {list(sample.keys())}")
        print(f"[dataset] First row preview: {preview}")
        if "image" in sample and isinstance(sample["image"], str):
            print("[dataset] HINT: image column contains file paths — "
                  "set sft.local_image_dir to the extracted image directory.")

    print(f"[dataset] Parsed {len(examples)} valid examples")
    examples = _select_subset(examples, max_samples, seed)
    print(f"[dataset] Using {len(examples)} examples (max_samples={max_samples})")
    return examples


def _parse_sft_row(
    row: dict,
    idx: int,
    img_root: Optional[Path] = None,
) -> Optional[Dict]:
    """Parse one row from an SFT dataset into the normalised format."""
    img_field = row.get("image")
    # Resolve relative path strings against the local image root
    if isinstance(img_field, str) and img_root is not None:
        img_field = img_root / img_field
    if not _has_image(img_field):
        return None  # skip rows whose image is missing
    image = img_field  # decoded lazily (load_image) to keep RAM flat

    # Format 1: LLaVA conversations
    if "conversations" in row:
        convs = row["conversations"]
        # Some datasets serialise the list as a Python-repr string
        if isinstance(convs, str):
            import ast
            import json as _json
            try:
                convs = _json.loads(convs)
            except Exception:
                try:
                    convs = ast.literal_eval(convs)
                except Exception:
                    return None
        if not isinstance(convs, list):
            return None
        human = next((c for c in convs if c.get("from") in ("human", "user")), None)
        gpt = next((c for c in convs if c.get("from") in ("gpt", "assistant")), None)
        if human is None or gpt is None:
            return None
        question = human["value"].replace("<image>", "").replace("<image>\n", "").strip()
        answer = gpt["value"].strip()
        if not question or not answer:
            return None
        return {
            "id": row.get("id", str(idx)),
            "image": image,
            "question": question,
            "answer": answer,
        }

    # Format 2: LLaVA-CoT / problem-solution
    if "problem" in row and "solution" in row:
        question = str(row["problem"]).strip()
        answer = str(row["solution"]).strip()
        if not question or not answer:
            return None
        return {
            "id": row.get("id", str(idx)),
            "image": image,
            "question": question,
            "answer": answer,
        }

    # Format 3: generic question-answer
    if "question" in row and "answer" in row:
        question = str(row["question"]).strip()
        answer = str(row["answer"]).strip()
        if not question or not answer:
            return None
        return {
            "id": row.get("id", str(idx)),
            "image": image,
            "question": question,
            "answer": answer,
        }

    return None


# ── Evaluation datasets ───────────────────────────────────────────────────────

def load_mathvista(
    dataset_id: str,
    split: str,
    max_samples: Optional[int],
    seed: int,
) -> List[Dict]:
    """
    Load MathVista testmini.

    Returns dicts with keys:
        id, image (undecoded — see load_image), question, answer, metadata
    metadata includes: question_type, answer_type, choices
    """
    from datasets import load_dataset

    print(f"[dataset] Loading MathVista ({split})...")
    ds = _no_decode(load_dataset(dataset_id, split=split))

    examples = []
    for row in ds:
        image = row.get("decoded_image") or row.get("image")
        if not _has_image(image):
            continue

        # Build question text
        question_parts = []
        if row.get("question"):
            question_parts.append(row["question"])
        if row.get("choices"):
            choices = row["choices"]
            if isinstance(choices, list):
                lettered = [f"({chr(65+i)}) {c}" for i, c in enumerate(choices)]
                question_parts.append("Choices: " + "  ".join(lettered))

        question = "\n".join(question_parts)
        answer = str(row.get("answer", "")).strip()

        examples.append({
            "id": str(row.get("pid", row.get("id", len(examples)))),
            "image": image,
            "question": question,
            "answer": answer,
            "metadata": {
                "question_type": row.get("question_type", ""),
                "answer_type": row.get("answer_type", ""),
                "choices": row.get("choices") or [],
                "precision": row.get("precision"),
                # MathVista's own metadata: task (e.g. "geometry problem solving"),
                # source dataset (e.g. "GeoQA+", overlapping LLaVA-CoT), skills
                "task": (row.get("metadata") or {}).get("task", ""),
                "source": (row.get("metadata") or {}).get("source", ""),
                "skills": list((row.get("metadata") or {}).get("skills") or []),
            },
        })

    examples = _select_subset(examples, max_samples, seed)
    print(f"[dataset] MathVista: {len(examples)} examples")
    return examples


def load_mathvision(
    dataset_id: str,
    split: str,
    max_samples: Optional[int],
    seed: int,
) -> List[Dict]:
    """
    Load MathVision (competition math with images).

    Returns dicts with keys: id, image, question, answer, metadata
    """
    from datasets import load_dataset

    print(f"[dataset] Loading MathVision ({split})...")
    ds = _no_decode(load_dataset(dataset_id, split=split))

    examples = []
    for i, row in enumerate(ds):
        image = row.get("decoded_image") or row.get("image") or row.get("figure")
        if not _has_image(image):
            continue

        question = str(row.get("question", row.get("problem", ""))).strip()
        answer = str(row.get("answer", row.get("solution", ""))).strip()

        # For multiple-choice rows, append choices
        choices = row.get("choices") or row.get("options")
        if choices and isinstance(choices, list):
            lettered = [f"({chr(65+j)}) {c}" for j, c in enumerate(choices)]
            question = question + "\nChoices: " + "  ".join(lettered)

        if not question or not answer:
            continue

        examples.append({
            "id": str(row.get("id", row.get("pid", i))),
            "image": image,
            "question": question,
            "answer": answer,
            "metadata": {
                "subject": row.get("subject", ""),
                "level": row.get("level", ""),
                "choices": choices if isinstance(choices, list) else [],
                "question_type": row.get("question_type", ""),
            },
        })

    examples = _select_subset(examples, max_samples, seed)
    print(f"[dataset] MathVision: {len(examples)} examples")
    return examples


def load_mmmu(
    dataset_id: str,
    split: str,
    max_samples: Optional[int],
    seed: int,
    subjects: Optional[list] = None,
) -> List[Dict]:
    """
    Load MMMU validation set.

    MMMU is split by subject on HuggingFace; we load multiple subjects and
    combine them, then sample to max_samples.

    Returns dicts with keys: id, image, question, answer, metadata
    """
    from datasets import load_dataset, get_dataset_config_names

    print(f"[dataset] Loading MMMU ({split})...")

    # Discover subject configs
    try:
        all_subjects = get_dataset_config_names(dataset_id)
    except Exception:
        # Fallback list covering the standard MMMU subjects
        all_subjects = [
            "Accounting", "Agriculture", "Architecture_and_Engineering",
            "Art", "Art_Theory", "Basic_Medical_Science", "Biology",
            "Chemistry", "Clinical_Medicine", "Computer_Science",
            "Design", "Diagnostics_and_Laboratory_Medicine", "Economics",
            "Electronics", "Energy_and_Power", "Finance", "Geography",
            "History", "Literature", "Manage", "Marketing",
            "Materials", "Math", "Mechanical_Engineering", "Music",
            "Pharmacy", "Physics", "Psychology", "Public_Health",
            "Sociology",
        ]

    if subjects:
        all_subjects = [s for s in all_subjects if s in subjects]

    examples = []
    for subj in all_subjects:
        try:
            ds = _no_decode(load_dataset(dataset_id, subj, split=split))
        except Exception as e:
            print(f"[dataset] MMMU: skipping {subj}: {e}")
            continue

        for row in ds:
            # MMMU can have up to 7 images; take the first non-None one
            image = None
            for img_key in ["image_1", "image_2", "image_3", "image_4"]:
                image = row.get(img_key)
                if _has_image(image):
                    break
                image = None
            if image is None:
                # Some MMMU questions have no image; skip for VLM eval
                continue

            question = str(row.get("question", "")).strip()
            options_raw = row.get("options", [])
            # HF MMMU stores options as a Python-repr *string*: "['a', 'b', ...]"
            if isinstance(options_raw, str):
                import ast
                try:
                    options_raw = ast.literal_eval(options_raw)
                except (ValueError, SyntaxError):
                    options_raw = []
            if isinstance(options_raw, list) and options_raw:
                lettered = [f"({chr(65+j)}) {c}" for j, c in enumerate(options_raw)]
                question = question + "\n" + "  ".join(lettered)

            answer = str(row.get("answer", "")).strip()
            if not question or not answer:
                continue

            examples.append({
                "id": str(row.get("id", len(examples))),
                "image": image,
                "question": question,
                "answer": answer,
                "metadata": {
                    "subject": subj,
                    "question_type": row.get("question_type", ""),
                    "choices": options_raw if isinstance(options_raw, list) else [],
                    "topic": row.get("topic", ""),
                    "image_type": row.get("img_type", ""),
                },
            })

    examples = _select_subset(examples, max_samples, seed)
    print(f"[dataset] MMMU: {len(examples)} examples across {len(all_subjects)} subjects")
    return examples


# ── E4.6 transfer benchmarks ──────────────────────────────────────────────────
# Items are chosen from cheap metadata columns first (seeded), so only the
# selected rows' images are read. Every loader returns the common format:
# id, image (undecoded), question, answer, metadata.

def _stratified_indices(labels: List[Any], per_label: Optional[int], seed: int) -> List[int]:
    """`per_label` indices per label value (all if None), seeded, in index order."""
    rng = random.Random(seed)
    out: List[int] = []
    for lab in sorted(set(labels), key=str):
        idx = [i for i, x in enumerate(labels) if x == lab]
        out += idx if per_label is None or per_label >= len(idx) else rng.sample(idx, per_label)
    return sorted(out)


def load_geometry3k(dataset_id: str, split: str, max_samples: Optional[int], seed: int) -> List[Dict]:
    """
    Geometry3K (hiyouga/geometry3k): free-form numeric geometry answers, no options.
    Ground truths that are not one numeric expression ("angles 2, 3, 6, and 7") are
    dropped; surds / fractions are evaluated once (metadata.gt_value).
    """
    from datasets import load_dataset
    from common.scoring_logic import math_value

    print(f"[dataset] Loading Geometry3K ({split})...")
    ds = load_dataset(dataset_id, split=split)
    answers = ds["answer"]
    keep = [i for i, a in enumerate(answers) if math_value(a) is not None]
    dropped = len(answers) - len(keep)
    keep = sorted(_select_subset(keep, max_samples, seed))
    examples = []
    for i in keep:
        row = ds[i]
        imgs = row.get("images") or []
        if not imgs:
            continue
        q = re.sub(r"^\s*<image>\s*", "", str(row["problem"])).strip()
        examples.append({
            "id": f"g3k_{i}", "image": imgs[0],
            "question": q + "\nAnswer the question with a number or a numeric expression.",
            "answer": str(row["answer"]).strip(),
            "metadata": {"gt_value": math_value(row["answer"]), "row": i},
        })
    print(f"[dataset] Geometry3K: {len(examples)} examples ({dropped} non-numeric answers dropped)")
    return examples


def load_chartqa(dataset_id: str, split: str, max_samples: Optional[int], seed: int) -> List[Dict]:
    """ChartQA: max_samples split evenly between human-written and machine-generated questions."""
    from datasets import load_dataset

    print(f"[dataset] Loading ChartQA ({split})...")
    ds = _no_decode(load_dataset(dataset_id, split=split))
    kinds = ds["human_or_machine"]
    per = None if max_samples is None else max_samples // 2
    examples = []
    for i in _stratified_indices(kinds, per, seed):
        row = ds[i]
        label = row["label"]
        if isinstance(label, str):
            label = ast.literal_eval(label) if label.startswith("[") else [label]
        examples.append({
            "id": f"chartqa_{i}", "image": row["image"],
            "question": str(row["query"]).strip() + "\nAnswer the question with a single word, phrase or number.",
            "answer": str(label[0]).strip(),
            "metadata": {"kind": "human" if row["human_or_machine"] == 0 else "machine", "row": i},
        })
    print(f"[dataset] ChartQA: {len(examples)} examples")
    return examples


def load_ai2d(dataset_id: str, split: str, max_samples: Optional[int], seed: int) -> List[Dict]:
    """AI2D: options as 'A. …' lines (GeoQA+ style); ground truth index → letter."""
    from datasets import load_dataset

    print(f"[dataset] Loading AI2D ({split})...")
    ds = _no_decode(load_dataset(dataset_id, split=split))
    idx = sorted(_select_subset(list(range(len(ds))), max_samples, seed))
    examples = []
    for i in idx:
        row = ds[i]
        opts = row["options"]
        if isinstance(opts, str):
            opts = ast.literal_eval(opts)
        opts = [str(o) for o in opts]
        ans = int(str(row["answer"]).strip())
        lines = "\n".join(f"{chr(65 + k)}. {o}" for k, o in enumerate(opts))
        examples.append({
            "id": f"ai2d_{i}", "image": row["image"],
            "question": f"{str(row['question']).strip()}\n{lines}",
            "answer": chr(65 + ans),
            "metadata": {"choices": opts, "row": i},
        })
    print(f"[dataset] AI2D: {len(examples)} examples")
    return examples


def load_pope(dataset_id: str, split: str, max_samples: Optional[int], seed: int) -> List[Dict]:
    """POPE: max_samples split evenly over the random / popular / adversarial categories."""
    from datasets import load_dataset

    print(f"[dataset] Loading POPE ({split})...")
    ds = _no_decode(load_dataset(dataset_id, split=split))
    cats = ds["category"]
    per = None if max_samples is None else max_samples // len(set(cats))
    examples = []
    for i in _stratified_indices(cats, per, seed):
        row = ds[i]
        examples.append({
            "id": f"pope_{i}", "image": row["image"],
            "question": str(row["question"]).strip() + "\nAnswer yes or no.",
            "answer": str(row["answer"]).strip().lower(),
            "metadata": {"category": row["category"], "image_source": row.get("image_source", ""), "row": i},
        })
    print(f"[dataset] POPE: {len(examples)} examples")
    return examples
