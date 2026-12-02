#!/usr/bin/env python3
"""
E4_4_grounding_check.py — E4.4 Task 1: validate the grounding metric before any GPU time.

CPU only; reads outputs that already exist.

Subcommands
  score       Apply common/grounding.py to the GeoQA+ test outputs of existing runs
              (default tags: sft, grpo_s42, plus grpo_s42_ckpt50/100 if present) and to the
              reference captions themselves. Writes per-item JSONL, summary.json and
              summary.md to <output_root>/e4_4/grounding_check/, and evaluates go-criterion (a).
  make-page   Hand check: a self-contained HTML page with N test items (default 20) from one
              tag (default grpo_s42) — diagram, question, reference caption, model caption and
              each entity the metric flags as unsupported. For every flagged entity the
              reviewer marks "real error" / "false flag"; for every item whether the reference
              caption is right and whether the model caption has errors the metric missed.
              Results stay in the browser and download as grounding_check_results.json.
  summarize   Read that JSON, report rates with Wilson CIs, and print the go / no-go
              decision from criteria (a)–(c) below.

Go-criteria (docs/E4_4_PLAN.md, Task 1; fixed before looking at the hand check):
  (a) room to improve: grpo_s42 mean caption precision < 0.90, or ≥ 15% of its captions have
      at least one unsupported entity;
  (b) the metric tracks real errors: > 50% of the flagged entities judged are real errors;
  (c) the reference is usable: ≤ 20% of judged reference captions are "wrong"
      ("minor error" counts as usable).

Usage:
    python E4_4_grounding_check.py score --set output_root=$OUT
    python E4_4_grounding_check.py make-page --set output_root=$OUT
    python E4_4_grounding_check.py summarize grounding_check_results.json --set output_root=$OUT
"""

from __future__ import annotations

import base64
import html
import json
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from common.config import base_argparser, load_config
from common.grounding import extract_caption, question_stem, score_caption
from common.rewards import is_correct
from common.stats import paired_bootstrap, wilson_ci

DEFAULT_TAGS = ["sft", "grpo_s42", "grpo_s42_ckpt50", "grpo_s42_ckpt100"]
BASELINE_TAG = "grpo_s42"           # the E4.4 comparison arm; criterion (a) is read from it
PREC_MAX, FLAG_SHARE_MIN = 0.90, 0.15
GENUINE_MIN, REF_WRONG_MAX = 0.50, 0.20

KIND_NAMES = {"pt": "point", "seg": "segment", "ang": "angle", "poly": "polygon",
              "circ": "circle", "val": "value", "kw": "relation/shape"}


def _load_jsonl(path: Path) -> List[dict]:
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _out_dir(cfg: Dict) -> Path:
    d = Path(cfg["output_root"]) / "e4_4" / "grounding_check"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _test_items(cfg: Dict) -> Dict[str, dict]:
    return {it["id"]: it for it in _load_jsonl(Path(str(cfg["grpo"]["test_file"])).expanduser())}


def describe(entity: str) -> str:
    """'seg:AB' → 'segment AB', 'ang:B:AC' → 'angle ∠ABC', 'kw:parallel' → 'relation/shape: parallel'."""
    kind, _, rest = entity.partition(":")
    if kind == "ang":
        if rest.startswith("#"):
            return f"angle ∠{rest[1:]}"
        if ":" in rest:
            v, ends = rest.split(":")
            return f"angle ∠{ends[0]}{v}{ends[1:]}"
        return f"angle ∠{rest}"
    if kind == "circ":
        return f"circle ⊙{rest}"
    return f"{KIND_NAMES.get(kind, kind)} {rest}" if kind != "kw" else f"relation/shape: {rest}"


# ── score ─────────────────────────────────────────────────────────────────────

def _mean(xs) -> Optional[float]:
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def score_tag(tag_dir: Path, items: Dict[str, dict]) -> List[dict]:
    rows = []
    for r in _load_jsonl(tag_dir / "eval_geoqa_test.jsonl"):
        it = items.get(r["id"])
        if it is None:
            continue
        s = score_caption(extract_caption(r["response"]), it["question"], extract_caption(it["reference"]))
        rows.append({"id": r["id"], "image": it["image"],
                     "correct": int(is_correct(r["response"], it["gt"], it["choices"])),
                     "caption": extract_caption(r["response"]), **s.as_dict()})
    return rows


def summarise_rows(rows: List[dict]) -> Dict:
    capt = [r for r in rows if r["has_caption"]]
    scored = [r for r in capt if r["precision"] is not None]
    flagged = [r for r in scored if r["unsupported"]]
    kinds = Counter(e.split(":")[0] for r in scored for e in r["unsupported"])
    faithful = [r["correct"] for r in scored if not r["unsupported"]]
    unfaithful = [r["correct"] for r in scored if r["unsupported"]]
    return {
        "n": len(rows), "caption_rate": len(capt) / len(rows) if rows else None,
        "n_scored": len(scored),
        "precision_mean": _mean(r["precision"] for r in scored),
        "precision_median": st.median([r["precision"] for r in scored]) if scored else None,
        "recall_mean": _mean(r["recall"] for r in scored),
        "f05_mean_all": _mean(r["f05"] for r in rows),          # the reward value, 0 without a caption
        "flagged_share": len(flagged) / len(scored) if scored else None,
        "unsupported_per_caption": _mean(len(r["unsupported"]) for r in scored),
        "asserted_per_caption": _mean(r["n_asserted"] for r in scored),
        "unsupported_kinds": dict(kinds.most_common()),
        "acc_faithful": (_mean(faithful), len(faithful)),
        "acc_unfaithful": (_mean(unfaithful), len(unfaithful)),
    }


def reference_vs_question(items: Dict[str, dict]) -> Dict:
    """How much the reference caption adds beyond the question (its precision against the
    question alone), and whether the extractor reads it at all."""
    ps, n_none = [], 0
    for it in items.values():
        cap = extract_caption(it["reference"])
        s = score_caption(cap, it["question"], None)
        if s.precision is None:
            n_none += 1
        else:
            ps.append(s.precision)
    return {"n": len(items), "no_entities_or_caption": n_none,
            "precision_vs_question_mean": _mean(ps),
            "share_adding_entities": sum(p < 1 for p in ps) / len(ps) if ps else None}


def criterion_a(summ: Dict) -> Dict:
    p, f = summ["precision_mean"], summ["flagged_share"]
    ok = (p is not None and p < PREC_MAX) or (f is not None and f >= FLAG_SHARE_MIN)
    return {"pass": bool(ok), "precision_mean": p, "flagged_share": f,
            "rule": f"precision_mean < {PREC_MAX} or flagged_share ≥ {FLAG_SHARE_MIN}"}


def _f(x, pct=False) -> str:
    if x is None:
        return "–"
    return f"{100 * x:.1f}%" if pct else f"{x:.3f}"


def cmd_score(cfg: Dict, tags: List[str], n_boot: int) -> None:
    eval_root = Path(cfg["output_root"]) / "e4_2" / "eval"
    items = _test_items(cfg)
    out = _out_dir(cfg)
    per_tag: Dict[str, List[dict]] = {}
    for tag in tags:
        f = eval_root / tag / "eval_geoqa_test.jsonl"
        if not f.is_file():
            print(f"·  {tag}: no {f} — skipped")
            continue
        rows = score_tag(eval_root / tag, items)
        per_tag[tag] = rows
        with open(out / f"{tag}_grounding.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    if not per_tag:
        sys.exit(f"no eval outputs found under {eval_root}")

    summaries = {t: summarise_rows(r) for t, r in per_tag.items()}
    ref = reference_vs_question(items)
    result: Dict = {"tags": summaries, "reference_vs_question": ref}

    if "sft" in per_tag and BASELINE_TAG in per_tag:
        a = {r["id"]: r for r in per_tag["sft"]}
        b = {r["id"]: r for r in per_tag[BASELINE_TAG]}
        ids = [i for i in a if i in b and a[i]["precision"] is not None and b[i]["precision"] is not None]
        bt = paired_bootstrap([a[i]["precision"] for i in ids], [b[i]["precision"] for i in ids],
                              n=n_boot, seed=0, clusters=[a[i]["image"] for i in ids])
        sd = st.pstdev([b[i]["precision"] - a[i]["precision"] for i in ids]) if ids else None
        result["delta_precision_grpo_minus_sft"] = {**bt, "sd_item_diff": sd}

    if BASELINE_TAG in summaries:
        result["criterion_a"] = criterion_a(summaries[BASELINE_TAG])
    (out / "summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))

    lines = ["# E4.4 Task 1 — grounding metric on existing GeoQA+ test outputs\n",
             f"Test items: {ref['n']}. Precision is against question ∪ reference caption; recall is "
             "coverage of the reference caption's entities; F0.5 counts a missing caption as 0.\n",
             "| Tag | caption rate | P mean | P median | R mean | F0.5 (all) | ≥1 unsupported | "
             "unsupported / caption | acc. faithful (n) | acc. ≥1 unsupported (n) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t, s in summaries.items():
        af, nf = s["acc_faithful"]
        au, nu = s["acc_unfaithful"]
        lines.append(f"| {t} | {_f(s['caption_rate'], True)} | {_f(s['precision_mean'])} | "
                     f"{_f(s['precision_median'])} | {_f(s['recall_mean'])} | {_f(s['f05_mean_all'])} | "
                     f"{_f(s['flagged_share'], True)} | {_f(s['unsupported_per_caption'])} | "
                     f"{_f(af, True)} ({nf}) | {_f(au, True)} ({nu}) |")
    lines.append("\n**Unsupported entities by kind:**\n")
    for t, s in summaries.items():
        lines.append(f"- {t}: " + ", ".join(f"{KIND_NAMES.get(k, k)} {v}" for k, v in s["unsupported_kinds"].items()))
    lines.append(f"\n**Reference captions vs the question alone:** mean precision "
                 f"{_f(ref['precision_vs_question_mean'])}; {_f(ref['share_adding_entities'], True)} add "
                 f"entities not in the question; {ref['no_entities_or_caption']} without readable entities.")
    if "delta_precision_grpo_minus_sft" in result:
        d = result["delta_precision_grpo_minus_sft"]
        lines.append(f"\n**Δ precision {BASELINE_TAG} − sft:** {d['delta']:+.3f} "
                     f"[{d['ci_lo']:+.3f}, {d['ci_hi']:+.3f}] (bootstrap over {d['n_clusters']} diagrams, "
                     f"n = {d['n_items']}); SE {d['se']:.3f} → detectable effect ≈ {2.8 * d['se']:.3f}.")
    if "criterion_a" in result:
        c = result["criterion_a"]
        lines.append(f"\n**Go-criterion (a)** ({c['rule']}): **{'pass' if c['pass'] else 'FAIL'}** "
                     f"(precision {_f(c['precision_mean'])}, flagged {_f(c['flagged_share'], True)}).")
    lines.append("\nCriteria (b) and (c) come from the hand check: `make-page`, then `summarize`.")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n→ {out}")


# ── make-page ─────────────────────────────────────────────────────────────────

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>E4.4 grounding-metric hand check</title>
<style>
  :root {{ --bg:#fff; --fg:#1b1b1f; --muted:#5f6068; --line:#dcdce0; --card:#f7f7f9;
          --flag:#fdf0e6; --flagb:#b25b00; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#16161a; --fg:#e8e8ec; --muted:#a0a0aa; --line:#33333a; --card:#1f1f25;
            --flag:#3a2a1a; --flagb:#f0a860; }} }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
  header {{ position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line);
           padding:12px 20px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }}
  header h1 {{ font-size:17px; margin:0 12px 0 0; }}
  #progress {{ color:var(--muted); font-variant-numeric:tabular-nums; }}
  button {{ font:inherit; padding:6px 14px; border-radius:6px; border:1px solid var(--line); background:var(--card); color:var(--fg); cursor:pointer; }}
  main {{ max-width:1040px; margin:0 auto; padding:16px 20px 80px; }}
  .intro {{ color:var(--muted); margin:8px 0 20px; max-width:75ch; }}
  .item {{ border:1px solid var(--line); border-radius:10px; padding:16px; margin:0 0 18px;
          display:grid; grid-template-columns:minmax(220px, 340px) 1fr; gap:18px; }}
  .item.done {{ opacity:.72; }}
  @media (max-width:760px) {{ .item {{ grid-template-columns:1fr; }} }}
  .item img {{ width:100%; background:#fff; border-radius:6px; border:1px solid var(--line); }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:6px; }}
  h3 {{ font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin:12px 0 4px; }}
  .txt {{ white-space:pre-wrap; margin:0; }}
  .cap {{ background:var(--card); padding:8px 10px; border-radius:6px; }}
  table.flags {{ border-collapse:collapse; width:100%; margin-top:4px; }}
  table.flags td {{ padding:4px 6px; border-top:1px solid var(--line); vertical-align:middle; }}
  table.flags td.ent {{ background:var(--flag); border-left:3px solid var(--flagb); font-weight:600; white-space:nowrap; }}
  .none {{ color:var(--muted); font-style:italic; }}
  .q {{ display:flex; gap:14px; flex-wrap:wrap; margin:4px 0; }}
  label {{ cursor:pointer; }}
  textarea {{ width:100%; margin-top:8px; font:inherit; font-size:13px; padding:6px; background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px; }}
</style></head>
<body>
<header><h1>Grounding-metric hand check (E4.4 Task 1)</h1><span id="progress"></span>
<button id="export">Download results (JSON)</button></header>
<main>
<p class="intro">{n} GeoQA+ test items, captions from <b>{tag}</b> ({n_flag} with at least one flagged entity,
{n_clean} without). For each item: (1) look at the diagram and mark every <b>flagged entity</b> as a
<b>real error</b> (the model's caption states something not true of this figure) or a <b>false flag</b>
(it is true, or a harmless rewording); (2) judge the <b>reference caption</b>; (3) say whether the model
caption has errors the metric <b>missed</b>. Answers are saved in this browser; press “Download results”
when done and run <code>python E4_4_grounding_check.py summarize grounding_check_results.json</code>.</p>
{items}
</main>
<script>
const KEY = "e4_4_grounding_check_{tag}_{seed}_{n}";
const state = JSON.parse(localStorage.getItem(KEY) || "{{}}");
function save() {{ localStorage.setItem(KEY, JSON.stringify(state)); render(); }}
function complete(el) {{
  const s = state[el.dataset.id] || {{}};
  const ents = [...el.querySelectorAll("tr[data-ent]")].map(r => r.dataset.ent);
  return s.ref && s.missed && ents.every(e => (s.flags || {{}})[e]);
}}
function render() {{
  let done = 0; const items = document.querySelectorAll(".item");
  items.forEach(el => {{
    const s = state[el.dataset.id] || {{}};
    el.querySelectorAll("input[type=radio]").forEach(r => {{
      const v = r.dataset.ent ? (s.flags || {{}})[r.dataset.ent] : s[r.dataset.q];
      r.checked = (r.value === v);
    }});
    const t = el.querySelector("textarea"); if (document.activeElement !== t) t.value = s.note || "";
    if (complete(el)) {{ done++; el.classList.add("done"); }} else el.classList.remove("done");
  }});
  document.getElementById("progress").textContent = done + " / " + items.length + " complete";
}}
document.querySelectorAll(".item").forEach(el => {{
  const id = el.dataset.id;
  el.querySelectorAll("input[type=radio]").forEach(r => r.addEventListener("change", () => {{
    const s = state[id] = state[id] || {{}};
    if (r.dataset.ent) {{ s.flags = s.flags || {{}}; s.flags[r.dataset.ent] = r.value; }} else s[r.dataset.q] = r.value;
    save(); }}));
  el.querySelector("textarea").addEventListener("input", e => {{
    state[id] = Object.assign(state[id] || {{}}, {{note: e.target.value}}); save(); }});
}});
document.getElementById("export").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify({{tag: "{tag}", seed: {seed}, n: {n}, items: state}}, null, 2)], {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "grounding_check_results.json"; a.click();
}});
render();
</script>
</body></html>
"""


def _radio(name: str, value: str, label: str, attr: str) -> str:
    return f'<label><input type="radio" name="{name}" value="{value}" {attr}> {label}</label>'


def _item_html(k: int, row: dict, it: dict, img_root: Path) -> str:
    img_path = img_root / it["image"]
    if img_path.is_file():
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        img = f'<img alt="diagram {html.escape(it["image"])}" src="data:{mime};base64,{b64}">'
    else:
        img = f'<p class="meta">⚠ image not found: {html.escape(str(img_path))}</p>'
    iid = html.escape(row["id"])
    if row["unsupported"]:
        trs = "".join(
            f'<tr data-ent="{html.escape(e)}"><td class="ent">{html.escape(describe(e))}</td><td class="q">'
            + _radio(f"{iid}-{j}", "error", "real error", f'data-ent="{html.escape(e)}"')
            + _radio(f"{iid}-{j}", "false", "false flag", f'data-ent="{html.escape(e)}"')
            + _radio(f"{iid}-{j}", "unclear", "can't tell", f'data-ent="{html.escape(e)}"')
            + "</td></tr>" for j, e in enumerate(row["unsupported"]))
        flags = f'<table class="flags">{trs}</table>'
    else:
        flags = '<p class="none">No entity flagged.</p>'
    ref_q = "".join(_radio(f"{iid}-ref", v, l, 'data-q="ref"') for v, l in
                    (("right", "right"), ("minor", "minor error"), ("wrong", "wrong")))
    miss_q = "".join(_radio(f"{iid}-miss", v, l, 'data-q="missed"') for v, l in
                     (("no", "no"), ("yes", "yes")))
    p = row["precision"]
    return f"""
<section class="item" data-id="{iid}">
  <div>{img}</div>
  <div>
    <div class="meta">#{k + 1} · {iid[:8]} · {html.escape(it["image"])} · precision {p if p is None else f"{p:.2f}"}
      · recall {row["recall"] if row["recall"] is None else f"{row['recall']:.2f}"} · answer {"correct" if row["correct"] else "wrong"}</div>
    <h3>Question</h3><p class="txt">{html.escape(question_stem(it["question"]).strip())}</p>
    <h3>Reference caption (GPT-4o)</h3><p class="txt cap">{html.escape(extract_caption(it["reference"]) or "—")}</p>
    <div class="q">Reference caption is: {ref_q}</div>
    <h3>Model caption</h3><p class="txt cap">{html.escape(row["caption"] or "— no CAPTION block —")}</p>
    <h3>Flagged as unsupported</h3>{flags}
    <div class="q">Model caption has errors the metric did not flag: {miss_q}</div>
    <textarea placeholder="Note (optional)"></textarea>
  </div>
</section>"""


def cmd_make_page(cfg: Dict, tag: str, n: int, n_flagged: int, seed: int, img_root: Path) -> None:
    out = _out_dir(cfg)
    f = out / f"{tag}_grounding.jsonl"
    if not f.is_file():
        sys.exit(f"{f} not found — run `score` first")
    rows = [r for r in _load_jsonl(f) if r["precision"] is not None]
    items = _test_items(cfg)
    rng = random.Random(seed)
    flagged = [r for r in rows if r["unsupported"]]
    clean = [r for r in rows if not r["unsupported"]]
    k_f = min(n_flagged, len(flagged))
    sample = rng.sample(flagged, k_f) + rng.sample(clean, min(n - k_f, len(clean)))
    rng.shuffle(sample)
    page = _PAGE.format(n=len(sample), tag=tag, seed=seed, n_flag=k_f, n_clean=len(sample) - k_f,
                        items="\n".join(_item_html(k, r, items[r["id"]], img_root) for k, r in enumerate(sample)))
    path = out / "grounding_check.html"
    path.write_text(page)
    (out / "grounding_check_ids.json").write_text(json.dumps(
        {"tag": tag, "seed": seed, "ids": [r["id"] for r in sample],
         "flagged": {r["id"]: r["unsupported"] for r in sample}}, indent=1))
    missing = sum(not (img_root / items[r["id"]]["image"]).is_file() for r in sample)
    print(f"✓  wrote {path}  ({len(sample)} items: {k_f} flagged, {len(sample) - k_f} clean; "
          f"{sum(len(r['unsupported']) for r in sample)} flagged entities; {path.stat().st_size / 1e6:.1f} MB)")
    if missing:
        print(f"⚠  {missing} diagrams not found under {img_root}")


# ── summarize ─────────────────────────────────────────────────────────────────

def _rate_line(name: str, k: int, n: int) -> str:
    if not n:
        return f"{name}: no judgements"
    lo, hi = wilson_ci(k, n)
    return f"{name}: {k}/{n} = {k / n:.1%} (95% CI {lo:.1%}–{hi:.1%})"


def cmd_summarize(cfg: Dict, results: Path) -> None:
    out = _out_dir(cfg)
    res = json.loads(results.read_text())["items"]
    ids_info = json.loads((out / "grounding_check_ids.json").read_text())
    expected, flagged_map = ids_info["ids"], ids_info["flagged"]

    ent_votes = Counter()
    by_kind: Dict[str, Counter] = {}
    for i in expected:
        for e, v in ((res.get(i) or {}).get("flags") or {}).items():
            ent_votes[v] += 1
            by_kind.setdefault(e.split(":")[0], Counter())[v] += 1
    n_ent_total = sum(len(v) for v in flagged_map.values())
    ref = Counter((res.get(i) or {}).get("ref") for i in expected)
    missed = Counter((res.get(i) or {}).get("missed") for i in expected)
    incomplete = [i for i in expected if not (res.get(i) or {}).get("ref")]

    genuine_n = ent_votes["error"] + ent_votes["false"]
    ref_n = ref["right"] + ref["minor"] + ref["wrong"]
    miss_n = missed["yes"] + missed["no"]
    lines = ["# E4.4 Task 1 — hand check of the grounding metric\n",
             f"Tag {ids_info['tag']}, {len(expected)} items, {n_ent_total} flagged entities "
             f"({sum(ent_votes.values())} judged, {ent_votes['unclear']} can't tell).\n",
             "- " + _rate_line("Flagged entities that are real errors", ent_votes["error"], genuine_n),
             "- " + _rate_line("Reference captions judged wrong", ref["wrong"], ref_n)
             + f" · minor error {ref['minor']} · right {ref['right']}",
             "- " + _rate_line("Model captions with errors the metric missed", missed["yes"], miss_n),
             "\nBy entity kind (real error / false flag / can't tell):"]
    for k, c in sorted(by_kind.items()):
        lines.append(f"- {KIND_NAMES.get(k, k)}: {c['error']} / {c['false']} / {c['unclear']}")
    if incomplete:
        lines.append(f"\n⚠ {len(incomplete)} items without a reference verdict yet.")

    summ_path = out / "summary.json"
    a = json.loads(summ_path.read_text()).get("criterion_a") if summ_path.is_file() else None
    b_ok = genuine_n > 0 and ent_votes["error"] / genuine_n > GENUINE_MIN
    c_ok = ref_n > 0 and ref["wrong"] / ref_n <= REF_WRONG_MAX
    a_ok = bool(a and a["pass"])
    lines += ["\n## Go / no-go",
              f"- (a) room to improve: {'pass' if a_ok else ('FAIL' if a else 'not computed — run `score`')}",
              f"- (b) flagged entities mostly real errors (> {GENUINE_MIN:.0%}): {'pass' if b_ok else 'FAIL'}",
              f"- (c) reference captions usable (wrong ≤ {REF_WRONG_MAX:.0%}): {'pass' if c_ok else 'FAIL'}",
              f"\n**{'GO' if a_ok and b_ok and c_ok else 'NO-GO'}**"
              + ("" if a_ok and b_ok and c_ok else " — report why before any training (docs/E4_4_PLAN.md)")]
    text = "\n".join(lines) + "\n"
    (out / "hand_check.md").write_text(text)
    (out / "hand_check.json").write_text(json.dumps({
        "entity_votes": ent_votes, "by_kind": by_kind, "reference": ref, "missed": missed,
        "criteria": {"a": a_ok, "b": b_ok, "c": c_ok}, "go": a_ok and b_ok and c_ok,
        "items": res}, indent=2, ensure_ascii=False))
    print(text + f"→ {out / 'hand_check.md'}")


def main() -> None:
    p = base_argparser("E4.4 Task 1 — grounding-metric check on existing outputs "
                       "(put --set last: it takes all following KEY=VALUE words)")
    p.add_argument("cmd", choices=["score", "make-page", "summarize"])
    p.add_argument("results", nargs="?", help="summarize: grounding_check_results.json from the page")
    p.add_argument("--tags", nargs="+", default=DEFAULT_TAGS, help="score: eval tags under e4_2/eval")
    p.add_argument("--n-boot", type=int, default=10_000)
    p.add_argument("--tag", default=BASELINE_TAG, help="make-page: which run's captions to check")
    p.add_argument("--n", type=int, default=20, help="make-page: items")
    p.add_argument("--n-flagged", type=int, default=15, help="make-page: of which with ≥1 flagged entity")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--images", default=None, help="make-page: image root (default: grpo.image_dir)")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])
    if args.cmd == "score":
        cmd_score(cfg, args.tags, args.n_boot)
    elif args.cmd == "make-page":
        cmd_make_page(cfg, args.tag, args.n, args.n_flagged, args.seed,
                      Path(args.images or str(cfg["grpo"]["image_dir"])).expanduser())
    else:
        if not args.results:
            p.error("summarize needs the path of grounding_check_results.json")
        cmd_summarize(cfg, Path(args.results))


if __name__ == "__main__":
    main()
