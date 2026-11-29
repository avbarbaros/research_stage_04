#!/usr/bin/env python3
"""
E4_2_label_audit.py — Task 2 checks for the E4.2 GeoQA+ labels and rewards.

Subcommands
  reference-check   Score every split item's own reference trace with
                    common/rewards.py against its label (accept: ≥ 98%).
                    This only shows the reward and the labeller agree — it is
                    not evidence that the labels are right.
  make-page         Independent check: write a self-contained HTML page with
                    N random TEST items (diagram embedded, labelled option
                    highlighted) for a human to judge. Verdicts are kept in
                    the browser and exported as label_audit_results.json.
  summarize         Read that JSON and report the label error rate with a
                    Wilson 95% CI.

Usage:
    python E4_2_label_audit.py reference-check
    python E4_2_label_audit.py make-page --n 50 --images /content/llava_cot_images
    python E4_2_label_audit.py summarize label_audit_results.json
"""

from __future__ import annotations

import base64
import html
import json
import random
import sys
from pathlib import Path
from typing import Dict, List

from common.config import base_argparser, load_config
from common.e4_2_data import LETTERS
from common.rewards import format_ok, is_correct, predicted_letter
from common.scoring_logic import wilson_ci


def _load(path: Path) -> List[dict]:
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


# ── reference-check ───────────────────────────────────────────────────────────

def reference_check(cfg: Dict) -> bool:
    ok_all = True
    for name in ("test_file", "train_file"):
        path = Path(str(cfg["grpo"][name])).expanduser()
        items = _load(path)
        bad = [it for it in items if not is_correct(it["reference"], it["gt"], it["choices"])]
        fmt = sum(format_ok(it["reference"]) for it in items)
        rate = 1 - len(bad) / len(items)
        ok = rate >= 0.98
        ok_all &= ok
        print(f"{'✓' if ok else '✗'}  {path.name}: reference scored correct {len(items) - len(bad)}"
              f"/{len(items)} = {rate:.2%} (accept ≥ 98%) · reference format_ok {fmt / len(items):.1%}")
        for it in bad[:10]:
            print(f"     {it['id'][:8]}  gt {it['gt']}  pred {predicted_letter(it['reference'], it['choices'])}"
                  f"  CONCLUSION {it['label_text'][:80]!r}")
    return ok_all


# ── make-page ─────────────────────────────────────────────────────────────────

_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>GeoQA+ label audit (E4.2)</title>
<style>
  :root {{ --bg:#fff; --fg:#1b1b1f; --muted:#5f6068; --line:#dcdce0; --card:#f7f7f9;
          --hl:#e6f1ea; --hlb:#2f7d4f; --bad:#b3261e; }}
  @media (prefers-color-scheme: dark) {{
    :root {{ --bg:#16161a; --fg:#e8e8ec; --muted:#a0a0aa; --line:#33333a; --card:#1f1f25;
            --hl:#1f3a2a; --hlb:#6cc596; --bad:#f2938c; }} }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
         font:15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }}
  header {{ position:sticky; top:0; z-index:2; background:var(--bg); border-bottom:1px solid var(--line);
           padding:12px 20px; display:flex; gap:16px; align-items:center; flex-wrap:wrap; }}
  header h1 {{ font-size:17px; margin:0 12px 0 0; }}
  #progress {{ color:var(--muted); font-variant-numeric: tabular-nums; }}
  button {{ font:inherit; padding:6px 14px; border-radius:6px; border:1px solid var(--line);
           background:var(--card); color:var(--fg); cursor:pointer; }}
  main {{ max-width:980px; margin:0 auto; padding:16px 20px 80px; }}
  .intro {{ color:var(--muted); margin:8px 0 20px; }}
  .item {{ border:1px solid var(--line); border-radius:10px; padding:16px; margin:0 0 18px;
          display:grid; grid-template-columns: minmax(220px, 340px) 1fr; gap:18px; }}
  .item.done {{ opacity:.72; }}
  @media (max-width:720px) {{ .item {{ grid-template-columns: 1fr; }} }}
  .item img {{ width:100%; background:#fff; border-radius:6px; border:1px solid var(--line); }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:6px; }}
  .q {{ white-space:pre-wrap; margin:0 0 10px; }}
  ol.opts {{ list-style:none; padding:0; margin:0 0 10px; }}
  ol.opts li {{ padding:4px 10px; border-radius:6px; margin:2px 0; border:1px solid transparent; }}
  ol.opts li.gt {{ background:var(--hl); border-color:var(--hlb); font-weight:600; }}
  .concl {{ font-size:13px; color:var(--muted); }}
  details {{ margin:8px 0; font-size:13px; }}
  details pre {{ white-space:pre-wrap; background:var(--card); padding:10px; border-radius:6px; }}
  .verdict {{ display:flex; gap:14px; flex-wrap:wrap; margin-top:10px; }}
  .verdict label {{ cursor:pointer; }}
  textarea {{ width:100%; margin-top:8px; font:inherit; font-size:13px; padding:6px;
             background:var(--card); color:var(--fg); border:1px solid var(--line); border-radius:6px; }}
</style></head>
<body>
<header>
  <h1>GeoQA+ label audit</h1>
  <span id="progress"></span>
  <button id="export">Download results (JSON)</button>
</header>
<main>
<p class="intro">{n} random items from the E4.2 test split ({split}). The highlighted option is the
label derived from the LLaVA-CoT reference CONCLUSION. Solve the problem from the diagram and
question, then mark whether the <b>highlighted option is the correct answer</b>. Use “can't tell”
when the problem itself is ambiguous or unreadable. Your choices are saved in this browser;
press “Download results” when done and run
<code>python E4_2_label_audit.py summarize label_audit_results.json</code>.</p>
{items}
</main>
<script>
const KEY = "e4_2_label_audit_{seed}_{n}";
const state = JSON.parse(localStorage.getItem(KEY) || "{{}}");
const total = document.querySelectorAll(".item").length;
function save() {{ localStorage.setItem(KEY, JSON.stringify(state)); render(); }}
function render() {{
  let done = 0;
  document.querySelectorAll(".item").forEach(el => {{
    const s = state[el.dataset.id] || {{}};
    if (s.verdict) {{ done++; el.classList.add("done"); }} else el.classList.remove("done");
    el.querySelectorAll("input[type=radio]").forEach(r => r.checked = (r.value === s.verdict));
    const t = el.querySelector("textarea"); if (document.activeElement !== t) t.value = s.note || "";
  }});
  document.getElementById("progress").textContent = done + " / " + total + " judged";
}}
document.querySelectorAll(".item").forEach(el => {{
  const id = el.dataset.id;
  el.querySelectorAll("input[type=radio]").forEach(r => r.addEventListener("change", () => {{
    state[id] = Object.assign(state[id] || {{}}, {{verdict: r.value}}); save(); }}));
  el.querySelector("textarea").addEventListener("input", e => {{
    state[id] = Object.assign(state[id] || {{}}, {{note: e.target.value}}); save(); }});
}});
document.getElementById("export").addEventListener("click", () => {{
  const blob = new Blob([JSON.stringify({{seed: {seed}, n: total, split: "{split}", verdicts: state}}, null, 2)],
                        {{type: "application/json"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob);
  a.download = "label_audit_results.json"; a.click();
}});
render();
</script>
</body></html>
"""


def _item_html(k: int, it: dict, img_root: Path) -> str:
    img_path = img_root / it["image"]
    if img_path.is_file():
        mime = "image/png" if img_path.suffix.lower() == ".png" else "image/jpeg"
        b64 = base64.b64encode(img_path.read_bytes()).decode()
        img = f'<img alt="diagram {html.escape(it["image"])}" src="data:{mime};base64,{b64}">'
    else:
        img = f'<p class="meta">⚠ image not found: {html.escape(str(img_path))}</p>'
    stem = it["question"]
    first_opt = min((stem.find(f"\n{L}") for L in LETTERS[: len(it["choices"])] if f"\n{L}" in stem),
                    default=-1)
    if first_opt > 0:
        stem = stem[:first_opt]
    opts = "".join(
        f'<li class="{"gt" if LETTERS[i] == it["gt"] else ""}">{LETTERS[i]}. {html.escape(c)}'
        + (" &nbsp;← label" if LETTERS[i] == it["gt"] else "") + "</li>"
        for i, c in enumerate(it["choices"]))
    iid = html.escape(it["id"])
    radios = "".join(
        f'<label><input type="radio" name="v{k}" value="{v}"> {lab}</label>'
        for v, lab in (("correct", "label correct"), ("wrong", "label wrong"), ("unclear", "can't tell")))
    return f"""<section class="item" data-id="{iid}">
  <div>{img}</div>
  <div>
    <div class="meta">#{k + 1} · {iid[:8]} · {html.escape(it["image"])}</div>
    <p class="q">{html.escape(stem.strip())}</p>
    <ol class="opts">{opts}</ol>
    <div class="concl">Reference CONCLUSION: <code>{html.escape(it["label_text"] or "")}</code></div>
    <details><summary>Reference reasoning (GPT-4o)</summary><pre>{html.escape(it["reference"])}</pre></details>
    <div class="verdict">{radios}</div>
    <textarea rows="1" placeholder="note (optional)"></textarea>
  </div>
</section>"""


def make_page(cfg: Dict, n: int, seed: int, img_root: Path) -> Path:
    test_path = Path(str(cfg["grpo"]["test_file"])).expanduser()
    items = _load(test_path)
    sample = random.Random(seed).sample(items, min(n, len(items)))
    missing = sum(not (img_root / it["image"]).is_file() for it in sample)
    page = _PAGE.format(n=len(sample), split=test_path.name, seed=seed,
                        items="\n".join(_item_html(k, it, img_root) for k, it in enumerate(sample)))
    out = test_path.parent / "label_audit.html"
    out.write_text(page)
    (test_path.parent / "label_audit_ids.json").write_text(
        json.dumps({"seed": seed, "ids": [it["id"] for it in sample]}, indent=1))
    print(f"✓  wrote {out}  ({len(sample)} items, {out.stat().st_size / 1e6:.1f} MB)")
    if missing:
        print(f"⚠  {missing} diagrams not found under {img_root} — extract them with "
              "`python setup.py --only-prefix geoqa+` first")
    return out


# ── summarize ─────────────────────────────────────────────────────────────────

def summarize(cfg: Dict, results_path: Path) -> None:
    res = json.loads(results_path.read_text())
    verdicts = {k: v.get("verdict") for k, v in res.get("verdicts", {}).items()}
    ids_file = Path(str(cfg["grpo"]["test_file"])).expanduser().parent / "label_audit_ids.json"
    expected = json.loads(ids_file.read_text())["ids"] if ids_file.is_file() else list(verdicts)
    unjudged = [i for i in expected if not verdicts.get(i)]
    counts = {v: sum(1 for x in verdicts.values() if x == v) for v in ("correct", "wrong", "unclear")}
    judged = counts["correct"] + counts["wrong"]
    print(f"judged {judged + counts['unclear']}/{len(expected)} · correct {counts['correct']} · "
          f"wrong {counts['wrong']} · can't tell {counts['unclear']}")
    if unjudged:
        print(f"⚠  {len(unjudged)} items not judged yet")
    if judged:
        lo, hi = wilson_ci(counts["wrong"], judged)
        print(f"label error rate = {counts['wrong'] / judged:.1%}  (95% CI {lo:.1%}–{hi:.1%}, "
              f"n = {judged} decidable items)")
    for i, v in res.get("verdicts", {}).items():
        if v.get("verdict") in ("wrong", "unclear"):
            print(f"   {v['verdict']:<7} {i[:8]}  {v.get('note', '')}")
    out = ids_file.parent / "label_audit_summary.json"
    out.write_text(json.dumps({"counts": counts, "n_expected": len(expected),
                               "unjudged": unjudged, "verdicts": res.get("verdicts", {})}, indent=2))
    print(f"→ {out}")


def main() -> None:
    p = base_argparser("E4.2 Task 2 — reward/label checks and human label audit "
                       "(put --set last: it takes all following KEY=VALUE words)")
    p.add_argument("cmd", choices=["reference-check", "make-page", "summarize"])
    p.add_argument("results", nargs="?", help="summarize: label_audit_results.json from the page")
    p.add_argument("--n", type=int, default=50, help="make-page: number of test items")
    p.add_argument("--seed", type=int, default=0, help="make-page: sampling seed")
    p.add_argument("--images", default=None, help="make-page: image root (default: sft.local_image_dir)")
    args = p.parse_args()
    cfg = load_config(args.config, overrides=args.set or [])

    if args.cmd == "reference-check":
        sys.exit(0 if reference_check(cfg) else 1)
    if args.cmd == "make-page":
        make_page(cfg, args.n, args.seed, Path(args.images or cfg["sft"]["local_image_dir"]))
    if args.cmd == "summarize":
        if not args.results:
            p.error("summarize needs the path of label_audit_results.json")
        summarize(cfg, Path(args.results))


if __name__ == "__main__":
    main()
