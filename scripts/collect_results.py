#!/usr/bin/env python
"""汇总 outputs/eval/**/eval_info.json → results/evals_summary.{json,md}

目录约定: outputs/eval/<policy_tag>/<suite_or_setting>/eval_info.json
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "outputs" / "eval"
RESULTS = ROOT / "results"


def main():
    rows = []
    for f in sorted(EVAL_DIR.glob("*/*/eval_info.json")):
        tag, setting = f.parent.parent.name, f.parent.name
        try:
            d = json.loads(f.read_text())
        except Exception as e:
            print(f"[warn] 解析失败 {f}: {e}")
            continue
        o = d.get("overall", {})
        per_task = {}
        for item in d.get("per_task", []):
            m = item.get("metrics", {})
            succ = m.get("successes", [])
            per_task[f"{item.get('task_group')}/{item.get('task_id')}"] = (
                100.0 * sum(succ) / len(succ) if succ else None
            )
        rows.append({
            "policy_tag": tag,
            "setting": setting,
            "pc_success": o.get("pc_success"),
            "n_episodes": o.get("n_episodes"),
            "eval_s": round(o.get("eval_s", 0), 1),
            "per_task": per_task,
        })

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evals_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    lines = ["# 评测结果汇总\n", "| policy | setting | success% | n_eps | 耗时(s) |", "|---|---|---|---|---|"]
    for r in rows:
        pc = f"{r['pc_success']:.1f}" if r["pc_success"] is not None else "-"
        lines.append(f"| {r['policy_tag']} | {r['setting']} | {pc} | {r['n_episodes']} | {r['eval_s']} |")
    (RESULTS / "evals_summary.md").write_text("\n".join(lines) + "\n")
    print(f"共 {len(rows)} 条评测记录 → results/evals_summary.md")
    for r in rows:
        print(f"  {r['policy_tag']:32s} {r['setting']:20s} {r['pc_success']}")


if __name__ == "__main__":
    main()
