#!/usr/bin/env python
"""汇总 outputs/eval/**/eval_info.json → results/evals_summary.{json,md}

目录约定: outputs/eval/<policy_tag>/<setting>/eval_info.json
其中 <setting> 可以是 "<suite>" 或分片形式 "<suite>@<lo>-<hi>"（由 eval_policy.sh 产生），
分片会按 suite 合并回一条记录（成功率 = 全部 episode 的加权平均）。
"""

import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = ROOT / "outputs" / "eval"
RESULTS = ROOT / "results"


def main():
    # (tag, suite) -> 累积
    acc: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"n_succ": 0, "n_ep": 0, "eval_s": 0.0, "per_task": {}, "shards": 0}
    )

    for f in sorted(EVAL_DIR.glob("*/*/eval_info.json")):
        tag, setting = f.parent.parent.name, f.parent.name
        if tag.startswith("_"):  # 冒烟/中检等临时目录
            continue
        suite = setting.split("@")[0]
        try:
            d = json.loads(f.read_text())
        except Exception as e:
            print(f"[warn] 解析失败 {f}: {e}")
            continue
        a = acc[(tag, suite)]
        a["shards"] += 1
        a["eval_s"] += d.get("overall", {}).get("eval_s", 0.0)
        for item in d.get("per_task", []):
            succ = item.get("metrics", {}).get("successes", [])
            if not succ:
                continue
            a["n_succ"] += sum(succ)
            a["n_ep"] += len(succ)
            a["per_task"][f"{item.get('task_group')}/{item.get('task_id')}"] = (
                100.0 * sum(succ) / len(succ)
            )

    rows = []
    for (tag, suite), a in sorted(acc.items()):
        rows.append({
            "policy_tag": tag,
            "suite": suite,
            "pc_success": 100.0 * a["n_succ"] / a["n_ep"] if a["n_ep"] else None,
            "n_episodes": a["n_ep"],
            "n_shards": a["shards"],
            "eval_s": round(a["eval_s"], 1),
            "per_task": dict(sorted(a["per_task"].items())),
        })

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "evals_summary.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))

    # 明细表
    lines = ["# 评测结果汇总\n", "| policy | suite | success% | n_eps | 分片 | 耗时(s) |", "|---|---|---|---|---|---|"]
    for r in rows:
        pc = f"{r['pc_success']:.1f}" if r["pc_success"] is not None else "-"
        lines.append(
            f"| {r['policy_tag']} | {r['suite']} | {pc} | {r['n_episodes']} | {r['n_shards']} | {r['eval_s']:.0f} |"
        )

    # 交叉表: 行=policy, 列=suite, 末列=4 suite 平均(官方协议口径)
    suite_order = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    by_tag: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows:
        if r["pc_success"] is not None:
            by_tag[r["policy_tag"]][r["suite"]] = r["pc_success"]
    lines += ["\n## 主表 (成功率 %)\n", "| policy | " + " | ".join(suite_order) + " | 平均 |",
              "|---" * (len(suite_order) + 2) + "|"]
    for tag, d in sorted(by_tag.items()):
        cells = [f"{d[s]:.1f}" if s in d else "-" for s in suite_order]
        vals = [d[s] for s in suite_order if s in d]
        avg = f"**{sum(vals) / len(vals):.2f}**" if len(vals) == len(suite_order) else "-"
        lines.append(f"| {tag} | " + " | ".join(cells) + f" | {avg} |")

    (RESULTS / "evals_summary.md").write_text("\n".join(lines) + "\n")
    print(f"共 {len(rows)} 条 (tag,suite) 记录 → results/evals_summary.md")
    for r in rows:
        pc = f"{r['pc_success']:.1f}" if r["pc_success"] is not None else "-"
        print(f"  {r['policy_tag']:28s} {r['suite']:16s} {pc:>6s}  (n={r['n_episodes']})")


if __name__ == "__main__":
    main()
