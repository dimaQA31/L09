"""calibrate_run.py: прогнати суддю N разів по ЗАПИСАНИХ відповідях і порахувати
самоузгодженість та узгодженість з інтервалом Вілсона.

Запуск у контейнері з кореня репозиторію (де лежать judge.py і sets/):
  docker compose run --rm --entrypoint python eval tools/calibrate_run.py l09_labels
  (JUDGE_MODEL у .env; необов'язково: RUNS=5, TEMP=0.7, GROUP_BY_DISPUTED=1)
  RESUME_FROM=reports/checkpoints/<file>.json продовжує перерваний прогін
  без повторення збережених оцінок; набір і параметри мають збігатися.

Чому не runner.py: для assertion "judge" ранер судить свіжу відповідь агента на `input`
і бере лише останній з runs. Тут судиться саме `answer_under_test`.
"""
import hashlib, json, os, sys, time
from collections import Counter
from datetime import datetime, timezone
from math import sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from judge import (judge, RUBRIC_VERSION, MAX_OUTPUT_TOKENS,
                   JUDGE_PROMPT_VERSION, JUDGE_PROMPT_HASH)  # noqa: E402


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h, h


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "l09_labels"
    path = ROOT / "sets" / f"{name}.jsonl"
    runs = int(os.environ.get("RUNS", "5"))
    temp = float(os.environ["TEMP"]) if os.environ.get("TEMP") else None
    model = os.environ.get("JUDGE_MODEL", "")
    if not model or model == "not-used":
        sys.exit("JUDGE_MODEL не задано (див. .env)")
    if not path.exists():
        sys.exit(f"Немає sets/{name}.jsonl. Це ваш розмічений набір: скопіюйте "
                 f"sets/{name}.lab.jsonl у sets/{name}.jsonl і поставте label кожному кейсу "
                 f"(крок 3 лабораторної), тоді запускайте скрипт.")
    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("//")]
    cases = [c for c in cases if c["additional_metadata"].get("assertion") == "judge"]
    missing = [c["id"] for c in cases if "label" not in c["additional_metadata"]]
    if missing:
        sys.exit(f"немає label (розмітьте набір до прогону судді): {missing}")

    signature = {"set": name,
                 "set_hash": hashlib.sha256(path.read_bytes()).hexdigest()[:12],
                 "judge_model": model, "temperature": temp, "runs": runs,
                 "rubric_version": RUBRIC_VERSION,
                 "judge_prompt_version": JUDGE_PROMPT_VERSION,
                 "judge_prompt_hash": JUDGE_PROMPT_HASH,
                 "max_output_tokens": (None if model.startswith("ollama:")
                                       or os.environ.get("JUDGE_BACKEND") == "ollama"
                                       else MAX_OUTPUT_TOKENS)}
    rep = ROOT / "reports"
    checkpoints = rep / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    resume = os.environ.get("RESUME_FROM")
    checkpoint = Path(resume) if resume else checkpoints / f"calibration-{name}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    saved = json.loads(checkpoint.read_text(encoding="utf-8")) if resume else {}
    if resume and saved.get("configuration") != signature:
        sys.exit("Checkpoint configuration does not match the set/model/run parameters")
    rows = saved.get("completed_cases", [])
    completed = {r["id"] for r in rows}
    partial = saved.get("current_case") or {}

    def save_progress(case_id, judgments):
        payload = {"configuration": signature, "completed_cases": rows,
                   "current_case": {"id": case_id, "judgments": judgments},
                   "updated_at": datetime.now(timezone.utc).isoformat()}
        staging = checkpoint.with_suffix(".tmp")
        staging.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        staging.replace(checkpoint)

    for c in cases:
        if c["id"] in completed:
            continue
        m = c["additional_metadata"]
        judgments = partial.get("judgments", []) if partial.get("id") == c["id"] else []
        vs = [r["verdict"] for r in judgments]
        quotes = [r["quote"] for r in judgments]
        save_progress(c["id"], judgments)
        for _ in range(len(judgments), runs):
            r = judge(c["input"], c["answer_under_test"], m["rubric"], model, temp)
            vs.append(r["verdict"]); quotes.append(r["quote"])
            judgments.append(r)
            save_progress(c["id"], judgments)
        major = Counter(vs).most_common(1)[0][0]
        rows.append({"id": c["id"], "label": m["label"], "disputed": bool(m.get("disputed")),
                     "verdicts": vs, "majority": major, "stable": len(set(vs)) == 1,
                     "agree": major == m["label"], "quote_sample": quotes[0],
                     "judgments": judgments})
        save_progress(None, [])
        print(f'{c["id"]:<8} мітка {m["label"]:<4} вердикти {"".join(v[0] for v in vs)}'
              f'  більшість {major:<4} {"збіг" if major == m["label"] else "РОЗБІГ"}'
              f'{"" if len(set(vs)) == 1 else "  (нестабільний)"}')

    n = len(rows)
    stable = sum(r["stable"] for r in rows)
    agree = sum(r["agree"] for r in rows)
    _, slo, shi, sh = wilson(stable, n)
    print(f"\nсамоузгодженість: {stable} з {n}, 95 % інтервал {slo:.2f}–{shi:.2f}  →  ±{sh:.2f}")
    p, lo, hi, h = wilson(agree, n)
    print(f"узгодженість:     {agree} з {n} = {p:.2f}, 95 % інтервал {lo:.2f}–{hi:.2f}  →  ±{h:.2f}")
    groups = {}
    for r in rows:
        g = "спірні" if r["disputed"] else ("очевидні " + r["label"])
        groups.setdefault(g, [0, 0]); groups[g][1] += 1; groups[g][0] += r["agree"]
    for g, (k, t) in sorted(groups.items()):
        print(f"  {g:<16} збіглося {k} з {t}")

    out = {**signature,
           "ran_at": datetime.now(timezone.utc).isoformat(),
           "self_consistency": [stable, n], "agreement": [agree, n],
           "self_consistency_wilson": [round(slo, 3), round(shi, 3)],
           "agreement_wilson": [round(lo, 3), round(hi, 3)],
           "groups": groups, "cases": rows}
    f = rep / f"calibration-{name}-{time.strftime('%Y%m%dT%H%M%S')}.json"
    f.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("звіт:", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
