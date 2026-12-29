"""Note la lecture des questions : python -m tools.eval_assistant dev|test|test2"""
import json
import sys
import time

import pandas as pd

from src.assistant import Assistant, rules_parse, to_scenario
from src.config import REPORTS

from . import questions

FIELDS = ["price_pct", "demand_pct", "budget_pct", "margin", "order_line"]


def right(form, want):
    if form is None:                           # le code a refusé un nombre inventé et demande de reformuler
        return want.get("intent") == "autre"
    intent = want.get("intent", "scenario")
    empty = all(form.get(f) in (None, 0) for f in FIELDS)
    if intent == "autre":                      # refuser = dire « autre », ou ne remplir aucun champ
        return form["intent"] == "autre" or empty
    same = all(abs((form.get(f) or 0) - (want.get(f) or 0)) < 1e-6 for f in FIELDS)
    return form["intent"] == "scenario" and same and form["target"].upper().replace(" ", "_") == want["target"]


if __name__ == "__main__":
    split = sys.argv[1]
    a, rows = Assistant(engine=None, threads=int(sys.argv[2]) if len(sys.argv) > 2 else 4), []
    for text, want in getattr(questions, split.upper()):
        t = time.time()
        form = a.parse(text)
        dt = time.time() - t
        rr = rules_parse(text)
        rows.append(dict(question=text, expected=json.dumps(want, ensure_ascii=False), llm=json.dumps(form, ensure_ascii=False),
                         llm_ok=right(form, want), asks_again=form is None, runs=form is not None and to_scenario(form) is not None, rules_ok=right(rr, want), seconds=round(dt, 1)))
    d = pd.DataFrame(rows)
    d.to_csv(REPORTS / "tables" / f"assistant_{split}.csv", index=False)
    print(d[["llm_ok", "rules_ok"]].sum().to_dict(), "sur", len(d), "| s/question", d.seconds.mean(),
          "| calculs lancés à tort :", int((~d.llm_ok & d.runs).sum()))
    print(d[~d.llm_ok][["question", "llm"]].to_string())
