"""La seule brique d'IA générative : traduire une question en scénario.

Partage des rôles :
  - le modèle de langage (Qwen 2.5 3B, local) remplit un formulaire fermé ;
  - le code refuse tout nombre et tout rayon absents de la question ;
  - le moteur calcule, et le code écrit la réponse.
Une première version laissait le modèle rédiger la réponse, en vérifiant que chaque nombre existait dans les
résultats. Cela ne suffit pas : il a écrit « une baisse de 5,1 % » pour des ventes qui montaient de 5,1 %.
"""
import json
import os
import re

from .config import ROOT
from .scenario import Scenario

MODEL = os.environ.get("LLM_PATH", str(ROOT / "models" / "qwen2.5-3b-instruct-q4_k_m.gguf"))

NUM = {"type": ["number", "null"]}
SCHEMA = {
    "type": "object",
    "properties": {
        "intent": {"type": "string", "enum": ["scenario", "autre"]},
        "target": {"type": "string"},
        "price_pct": NUM, "demand_pct": NUM, "budget_pct": NUM, "margin": NUM, "order_line": NUM,
    },
    "required": ["intent", "target", "price_pct", "demand_pct", "budget_pct", "margin", "order_line"],
}

SYSTEM = """Tu remplis un formulaire JSON à partir de la question d'un responsable de magasin.
Champs :
- intent : "scenario" si la question demande l'effet d'un changement sur les ventes ou les commandes, sinon "autre".
- target : un code produit (ex. FOODS_3_090), un code rayon (FOODS_1, FOODS_2, FOODS_3, HOBBIES_1, HOBBIES_2, HOUSEHOLD_1, HOUSEHOLD_2), une famille (FOODS = alimentaire, HOBBIES = loisirs, HOUSEHOLD = maison/entretien) ou ALL pour tout le magasin.
- price_pct : variation du prix en %, négative pour une baisse.
- demand_pct : variation de la demande ou de l'affluence en %, hors effet du prix.
- budget_pct : variation du budget d'achat en %.
- margin : marge brute en %, si la question en donne une.
- order_line : coût fixe d'une ligne de commande en dollars, si la question en donne un.
Mets null pour tout ce qui n'est pas dit. N'invente aucun nombre. « Moitié » vaut 50, « doubler » vaut 100, « un quart » vaut 25."""

SHOTS = [
    ("Et si je baisse le prix de 10 % sur FOODS_3 ?",
     dict(intent="scenario", target="FOODS_3", price_pct=-10, demand_pct=None, budget_pct=None, margin=None, order_line=None)),
    ("Que commander si l'affluence monte d'un quart et que mon budget d'achat est amputé de 15 % ?",
     dict(intent="scenario", target="ALL", price_pct=None, demand_pct=25, budget_pct=-15, margin=None, order_line=None)),
    ("Quel temps fera-t-il demain ?",
     dict(intent="autre", target="ALL", price_pct=None, demand_pct=None, budget_pct=None, margin=None, order_line=None)),
]

def to_scenario(d):
    """Formulaire -> scénario, ou None si la question n'en est pas un."""
    n = {k: d.get(k) for k in ("price_pct", "demand_pct", "budget_pct", "margin", "order_line")}
    if d.get("intent") != "scenario" or all(v is None for v in n.values()):
        return None
    return Scenario(target=(d.get("target") or "ALL").strip().upper().replace(" ", "_"),
                    price_pct=n["price_pct"] or 0.0, demand_pct=n["demand_pct"] or 0.0,
                    budget_pct=n["budget_pct"] or 0.0, margin=n["margin"], order_line=n["order_line"])


def rules_parse(text):
    """Repère sans IA : des expressions régulières. Sert de comparaison et de secours."""
    t = text.lower().replace("−", "-").replace(",", ".")
    m = re.search(r"\b(foods|hobbies|household)(_\d(_\d{3})?)?\b", t)
    target = m.group(0).upper() if m else next(
        (v for k, v in {"alimentaire": "FOODS", "loisir": "HOBBIES", "maison": "HOUSEHOLD", "entretien": "HOUSEHOLD"}.items()
         if k in t), "ALL")
    out = dict(intent="autre", target=target, price_pct=None, demand_pct=None, budget_pct=None, margin=None, order_line=None)
    for part in re.split(r"\bet\b|,|;", t):
        x = re.search(r"([+-]?\d+(?:\.\d+)?)\s*(%|pour ?cent|pourcent)", part)
        if not x:
            continue
        v = float(x.group(1))
        if re.search(r"baiss|rédui|dimin|moins|recul|chut|coup|remise|solde|promo", part):
            v = -abs(v)
        key = ("margin" if "marge" in part else "budget_pct" if "budget" in part else "price_pct"
               if re.search(r"prix|remise|promo|solde|tarif", part) else "demand_pct")
        out[key], out["intent"] = abs(v) if key == "margin" else v, "scenario"
    return out


CODE = re.compile(r"\b(?:foods|hobbies|household)[ _]\d(?:[ _]\d{3})?\b", re.I)
WORDS = {r"moiti|demi|divis\w* par deux": 50, r"doubl": 100, r"tripl": 200, r"quart": 25, r"\btiers\b": 33, r"dixi[eè]me": 10}


def allowed_numbers(question):
    """Nombres que la question contient, en chiffres ou en mots, plus la variation d'un « de 4 à 5 dollars »."""
    t = CODE.sub(" ", question).replace(",", ".")
    n = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", t)]
    out = set(n) | {v for w, v in WORDS.items() if re.search(w, t.lower())}
    out |= {abs(b / a - 1) * 100 for a, b in zip(n, n[1:]) if a}
    return out | {x / 100 for x in n if re.search(r"cents?\b|centimes?", t.lower())}


def check(form, question):
    """Le code relit le formulaire. Renvoie None si un nombre a été inventé : mieux vaut faire répéter."""
    codes = {c.upper().replace(" ", "_") for c in CODE.findall(question)}
    t = str(form.get("target", "ALL")).upper().replace(" ", "_")
    if len(codes) == 1:
        t = codes.pop()                            # le code écrit par l'utilisateur prime toujours
    elif "_" in t and t not in codes:
        t = rules_parse(question)["target"]        # rayon recopié d'un exemple
    ok = allowed_numbers(question)
    values = [form.get(k) for k in ("price_pct", "demand_pct", "budget_pct", "margin", "order_line")]
    if form.get("intent") == "scenario" and any(v and min((abs(abs(v) - x) for x in ok), default=9) > 0.6 for v in values):
        return None
    return {**form, "target": t}


def fr(x, d=0):
    return f"{x:,.{d}f}".replace(",", " ").replace(".", ",")


def describe(r):
    """La réponse, écrite par le code à partir des seuls résultats du moteur."""
    s, o = r["scenario"], r["order_units"]
    where = "Dans tout le magasin" if s["target"] == "ALL" else f"Pour {s['target']}"
    lines = []
    if s["price_pct"] or s["demand_pct"]:
        for k, name, unit in (("demand", "les ventes attendues", "articles"), ("margin", "la marge brute attendue", "dollars")):
            v = r[k]
            p = (v["after"] / v["before"] - 1) * 100
            verb = ("montent", "monte") if p >= 0 else ("baissent", "baisse")
            text = f"{name} {verb[k == 'margin']} de {fr(abs(p), 1)} %, de {fr(v['before'])} à {fr(v['after'])} {unit}"
            if v["range"][1] - v["range"][0] > 1:
                text += f" (entre {fr(v['range'][0])} et {fr(v['range'][1])} selon l'effet réel du prix)"
            lines.append(text)
        lines = [f"{where}, sur quatre semaines, {lines[0]}.", lines[1][0].upper() + lines[1][1:] + "."]
        if s["price_pct"]:
            lines.append("Ces ventes supposent un stock suffisant.")
    order = "ne change pas" if o["after"] == o["before"] else f"passe de {fr(o['before'])} à {fr(o['after'])} articles"
    lines.append(f"{where if not lines else 'Cette semaine'}, la commande {order}, pour {fr(r['spend']['after'])} dollars d'achats.")
    if s["budget_pct"] < 0:
        lines.append(f"Ce budget trop court cette semaine coûte environ {fr(r['extra_cost'])} dollars de plus "
                     "(ventes perdues, stock et commandes), si le budget redevient normal ensuite.")
    return " ".join(lines)


class Assistant:
    def __init__(self, engine, model_path=MODEL, threads=4):
        self.engine, self.llm = engine, None
        if os.path.exists(model_path):
            from llama_cpp import Llama
            self.llm = Llama(model_path, n_ctx=2048, n_threads=threads, verbose=False, seed=1)

    def parse(self, question):
        if self.llm is None:
            return rules_parse(question)
        msg = [{"role": "system", "content": SYSTEM}]
        for q, a in SHOTS:
            msg += [{"role": "user", "content": q}, {"role": "assistant", "content": json.dumps(a, ensure_ascii=False)}]
        msg.append({"role": "user", "content": question[:500]})
        r = self.llm.create_chat_completion(msg, temperature=0, max_tokens=160,
                                            response_format={"type": "json_object", "schema": SCHEMA})
        try:
            return check(json.loads(r["choices"][0]["message"]["content"]), question)
        except json.JSONDecodeError:
            return rules_parse(question)

    def ask(self, question):
        form = self.parse(question)
        if form is None:
            return dict(ok=False, message="Je ne suis pas sûr d'avoir compris les chiffres. Pouvez-vous reformuler, "
                                          "par exemple « prix de FOODS_3 : -10 % » ?")
        s = to_scenario(form)
        if s is None:
            return dict(ok=False, message="Je réponds aux questions du type « et si le prix de FOODS_3 baisse de 10 % ? ».")
        try:
            r = self.engine.run(s)
        except (KeyError, ValueError) as e:
            return dict(ok=False, message=str(e.args[0]), understood=form)
        return dict(ok=True, understood=form, result=r, message=describe(r))
