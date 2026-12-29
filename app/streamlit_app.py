"""streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assistant import Assistant, fr          # noqa: E402
from src.config import BASE_COSTS, STORE, TABLES      # noqa: E402
from src.scenario import Engine, Scenario        # noqa: E402

st.set_page_config("Moteur de décision des ventes", layout="wide")
engine = st.cache_resource(Engine)()


@st.cache_resource
def assistant():
    return Assistant(engine)


def show(r):
    c = st.columns(4)
    for col, (k, label, unit) in zip(c, [("demand", "Ventes attendues, 4 semaines", ""), ("revenue", "Chiffre d'affaires", " $"),
                                         ("margin", "Marge brute", " $")]):
        v = r[k]
        col.metric(label, fr(v["after"]) + unit, f"{(v['after'] / v['before'] - 1) * 100:+.1f} %".replace(".", ","))
        if v["range"][1] - v["range"][0] > 1:
            col.caption(f"Entre {fr(v['range'][0])} et {fr(v['range'][1])} selon l'incertitude sur l'effet du prix")
    o = r["order_units"]
    c[3].metric("Commande de la semaine", fr(o["after"]) + " articles", fr(o["after"] - o["before"]))
    c[3].caption(f"{fr(r['order_lines']['after'])} références commandées, {fr(r['spend']['after'])} $ d'achats")
    if not r["changes"]:
        return
    st.markdown("**Produits dont la commande change le plus**")
    st.dataframe(pd.DataFrame(r["changes"]).rename(columns=dict(item="Produit", stock="Stock disponible", before="Commande sans scénario",
                                                                after="Commande avec scénario")), hide_index=True)


st.title("Combien commander, à quel prix ?")
st.caption(f"Magasin {STORE} (données M5 de Walmart), commande décidée après la semaine du {engine.week}. "
           "Les coûts sont des hypothèses : M5 ne les contient pas.")
ask, manual, table, about = st.tabs(["Poser une question", "Régler un scénario", "Commandes de la semaine", "Fiabilité"])
with ask:
    q = st.text_input("Votre question", "Et si je baisse le prix de FOODS_3 de 10 % ?")
    if st.button("Calculer", type="primary"):
        with st.spinner("Lecture de la question puis calcul"):
            a = assistant().ask(q)
        if not a["ok"]:
            st.warning(a["message"])
        else:
            st.info(a["message"])
            s = a["result"]["scenario"]
            names = dict(target="produits", price_pct="prix (%)", demand_pct="demande (%)", budget_pct="budget (%)", margin="marge (%)",
                         order_line="coût par ligne ($)")
            st.caption("Compris : " + ", ".join(f"{names[k]} = {v}" for k, v in s.items() if v not in (None, 0.0)))
            show(a["result"])
with manual:
    c = st.columns(3)
    depts = sorted(set(engine.dept))
    target = c[0].selectbox("Rayon", ["ALL"] + depts)
    item = c[0].text_input("ou un produit précis", placeholder="FOODS_3_090")
    price = c[1].slider("Prix", -30, 30, 0, format="%d %%")
    demand = c[1].slider("Choc de demande", -50, 100, 0, format="%d %%")
    budget = c[2].slider("Budget d'achat (0 = sans limite)", -80, 50, 0, format="%d %%")
    margin = c[2].slider("Marge brute supposée", 5, 60, int(BASE_COSTS.margin * 100), format="%d %%")
    try:
        show(engine.run(Scenario(item or target, price, demand, budget, margin)))
    except KeyError as e:
        st.error(e.args[0])
with table:
    r = engine._solve(Scenario(), engine.mask("ALL"), 0)
    d = pd.DataFrame(dict(Produit=engine.items, Rayon=engine.dept, Prix=engine.price.round(2), Stock=engine.stock.astype(int),
                          Commande=r["q"].astype(int), Achat=r["spend"].round(2)))
    st.dataframe(d[d.Commande > 0].sort_values("Achat", ascending=False), hide_index=True, height=520)
with about:
    for name, title in [("decisions_test.csv", "Coût des décisions, année de test"), ("forecast_test.csv", "Qualité des prévisions"),
                        ("elasticity_specs.csv", "Effet du prix selon la méthode")]:
        if (TABLES / name).exists():
            st.markdown(f"**{title}**")
            st.dataframe(pd.read_csv(TABLES / name), hide_index=True)
