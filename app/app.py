"""Dashboard Streamlit : optimisation des prix e-commerce.

Outil d'aide à la décision pour les Product Managers. Toutes les données viennent des fichiers
du dossier reports/ produits par les notebooks du projet. L'app ne se connecte à aucune base.
"""
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Optimisation des prix e-commerce", layout="wide")

DEPOT = "https://github.com/Andyjr29/optimisation-prix-e-commerce"


def trouver_racine():
    candidats = []
    try:
        candidats.append(Path(__file__).resolve().parents[1])
    except NameError:
        pass
    candidats += [Path.cwd(), Path.cwd().parent]
    for c in candidats:
        if (c / "reports").is_dir():
            return c
    return candidats[0]


RAPPORTS = trouver_racine() / "reports"


@st.cache_data
def lire_csv(nom, **kw):
    chemin = RAPPORTS / nom
    return pd.read_csv(chemin, **kw) if chemin.exists() else None


@st.cache_data
def lire_json(nom):
    chemin = RAPPORTS / nom
    return json.loads(chemin.read_text()) if chemin.exists() else None


def pct(x, signe=True):
    return f"{x * 100:+.2f} %" if signe else f"{x * 100:.1f} %"


def statut(bas, haut):
    if haut < -1:
        return "Nettement élastique"
    if bas > -1 and haut < 0:
        return "Nettement inélastique"
    if bas > -1:
        return "Inélastique probable (IC contient 0)"
    return "Indéterminé (IC contient -1)"


# ---------------------------------------------------------------- données
elast = lire_csv("elasticites_par_segment.csv")
base = lire_csv("dashboard_base_segments.csv")
meta = lire_json("dashboard_meta.json") or {}

manquants = [n for n, d in [("elasticites_par_segment.csv", elast), ("dashboard_base_segments.csv", base)] if d is None]
if manquants:
    st.error("Fichiers indispensables absents du dossier reports/ : " + ", ".join(manquants)
             + ". Il faut exécuter les notebooks 03 et 06, puis pousser les résultats sur GitHub.")
    st.stop()

elast = elast.set_index("segment")
base = base.set_index("segment")
SEGMENTS = [s for s in elast.index if s in base.index]
elast = elast.loc[SEGMENTS].copy()
base = base.loc[SEGMENTS].copy()
elast["statut"] = [statut(b, h) for b, h in zip(elast["ic95_bas"], elast["ic95_haut"])]

devises = lire_json("dashboard_devises.json") or {"BRL": 1.0}
CODES = [c for c in ["BRL", "EUR", "USD"] if c in devises]
if len(CODES) > 1:
    DEVISE = st.sidebar.selectbox("Devise d'affichage des montants", CODES)
    st.sidebar.caption("La devise ne change que l'affichage des montants. Les pourcentages et les conclusions "
                       "restent identiques. Montants d'origine supposés en réaux brésiliens (BRL). "
                       f"Taux : {devises.get('source', 'non précisé')}, moyenne mensuelle pondérée par le CA.")
else:
    DEVISE = "BRL"
FACT = float(devises.get(DEVISE, 1.0))


def montant(x):
    return f"{x * FACT:,.0f} {DEVISE}".replace(",", " ")


plan4 = lire_csv("plan_prix_par_segment.csv", index_col="segment")
frontiere = lire_csv("frontiere_ca_volume.csv")
sim_ab = lire_csv("simulation_ab.csv")
cv_ab = lire_csv("dashboard_ab_cv.csv")
comp_plans = lire_csv("comparaison_plans_xgb.csv", index_col="plan")
xgb_vs_fe = lire_csv("elasticites_xgb_vs_etape3.csv", index_col="segment")
fret_fe = lire_csv("verif_hypothese_fret.csv", index_col=0)
fret_tr_fe = lire_csv("elasticite_par_tranche_fret_fe.csv")
fret_tr_xgb = lire_csv("elasticite_par_tranche_fret_xgb.csv")
fret_effet = lire_csv("effet_baisse_fret.csv")

R_REF = float(base["R0"].sum())
Q_REF = float(base["Q0"].sum())
PART_PERIMETRE = float(base["R0_panel"].sum() / R_REF)


def plan_robuste(borne):
    x = pd.Series(0.0, index=SEGMENTS)
    x[elast["ic95_haut"] < -1] = -borne
    x[(elast["ic95_bas"] > -1) & (elast["ic95_haut"] < 0)] = borne
    return x


def simuler(x, perimetre, n_tirages=4000, seed=7):
    """Effet d'un plan de prix x (une variation par segment) sous élasticité constante par segment."""
    x = np.asarray(x, dtype=float)
    if perimetre == "prudent":
        Q0, R0 = base["Q0_panel"].to_numpy(), base["R0_panel"].to_numpy()
    else:
        Q0, R0 = base["Q0"].to_numpy(), base["R0"].to_numpy()
    Qfix = base["Q0"].to_numpy() - Q0
    Rfix = base["R0"].to_numpy() - R0
    f = 1 + x

    def totaux(e):
        R = (R0 * f ** (1 + e) + Rfix).sum(axis=-1)
        Q = (Q0 * f ** e + Qfix).sum(axis=-1)
        return R / R_REF - 1, Q / Q_REF - 1

    e_hat = elast["elasticite"].to_numpy()
    se = elast["erreur_type"].fillna(0).to_numpy()
    rng = np.random.default_rng(seed)
    tirages = rng.normal(e_hat, se, size=(n_tirages, len(e_hat)))
    gain_c, vol_c = totaux(e_hat)
    gains, vols = totaux(tirages)
    return gain_c, vol_c, gains, vols, (R0 * f ** (1 + e_hat) - R0)


# ---------------------------------------------------------------- en-tête
st.title("Optimisation des prix e-commerce")
st.caption("Aide à la décision pour les Product Managers. Ce tableau de bord montre ce que les données permettent "
           "d'affirmer, et ce qu'elles ne permettent pas d'affirmer.")
if meta:
    st.caption(f"Période de référence : {meta.get('debut_base', '?')} à {meta.get('fin_base', '?')} "
               f"| Source : Brazilian E-Commerce Public Dataset (Olist), commandes livrées.")

onglets = st.tabs(["Synthèse", "Élasticités", "Simulateur de prix", "Frontière CA / volume",
                   "Test A/B", "Frais de port", "Méthode et limites"])

# ---------------------------------------------------------------- Synthèse
with onglets[0]:
    n_el = int((elast["statut"] == "Nettement élastique").sum())
    n_in = int((elast["statut"] == "Nettement inélastique").sum())
    n_ind = len(elast) - n_el - n_in

    x_rob = plan_robuste(0.15)
    g_c, v_c, gains, vols, _ = simuler(x_rob, "prudent")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("CA de référence (12 mois)", montant(R_REF))
    c2.metric("Part du CA où l'élasticité est mesurée", pct(PART_PERIMETRE, signe=False))
    c3.metric("Gain du plan robuste (±15 %)", pct(g_c),
              help="Estimation centrale, périmètre prudent, élasticité constante par segment.")
    c4.metric("Objectif +10 % de CA", "Atteint" if g_c >= 0.10 else "Non atteint",
              help="Estimation centrale du plan robuste, périmètre prudent.")

    st.subheader("Ce que les données permettent d'affirmer")
    st.markdown(
        f"- **{len(elast)} segments** ont une élasticité-prix estimée (modèle à effets fixes produit et mois).\n"
        f"- **{n_el} segment(s) nettement élastique(s)** (intervalle de confiance entièrement sous -1) : baisser le prix y augmente le CA.\n"
        f"- **{n_in} segment(s) nettement inélastique(s)** (intervalle entre -1 et 0) : monter le prix y augmente le CA, au prix d'une baisse de volume.\n"
        f"- **{n_ind} segment(s)** restent indéterminés : les données ne permettent pas de trancher.\n"
        f"- Le plan robuste (±15 %) donne, avec l'incertitude sur les élasticités, un gain de CA de la plateforme "
        f"entre {pct(np.percentile(gains, 5))} et {pct(np.percentile(gains, 95))} (5e à 95e percentile), "
        f"pour une variation de volume entre {pct(np.percentile(vols, 5))} et {pct(np.percentile(vols, 95))}."
    )

    st.subheader("Ce que les données ne permettent pas d'affirmer")
    st.markdown(
        "- **Un gain de +10 % ou +15 % de CA** : aucun des plans testés ne s'en approche. Le potentiel soutenable se situe à quelques pour cent.\n"
        "- **Un levier par les frais de port** : l'hypothèse n'est pas soutenue (voir l'onglet Frais de port).\n"
        "- **La rentabilité** : le jeu de données ne contient ni coûts ni marges. Seul le CA (somme des prix, hors frais de port) est mesuré.\n"
        "- **Un avantage de XGBoost** sur le modèle à effets fixes : ses élasticités contredisent celles du modèle de référence."
    )

    if comp_plans is not None:
        st.subheader("Un même plan, trois modèles : les résultats ne s'accordent pas")
        cols = [c for c in ["gain_CA_plateforme_xgb", "gain_CA_plateforme_loglog", "gain_CA_plateforme_tranche"] if c in comp_plans.columns]
        tab = (comp_plans[cols] * 100).round(2)
        tab.columns = [c.replace("gain_CA_plateforme_", "Modèle ") for c in cols]
        st.caption("Gain de CA de la plateforme (en %) sur avril-août 2018, mesuré par chaque modèle. "
                   "Quand le signe change d'un modèle à l'autre, le gain n'est pas démontré.")
        st.dataframe(tab)

# ---------------------------------------------------------------- Élasticités
with onglets[1]:
    st.subheader("Élasticité-prix par segment")
    st.markdown("L'élasticité dit de combien (en %) la quantité varie quand le prix augmente de 1 %. "
                "**Sous -1** : la demande est élastique, baisser le prix augmente le CA. **Entre -1 et 0** : "
                "elle est inélastique, monter le prix augmente le CA. Les barres montrent l'intervalle de confiance à 95 % : "
                "plus elles sont larges, moins l'estimation est précise.")
    choix = st.multiselect("Statuts affichés", sorted(elast["statut"].unique()), default=sorted(elast["statut"].unique()))
    comparer = st.checkbox("Comparer avec l'élasticité implicite de XGBoost", value=False,
                           disabled=xgb_vs_fe is None)

    d = elast[elast["statut"].isin(choix)].sort_values("elasticite", ascending=False)
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["elasticite"], y=d.index, mode="markers", name="Effets fixes (référence)",
        error_x=dict(type="data", symmetric=False,
                     array=(d["ic95_haut"] - d["elasticite"]).to_numpy(),
                     arrayminus=(d["elasticite"] - d["ic95_bas"]).to_numpy())))
    if comparer and xgb_vs_fe is not None:
        x2 = xgb_vs_fe.reindex(d.index)["elasticite_xgboost"]
        fig.add_trace(go.Scatter(x=x2, y=d.index, mode="markers", name="XGBoost (implicite)",
                                 marker=dict(symbol="diamond")))
    fig.add_vline(x=-1, line_dash="dash", annotation_text="-1")
    fig.add_vline(x=0, line_color="grey")
    fig.update_layout(height=max(400, 28 * len(d) + 150), xaxis_title="Élasticité-prix",
                      yaxis=dict(autorange="reversed"), margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig)

    tab = d[["elasticite", "ic95_bas", "ic95_haut", "statut", "observations", "produits"]].copy()
    tab["CA de référence"] = (base["R0"].reindex(tab.index) * FACT).round(0)
    tab.columns = ["Élasticité", "IC bas", "IC haut", "Statut", "Observations", "Produits", f"CA de référence ({DEVISE})"]
    st.dataframe(tab.round(3))

# ---------------------------------------------------------------- Simulateur
with onglets[2]:
    st.subheader("Simulateur de plan de prix")
    st.markdown("Je choisis un plan, un périmètre et une variation maximale. Le simulateur applique les élasticités "
                "estimées et tire 4 000 jeux d'élasticités plausibles pour montrer l'incertitude. "
                "**Il suppose une élasticité constante** : au-delà de ±15 % de variation, il sort de la plage de prix observée.")

    col_a, col_b = st.columns(2)
    with col_a:
        options = ["Plan robuste", "Aucun changement", "Plan personnalisé"]
        if plan4 is not None:
            options.insert(1, "Plan de l'étape 4")
        preset = st.radio("Plan", options, horizontal=True)
        borne = st.slider("Variation de prix maximale (±, en %)", 5, 25, 15) / 100
    with col_b:
        lib_perim = st.radio("Périmètre d'action", ["Prudent : produits à élasticité mesurée",
                                                    "Large : tout le catalogue des segments (extrapolation)"])
        perimetre = "prudent" if lib_perim.startswith("Prudent") else "large"
        tolerance = st.slider("Perte de volume tolérée (%)", 0, 20, 5) / 100

    x0 = plan_robuste(borne)
    if preset == "Aucun changement":
        x_plan = pd.Series(0.0, index=SEGMENTS)
    elif preset == "Plan de l'étape 4" and plan4 is not None:
        colonne = "variation_prix_prudent" if perimetre == "prudent" else "variation_prix_large"
        if colonne not in plan4.columns:
            colonne = plan4.columns[plan4.columns.str.startswith("variation_prix")][0]
        x_plan = plan4[colonne].reindex(SEGMENTS).fillna(0.0)
    elif preset == "Plan personnalisé":
        editeur = pd.DataFrame({"variation_prix (%)": (x0 * 100).round(1)})
        with st.expander("Modifier les variations de prix par segment (en %)", expanded=True):
            edite = st.data_editor(editeur, key="editeur_plan")
        x_plan = (edite["variation_prix (%)"].astype(float) / 100).clip(-0.5, 0.5).reindex(SEGMENTS).fillna(0.0)
    else:
        x_plan = x0

    gain_c, vol_c, gains, vols, delta_ca_seg = simuler(x_plan, perimetre)
    hors_plage = int((x_plan.abs() > 0.15 + 1e-9).sum())

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Gain de CA (estimation centrale)", pct(gain_c))
    m2.metric("Variation de volume (centrale)", pct(vol_c))
    m3.metric("Probabilité de gain de CA > 0", pct(float((gains > 0).mean()), signe=False))
    m4.metric(f"Probabilité de respecter -{tolerance:.0%} de volume", pct(float((vols >= -tolerance).mean()), signe=False))
    m5.metric(f"Gain de CA en montant ({DEVISE})", montant(gain_c * R_REF))
    st.write(f"Intervalle 5e-95e percentile du gain de CA : **{pct(np.percentile(gains, 5))}** à "
             f"**{pct(np.percentile(gains, 95))}** | probabilité d'atteindre +10 % : "
             f"**{pct(float((gains >= 0.10).mean()), signe=False)}**")
    if hors_plage:
        st.warning(f"{hors_plage} segment(s) dépassent ±15 % : l'hypothèse d'élasticité constante y est peu fiable.")
    if perimetre == "large":
        st.warning("Le périmètre large applique des élasticités mesurées sur une partie des produits à toute la longue traîne : "
                   "c'est une hypothèse forte.")

    fig = go.Figure(go.Histogram(x=gains * 100, nbinsx=50))
    fig.add_vline(x=0, line_color="grey")
    fig.add_vline(x=gain_c * 100, line_dash="dash", annotation_text="centrale")
    fig.update_layout(height=320, xaxis_title="Gain de CA de la plateforme (%)", yaxis_title="Tirages",
                      margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig)

    detail = pd.DataFrame({"Variation de prix": (x_plan * 100).round(1),
                           "Élasticité": elast["elasticite"].round(2),
                           f"Gain de CA du segment (centrale, {DEVISE})": (delta_ca_seg * FACT).round(0)})
    st.dataframe(detail[detail["Variation de prix"] != 0])

# ---------------------------------------------------------------- Frontière
with onglets[3]:
    st.subheader("Frontière CA / volume")
    if frontiere is None:
        st.info("Fichier frontiere_ca_volume.csv absent (étape 4).")
    else:
        st.markdown("Pour chaque perte de volume tolérée, meilleur gain de CA atteignable par optimisation (`scipy.optimize`), "
                    "avec des variations de prix limitées à ±15 %.")
        fig = go.Figure()
        for nom, g in frontiere.groupby("plan"):
            fig.add_trace(go.Scatter(x=g["tolerance_volume"] * 100, y=g["gain_ca"] * 100, mode="lines+markers",
                                     name=f"Plan {nom}"))
        fig.add_hline(y=10, line_dash="dash", annotation_text="Objectif +10 %")
        fig.update_layout(xaxis_title="Perte de volume tolérée (%)", yaxis_title="Gain de CA atteignable (%)",
                          height=420, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig)
        st.markdown("**Lecture :** la courbe est plate. Tolérer plus de perte de volume ne rapporte rien de plus : "
                    "c'est la borne de ±15 % sur les prix qui limite le gain, pas le volume. Élargir les bornes "
                    "augmenterait le gain dans le modèle, mais en sortant de la plage de prix observée.")
        st.dataframe(frontiere.assign(gain_ca=(frontiere["gain_ca"] * 100).round(2),
                                      var_volume=(frontiere["var_volume"] * 100).round(2)))

# ---------------------------------------------------------------- Test A/B
with onglets[4]:
    st.subheader("Test A/B : combien de produits faut-il ?")
    st.markdown("Un test A/B compare un groupe de produits aux prix modifiés à un groupe témoin. "
                "Le calculateur ci-dessous estime la taille nécessaire pour détecter un gain donné.")
    if cv_ab is None:
        st.info("Fichier dashboard_ab_cv.csv absent (notebook 06).")
    else:
        c1, c2, c3 = st.columns(3)
        duree = c1.selectbox("Durée du test (mois)", sorted(cv_ab["duree_mois"].unique()), index=min(1, len(cv_ab) - 1))
        gain_vise = c2.slider("Gain de CA à détecter (par produit, en %)", 1.0, 20.0, 3.0, 0.5) / 100
        puissance = c3.select_slider("Puissance visée", options=[0.7, 0.8, 0.9], value=0.8)
        ligne = cv_ab[cv_ab["duree_mois"] == duree].iloc[0]
        loi = NormalDist()
        z = loi.inv_cdf(1 - 0.05 / 2) + loi.inv_cdf(puissance)
        cv = float(ligne["cv"])
        n_groupe = 2 * (z * cv / gain_vise) ** 2
        n_dispo = float(ligne["produits_perimetre"])
        delta_min = z * cv * np.sqrt(2 / (n_dispo / 2))

        k1, k2, k3 = st.columns(3)
        k1.metric("Produits nécessaires par groupe", f"{n_groupe:,.0f}".replace(",", " "))
        k2.metric("Produits disponibles (périmètre)", f"{n_dispo:,.0f}".replace(",", " "))
        k3.metric("Plus petit gain détectable avec ces produits", pct(delta_min, signe=False))
        if n_groupe * 2 > n_dispo:
            st.warning("Le nombre de produits nécessaires dépasse ce qui est disponible : un test classique par produit "
                       "ne pourrait pas détecter ce gain.")
        st.caption(f"Le CA par produit est très inégal (coefficient de variation de {cv:.1f} sur {duree} mois), "
                   "d'où des tailles de test élevées. Calcul par approximation normale, test bilatéral à 5 %.")

    if sim_ab is not None:
        st.markdown("**Simulation de l'étape 4** (ventes simulées, test de 3 mois, plan prudent) : la puissance de détection "
                    "reste au niveau du taux de faux positifs, donc le test ne détecterait pas le gain.")
        st.dataframe(sim_ab.round(3))
    st.markdown("**Pistes à explorer (non testées dans ce projet) :** tester par segment en alternant les prix dans le temps, "
                "allonger la durée, ou réserver le test aux produits les plus vendus.")

# ---------------------------------------------------------------- Frais de port
with onglets[5]:
    st.subheader("Hypothèse : baisser les frais de port augmente-t-il les ventes ?")
    st.markdown("**Verdict : hypothèse non soutenue par les données.** Les frais de port (`freight_value`) n'entrent pas dans le CA ; "
                "ils ont été testés comme levier possible.")
    if fret_fe is not None:
        st.markdown("**Régression à effets fixes** (log-quantité expliquée par le log-prix et le log du fret) :")
        st.dataframe(fret_fe.round(3))
        st.caption("Un coefficient du fret nul ou positif contredit l'idée qu'une baisse du fret fait monter les ventes. "
                   "Le fret varie surtout avec la destination des clients, ce qui rend son effet difficile à isoler.")
    if fret_effet is not None:
        st.markdown("**Effet prédit par XGBoost d'une baisse de 10 % des frais de port sur le volume (en %) :**")
        st.dataframe((fret_effet.set_index("groupe") * 100).round(2))
    if fret_tr_fe is not None or fret_tr_xgb is not None:
        st.markdown("**L'élasticité-prix change-t-elle avec le poids du fret dans le prix ?** Les deux méthodes ne s'accordent pas :")
        g1, g2 = st.columns(2)
        if fret_tr_fe is not None:
            g1.write("Effets fixes")
            g1.dataframe(fret_tr_fe.round(3))
        if fret_tr_xgb is not None:
            g2.write("XGBoost")
            g2.dataframe(fret_tr_xgb.round(3))

# ---------------------------------------------------------------- Méthode
with onglets[6]:
    st.subheader("Méthode, hypothèses et limites")
    st.markdown(
        "**Définition du CA :** somme des prix (`price`) des articles livrés. Les frais de port sont exclus.\n\n"
        "**Modèle d'élasticité :** régression log-log avec effets fixes produit et mois, estimée sur un panel produit × mois, "
        "erreurs-types regroupées par produit. Chaque segment est une catégorie de produit.\n\n"
        "**Optimisation :** `scipy.optimize` sous contrainte de volume et de bornes de prix.\n\n"
        "**Hypothèses du simulateur :** élasticité constante par segment, segments indépendants, base de référence de 12 mois.\n\n"
        "**Devises :** les montants d'origine sont supposés en réaux brésiliens. La conversion en euros ou en dollars utilise "
        "les taux de référence de la BCE via l'API Frankfurter (frankfurter.dev), en moyenne mensuelle pondérée par le CA. "
        "Elle ne change que l'affichage : aucun pourcentage ni aucune conclusion n'en dépend."
    )
    st.markdown("**Limites principales :**")
    st.markdown(
        "- Les élasticités ne sont mesurées que sur les produits vendus sur plusieurs mois avec des prix qui varient, une minorité du catalogue.\n"
        "- Les mois sans vente ne sont pas observés, ce qui peut tirer les élasticités vers zéro.\n"
        "- Les promotions peuvent gonfler l'élasticité en valeur absolue.\n"
        "- Aucun coût ni marge : le CA n'est pas le profit.\n"
        "- L'incertitude affichée ne couvre que le bruit d'estimation, pas les erreurs de modèle."
    )
    st.markdown(
        "**Notebooks du projet :** "
        f"[00 Setup]({DEPOT}/blob/main/notebooks/00_setup_colab.ipynb) · "
        f"[01 Chargement]({DEPOT}/blob/main/notebooks/01_chargement_supabase.ipynb) · "
        f"[02 EDA]({DEPOT}/blob/main/notebooks/02_eda.ipynb) · "
        f"[03 Élasticité]({DEPOT}/blob/main/notebooks/03_modele_elasticite.ipynb) · "
        f"[04 Optimisation]({DEPOT}/blob/main/notebooks/04_optimisation_prix.ipynb) · "
        f"[05 XGBoost et fret]({DEPOT}/blob/main/notebooks/05_xgboost_fret.ipynb) · "
        f"[06 Dashboard]({DEPOT}/blob/main/notebooks/06_dashboard_streamlit.ipynb) · "
        f"[07 Taux de change et README]({DEPOT}/blob/main/notebooks/07_finalisation.ipynb)"
    )
