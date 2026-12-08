# Optimisation des prix e-commerce

Projet de data science sur la tarification d'une marketplace : mesurer comment la demande réagit au prix, chercher des prix qui augmentent le chiffre d'affaires, et mettre le résultat à disposition des Product Managers dans un dashboard.

## Résumé

**L'objectif initial n'est pas atteint, et ce projet documente pourquoi.** Le cahier des charges visait +15 % de chiffre d'affaires sans perte de volume, avec une simulation montrant au moins +10 %. Avec ces données et ces méthodes, le potentiel que je peux soutenir se situe à quelques pour cent : **+1,56 %** pour un plan prudent (produits dont l'élasticité est mesurée) et **+3,52 %** pour un plan large qui extrapole à tout le catalogue, selon le modèle log-linéaire, avec une forte incertitude. Les pistes supplémentaires testées (levier des frais de port, modèle XGBoost) n'ont pas amélioré ce résultat.

Je préfère un résultat négatif documenté, avec ses tests de robustesse, à un chiffre flatteur obtenu par un artefact de modèle. Plusieurs de mes tests ont d'ailleurs servi à écarter de faux gains (voir « Ce que j'ai écarté »).

## Problématique business

- **Question :** peut-on augmenter le CA d'une marketplace en ajustant les prix selon l'élasticité de la demande ?
- **Objectif du cahier des charges :** +15 % de CA sans perdre de volume ; critère de réussite : une simulation montrant +10 % de CA potentiel.
- **Livrables :** analyse exploratoire, modèle de demande (élasticité), optimisation des prix, dashboard interactif, tests A/B simulés.

## Données

- **Source :** [Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce) (Kaggle), chargé dans une base PostgreSQL hébergée sur Supabase.
- **Volume exploité :** 112 650 lignes d'articles vendus, dont 110 197 livrées (97,8 %), 74 catégories, du 15/09/2016 au 29/08/2018. L'année 2016 est presque vide ; les ventes croissent en 2017 avec un pic en novembre 2017.
- **Définition du CA :** somme des prix (`price`) des articles livrés. Les frais de port sont exclus : seul le prix est actionnable.
- **Taux de change :** API [Frankfurter](https://frankfurter.dev) (taux de référence de la BCE), utilisée uniquement pour **afficher** les montants du dashboard en euros ou en dollars. Les montants d'origine sont supposés en réaux brésiliens. La devise ne change aucun résultat.

## Démarche

| Étape | Notebook | Ce que fait le notebook |
|---|---|---|
| 0 | `00_setup_colab` | Environnement Colab, secrets, dépôt, arborescence, téléchargement Kaggle |
| 1 | `01_chargement_supabase` | Chargement des CSV dans Supabase (schéma `olist`), index, vérifications SQL |
| 2 | `02_eda` | Table d'analyse, qualité des données, prix, catégories, saisonnalité, avis |
| 3 | `03_modele_elasticite` | Élasticité par segment : régression log-log à effets fixes produit et mois |
| 4 | `04_optimisation_prix` | Optimisation `scipy.optimize`, frontière CA / volume, incertitude, test A/B simulé |
| 5 | `05_xgboost_fret` | Hypothèse des frais de port, modèle de demande XGBoost, comparaison des plans |
| 6 | `06_dashboard_streamlit` | Dashboard Streamlit pour les Product Managers |
| 7 | `07_finalisation` | Taux de change, README |

## Résultats principaux

| Question | Résultat |
|---|---|
| Élasticité-prix moyenne | **-0,74** (IC 95 % de -0,85 à -0,62) avec effets fixes, contre -0,025 pour une régression naïve : sans effets fixes, la croissance de la plateforme masque la réaction au prix |
| Élasticité par segment | 21 segments estimés ; 14 ont une élasticité négative avec un intervalle excluant 0 ; **1 seul nettement élastique** (`watches_gifts`, -1,48) ; 7 nettement inélastiques ; 13 indéterminés (l'intervalle contient -1) |
| Gain de CA (plan prudent / large, ±15 % de prix) | **+1,56 %** / **+3,52 %**, sans perte de volume (+0,33 % / +0,20 %) |
| Incertitude (plan prudent) | gain médian +1,59 %, entre +0,95 % et +2,23 % (5e à 95e percentile) ; probabilité d'atteindre +10 % : 0 % |
| Frontière CA / volume | plate : c'est la borne de ±15 % sur les prix qui limite le gain, pas la tolérance de volume |
| Test A/B simulé | puissance de détection de 3 à 8 %, au niveau des faux positifs : à cette échelle, le gain ne serait pas détectable |
| Frais de port comme levier | **non soutenu** : coefficient du fret nul ou légèrement positif, et une baisse de 10 % du fret fait baisser le volume prédit de 1,71 % |
| XGBoost | gain de 5,7 % seulement en erreur quadratique par rapport à une référence simple ; élasticités peu corrélées avec le modèle de référence (0,15) |

## Ce que j'ai écarté

- **Une fuite d'information dans XGBoost** (la part des États du mois révélait la quantité à prédire) : elle donnait une précision de 72 % et des élasticités écrasées. Corrigée, la précision tombe à 5,7 %.
- **Un double comptage dans l'optimiseur**, qui gonflait les gains affichés.
- **Un gain optimisé de +3,78 % qui disparaît hors échantillon** (+0,27 % sur des produits mis de côté) : il venait des erreurs du modèle.
- **Des plans dont le signe change selon le modèle** : je ne retiens un gain que si les modèles s'accordent.
- **L'objectif de +10 %** : il faudrait +61 % de CA sur le périmètre où l'élasticité est mesurée, qui ne pèse que 16 % du CA de la plateforme sur la période de test.

## Dashboard

Application Streamlit en sept onglets (synthèse, élasticités, simulateur de prix, frontière CA / volume, test A/B, frais de port, méthode et limites). Elle lit uniquement les fichiers de `reports/` et ne se connecte à aucune base.

- **Lien :** https://optimisation-prix-e-commerce-by-msja.streamlit.app/
- **Lancer en local :** `pip install -r app/requirements.txt` puis `streamlit run app/app.py`.

## Reproduire le projet

1. Créer un dépôt GitHub et un projet [Supabase](https://supabase.com) (chaîne de connexion « Session pooler »).
2. Dans Google Colab, créer quatre secrets avec l'accès notebook activé : `GITHUB_TOKEN`, `KAGGLE_USERNAME`, `KAGGLE_KEY`, `SUPABASE_DB_URL`.
3. Exécuter les notebooks dans l'ordre, de `00` à `07`. Chaque notebook reprend la session (secrets, dépôt, données) et pousse ses résultats sur GitHub.

Les données brutes ne sont pas versionnées : elles se retéléchargent depuis Kaggle.

## Structure du dépôt

```
notebooks/   les huit notebooks, un par étape
reports/     tableaux de résultats (CSV), figures et fichiers du dashboard
models/      modèle XGBoost de demande (xgb_demande.json)
app/         application Streamlit (app.py, requirements.txt)
docs/        cahier des charges initial
data/        données brutes et traitées (non versionnées)
```

## Stack

Python, pandas, numpy, matplotlib, scikit-learn, XGBoost, scipy (`scipy.optimize`), PostgreSQL (Supabase), SQLAlchemy, Streamlit, Plotly, Google Colab, Git.

## Limites

- Les élasticités ne sont mesurées que sur les produits vendus sur plusieurs mois avec des prix qui varient, une minorité du catalogue.
- Les mois sans vente ne sont pas observés, ce qui peut tirer les élasticités vers zéro.
- Les promotions peuvent gonfler l'élasticité en valeur absolue ; le fret varie surtout avec la destination des clients, ce qui empêche d'isoler son effet.
- Le jeu de données ne contient ni coûts, ni marges, ni historique de promotions, ni prix des concurrents : le projet optimise le CA, pas le profit.
- L'incertitude affichée ne couvre que le bruit d'estimation, pas les erreurs de modèle.

## Pistes pour aller plus loin

- Intégrer les coûts et les marges pour optimiser le profit plutôt que le CA.
- Disposer d'un historique de promotions pour séparer l'effet du prix de celui de la mise en avant.
- Mener une expérimentation réelle, par exemple par segment en alternant les prix dans le temps, plutôt qu'un test par produit.
- Élargir le périmètre d'estimation avec davantage d'historique par produit.

## Auteur

**Anderson SIMO**
- GitHub : [@Andyjr29](https://github.com/Andyjr29)
- LinkedIn : [Anderson SIMO](https://www.linkedin.com/in/anderson-simo-987b7a227/)

## Licence

MIT
