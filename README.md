# ⚙️ Maintenance Prédictive Industrielle — Pipeline MLOps End-to-End

Ce projet met en œuvre une architecture **MLOps complète (CI / CD / CT)** pour prédire les pannes de machines industrielles à partir de capteurs physiques. L'infrastructure repose sur une approche hybride 100 % gratuite combinant entraînement automatisé en local et déploiement continu dans le cloud.

## Membres

- HERAULT Nicolas
- DONFACK KENGUE Bertina

## 📊 Jeu de données : AI4I 2020 Predictive Maintenance

Le projet utilise le dataset [AI4I 2020 Predictive Maintenance](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset) issu de l'**UCI Machine Learning Repository** (10 000 instances, aucune valeur manquante).

### Variables utilisées
* **Identifiants (exclus de l'entraînement) :** `UID`, `Product ID`
* **Features (Capteurs & Qualité) :**
  * `Type` : Variante de qualité du produit (`L` : Low 50%, `M` : Medium 30%, `H` : High 20%)
  * `Air temperature [K]` : Température de l'air ambiant (en Kelvin)
  * `Process temperature [K]` : Température du processus (en Kelvin)
  * `Rotational speed [rpm]` : Vitesse de rotation de l'outil (en tr/min)
  * `Torque [Nm]` : Couple mécanique (en Newton-mètres)
  * `Tool wear [min]` : Usure accumulée de l'outil (en minutes)
* **Cible (Target) :**
  * `Machine failure` : Variable binaire (`0` = fonctionnement normal, `1` = panne). 
  
  Note : les 5 sous-modes de panne (`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) sont retirés des target pour garder un model simple de prédictions

---

## 🏗️ Architecture MLOps & Stack Technique

```text
[Code Push (GitHub)] 
       │
       ▼
[GitHub Actions] ──► Déclenche le pipeline sur PC local (Self-Hosted Runner)
                           │
                           ├── 1. Récupère les données (DVC pull) ◄── [DagsHub Storage]
                           ├── 2. Exécute le pipeline (dvc.yaml)
                           ├── 3. Log métriques & modèle @champion ──► [DagsHub MLflow]
                           └── 4. Déclenche le /reload du model ──► [Render (API Docker)]
                                                                               │
[Utilisateur / Jury] ◄─────────────────────── Prédictions (/predict) ──────────┤
                                                                               │
[Grafana Cloud] ◄──────────────────────────── Métriques (/metrics) ────────────┘
```

* **Versioning Code & CI/CD/CT :** GitHub & **GitHub Actions** (avec *Self-Hosted Runner* local pour le Continuous Training).
* **Versioning Données & Pipeline :** **DVC** (`dvc.yaml`) connecté au stockage distant S3 de **DagsHub**.
* **Tracking & Model Registry :** **MLflow** hébergé sur **DagsHub** (promotion automatique du meilleur modèle sous l'alias `@champion`).
* **Inférence & Conteneurisation :** API REST **FastAPI** conteneurisée via **Docker** et déployée sur **Render**.
* **Monitoring & Observabilité :** **Prometheus** (`prometheus-fastapi-instrumentator`) et tableaux de bord temps réel sur **Grafana Cloud**.

---

## 📁 Structure du dépôt

```text
├── .github/workflows/       # Pipelines automatisés CI/CD/CT (GitHub Actions)
├── api/                     # Application de production (FastAPI + Dockerfile allégé)
│   ├── Dockerfile
│   ├── main.py
│   └── requirements-api.txt
├── data/                    # Données brutes et traitées suivies par DVC (.dvc)
├── monitoring/              # Export JSON du dashboard Grafana Cloud
├── src/                     # Scripts du pipeline ML (prepare.py, train.py, evaluate.py)
├── tests/                   # Tests unitaires exécutés en CI (pytest)
├── dvc.yaml                 # Définition des étapes du pipeline DVC
├── dvc.lock                 # Empreinte des versions de données et modèles
├── params.yaml              # Hyperparamètres centralisés
└── requirements-train.txt   # Dépendances complètes pour l'entraînement local
```

---

## Contribution Axemeca Industrie - jours 1 et 2

L’architecture présentée plus haut décrit la cible du projet. Pour ce premier
rendu, nous avons vérifié la préparation des données et le stockage DVC local
sur le poste de préparation.

## Contexte

Nous représentons l’équipe data d’Axemeca Industrie, une entreprise fictive
d’usinage. Nous cherchons à repérer les relevés associés à une défaillance
pour aider l’équipe maintenance à prioriser ses contrôles.

Nous utilisons le jeu [AI4I 2020 Predictive Maintenance](https://doi.org/10.24432/C5HS5C)
d’UCI, distribué sous licence CC BY 4.0. Il contient 10 000 observations
synthétiques, dont 339 défaillances. Notre cible est `Machine failure`.

## Versionnement et préparation

Nous versionnons `data/raw/ai4i2020.csv` avec DVC. Git conserve le fichier
`data/raw/ai4i2020.csv.dvc`, qui contient l’empreinte MD5
`f0adaa9c5e25366c6df1cc2684479871`. Nous avons vérifié l’envoi du CSV
vers un stockage DVC local sur le poste de préparation.

Sur l’autre poste, nous téléchargeons le même CSV depuis UCI,
le plaçons dans `data/raw/ai4i2020.csv` et vérifions son empreinte :

```powershell
Get-FileHash -LiteralPath 'data/raw/ai4i2020.csv' -Algorithm MD5
```

Dans `src/prepare.py`, nous sélectionnons les variables utiles et la cible :

```python
# Nous conservons les six variables d’entrée et la cible.
data = raw[[*FEATURES, TARGET]]
```

Avec l’environnement Python prêt, nous exécutons `python src/prepare.py`.

| Fichier généré | Observations | Défaillances |
|---|---:|---:|
| `data/processed/train.csv` | 6 000 | 255 |
| `data/processed/validation.csv` | 2 000 | 45 |
| `data/processed/test.csv` | 2 000 | 39 |

## Expériences MLflow et registre

Nous ajouterons les captures des runs, des métriques et de la version
du modèle associée à `@staging` après l’entraînement du binôme.