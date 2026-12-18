# Axemeca Industrie

## Participants

| Prénom et nom | Identifiant GitHub | Contribution |
|---|---|---|

| Bertina DONFACK KENGUE | https://github.com/Dan-Joyce | Git, DVC et préparation des données |


| À compléter | À compléter | Entraînement, MLflow et registre de modèles |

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