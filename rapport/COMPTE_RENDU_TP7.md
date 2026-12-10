# Compte Rendu Technique — TP7 : HousePrice AI (MLflow + DVC + Git)

**Projet :** `TP7_HousePrice_AI`  
**Expérience MLflow :** `HousePrice-AI`  
**Modèle enregistré :** `HousePriceRegressor` (alias `champion`)  
**Environnement :** Windows / Python 3.11.0 / MLflow 3.18.0 / DVC 3.67.1 / Git 2.51.0  

---

## 1. Contexte et objectifs

Le projet **HousePrice AI** porte sur l'estimation du prix de biens immobiliers au Maroc (`price_mad`, en dirhams marocains) à partir de caractéristiques structurelles et géographiques (`area_m2`, `bedrooms`, `bathrooms`, `age_years`, `distance_center_km`, `neighborhood`) sur un dataset synthétique de 600 observations (`data/raw/house_prices.csv`).

Les objectifs MLOps de ce TP7 sont :
- Mettre en place un environnement Python isolé et reproductible (`.venv`).
- Assurer le suivi des expériences, hyperparamètres, métriques et artefacts de modèles via **MLflow Tracking**.
- Comparer quatre configurations expérimentales et automatiser la promotion du meilleur modèle dans le **MLflow Model Registry** sous l'alias `champion`.
- Versionner les données et leur évolution simulée (+5 % sur les prix) avec **DVC** et **Git**, et valider la restauration d'une version antérieure.
- Orchestrer un pipeline reproductible via `dvc.yaml` et `dvc.lock`, et garantir la traçabilité complète **Run ID MLflow / MD5 Dataset / Commit Git**.

---

## 2. Environnement technique

Un environnement virtuel dédié `.venv` a été configuré à la racine du projet (`TP7_HousePrice_AI/`). Les versions vérifiées et épinglées dans `requirements.txt` sont :

| Composant / Paquet | Version vérifiée | Rôle |
|---|---|---|
| Python | `3.11.0` | Interpréteur du projet (`.venv`) |
| Git | `2.51.0.windows.2` | Versionnement du code, `.dvc`, `dvc.yaml`, `dvc.lock` |
| MLflow | `3.18.0` | Tracking serveur, artefacts et Model Registry |
| DVC | `3.67.1` | Versionnement des données et pipeline reproductible |
| pandas | `3.1.2` | Manipulation des données tabulaires |
| numpy | `2.4.6` | Calcul numérique |
| scikit-learn | `1.9.1` | Prétraitement (`ColumnTransformer`) et modèles |
| PyYAML | `6.0.4` | Lecture de `params.yaml` |
| joblib | `1.6.0` | Sérialisation locale (`models/model.joblib`) |
| skops | `0.16.0` | Sérialisation sécurisée MLflow (`skops_trusted_types`) |

Commandes de vérification exécutées :
```powershell
.\.venv\Scripts\python.exe --version   # Python 3.11.0
git --version                          # git version 2.51.0.windows.2
.\.venv\Scripts\mlflow.exe --version   # mlflow, version 3.18.0
.\.venv\Scripts\dvc.exe --version      # 3.67.1
```

---

## 3. Architecture du projet

```text
TP7_HousePrice_AI/
├── .dvc/                      # Configuration interne et cache local DVC
├── .venv/                     # Environnement virtuel Python (ignoré par Git)
├── data/
│   └── raw/
│       ├── .gitignore         # Ignore house_prices.csv dans Git
│       ├── house_prices.csv   # Dataset versionné par DVC (600 lignes + en-tête)
│       └── house_prices.csv.dvc
├── metrics/
│   └── metrics.json           # Métriques et Run ID MLflow du pipeline DVC
├── mlartifacts/               # Stockage local des artefacts MLflow (ignoré par Git)
├── models/
│   ├── .gitignore             # Ignore model.joblib dans Git
│   └── model.joblib           # Modèle entraîné par le pipeline DVC
├── rapport/
│   └── COMPTE_RENDU_TP7.md    # Présent compte rendu
├── src/
│   ├── modify_dataset.py      # Simulation de collecte (+5 % sur price_mad)
│   ├── register_champion.py   # Sélection et enregistrement du modèle champion
│   └── train.py               # Entraînement, évaluation et logging MLflow
├── .dvcignore
├── .gitignore                 # Exclut .venv/, mlruns/, mlflow.db, mlartifacts/, __pycache__/
├── dvc.lock                   # Empreintes exactes des dépendances, params et sorties
├── dvc.yaml                   # Définition de l'étape train
├── mlflow.db                  # Base SQLite du serveur MLflow (ignorée par Git)
├── params.yaml                # Hyperparamètres du pipeline
├── README.md
└── requirements.txt           # Dépendances épinglées
```

---

## 4. Configuration de MLflow

Le serveur MLflow est démarré localement avec persistance SQLite et stockage dédié des artefacts :

```powershell
.\.venv\Scripts\mlflow.exe server `
  --backend-store-uri sqlite:///mlflow.db `
  --default-artifact-root ./mlartifacts `
  --host 127.0.0.1 `
  --port 5000
```

- **Tracking URI :** `http://127.0.0.1:5000`
- **Backend Store :** `sqlite:///mlflow.db`
- **Artifact Root :** `./mlartifacts`
- **Expérience :** `HousePrice-AI` (ID `1`)

Le script `src/train.py` a été fiabilisé :
- Prise en charge UTF-8 des flux `stdout`/`stderr` sous Windows (`reconfigure`) pour éviter les erreurs `cp1252` avec l'affichage MLflow 3.18.0.
- Pipeline scikit-learn complet (`SimpleImputer` + `StandardScaler` sur les 5 variables numériques, `SimpleImputer` + `OneHotEncoder(handle_unknown="ignore")` sur `neighborhood`).
- Enregistrement des paramètres (`model_type`, `n_estimators`, `max_depth`, `random_state`, `test_size`, `dataset_rows`), métriques (`mae_mad`, `rmse_mad`, `r2`), tags de traçabilité (`project`, `dataset`, `dataset_md5`, `git_commit`) et du modèle (`houseprice_model`).
- Export JSON dans `metrics/metrics.json` et codes de sortie explicites en cas d'erreur (`2` pour configuration/données invalides, `3` pour erreur MLflow, `1` pour erreur inattendue).

> **[CAPTURE D'ÉCRAN À INSÉRER — Figure 1 : Interface MLflow (`http://127.0.0.1:5000`) montrant la liste des Runs de l'expérience `HousePrice-AI`]**

---

## 5. Comparaison des quatre expériences

Les quatre expériences prescrites par le TP ont été exécutées sur la version initiale du dataset (`test_size = 0.2`, `random_state = 42`, MD5 `56033209ca588e32bde6947e43ffcaae`) :

| Run | Nom MLflow | Run ID | Modèle | `n_estimators` | `max_depth` | `mae_mad` | `rmse_mad` | `r2` |
|---|---|---|---|---|---|---|---|---|
| Run 1 | `resilient-skink-198` | `d60ca32756a84b0f98c60373d2940100` | `random_forest` | 100 | 8 | 87 122.54 | 105 467.88 | 0.9796 |
| **Run 2** | **`efficient-goat-508`** | **`16b02d03babc4b48bf7397403cae29cc`** | **`linear`** | **—** | **—** | **67 834.38** | **86 989.54** | **0.9861** |
| Run 3 | `languid-vole-495` | `3698cb87a247476b98fe9141bec1f577` | `random_forest` | 50 | 4 | 104 198.10 | 125 556.95 | 0.9711 |
| Run 4 | `rare-robin-975` | `852e84239dfc46108498f4a5cff42717` | `random_forest` | 200 | 12 | 86 229.56 | 104 347.85 | 0.9801 |

**Analyse :**
- Contrairement à l'intuition courante voulant que les méthodes ensemblistes dominent systématiquement, la **régression linéaire (`linear`, Run 2)** surpasse nettement les trois forêts aléatoires sur ce jeu de données, avec un `rmse_mad` de **86 989.54 MAD** (soit ~17 358 MAD de moins que le meilleur Random Forest) et un `r2` de **0.9861**.
- Parmi les modèles Random Forest, l'augmentation de capacité (`50/4` → `100/8` → `200/12`) réduit progressivement l'erreur (`rmse_mad` passant de `125 556.95` à `104 347.85`), sans toutefois atteindre la précision du modèle linéaire sur des relations globalement linéaires entre surface, distance, quartier et prix.
- Conformément aux consignes, `params.yaml` a ensuite été restauré à sa configuration initiale (`random_forest`, `n_estimators: 100`, `max_depth: 8`).

> **[CAPTURE D'ÉCRAN À INSÉRER — Figure 2 : Comparaison visuelle des 4 Runs dans MLflow (tableau comparatif ou graphique `rmse_mad` / `r2`)]**

---

## 6. Choix du modèle champion

Le critère de sélection retenu est la minimisation du **`rmse_mad`** (erreur quadratique moyenne en dirhams, pénalisant davantage les écarts importants).

- **Modèle retenu :** Run 2 (`16b02d03babc4b48bf7397403cae29cc`, `efficient-goat-508`), modèle `LinearRegression` dans un pipeline avec `StandardScaler` et `OneHotEncoder`.
- **Justification quantitative :**
  - Plus faible `rmse_mad` : **86 989.54** (vs 104 347.85 pour le meilleur Random Forest).
  - Plus faible `mae_mad` : **67 834.38** (vs 86 229.56).
  - Plus fort coefficient de détermination `r2` : **0.9861** (vs 0.9801).

---

## 7. Model Registry

Le script `src/register_champion.py` automatise la recherche du meilleur Run terminé dans `HousePrice-AI`, son enregistrement dans le Model Registry sous le nom **`HousePriceRegressor`** et l'attribution de l'alias **`champion`**. Il a été rendu idempotent (réutilisation de la version existante si le même `run_id` est déjà enregistré) et testé par deux exécutions consécutives sans erreur :

- **Run ID champion :** `16b02d03babc4b48bf7397403cae29cc`
- **Modèle enregistré :** `HousePriceRegressor`
- **Version :** `1` (`status = READY`)
- **Alias attribué :** `champion -> version 1`
- **Vérification d'inférence :** Chargement réussi via `mlflow.pyfunc.load_model("models:/HousePriceRegressor@champion")` (prédiction test sur un bien de 120 m² à `Centre` : `1 612 847.21 MAD`).

> **[CAPTURE D'ÉCRAN À INSÉRER — Figure 3 : Page Model Registry de `HousePriceRegressor` montrant la Version 1 et l'alias `champion`]**

---

## 8. Versionnement DVC

1. **Initialisation :** `git init`, `dvc init`, création du `.gitignore` et suivi du dataset initial via `dvc add data/raw/house_prices.csv`.
2. **Version 1 (initiale) :**
   - Fichier `.dvc` : `md5: 56033209ca588e32bde6947e43ffcaae`, `size: 19077`.
   - Cache DVC : `.dvc/cache/files/md5/56/033209ca588e32bde6947e43ffcaae`.
   - Commit Git : `be978b9` (`Version 1 : configuration initiale et dataset v1`).
3. **Simulation d'une nouvelle collecte (+5 %) :**
   - Exécution de `python src/modify_dataset.py` (augmentation de 5 % de `price_mad` uniquement).
   - Détection par `dvc status` puis mise à jour via `dvc add data/raw/house_prices.csv`.
   - Nouvelle empreinte : `md5: 06c6e5112bb666f04143c96a8fe5339a`, `size: 19690`.
   - Premier prix passé de `2248977` à `2361426` (`2248977 * 1.05 = 2361425.85`).
   - Commit Git : `bd3f8d5` (`Version 2 : mise à jour du dataset`).

> **[CAPTURE D'ÉCRAN À INSÉRER — Figure 4 : Sortie terminal de `git log --oneline`, `dvc status` et du contenu de `.dvc/cache/files/md5/` montrant les deux empreintes]**

---

## 9. Restauration du dataset

La restauration de la version initiale a été testée réellement à partir de l'historique Git et du cache DVC :

```powershell
git checkout be978b9 -- data/raw/house_prices.csv.dvc
dvc checkout data/raw/house_prices.csv.dvc
```

**Vérifications observées après restauration de la v1 :**
- **MD5 du fichier restauré :** `56033209ca588e32bde6947e43ffcaae` (correspondance exacte avec la v1).
- **Premières lignes :**
  ```csv
  area_m2,bedrooms,bathrooms,age_years,distance_center_km,neighborhood,price_mad
  193,7,4,33,9.1,Sidi Maarouf,2248977
  68,3,1,27,9.6,Centre,811365
  39,1,1,35,1.4,Ain Sebaa,498511
  154,5,3,36,8.1,Maarif,1911670
  ```
- **Premier prix :** `2248977` (identique à la version initiale).

La version courante (v2) a ensuite été restaurée via `git checkout HEAD -- data/raw/house_prices.csv.dvc` suivi de `dvc checkout data/raw/house_prices.csv.dvc` (MD5 `06c6e5112bb666f04143c96a8fe5339a`, premier prix `2361426`).

---

## 10. Pipeline DVC

Le fichier `dvc.yaml` définit l'étape `train` (`cmd: python src/train.py`) avec ses dépendances (`data/raw/house_prices.csv`, `src/train.py`), paramètres (`model_type`, `n_estimators`, `max_depth`, `test_size`, `random_state`), sortie (`models/model.joblib`) et métriques (`metrics/metrics.json` avec `cache: false`).

1. **Première exécution (`dvc repro`) :** Exécution de `src/train.py` sur le dataset v2, génération de `dvc.lock` et `models/.gitignore` (Run ID `9dc9ee629bb3411883a7b1f165432cfc`, `rmse_mad = 110741.3`, `r2 = 0.9796`).
2. **Graphe (`dvc dag`) :** `data\raw\house_prices.csv.dvc` → `train`.
3. **Deuxième exécution (`dvc repro`) :** Aucun changement détecté (`Stage 'train' didn't change, skipping`), `dvc status` confirme `Data and pipelines are up to date.`.
4. **Test de sensibilité aux paramètres (`n_estimators: 150`) :**
   - `dvc status` détecte `params.yaml: modified: n_estimators`.
   - `dvc repro` relance automatiquement l'entraînement (Run ID `4fc4874b419a4dc7b28d5531bfd28cba`, `rmse_mad = 110916.4`).
   - `dvc params diff` affiche `n_estimators: 100 -> 150`.
   - `dvc metrics show` affiche les métriques mises à jour.
5. **Restauration finale (`n_estimators: 100`) :** `dvc repro` restaure les sorties depuis le cache DVC (`Stage 'train' is cached - skipping run, checking out outputs`) et maintient `dvc.lock` synchronisé avec le commit Git `8b4d1c0`.

> **[CAPTURE D'ÉCRAN À INSÉRER — Figure 5 : Sortie terminal de `dvc dag`, `dvc params diff` et `dvc metrics show`]**

---

## 11. Traçabilité des expériences

La traçabilité complète relie chaque exécution MLflow (`metrics/metrics.json` et tags MLflow `dataset_md5` / `git_commit`), l'état des données (`dvc.lock` / `.dvc`) et l'historique Git :

| Contexte | Run ID MLflow | Empreinte MD5 du dataset | Commit Git |
|---|---|---|---|
| Expérimentations initiales v1 (Run 2 Champion `linear`) | `16b02d03babc4b48bf7397403cae29cc` | `56033209ca588e32bde6947e43ffcaae` | `be978b9` (`Version 1 : configuration initiale et dataset v1`, commit créé juste après les 4 runs) |
| Pipeline DVC v2 (`n_estimators=100`, `max_depth=8`) | `9dc9ee629bb3411883a7b1f165432cfc` | `06c6e5112bb666f04143c96a8fe5339a` | `bd3f8d5` (`Version 2 : mise à jour du dataset`) |
| Pipeline DVC v2 (`n_estimators=150`, test params) | `4fc4874b419a4dc7b28d5531bfd28cba` | `06c6e5112bb666f04143c96a8fe5339a` | `8b4d1c0` (`Pipeline DVC : ajout de dvc.lock et métriques initiales v2`) |

---

## 12. Difficultés rencontrées et solutions

1. **Instabilité réseau vers `files.pythonhosted.org` lors de la création de `.venv` :**
   - *Symptôme :* Timeouts HTTP répétés sur les téléchargements PyPI via `pip` et `uv`.
   - *Solution :* Utilisation de `uv` avec augmentation de `UV_HTTP_TIMEOUT`, limitation de la concurrence (`UV_CONCURRENT_DOWNLOADS=2`) et exploitation d'un miroir PyPI (`mirrors.aliyun.com`) puis du cache local pour installer l'ensemble des dépendances dans `.venv`.
2. **Erreur d'encodage `cp1252` sous Windows avec MLflow 3.18.0 :**
   - *Symptôme :* `UnicodeEncodeError: 'charmap' codec can't encode character '\U0001f3c3'` à la fermeture du bloc `with mlflow.start_run()` lorsque MLflow affiche les URLs avec emojis dans la console Windows.
   - *Solution :* Reconfiguration explicite de `sys.stdout` et `sys.stderr` en `utf-8` (`errors="replace"`) dans `src/train.py` et `src/register_champion.py`, puis suppression du run avorté initial.
3. **Résolution des modèles dans MLflow 3.18.0 (`name=` vs `artifact_path=`) :**
   - *Symptôme :* Avec `mlflow.sklearn.log_model(..., name="houseprice_model")`, MLflow 3 enregistre un `LoggedModel` (`models:/m-...`) plutôt qu'un artefact de run classique.
   - *Solution :* Vérification réelle de `mlflow.register_model(f"runs:/{run_id}/houseprice_model", "HousePriceRegressor")` qui résout automatiquement vers le `LoggedModel` correspondant, et ajout d'une vérification d'idempotence dans `src/register_champion.py` pour éviter de dupliquer les versions lors de réexécutions.

---

## 13. Conclusion

L'ensemble du workflow MLOps demandé dans le TP7 est opérationnel et vérifié de bout en bout :
- **MLflow** centralise les 4 expériences comparatives, le suivi des hyperparamètres/métriques/tags et la gouvernance du modèle champion (`HousePriceRegressor@champion`, `LinearRegression`, `rmse_mad = 86 989.54`, `r2 = 0.9861`).
- **DVC + Git** assurent le versionnement reproductible des données (v1 et v2, restauration vérifiée au bit près) et l'orchestration intelligente du pipeline d'entraînement via `dvc.yaml` et `dvc.lock`.
- La traçabilité complète **Run ID ↔ MD5 ↔ Commit Git** est garantie à la fois dans les fichiers de sortie (`metrics/metrics.json`, `dvc.lock`) et dans les tags MLflow.
