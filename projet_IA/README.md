# ECO VISION

Application web de détection et de classification de déchets par vision artificielle. Projet du cours « IA avancée » (ESITEC, L3 génie logiciel).

L'utilisateur importe une ou plusieurs photos. L'application localise les déchets (boîtes, catégories, confiance), donne le matériau dominant de l'image entière, enregistre l'analyse dans un historique et produit un rapport PDF.

Les 6 catégories : carton, verre, métal, papier, plastique, déchets divers.

## Fonctionnalités

- Détection d'objets avec YOLOv8 (jeu de données TACO), avec boîtes dessinées sur l'image et seuil de confiance réglable
- Classification de l'image entière avec YOLOv8-cls (jeu de données TrashNet)
- Traitement de plusieurs images d'un coup (20 au maximum par lot)
- Historique des analyses et statistiques (SQLite)
- Export d'un rapport PDF par analyse
- Messages d'erreur clairs (fichier invalide, image trop lourde, modèle absent, serveur injoignable)

## Prérequis

- Python 3.10 ou plus récent
- Git
- Environ 2 Go d'espace disque pour les dépendances (PyTorch est installé avec ultralytics)
- Les deux fichiers de poids `best.pt` et `classifier.pt` (voir la section Modèles)

## Installation

```bash
git clone https://github.com/Benimian/projet_IA_detecteur_de_dechet.git
cd projet_IA_detecteur_de_dechet/projet_IA
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Sous Windows, l'activation de l'environnement se fait avec :

```bash
.venv\Scripts\activate
```

## Modèles

Les fichiers de poids ne sont pas versionnés dans Git. Il faut les copier dans le dossier `models/` :

```
models/best.pt
models/classifier.pt
```

- `best.pt` : détecteur YOLOv8n entraîné sur TACO (voir `training/README.md`)
- `classifier.pt` : classifieur YOLOv8n-cls entraîné sur TrashNet (voir `training/colab/train_classifier_colab.ipynb`)

Si un fichier manque, l'application démarre quand même. L'état de chaque modèle est visible sur `http://127.0.0.1:8000/api/health` : `ready` (chargé), `idle` (présent, chargé au premier usage) ou `missing` (absent).

## Lancer l'application

```bash
uvicorn backend.main:app
```

Attends le message `Application startup complete`, puis ouvre `http://127.0.0.1:8000`. Le premier démarrage est plus long, car PyTorch et le modèle se chargent.

Pour relancer automatiquement le serveur à chaque modification du code pendant le développement :

```bash
uvicorn backend.main:app --reload
```

| Page | Adresse | Rôle |
|---|---|---|
| Accueil | `/` | Présentation et état du système |
| Détection | `/detection` | Importer des images, voir les résultats |
| Historique | `/historique` | Analyses passées et rapports PDF |
| Statistiques | `/statistiques` | Répartition des catégories détectées |
| Documentation de l'API | `/docs` | Interface interactive générée par FastAPI |

La base de données `database/eco_vision.db` et le dossier `uploads/` sont créés automatiquement au premier lancement. Ils ne doivent pas être versionnés.

## Utilisation

1. Ouvre la page Détection.
2. Importe une image, ou jusqu'à 20 images d'un coup (JPEG, PNG ou WEBP, 10 Mo au maximum chacune).
3. Règle le seuil de confiance avec le curseur. Un seuil bas montre plus d'objets mais plus de faux positifs.
4. Consulte la classification de l'image entière. Un avertissement apparaît quand la confiance est inférieure à 70 % ou quand aucun objet n'est localisé.
5. Retrouve l'analyse dans l'historique et télécharge son rapport PDF.

## API

| Méthode | Route | Description |
|---|---|---|
| GET | `/api/health` | État du serveur et des modèles |
| GET | `/api/classes` | Liste des catégories |
| POST | `/api/detect` | Détection seule, sans enregistrement |
| POST | `/api/classify` | Classification seule, sans enregistrement |
| POST | `/api/analyses/detect` | Détection et classification, enregistrées dans l'historique |
| GET | `/api/analyses` | Historique |
| GET | `/api/analyses/{id}` | Détail d'une analyse |
| GET | `/api/analyses/{id}/report.pdf` | Rapport PDF d'une analyse |
| GET | `/api/statistics` | Statistiques globales |

Exemple avec `curl` :

```bash
curl -X POST "http://127.0.0.1:8000/api/detect?confidence=0.25" -F "file=@photo.jpg"
```

Le seuil de confiance accepte des valeurs de 0,05 à 0,95 (0,25 par défaut).

## Tests

```bash
pip install pytest httpx2 requests
python -m pytest tests -q
```

Les tests utilisent de faux modèles : ils n'ont pas besoin des fichiers de poids et s'exécutent en quelques secondes.

## Entraînement des modèles

L'entraînement se fait sur Google Colab. Les détails et les choix de conception sont dans `training/README.md`.

Détecteur (TACO) :

- `training/prepare_dataset.py` convertit TACO (COCO, 60 catégories) en format YOLO (6 classes) avec `training/configs/taco_mapping.json`
- `training/train_detector.py` entraîne YOLOv8n
- `training/evaluate.py` calcule précision, rappel, F1, mAP et temps d'inférence
- Notebook : `training/colab/train_yolov8_colab.ipynb`

Classifieur (TrashNet) :

- `training/prepare_classifier_dataset.py` nettoie le jeu de données et le sépare en train, val et test
- `training/train_classifier.py` entraîne YOLOv8n-cls
- `training/evaluate_classifier.py` produit le rapport par classe et la matrice de confusion
- Notebook : `training/colab/train_classifier_colab.ipynb`

## Test sur photos réelles

Pour mesurer les performances sur tes propres photos :

1. Mets les photos dans `field_test/photos/`. Nomme-les `classe_scène_numéro.jpg`, par exemple `plastic_isolated_01.jpg`. Les classes sont `cardboard`, `glass`, `metal`, `paper`, `plastic`, `trash` et `none` (aucun déchet). Les scènes sont `isolated`, `pile`, `dark`, `cluttered` et `nonwaste`.
2. Lance le serveur dans un premier terminal :

```bash
uvicorn backend.main:app
```

3. Dans un second terminal, lance l'analyse des photos :

```bash
python training/run_field_test.py field_test/photos
```

4. Ouvre `field_test/grille.csv` et complète les colonnes `verite` et `scene` si le nom des photos ne les donnait pas. Enregistre au format CSV.
5. Calcule les résultats :

```bash
python training/evaluate_field_test.py
```

Le rapport est affiché et enregistré dans `field_test/resultats.md`. Pour comparer avec un autre seuil de confiance :

```bash
python training/run_field_test.py field_test/photos --confidence 0.10 --out field_test/grille_seuil010.csv
```

## Résultats

| Modèle | Mesure | Valeur |
|---|---|---|
| Détecteur (validation) | mAP50 | environ 0,20 |
| Détecteur (validation) | mAP50-95 | environ 0,14 |
| Détecteur (validation) | précision et rappel | environ 0,25 |
| Classifieur (test) | exactitude | 0,939 |
| Classifieur (test) | F1 macro | 0,919 |

## Limites connues

- Le détecteur est modeste : jeu de données TACO réduit, classes déséquilibrées (le verre et le papier sont rares), objets petits et tas denses difficiles.
- Les deux modèles sont entraînés sur des images différentes de celles prises en conditions réelles (objets tenus à la main, fonds blancs, intérieur). Dans ces cas, le classifieur peut se tromper, par exemple prendre une canette pour du papier sur un mur blanc.
- Le carton et le papier se confondent souvent.
- Les déchets organiques ne forment pas une catégorie : ils sont classés en déchets divers ou ignorés.
- Les résultats sont produits par un modèle d'intelligence artificielle : ils peuvent comporter des erreurs et doivent être vérifiés.

## Structure du projet

```
backend/        serveur FastAPI (main.py, routes.py)
core/           détecteur, classifieur, lecture des images, rapport PDF
database/       accès à SQLite (db_manager.py)
frontend/       pages HTML, CSS et JavaScript
models/         fichiers de poids (best.pt, classifier.pt), non versionnés
training/       préparation des données, entraînement, évaluation, notebooks Colab
field_test/     grille et résultats du test sur photos réelles
tests/          tests automatiques (pytest)
config.py       réglages (chemins, seuils, tailles)
```

## Réglages

Les réglages se trouvent dans `config.py` :

| Nom | Rôle | Valeur par défaut |
|---|---|---|
| `DEFAULT_CONFIDENCE` | Seuil de confiance du détecteur | 0,25 |
| `IMAGE_SIZE` | Taille d'image du détecteur | 1024 |
| `NMS_IOU` | Recouvrement au-delà duquel deux boîtes sont fusionnées | 0,5 |
| `AGNOSTIC_NMS` | Une seule boîte par objet, quelle que soit sa classe | activé |
| `MAX_BOX_AREA_RATIO` | Part de l'image au-delà de laquelle une boîte peu sûre est retirée | 0,85 |
| `CLASSIFIER_MIN_CONFIDENCE` | Confiance sous laquelle la classification est signalée peu fiable | 0,70 |
| `MAX_UPLOAD_BYTES` | Taille maximale d'une image | 10 Mo |

## Dépannage

| Problème | Solution |
|---|---|
| `ModuleNotFoundError` au lancement | Vérifie que l'environnement est activé (`source .venv/bin/activate`) puis relance `pip install -r requirements.txt` |
| `Modèle introuvable` | Copie `best.pt` et `classifier.pt` dans `models/` |
| `Address already in use` | Un serveur tourne déjà : arrête-le, ou lance `uvicorn backend.main:app --port 8001` |
| Première analyse très lente | Normal : les modèles se chargent au premier usage. Les suivantes durent environ 1 à 3 secondes |
| Page blanche ou ancienne version | Recharge sans le cache du navigateur (Cmd + Maj + R sur Mac, Ctrl + Maj + R ailleurs) |
| `Serveur injoignable` dans `run_field_test.py` | Lance d'abord `uvicorn backend.main:app` dans un autre terminal |

## Travail en équipe avec Git

Les branches suivent le modèle `feature/nom` et sont fusionnées dans `develop` par merge request GitLab. Pour ouvrir une merge request depuis le terminal :

```bash
git push -u origin feature/nom -o merge_request.create -o merge_request.target=develop -o merge_request.title="Titre de la merge request"
```

## Données et licences

- TACO (Trash Annotations in Context) : jeu de données d'images de déchets annotées, utilisé pour la détection
- TrashNet : jeu de données d'images de déchets classées en six catégories, utilisé pour la classification
- YOLOv8 : modèles Ultralytics (licence AGPL-3.0)