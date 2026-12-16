# ECO VISION — Entraînement du détecteur (YOLOv8 + TACO)

## Vue d'ensemble

```
TACO (COCO, 60 catégories)
   │  prepare_dataset.py + configs/taco_mapping.json
   ▼
Dataset YOLO (6 classes, train / val / test)
   │  train_detector.py   (Google Colab, GPU)
   ▼
best.pt  ──►  models/best.pt  ──►  core/detector.py (à venir)
   │
   └─ evaluate.py : précision, rappel, F1, mAP@50, mAP@50-95, temps d'inférence
```

## Utilisation (Colab)

1. Copie le dossier `training/` dans Google Drive : `Mon Drive/ECO-VISION/training/`.
2. Ouvre `colab/train_yolov8_colab.ipynb` dans Google Colab, choisis un GPU (T4), puis exécute les cellules dans l'ordre.
3. Récupère `ECO-VISION/models/best.pt` et copie-le dans le dossier `models/` du projet.

## Les choix de conception (à expliquer au jury)

**Table de correspondance TACO vers 6 classes** (`configs/taco_mapping.json`)
TACO a 60 catégories. Chacune est rangée selon le matériau de l'objet (une canette est du métal, pas du verre). Le script refuse de tourner si une catégorie n'a pas de règle : il ne devine jamais. Les choix discutables sont documentés dans le champ `notes` du fichier (brique de boisson, papier d'aluminium, polystyrène, etc.) et modifiables : change la valeur, ou mets `"ignore"` pour exclure une catégorie.

**Découpage par image, pas par boîte**
Toutes les boîtes d'une même image restent dans le même ensemble, sinon le modèle serait testé sur des images qu'il a déjà vues (fuite de données). Le découpage est stratifié (les classes rares sont présentes dans train, val et test) et reproductible (`--seed 42`).

**Images à 1024 px**
Les déchets TACO sont petits. Après regroupement, la taille médiane d'une boîte est de 0,04 % de l'image pour `trash` et 0,15 % pour `glass`. À 640 px, beaucoup d'objets ne feraient que quelques pixels.

**Orientation EXIF**
Certaines photos portent une rotation EXIF. Le script compare la taille annoncée par TACO avec celle de l'image (avec et sans rotation) et garde la bonne. Si aucune ne correspond, l'image est écartée et signalée : pas de boîtes mal placées.

**TrashNet n'est pas mélangé à TACO**
TrashNet n'a pas de boîtes (une classe par image). Il servira à un modèle de classification séparé, comparé au détecteur.

## Limites connues (à discuter dans le rapport)

- **Déséquilibre des classes** (1500 images) : `plastic` ≈ 2100 boîtes, `paper` ≈ 200.
- **`glass`** : 95 images seulement, dont une catégorie (`Broken glass`) concentrée sur 15 images.
- **`trash`** : dominé par les mégots de cigarette (667 boîtes), très petits.
- **Résultats à interpréter par classe**, pas seulement avec le mAP global.

## Tests

```bash
python -m pytest tests/test_prepare_dataset.py -q
```
