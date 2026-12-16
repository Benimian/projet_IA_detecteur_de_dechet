
import sqlite3
from pathlib import Path
from contextlib import contextmanager

# Chemin du projet ECO VISION
BASE_DIR = Path(__file__).resolve().parent.parent
DATABASE_DIR = BASE_DIR / "database"
DATABASE_PATH = DATABASE_DIR / "eco_vision.db"

# Six catégories de déchets
DEFAULT_CATEGORIES = [
    ("cardboard", "Carton"),
    ("glass", "Verre"),
    ("metal", "Métal"),
    ("paper", "Papier"),
    ("plastic", "Plastique"),
    ("trash", "Déchets divers"),
]


def get_connection():
    """Créer une connexion à la base SQLite."""
    DATABASE_DIR.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")

    return connection


@contextmanager
def database_connection():
    """Gérer automatiquement les connexions et transactions."""
    connection = get_connection()

    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def init_db():
    """Créer les tables et initialiser les catégories."""

    with database_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS categories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                display_name TEXT NOT NULL
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                image_filename TEXT NOT NULL,
                image_path TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                processing_time REAL,
                created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.execute("""
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL,
                category_id INTEGER NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL,
                y1 REAL,
                x2 REAL,
                y2 REAL,

                FOREIGN KEY (analysis_id)
                    REFERENCES analyses(id)
                    ON DELETE CASCADE,

                FOREIGN KEY (category_id)
                    REFERENCES categories(id)
            )
        """)

        connection.executemany("""
            INSERT OR IGNORE INTO categories (name, display_name)
            VALUES (?, ?)
        """, DEFAULT_CATEGORIES)

        # Bases créées avant l'ajout de la classification : on ajoute les colonnes
        # sans toucher aux analyses déjà enregistrées.
        existing = {row["name"] for row in connection.execute("PRAGMA table_info(analyses)")}
        for column, sql_type in (("classification_category", "TEXT"),
                                 ("classification_probability", "REAL")):
            if column not in existing:
                connection.execute(f"ALTER TABLE analyses ADD COLUMN {column} {sql_type}")


def create_analysis(image_filename, image_path):
    """Enregistrer une nouvelle analyse."""

    with database_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO analyses (image_filename, image_path)
            VALUES (?, ?)
        """, (image_filename, str(image_path)))

        return cursor.lastrowid


def save_analysis(image_filename, image_path, detections, processing_time,
                  classification=None):
    """Enregistrer une analyse terminée avec toutes ses détections.

    Tout est écrit dans une seule transaction : si une détection échoue,
    rien n'est enregistré. `detections` est la liste renvoyée par le détecteur
    (category, confidence, bbox{x1,y1,x2,y2}). `classification` (facultative) est
    le résultat du classifieur : {"category": ..., "probability": ...}.
    """
    classification = classification or {}
    with database_connection() as connection:
        cursor = connection.execute("""
            INSERT INTO analyses
                (image_filename, image_path, status, processing_time,
                 classification_category, classification_probability)
            VALUES (?, ?, 'completed', ?, ?, ?)
        """, (image_filename, str(image_path), processing_time,
              classification.get("category"), classification.get("probability")))
        analysis_id = cursor.lastrowid

        for item in detections:
            category_row = connection.execute(
                "SELECT id FROM categories WHERE name = ?",
                (item["category"],)).fetchone()
            if category_row is None:
                raise ValueError(f"Catégorie inconnue : {item['category']}")
            box = item["bbox"]
            connection.execute("""
                INSERT INTO detections
                    (analysis_id, category_id, confidence, x1, y1, x2, y2)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (analysis_id, category_row["id"], item["confidence"],
                  box["x1"], box["y1"], box["x2"], box["y2"]))

        return analysis_id


def save_detection(
    analysis_id,
    category,
    confidence,
    x1=None,
    y1=None,
    x2=None,
    y2=None
):
    """Enregistrer un objet détecté."""

    with database_connection() as connection:

        category_row = connection.execute("""
            SELECT id FROM categories
            WHERE name = ?
        """, (category,)).fetchone()

        if category_row is None:
            raise ValueError(f"Catégorie inconnue : {category}")

        cursor = connection.execute("""
            INSERT INTO detections (
                analysis_id,
                category_id,
                confidence,
                x1,
                y1,
                x2,
                y2
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            analysis_id,
            category_row["id"],
            confidence,
            x1,
            y1,
            x2,
            y2
        ))

        return cursor.lastrowid


def get_analysis_history(limit=50):
    """Récupérer les analyses récentes."""

    with database_connection() as connection:
        rows = connection.execute("""
            SELECT
                a.id,
                a.image_filename,
                a.status,
                a.processing_time,
                a.created_at,
                a.classification_category,
                a.classification_probability,
                COUNT(d.id) AS objects_count
            FROM analyses a
            LEFT JOIN detections d
                ON d.analysis_id = a.id
            GROUP BY a.id
            ORDER BY a.created_at DESC, a.id DESC
            LIMIT ?
        """, (limit,)).fetchall()

        return [dict(row) for row in rows]


def get_analysis(analysis_id):
    """Récupérer une analyse avec toutes ses détections (None si elle n'existe pas)."""

    with database_connection() as connection:
        row = connection.execute("""
            SELECT id, image_filename, image_path, status, processing_time,
                   created_at, classification_category, classification_probability
            FROM analyses
            WHERE id = ?
        """, (analysis_id,)).fetchone()

        if row is None:
            return None

        detections = connection.execute("""
            SELECT c.name AS category, c.display_name, d.confidence,
                   d.x1, d.y1, d.x2, d.y2
            FROM detections d
            JOIN categories c ON c.id = d.category_id
            WHERE d.analysis_id = ?
            ORDER BY d.confidence DESC, d.id
        """, (analysis_id,)).fetchall()

        analysis = dict(row)
        analysis["detections"] = [dict(item) for item in detections]
        return analysis


def get_statistics():
    """Récupérer les statistiques générales."""

    with database_connection() as connection:

        analyses_count = connection.execute("""
            SELECT COUNT(*) FROM analyses
        """).fetchone()[0]

        detections_count = connection.execute("""
            SELECT COUNT(*) FROM detections
        """).fetchone()[0]

        categories_count = connection.execute("""
            SELECT COUNT(*) FROM categories
        """).fetchone()[0]

        category_stats = connection.execute("""
            SELECT
                c.name,
                c.display_name,
                COUNT(d.id) AS total
            FROM categories c
            LEFT JOIN detections d
                ON d.category_id = c.id
            GROUP BY c.id
            ORDER BY c.id
        """).fetchall()

        return {
            "total_analyses": analyses_count,
            "total_objects": detections_count,
            "total_categories": categories_count,
            "categories": [dict(row) for row in category_stats]
        }
