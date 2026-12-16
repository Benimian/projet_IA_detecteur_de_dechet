import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from backend.routes import get_classifier, get_detector, router
from database.db_manager import init_db

# Chemins du projet
BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"



def _warm_up_model():
    """Charge le modèle en arrière-plan : la première analyse n'attend plus."""
    for name, getter in (("détecteur", get_detector), ("classifieur", get_classifier)):
        try:
            getter().model
        except Exception as error:   # modèle absent, torch manquant...
            print(f"[ECO VISION] {name} non chargé : {error}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()   # crée les tables au premier lancement (évite une erreur 500)
    threading.Thread(target=_warm_up_model, daemon=True).start()
    yield


# Initialisation de FastAPI
app = FastAPI(
    title="ECO VISION API",
    description="API intelligente de détection et classification des déchets",
    version="1.0.0",
    lifespan=lifespan
)

logger = logging.getLogger("ecovision")


@app.exception_handler(Exception)
async def unexpected_error(request: Request, error: Exception):
    """Toute erreur imprévue donne un message clair (JSON) au lieu d'une page d'erreur."""
    logger.exception("Erreur imprévue sur %s", request.url.path)
    return JSONResponse(
        status_code=500,
        content={"detail": "Erreur interne du serveur. Réessayez, ou consultez le terminal du serveur."},
    )


app.include_router(router)

# Fichiers statiques
app.mount(
    "/css",
    StaticFiles(directory=FRONTEND_DIR / "css"),
    name="css"
)

app.mount(
    "/js",
    StaticFiles(directory=FRONTEND_DIR / "js"),
    name="js"
)

app.mount(
    "/assets",
    StaticFiles(directory=FRONTEND_DIR / "assets"),
    name="assets"
)


# Fonction pour afficher une page HTML
def render_page(filename: str):
    return FileResponse(FRONTEND_DIR / filename)


# PAGE 1 : TABLEAU DE BORD
@app.get("/")
def home():
    return render_page("index.html")


# PAGE 2 : DÉTECTION IA
@app.get("/detection")
def detection():
    return render_page("detection.html")


# PAGE 3 : HISTORIQUE
@app.get("/historique")
def historique():
    return render_page("historique.html")


# PAGE 4 : STATISTIQUES
@app.get("/statistiques")
def statistiques():
    return render_page("statistiques.html")


# API : VÉRIFICATION DU SERVEUR
@app.get("/api/health")
def health():
    return {
        "application": "ECO VISION",
        "status": "online",
        "message": "Backend opérationnel",
        "model": get_detector().status,         # ready, idle (chargement) ou missing
        "classifier": get_classifier().status
    }


# API : CATÉGORIES DE DÉCHETS
@app.get("/api/classes")
def get_classes():
    return {
        "classes": [
            "cardboard",
            "glass",
            "metal",
            "paper",
            "plastic",
            "trash"
        ]
    }
