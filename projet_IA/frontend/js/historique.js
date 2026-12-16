
/* ECO VISION - HISTORIQUE */

const categoryNames = {
    cardboard: "Carton",
    glass: "Verre",
    metal: "Métal",
    paper: "Papier",
    plastic: "Plastique",
    trash: "Déchets divers"
};

async function loadHistory() {
    const container = document.getElementById("history-container");

    try {
        const response = await fetch("/api/analyses");
        if (!response.ok) throw new Error("Impossible de charger l'historique.");

        const data = await response.json();
        const analyses = data.analyses || [];

        document.getElementById("total-analyses").textContent =
            analyses.length;

        const totalObjects = analyses.reduce(
            (sum, item) => sum + item.objects_count, 0
        );

        document.getElementById("total-objects").textContent = totalObjects;

        container.innerHTML = "";

        if (analyses.length === 0) {
            container.className = "empty-state";

            const title = document.createElement("h3");
            title.textContent = "Aucune analyse disponible";

            const message = document.createElement("p");
            message.textContent = "Importez une image pour commencer.";

            container.append(title, message);
            return;
        }

        container.className = "history-list";

        analyses.forEach(item => {
            const card = document.createElement("article");
            card.className = "stat-card history-card";

            const title = document.createElement("h3");
            title.textContent = item.image_filename;

            const date = document.createElement("p");
            date.textContent = new Date(item.created_at.replace(" ", "T") + "Z").toLocaleString("fr-FR");

            const count = document.createElement("p");
            count.textContent = `Objets détectés : ${item.objects_count}`;

            card.append(title, date);

            if (item.classification_category) {
                const chip = document.createElement("span");
                chip.className = "det-label cat-" + item.classification_category;
                chip.textContent = `${categoryNames[item.classification_category] ||
                    item.classification_category} — ${Math.round(
                    item.classification_probability * 100)} %`;
                chip.title = "Classification de l'image entière";
                card.appendChild(chip);
            }

            card.appendChild(count);

            const report = document.createElement("a");
            report.className = "btn history-report";
            report.href = `/api/analyses/${item.id}/report.pdf`;
            report.textContent = "Rapport PDF";
            report.setAttribute("download", "");
            card.appendChild(report);

            container.appendChild(card);
        });

    } catch (error) {
        container.textContent = error.message;
        console.error(error);
    }
}

async function checkServer() {
    const status = document.getElementById("server-status");

    try {
        const response = await fetch("/api/health");
        if (!response.ok) throw new Error();

        const data = await response.json();
        status.textContent = data.message;
    } catch {
        status.textContent = "Serveur hors ligne";
    }
}

checkServer();
loadHistory();
