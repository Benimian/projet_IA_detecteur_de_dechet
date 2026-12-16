
/* ECO VISION - STATISTIQUES */

async function loadStatistics() {
    try {
        const response = await fetch("/api/statistics");

        if (!response.ok) {
            throw new Error("Impossible de charger les statistiques.");
        }

        const data = await response.json();

        document.getElementById("total-objects").textContent =
            data.total_objects;

        document.getElementById("total-images").textContent =
            data.total_analyses;

        const container = document.getElementById("category-statistics");
        container.innerHTML = "";

        data.categories.forEach(category => {
            const card = document.createElement("article");
            card.className = `category cat-${category.name}`;

            const title = document.createElement("h3");
            title.textContent = category.display_name;

            const count = document.createElement("p");
            count.textContent = `${category.total} objet(s)`;

            card.append(title, count);
            container.appendChild(card);
        });

        document.getElementById("average-confidence").textContent = "--";

    } catch (error) {
        console.error(error);
        document.getElementById("category-statistics").textContent =
            error.message;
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
loadStatistics();
