
/* =========================================
   ECO VISION - DASHBOARD JAVASCRIPT
========================================= */

const API = {
    health: "/api/health",
    classes: "/api/classes"
};

const categoryNames = {
    cardboard: "Carton",
    glass: "Verre",
    metal: "Métal",
    paper: "Papier",
    plastic: "Plastique",
    trash: "Déchets divers"
};

// Icônes (tracés SVG 24x24) pour chaque catégorie
const categoryIcons = {
    cardboard: "M3 7l9-4 9 4v10l-9 4-9-4z M3 7l9 4 9-4 M12 11v10",
    glass: "M10 2h4v4l2 3v11a2 2 0 0 1-2 2h-4a2 2 0 0 1-2-2V9l2-3z M8 13h8",
    metal: "M6 5c0-1.1 2.7-2 6-2s6 .9 6 2-2.7 2-6 2-6-.9-6-2z M6 5v14c0 1.1 2.7 2 6 2s6-.9 6-2V5 M6 12c0 1.1 2.7 2 6 2s6-.9 6-2",
    paper: "M7 3h8l4 4v14H7z M15 3v4h4 M10 12h6 M10 16h6",
    plastic: "M9 2h6v3H9z M8 5h8l1 4v11a2 2 0 0 1-2 2H9a2 2 0 0 1-2-2V9z M7 13c2 1.5 3 1.5 5 0s3-1.5 5 0",
    trash: "M4 7h16 M9 7V4h6v3 M6 7l1 14h10l1-14 M10 11v6 M14 11v6"
};

// Construit une carte de catégorie (couleur + icône + nom)
function createCategoryCard(category) {
    const card = document.createElement("article");
    card.className = "category cat-" + category;

    const name = categoryNames[category] || category;
    const iconPath = categoryIcons[category] || categoryIcons.trash;

    card.innerHTML =
        '<div class="category-top">' +
            '<svg width="30" height="30" viewBox="0 0 24 24" fill="none" ' +
            'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" ' +
            'stroke-linejoin="round" aria-hidden="true">' +
            '<path d="' + iconPath + '"/></svg>' +
            '<span class="category-dot"></span>' +
        '</div>' +
        '<span class="category-name"></span>';

    // textContent : le nom n'est jamais interprété comme du HTML
    card.querySelector(".category-name").textContent = name;

    return card;
}

// DOM ELEMENTS
const serverStatus = document.getElementById("server-status");
const categoriesContainer = document.getElementById("categories");
const categoriesCount = document.getElementById("categories-count");

const uploadArea = document.getElementById("upload-area");
const imageInput = document.getElementById("image-input");
const uploadButton = document.getElementById("upload-button");
const imagePreview = document.getElementById("image-preview");
const previewImage = document.getElementById("preview-image");
const fileName = document.getElementById("file-name");
const removeImageButton = document.getElementById("remove-image");

let selectedImage = null;
let previewUrl = null;

// SERVER CONNECTION
async function checkServer() {
    try {
        const response = await fetch(API.health);

        if (!response.ok) {
            throw new Error("Serveur indisponible");
        }

        const data = await response.json();

        serverStatus.textContent = data.message;
        document.querySelector(".server-status .status-dot")
            .style.background = "#1F7A4D";

    } catch (error) {
        serverStatus.textContent = "Serveur hors ligne";
        document.querySelector(".server-status .status-dot")
            .style.background = "#B3261E";

        console.error("Erreur API :", error);
    }
}

// LOAD WASTE CATEGORIES
async function loadCategories() {
    try {
        const response = await fetch(API.classes);

        if (!response.ok) {
            throw new Error("Impossible de charger les catégories");
        }

        const data = await response.json();

        categoriesContainer.innerHTML = "";

        data.classes.forEach(category => {
            categoriesContainer.appendChild(createCategoryCard(category));
        });

        categoriesCount.textContent = data.classes.length;

    } catch (error) {
        categoriesContainer.textContent =
            "Impossible de charger les catégories.";

        console.error("Erreur catégories :", error);
    }
}

// IMAGE VALIDATION
function validateImage(file) {
    if (!file) {
        return false;
    }

    const allowedTypes = [
        "image/jpeg",
        "image/png"
    ];

    if (!allowedTypes.includes(file.type)) {
        alert("Format invalide. Sélectionnez une image JPG ou PNG.");
        return false;
    }

    const maxSize = 10 * 1024 * 1024;

    if (file.size > maxSize) {
        alert("L'image ne doit pas dépasser 10 Mo.");
        return false;
    }

    return true;
}

// IMAGE PREVIEW
function displayImage(file) {
    if (!validateImage(file)) {
        return;
    }

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
    }

    selectedImage = file;
    previewUrl = URL.createObjectURL(file);

    previewImage.src = previewUrl;
    fileName.textContent = file.name;

    imagePreview.classList.remove("hidden");
    uploadArea.classList.add("hidden");

    console.log("Image sélectionnée :", file.name);
}

// REMOVE IMAGE
function removeImage() {
    selectedImage = null;

    if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
        previewUrl = null;
    }

    previewImage.removeAttribute("src");
    imageInput.value = "";

    imagePreview.classList.add("hidden");
    uploadArea.classList.remove("hidden");
}

// FILE SELECTION
uploadButton.addEventListener("click", () => {
    imageInput.click();
});

imageInput.addEventListener("change", event => {
    const file = event.target.files[0];

    if (file) {
        displayImage(file);
    }
});

removeImageButton.addEventListener("click", removeImage);

// DRAG AND DROP
uploadArea.addEventListener("dragover", event => {
    event.preventDefault();
    uploadArea.classList.add("drag-over");
});

uploadArea.addEventListener("dragleave", () => {
    uploadArea.classList.remove("drag-over");
});

uploadArea.addEventListener("drop", event => {
    event.preventDefault();

    uploadArea.classList.remove("drag-over");

    const file = event.dataTransfer.files[0];

    if (file) {
        displayImage(file);
    }
});

// INITIALIZATION
async function initializeDashboard() {
    await Promise.all([
        checkServer(),
        loadCategories()
    ]);
}

initializeDashboard();
