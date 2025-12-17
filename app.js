document.addEventListener('DOMContentLoaded', () => {
    // Initialize Lucide icons
    lucide.createIcons();

    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const fileInput = document.getElementById('file-input');
    const uploadPrompt = document.getElementById('upload-prompt');
    const previewContainer = document.getElementById('preview-container');
    const imagePreview = document.getElementById('image-preview');
    const clearBtn = document.getElementById('clear-btn');
    const identifyBtn = document.getElementById('identify-btn');
    const resetBtn = document.getElementById('reset-btn');

    // Sections
    const heroSection = document.getElementById('hero');
    const uploadSection = document.getElementById('upload');
    const simulationSection = document.getElementById('simulation');
    const resultSection = document.getElementById('result');

    // State
    let currentImage = null;

    // --- Event Listeners ---

    // Drag & Drop
    dropZone.addEventListener('click', () => {
        if (!currentImage) fileInput.click();
    });

    dropZone.addEventListener('dragover', (e) => {
        e.preventDefault();
        dropZone.classList.add('drag-active');
    });

    dropZone.addEventListener('dragleave', () => {
        dropZone.classList.remove('drag-active');
    });

    dropZone.addEventListener('drop', (e) => {
        e.preventDefault();
        dropZone.classList.remove('drag-active');
        if (e.dataTransfer.files && e.dataTransfer.files[0]) {
            handleFile(e.dataTransfer.files[0]);
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFile(e.target.files[0]);
        }
    });

    // Clear Image
    clearBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearImage();
    });

    // Identify
    identifyBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        startSimulation();
    });

    // Reset
    resetBtn.addEventListener('click', resetApp);

    // --- Functions ---

    function handleFile(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please upload an image file.');
            return;
        }

        const reader = new FileReader();
        reader.onload = (e) => {
            currentImage = e.target.result;
            imagePreview.src = currentImage;

            // Show preview, hide prompt
            uploadPrompt.classList.add('hidden');
            previewContainer.classList.remove('hidden');
        };
        reader.readAsDataURL(file);
    }

    function clearImage() {
        currentImage = null;
        fileInput.value = '';
        imagePreview.src = '';

        // Show prompt, hide preview
        uploadPrompt.classList.remove('hidden');
        previewContainer.classList.add('hidden');
    }

    function startSimulation() {
        // Hide Hero and Upload
        heroSection.classList.add('hidden');
        heroSection.classList.remove('active');
        uploadSection.classList.add('hidden');
        uploadSection.classList.remove('active');

        // Show Simulation
        simulationSection.classList.remove('hidden');
        simulationSection.classList.add('active');

        // Wait 3 seconds
        setTimeout(() => {
            showResult();
        }, 3000);
    }

    function showResult() {
        // Hide Simulation
        simulationSection.classList.add('hidden');
        simulationSection.classList.remove('active');

        // Show Result
        resultSection.classList.remove('hidden');
        resultSection.classList.add('active');
    }

    function resetApp() {
        clearImage();

        // Hide Result
        resultSection.classList.add('hidden');
        resultSection.classList.remove('active');

        // Show Hero and Upload
        heroSection.classList.remove('hidden');
        heroSection.classList.add('active');
        uploadSection.classList.remove('hidden');
        uploadSection.classList.add('active');
    }
});
