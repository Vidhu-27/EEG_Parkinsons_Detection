const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const browseBtn = document.getElementById('browse-btn');
const fileListContainer = document.getElementById('file-list');
const filesUl = document.getElementById('files-ul');
const analyzeBtn = document.getElementById('analyze-btn');

const uploadPanel = document.querySelector('.upload-panel');
const loadingState = document.getElementById('loading-state');
const resultsPanel = document.getElementById('results-panel');

let selectedFiles = [];

// Drag and drop mechanics execution
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
    e.preventDefault();
    e.stopPropagation();
}

['dragenter', 'dragover'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => dropZone.classList.add('dragover'), false);
});

['dragleave', 'drop'].forEach(eventName => {
    dropZone.addEventListener(eventName, () => dropZone.classList.remove('dragover'), false);
});

dropZone.addEventListener('drop', (e) => {
    handleFiles(e.dataTransfer.files);
});

browseBtn.addEventListener('click', () => fileInput.click());
fileInput.addEventListener('change', function() { handleFiles(this.files); });

function handleFiles(files) {
    selectedFiles = Array.from(files);
    
    if (selectedFiles.length > 0) {
        // Hydrate DOM with selected file tracking
        filesUl.innerHTML = '';
        selectedFiles.forEach(f => {
            const li = document.createElement('li');
            li.innerHTML = `<span>${f.name}</span> <span style="opacity:0.5">${(f.size/1024/1024).toFixed(2)} MB</span>`;
            filesUl.appendChild(li);
        });
        
        fileListContainer.classList.remove('hidden');
    }
}

analyzeBtn.addEventListener('click', async () => {
    if (selectedFiles.length === 0) return;

    // Transition DOM state to loading pulse mode
    uploadPanel.classList.add('hidden');
    loadingState.classList.remove('hidden');

    const formData = new FormData();
    selectedFiles.forEach(file => {
        formData.append('files', file);
    });

    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || 'Server processing failed.');
        }

        // Dehydrate loading phase and present payload metrics
        loadingState.classList.add('hidden');
        resultsPanel.classList.remove('hidden');

        document.getElementById('prob-percentage').textContent = (data.probability * 100).toFixed(1) + '%';
        document.getElementById('verdict-text').textContent = data.classification;
        
        // Dynamically shift CSS borders based on likelihood thresholds
        const isHighRisk = data.probability > 0.5;
        document.getElementById('verdict-text').style.color = isHighRisk ? '#EF4444' : '#10B981';
        document.querySelector('.verdict-box').style.borderLeftColor = isHighRisk ? '#EF4444' : '#10B981';
        
        document.getElementById('filename-text').textContent = `Target File Evaluated: ${data.filename}`;

        // Populate deep technical details from the Random Forest Array Map
        document.getElementById('val-epochs').textContent = data.epochs.toLocaleString();
        document.getElementById('val-duration').textContent = data.duration.toLocaleString();
        document.getElementById('val-features').textContent = data.features.toLocaleString();
        
        // Compute an advanced bio-marker via Alpha/Beta Frequency PSD ratio 
        const ratio = data.bands.Alpha / data.bands.Beta;
        document.getElementById('val-ratio').textContent = ratio.toFixed(2);
        
        document.getElementById('details-grid').classList.remove('hidden');

        if (data.ensemble) {
            document.getElementById('e-svm').textContent = (data.ensemble['svm'] !== undefined) ? data.ensemble['svm'].toFixed(2) + '%' : "N/A";
            document.getElementById('e-bg').textContent = (data.ensemble['bg'] !== undefined) ? data.ensemble['bg'].toFixed(2) + '%' : "N/A";
            document.getElementById('e-rf').textContent = (data.ensemble['rf'] !== undefined) ? data.ensemble['rf'].toFixed(2) + '%' : "N/A";
            document.getElementById('e-lr').textContent = (data.ensemble['lr'] !== undefined) ? data.ensemble['lr'].toFixed(2) + '%' : "N/A";
            document.getElementById('ensemble-matrix').classList.remove('hidden');
        }
        
        if (data.cluster) {
            document.getElementById('e-cluster').textContent = data.cluster;
        }

        // Dynamically inject the natively Python-rendered Explainable AI Graph
        if (data.xai_graph) {
            document.getElementById('xai-img').src = data.xai_graph;
            document.getElementById('xai-container').classList.remove('hidden');
        }

    } catch (err) {
        alert("ML Engine Error: " + err.message);
        loadingState.classList.add('hidden');
        uploadPanel.classList.remove('hidden');
    }
});

document.getElementById('reset-btn').addEventListener('click', () => {
    selectedFiles = [];
    fileListContainer.classList.add('hidden');
    resultsPanel.classList.add('hidden');
    document.getElementById('ensemble-matrix').classList.add('hidden');
    document.getElementById('xai-container').classList.add('hidden');
    uploadPanel.classList.remove('hidden');
    fileInput.value = '';
});
