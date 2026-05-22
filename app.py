import os
import sys
import tempfile
import uuid
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename

# Guarantee project root is in sys.path
project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.predict import predict_eeg

app = Flask(__name__, static_folder='frontend', static_url_path='')
app.config['MAX_CONTENT_LENGTH'] = 200 * 1024 * 1024  # 200 MB limit for raw EEG arrays

@app.route('/')
def serve_index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/api/predict', methods=['POST'])
def predict_endpoint():
    if 'files' not in request.files:
        return jsonify({'error': 'No files uploaded'}), 400
        
    uploaded_files = request.files.getlist('files')
    if len(uploaded_files) == 0:
        return jsonify({'error': 'No files selected'}), 400
        
    # Create a unique temp directory for this request isolated from others
    session_id = str(uuid.uuid4())
    temp_dir = os.path.join(tempfile.gettempdir(), f'eeg_upload_{session_id}')
    os.makedirs(temp_dir, exist_ok=True)
    
    target_eeg_file = None
    
    try:
        # Save all uploaded files to same folder to allow MNE to link binary chunks (e.g. .eeg + .vhdr)
        for file in uploaded_files:
            filename = secure_filename(file.filename)
            filepath = os.path.join(temp_dir, filename)
            file.save(filepath)
            
            # Identify the primary structural data file for inference
            if filename.lower().endswith(('.eeg', '.edf', '.bdf', '.fif', '.set')):
                target_eeg_file = filepath
                
        if not target_eeg_file:
            return jsonify({'error': 'No valid EEG data file (.eeg, .edf, .bdf) found in the upload array.'}), 400
            
        # Run Mathematical Prediction Model (Random Forest loaded from pickled checkpoint)
        details = predict_eeg(target_eeg_file)
        
        if details is None:
            return jsonify({'error': 'Failed to extract valid structural wave features from the provided file.'}), 500
            
        details['filename'] = os.path.basename(target_eeg_file)
        return jsonify(details)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500
        
if __name__ == '__main__':
    print("🚀 Firing up Parkinson's AI Diagnostic Web Interface on port 5000...")
    app.run(debug=True, port=5000)
