# Clinical-Grade ECG AI & Agentic Active-Learning Pipeline
*Developed for Cardiac Design Labs Technical Assessment*

An end-to-end, production-grade ECG arrhythmia classification and active-learning system featuring strict patient-wise data splitting, SQLite WAL-mode audit persistence, a clinician feedback loop, agentic model retraining (`v1.0.0` -> `v1.1.0`), and a FastAPI clinical workstation backend.

---

## 🏗️ System Architecture & Workflow

```text
 [Raw ECG Signals (MIT-BIH)] 
            │
            ▼
 [Preprocessing & Windowing] (360 Hz, 300-samples)
            │
            ├──► [Part A: 1D CNN Training] (DS1 Train / DS2 Test)
            │
            ├──► [Part B: Inference & SQLite Persistence] (Batch Processing, WAL DB, Audit Trails)
            │
            ▼
 [Part C: Agentic Active Learning Loop] (Clinician Reclassification ──► Fine-Tuning ──► v1.1.0 Registry)
            │
            ▼
 [Part D: FastAPI Clinical Workstation] (Interactive REST Endpoints & Swagger UI)


## 📂 Project Structure

```text
CARDIAC_DESIGN_LABS/
│
├── data/
│   └── raw/                    # MIT-BIH Arrhythmia Database records
├── models/
│   └── artifacts/              # PyTorch model checkpoints (v1.0.0.pt, v1.1.0.pt)
├── src/
│   ├── __init__.py
│   ├── database.py             # SQLite DB connection & schema management
│   ├── dataset.py              # PyTorch Dataset loader & AAMI EC57 mapping
│   ├── model.py                # 1D Convolutional Neural Network Architecture
│   ├── preprocessing.py        # Signal filtering, windowing, and normalization
│   ├── train.py                # Model training script for DS1 dataset
│   ├── test.py                 # Generalization evaluation script on DS2 unseen patients
│   ├── inference.py            # Record-level batch inference & database logging
│   ├── agent.py                # Agentic active-learning fine-tuning loop
│   ├── simulate_feedback.py    # Simulated clinician correction utility
│   └── app.py                  # FastAPI clinical backend wrapper
│
├── ecg_system.db               # SQLite database with audit and model registry
└── README.md

⚙️ Key Technical Modules
1. Model Training & Generalization (Part A)
Architecture: 1D Convolutional Neural Network (1D CNN) optimized for time-series ECG signal classification.

Standardization: Follows AAMI EC57 standard classification guidelines mapping heartbeats into 4 core classes:

N: Normal beats

S: Supraventricular ectopic beats

V: Ventricular ectopic beats (High clinical recall priority)

F: Fusion beats

Validation: Strict patient-independent splitting (DS1 for training, DS2 for unseen patient generalization testing yielding ~78% overall accuracy).

2. SQLite Persistence & Audit Trail (Part B)
Uses SQLite in WAL (Write-Ahead Logging) mode for high-concurrency read/write operations.

Persists batch inference results, confidence scores, signal blobs, and clinician review logs (classified_beats and reclassification_audit tables).

3. Agentic Active-Learning Loop (Part C)
Captures clinician feedback and corrected labels from the database.

Dynamically constructs an augmented dataset combining original training records with clinician-corrected rare beats.

Fine-tunes model weights and automatically registers new versioned checkpoints (v1.1.0) into the model_registry.

4. FastAPI Clinical Workstation (Part D)
Exposes clean REST API endpoints for clinicians and downstream review apps.

Includes interactive Swagger UI documentation (/docs).

🚀 Installation & Quickstart
1. Setup Environment
Bash
python -m venv venv
# Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate
pip install torch torchvision torchaudio numpy pandas scikit-learn fastapi uvicorn pydantic
2. Run Inference on Unseen Records
Bash
python -m src.inference
3. Simulate Clinician Feedback & Run Agentic Retraining
Bash
python -m src.simulate_feedback
python -m src.agent
4. Launch FastAPI Clinical Backend
Bash
python -m uvicorn src.app:app --reload
Open your browser at http://127.0.0.1:8000/docs to explore and test the interactive API endpoints.

📌 API Endpoints ReferenceMethodEndpointDescriptionGET/System health check and statusGET/beatsFetch paginated classified ECG beats from databasePOST/reclassifyUpdate beat label and log clinician audit trailPOST/trigger-retrainExecute agentic active-learning loop and bump model versionDeveloped by Shreyas Paithane | B.Tech Biomedical Engineering
