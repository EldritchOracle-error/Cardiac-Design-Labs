# src/app.py
from datetime import datetime, timezone
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Absolute imports
from database import get_db_connection
from agent import run_agentic_retraining

app = FastAPI(title="ECG AI Agentic Backend", version="1.0.0")

class ReclassifyRequest(BaseModel):
    beat_id: str
    new_label: str
    reviewer_id: str

@app.get("/")
def root():
    return {"status": "online", "message": "Cardiac Design Labs ECG AI Agentic Backend is running."}

@app.get("/beats")
def get_beats(limit: int = 20):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT beat_id, source_record, sample_index, current_label, 
               original_predicted_label, confidence, model_version, is_reclassified 
        FROM classified_beats LIMIT ?
    """, (limit,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

@app.post("/reclassify")
def reclassify_beat(req: ReclassifyRequest):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("SELECT current_label, model_version FROM classified_beats WHERE beat_id = ?", (req.beat_id,))
    row = cursor.fetchone()
    if not row:
        conn.close()
        raise HTTPException(status_code=404, detail="Beat not found.")
        
    old_label = row["current_label"]
    model_version = row["model_version"]
    
    # Update beat label
    cursor.execute("""
        UPDATE classified_beats 
        SET current_label = ?, is_reclassified = 1 
        WHERE beat_id = ?
    """, (req.new_label, req.beat_id))
    
    # Audit trail log
    timestamp = datetime.now(timezone.utc).isoformat()
    cursor.execute("""
        INSERT INTO reclassification_audit 
        (beat_id, old_label, new_label, reviewer_id, original_model_version, reclassified_at, consumed_in_retrain)
        VALUES (?, ?, ?, ?, ?, ?, 0)
    """, (req.beat_id, old_label, req.new_label, req.reviewer_id, model_version, timestamp))
    
    conn.commit()
    conn.close()
    return {"status": "success", "message": f"Beat {req.beat_id} reclassified from {old_label} to {req.new_label}"}

@app.post("/trigger-retrain")
def trigger_retrain():
    try:
        run_agentic_retraining()
        return {"status": "success", "message": "Agentic retraining completed successfully. Model v1.1.0 updated."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))