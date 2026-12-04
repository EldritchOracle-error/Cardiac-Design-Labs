from datetime import datetime, timezone
from database import get_db_connection

def simulate_feedback():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Pick one beat from classified_beats to simulate clinician correction
    cursor.execute("SELECT beat_id, current_label FROM classified_beats WHERE is_reclassified = 0 LIMIT 1")
    row = cursor.fetchone()
    
    if not row:
        print("No beats found in database. Run inference.py first!")
        conn.close()
        return
        
    beat_id = row["beat_id"]
    old_label = row["current_label"]
    new_label = "V" if old_label != "V" else "S" # Switch label to simulate correction
    
    print(f"Simulating clinician correction for beat {beat_id}: {old_label} -> {new_label}")
    
    # Update classified_beats table
    cursor.execute("""
        UPDATE classified_beats 
        SET current_label = ?, is_reclassified = 1 
        WHERE beat_id = ?
    """, (new_label, beat_id))
    
    # Log into reclassification audit trail
    timestamp = datetime.now(timezone.utc).isoformat()
    cursor.execute("""
        INSERT INTO reclassification_audit 
        (beat_id, old_label, new_label, reviewer_id, original_model_version, reclassified_at, consumed_in_retrain)
        VALUES (?, ?, ?, ?, ?, ?, 0)
    """, (beat_id, old_label, new_label, "Dr. Sharma", "v1.0.0", timestamp))
    
    conn.commit()
    conn.close()
    print("Successfully simulated clinician feedback!")

if __name__ == "__main__":
    simulate_feedback()