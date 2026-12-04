import os
import sqlite3

DB_PATH = "data/ecg_system.db"


def get_db_connection():
  os.makedirs("data", exist_ok=True)
  conn = sqlite3.connect(DB_PATH)
  # Enable Write Ahead Logging (WAL) mode for concurrency and safety
  conn.execute("PRAGMA journal_mode=WAL;")
  conn.row_factory = sqlite3.Row
  return conn


def init_db():
  conn = get_db_connection()
  cursor = conn.cursor()

  # Table 1: Classified Beats 
  cursor.execute("""
        CREATE TABLE IF NOT EXISTS classified_beats (
            beat_id TEXT PRIMARY KEY,
            source_record TEXT NOT NULL,
            sample_index INTEGER NOT NULL,
            signal_blob BLOB NOT NULL,
            current_label TEXT NOT NULL,
            original_predicted_label TEXT NOT NULL,
            confidence REAL NOT NULL,
            model_version TEXT NOT NULL,
            classified_at TEXT NOT NULL,
            is_reclassified INTEGER DEFAULT 0
        )
    """)

  # Table 2: Reclassification Audit Trail 
  cursor.execute("""
        CREATE TABLE IF NOT EXISTS reclassification_audit (
            audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
            beat_id TEXT NOT NULL,
            old_label TEXT NOT NULL,
            new_label TEXT NOT NULL,
            reviewer_id TEXT NOT NULL,
            original_model_version TEXT NOT NULL,
            reclassified_at TEXT NOT NULL,
            consumed_in_retrain INTEGER DEFAULT 0,
            FOREIGN KEY (beat_id) REFERENCES classified_beats(beat_id)
        )
    """)

  # Table 3: Model Version Registry 
  cursor.execute("""
        CREATE TABLE IF NOT EXISTS model_registry (
            model_version TEXT PRIMARY KEY,
            artifact_path TEXT NOT NULL,
            parent_version TEXT,
            macro_f1 REAL NOT NULL,
            minority_f1_v REAL NOT NULL,
            status TEXT NOT NULL,
            gate_decision_reason TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    """)

  conn.commit()
  conn.close()
  print("SQLite WAL database initialized successfully with 3 core tables.")


if __name__ == "__main__":
  init_db()