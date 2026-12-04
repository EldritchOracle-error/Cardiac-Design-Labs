# src/inference.py
from datetime import datetime, timezone
import os
import uuid
import numpy as np
import torch
import wfdb

from database import get_db_connection, init_db
from model import ECG1DCNN
from preprocessing import preprocess_single_beat

# AAMI Inverse Mapping for readable labels
INV_AAMI_MAPPING = {0: "N", 1: "S", 2: "V", 3: "F"}


class ECGInferenceService:

  def __init__(self, model_path="models/artifacts/ecg_cnn_v1.0.0.pt"):
    init_db()
    self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    self.model_version = "v1.0.0"

    # Load Model
    self.model = ECG1DCNN(num_classes=4).to(self.device)
    if os.path.exists(model_path):
      self.model.load_state_dict(
          torch.load(model_path, map_location=self.device)
      )
      print(f"Loaded model checkpoint from {model_path}")
    else:
      print(
          f"Warning: Model checkpoint not found at {model_path}. Using"
          " untrained weights."
      )
    self.model.eval()

  def classify_record(self, record_name="200", data_dir="data/raw", limit=50):
    """Classifies beats from a given MIT-BIH record and persists them to SQLite."""
    record_path = os.path.join(data_dir, record_name)
    if not os.path.exists(record_path + ".dat"):
      print(f"Downloading record {record_name} for inference...")
      wfdb.dl_database("mitdb", dl_dir=data_dir, records=[record_name])

    annotation = wfdb.rdann(record_path, "atr")
    signals, fields = wfdb.rdsamp(record_path)
    signal_channel = signals[:, 0]

    conn = get_db_connection()
    cursor = conn.cursor()

    count = 0
    print(
        f"Running inference on record {record_name} (limit {limit} beats)..."
    )

    with torch.no_grad():
      for r_idx, symbol in zip(annotation.sample, annotation.symbol):
        if count >= limit:
          break
        # Preprocess beat
        processed_beat = preprocess_single_beat(signal_channel, r_idx)
        tensor_beat = (
            torch.tensor(processed_beat).unsqueeze(0).unsqueeze(0).to(self.device
                                                                      )
        )  # [1, 1, 300]

        outputs = self.model(tensor_beat)
        probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]
        pred_idx = int(np.argmax(probabilities))
        confidence = float(probabilities[pred_idx])
        pred_label = INV_AAMI_MAPPING[pred_idx]

        beat_id = str(uuid.uuid4())
        signal_blob = processed_beat.tobytes()
        timestamp = datetime.now(timezone.utc).isoformat()

        cursor.execute(
            """
                    INSERT OR REPLACE INTO classified_beats 
                    (beat_id, source_record, sample_index, signal_blob, current_label, 
                     original_predicted_label, confidence, model_version, classified_at, is_reclassified)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
            (
                beat_id,
                record_name,
                int(r_idx),
                signal_blob,
                pred_label,
                pred_label,
                confidence,
                self.model_version,
                timestamp,
            ),
        )
        count += 1

    conn.commit()
    conn.close()
    print(
        f"Successfully classified and persisted {count} beats from record"
        f" {record_name} into SQLite!"
    )


if __name__ == "__main__":
  service = ECGInferenceService()
  service.classify_record(record_name="200", limit=100)