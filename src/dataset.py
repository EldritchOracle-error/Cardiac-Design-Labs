import os
import numpy as np
import torch
from torch.utils.data import Dataset
import wfdb

from preprocessing import preprocess_single_beat

# Standard De Chazal Inter-Patient Record Splits
DS1_RECORDS = [
    '101',
    '106',
    '108',
    '109',
    '112',
    '114',
    '115',
    '116',
    '118',
    '119',
    '122',
    '124',
    '201',
    '203',
    '205',
    '207',
    '208',
    '209',
    '215',
    '220',
    '223',
    '230',
]
DS2_RECORDS = [
    '100',
    '103',
    '105',
    '111',
    '113',
    '117',
    '121',
    '123',
    '200',
    '202',
    '210',
    '212',
    '213',
    '214',
    '219',
    '221',
    '222',
    '228',
    '231',
    '232',
    '233',
    '234',
]

# AAMI EC57 Symbol Mapping Dictionary
AAMI_MAPPING = {
    'N': 0,
    'L': 0,
    'R': 0,
    'e': 0,
    'j': 0,  # Class 0: Normal / LBBB / RBBB
    'A': 1,
    'a': 1,
    'J': 1,
    'S': 1,  # Class 1: Supraventricular Ectopic
    'V': 2,
    'E': 2,  # Class 2: Ventricular Ectopic
    'F': 3,  # Class 3: Fusion Beats
    # 'Q': 4 # (Optional/Ignored or mapped if needed, usually excluded per AAMI)
}


class ECGDataset(Dataset):

  def __init__(self, record_list, data_dir='data/raw'):
    self.beats = []
    self.labels = []
    self.record_ids = []

    os.makedirs(data_dir, exist_ok=True)

    for rec in record_list:
      try:
        # Download record from PhysioNet if not already local
        record_path = os.path.join(data_dir, rec)
        if not os.path.exists(record_path + '.dat'):
          wfdb.dl_database('mitdb', dl_dir=data_dir, records=[rec])

        annotation = wfdb.rdann(record_path, 'atr')
        signals, fields = wfdb.rdsamp(record_path)

        # Use Modified Limb Lead II (MLII) which is typically index 0 or 1
        signal_channel = (
            signals[:, 0]
            if 'MLII' in fields['sig_name']
            else signals[:, fields['sig_name'].index('MLII')
                         if 'MLII' in fields['sig_name'] else 0]
        )

        for r_idx, symbol in zip(annotation.sample, annotation.symbol):
          if symbol in AAMI_MAPPING:
            processed_beat = preprocess_single_beat(signal_channel, r_idx)
            self.beats.append(processed_beat)
            self.labels.append(AAMI_MAPPING[symbol])
            self.record_ids.append(rec)

      except Exception as e:
        print(f'Error processing record {rec}: {e}')

    self.beats = np.array(self.beats, dtype=np.float32)
    # Reshape for PyTorch Conv1d: [Batch, Channels=1, Length=300]
    self.beats = np.expand_dims(self.beats, axis=1)
    self.labels = np.array(self.labels, dtype=np.int64)

  def __len__(self):
    return len(self.labels)

  def __getitem__(self, idx):
    return torch.tensor(self.beats[idx]), torch.tensor(self.labels[idx])