from sklearn.metrics import classification_report, confusion_matrix
import torch
from torch.utils.data import DataLoader

from dataset import DS2_RECORDS, ECGDataset
from model import ECG1DCNN

INV_AAMI_MAPPING = {0: 'N', 1: 'S', 2: 'V', 3: 'F'}


def evaluate_model():
  device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
  print(f'Using device: {device}')

  # 1. Load Held-Out Test Dataset (DS2 Records - Unseen Patients)
  print('Loading DS2 Test Dataset (Unseen Patients)...')
  test_dataset = ECGDataset(DS2_RECORDS)
  test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)
  print(f'Test batches loaded: {len(test_loader)}')

  # 2. Load Trained Model Checkpoint
  model = ECG1DCNN(num_classes=4).to(device)
  model_path = 'models/artifacts/ecg_cnn_v1.0.0.pt'
  model.load_state_dict(torch.load(model_path, map_location=device))
  model.eval()
  print(f'Loaded model from {model_path}')

  # 3. Run Evaluation
  all_preds = []
  all_labels = []

  print('\nRunning Evaluation on DS2 Test Set...')
  with torch.no_grad():
    for batch_x, batch_y in test_loader:
      batch_x = batch_x.to(device)
      outputs = model(batch_x)
      _, predicted = torch.max(outputs, 1)

      all_preds.extend(predicted.cpu().numpy())
      all_labels.extend(batch_y.numpy())

  # 4. Print Metrics
  print('\n--- AAMI EC57 Test Evaluation Results (DS2 Set) ---')
  target_names = ['Normal (N)', 'Supraventricular (S)', 'Ventricular (V)', 'Fusion (F)']
  
  print('\nConfusion Matrix:')
  print(confusion_matrix(all_labels, all_preds))

  print('\nClassification Report:')
  print(classification_report(all_labels, all_preds, target_names=target_names, zero_division=0))


if __name__ == '__main__':
  evaluate_model()