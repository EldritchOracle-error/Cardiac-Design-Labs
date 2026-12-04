from dataset import DS1_RECORDS, ECGDataset

print("Initializing ECGDataset for record:", DS1_RECORDS[:1])
ds = ECGDataset(DS1_RECORDS[:1])

print("Total beats loaded:", len(ds))
print("Tensor shape of first beat:", ds[0][0].shape)
print("Label of first beat:", ds[0][1])