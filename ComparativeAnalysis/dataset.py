import torch
from torch.utils.data import BatchSampler, SequentialSampler

class StockDataset(torch.utils.data.Dataset):
    def __init__(self, df, index, preconvert_tensors=False):
        """
        Stock dataset for cross-sectional time-series data.
        
        Args:
            df: DataFrame with features and 'label' column
            index: Array of indices for each sample
            preconvert_tensors: If True, pre-convert data to float32 tensors
                               (faster for MPS/GPU, uses more memory)
        """
        data = df[df.columns.drop(["label"])].values
        label = df["label"].values
        
        if preconvert_tensors:
            # Pre-convert to float32 tensors for faster GPU transfer
            self.data = torch.from_numpy(data).float()
            self.label = torch.from_numpy(label).float()
        else:
            self.data = data
            self.label = label
        
        self.index = index
        self.preconverted = preconvert_tensors

    def __len__(self):
        return len(self.index)  

    def __getitem__(self, idx):
        idx_list = self.index[idx]
        data = self.data[idx_list]
        label = self.label[idx_list]
        return (data, label)

class DynamicBatchSampler(BatchSampler):
    def __init__(self, dataset, batch_sizes):
        self.dataset = dataset
        self.total_batches = batch_sizes.shape[0]
        self.batch_sizes = batch_sizes
        self.iter_batch_sizes = iter(self.batch_sizes)
        

    def __iter__(self):
        batch_size = next(self.iter_batch_sizes, None)
        sampler = SequentialSampler(self.dataset)
        batch = []

        for idx in sampler:
            batch.append(idx)
            if len(batch) == batch_size:
                yield batch
                batch = []
                batch_size = next(self.iter_batch_sizes, None)
                if batch_size is None:
                    self.iter_batch_sizes = iter(self.batch_sizes)
                    break

        if batch:
            # Yield the last batch
            yield batch

    def __len__(self):
        return self.total_batches
