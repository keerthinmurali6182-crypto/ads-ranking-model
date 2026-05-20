import torch
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np

class AdsDataset(Dataset):
    def __init__(self, csv_file=None, num_samples=1000):
        """
        Generates dummy data if no csv_file is provided to make the repo instantly runnable.
        """
        if csv_file:
            self.df = pd.read_csv(csv_file)
        else:
            self.df = self._generate_dummy_data(num_samples)
            
        # Feature columns
        self.sparse_features = ['user_id', 'ad_id', 'device', 'slot_id']
        self.dense_features = ['user_age', 'historical_ctr', 'ad_bid']
        
        # Determine embedding sizes for sparse features: {feature_name: (num_classes, embedding_dim)}
        self.sparse_dims = {feat: (self.df[feat].nunique() + 1, 16) for feat in self.sparse_features}
        
    def _generate_dummy_data(self, num_samples):
        np.random.seed(42)
        data = {
            'user_id': np.random.randint(0, 500, size=num_samples),
            'ad_id': np.random.randint(0, 100, size=num_samples),
            'device': np.random.randint(0, 3, size=num_samples),
            'slot_id': np.random.randint(0, 5, size=num_samples),
            'user_age': np.random.uniform(18, 70, size=num_samples),
            'historical_ctr': np.random.uniform(0.001, 0.1, size=num_samples),
            'ad_bid': np.random.uniform(0.1, 5.0, size=num_samples),
            'click': np.random.choice([0, 1], p=[0.85, 0.15], size=num_samples),
            'conversion': np.random.choice([0, 1], p=[0.95, 0.05], size=num_samples)
        }
        return pd.DataFrame(data)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        
        sparse_tensor = torch.tensor([row[f] for f in self.sparse_features], dtype=torch.long)
        dense_tensor = torch.tensor([row[f] for f in self.dense_features], dtype=torch.float32)
        
        # Targets for Multi-Task Learning
        click_target = torch.tensor(row['click'], dtype=torch.float32)
        conversion_target = torch.tensor(row['conversion'], dtype=torch.float32)
        
        return sparse_tensor, dense_tensor, click_target, conversion_target

def get_dataloader(batch_size=64, num_samples=1000):
    dataset = AdsDataset(num_samples=num_samples)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True), dataset.sparse_dims, len(dataset.dense_features)