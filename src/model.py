import torch
import torch.nn as nn

class AdsRankingModel(nn.Module):
    def __init__(self, sparse_dims, dense_dim, hidden_dims=[128, 64]):
        super(AdsRankingModel, self).__init__()
        
        # 1. Embedding layers for Categorical/Sparse Features
        self.embeddings = nn.ModuleDict({
            feat: nn.Embedding(num_embeddings=dim[0], embedding_dim=dim[1])
            for feat, dim in sparse_dims.items()
        })
        
        total_sparse_dim = sum([dim[1] for dim in sparse_dims.values()])
        input_dim = total_sparse_dim + dense_dim
        
        # 2. Shared Bottom Representation Layers
        bottom_layers = []
        curr_dim = input_dim
        for h_dim in hidden_dims:
            bottom_layers.append(nn.Linear(curr_dim, h_dim))
            bottom_layers.append(nn.ReLU())
            bottom_layers.append(nn.Dropout(0.2))
            curr_dim = h_dim
            
        self.shared_bottom = nn.Sequential(*bottom_layers)
        
        # 3. Task-Specific Towers (CTR Tower & CVR Tower)
        self.ctr_tower = nn.Sequential(
            nn.Linear(curr_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
        
        self.cvr_tower = nn.Sequential(
            nn.Linear(curr_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, sparse_inputs, dense_inputs):
        # Process embeddings
        embedded = []
        for i, (feat, _) in enumerate(self.embeddings.items()):
            embedded.append(self.embeddings[feat](sparse_inputs[:, i]))
            
        # Concatenate sparse embeddings and dense features
        x = torch.cat(embedded + [dense_inputs], dim=1)
        
        # Shared bottom forward pass
        shared_features = self.shared_bottom(x)
        
        # Independent task predictions
        ctr_pred = self.ctr_tower(shared_features).squeeze(-1)
        cvr_pred = self.cvr_tower(shared_features).squeeze(-1)
        
        return ctr_pred, cvr_pred