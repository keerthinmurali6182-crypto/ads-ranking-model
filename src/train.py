import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_dataloader
from model import AdsRankingModel
from sklearn.metrics import roc_auc_score
import numpy as np

def train():
    # Hyperparameters
    EPOCHS = 5
    BATCH_SIZE = 64
    LEARNING_RATE = 0.001
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training on device: {device}")
    
    # Data Setup
    dataloader, sparse_dims, dense_dim = get_dataloader(batch_size=BATCH_SIZE, num_samples=5000)
    
    # Model initialization
    model = AdsRankingModel(sparse_dims, dense_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.BCELoss() # Binary Cross Entropy for classification targets
    
    # Training Loop
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        all_ctr_targets, all_ctr_preds = [], []
        all_cvr_targets, all_cvr_preds = [], []
        
        for sparse_inputs, dense_inputs, ctr_targets, cvr_targets in dataloader:
            sparse_inputs = sparse_inputs.to(device)
            dense_inputs = dense_inputs.to(device)
            ctr_targets = ctr_targets.to(device)
            cvr_targets = cvr_targets.to(device)
            
            # Forward pass
            ctr_preds, cvr_preds = model(sparse_inputs, dense_inputs)
            
            # Compute Loss for both tasks
            loss_ctr = criterion(ctr_preds, ctr_targets)
            loss_cvr = criterion(cvr_preds, cvr_targets)
            
            # Joint Multi-Task Loss optimization
            loss = loss_ctr + loss_cvr 
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Save for evaluation metrics
            all_ctr_targets.extend(ctr_targets.cpu().numpy())
            all_ctr_preds.extend(ctr_preds.detach().cpu().numpy())
            all_cvr_targets.extend(cvr_targets.cpu().numpy())
            all_cvr_preds.extend(cvr_preds.detach().cpu().numpy())
            
        # Metric calculation (AUC-ROC is the standard for Ads Ranking)
        ctr_auc = roc_auc_score(all_ctr_targets, all_ctr_preds)
        cvr_auc = roc_auc_score(all_cvr_targets, all_cvr_preds)
        
        print(f"Epoch {epoch+1}/{EPOCHS} | "
              f"Loss: {total_loss/len(dataloader):.4f} | "
              f"CTR AUC: {ctr_auc:.4f} | "
              f"CVR AUC: {cvr_auc:.4f}")

    # Save model artifact
    torch.save(model.state_dict(), 'ads_ranking_model.pth')
    print("Model successfully trained and saved as 'ads_ranking_model.pth'!")

if __name__ == "__main__":
    train()