# Multi-Task Learning for Large-Scale Ads Personalization & Ranking

This repository implements a deep learning neural network system for **Ads Ranking** (CTR & CVR prediction) using PyTorch. It leverages embedding techniques for high-cardinality categorical features and uses a joint multi-task architecture to optimize predictions efficiently.

## 🚀 Key Features
* **Multi-Task Optimization:** Jointly predicts Click-Through Rate (CTR) and Conversion Rate (CVR).
* **Sparse Embedding Pipelines:** Handles high-cardinality entities (User ID, Ad ID) cleanly using specialized Embedding layers.
* **Evaluation Metrics:** Evaluated using industry-standard **AUC-ROC** curves rather than standard accuracy to mitigate highly imbalanced positive label scenarios.

## 📦 Installation
```bash
pip install -r requirements.txt
python src/train.py

pip install streamlit
streamlit run app.py
