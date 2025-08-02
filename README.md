# Autoencoder-based Index Benchmarking and Forecasting (AIBF)

This project implements an Autoencoder-based model to track or replicate the performance of a financial index (e.g., Nifty 50). The goal is to minimize tracking error and explore deep learning-based dimensionality reduction techniques for portfolio construction.

##  Project Objective

To build a machine learning pipeline (using Autoencoders) that:

- Reduces the dimensionality of financial stock features
- Reconstructs or tracks the behavior of a target index (like Nifty 50)
- Evaluates tracking performance using tracking error metrics

##  Files

- `aibf.ipynb`: Main Jupyter notebook containing the model pipeline including:
  - Data preprocessing
  - Autoencoder architecture
  - Training and evaluation
  - Tracking error analysis

##  Methodology

1. **Data Preprocessing**
   - Feature scaling using `StandardScaler`
   - Conversion of time series data to supervised format

2. **Model Design**
   - Autoencoder using `TensorFlow/Keras`
   - Encoder compresses the features into a lower-dimensional space
   - Decoder attempts to reconstruct the original inputs

3. **Training**
   - Optimized using MSE loss
   - Early stopping or custom validation metrics may be applied

4. **Evaluation**
   - Reconstruction accuracy
   - Tracking Error (TE)
   - Visualization of predicted vs actual index returns

## Libraries Used

- `pandas`
- `numpy`
- `matplotlib`
- `sklearn`
- `tensorflow.keras`

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/aibf.git
   cd aibf
   ```
Install required libraries:

```bash
pip install -r requirements.txt
```
Open the notebook:

```bash
jupyter notebook aibf.ipynb
```
Follow the instructions in the notebook to run each cell.

## Results
Dimensionality reduction achieved via Autoencoder.

Model successfully replicates index trends with acceptable tracking error.

Potential for extension into ETF design or portfolio optimization.

## Future Work
Incorporate LSTM or Temporal Convolutional Networks for better time-series modeling.

Experiment with different encoding sizes and regularization techniques.

Extend to multi-index benchmarking or dynamic asset selection.
