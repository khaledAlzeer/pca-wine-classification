# Principal Component Analysis (PCA)

A hands-on implementation of **Principal Component Analysis (PCA)** for dimensionality reduction, applied to the **Wine dataset**, followed by classification using **Logistic Regression**.

PCA is a **Feature Extraction** technique (a subfield of **Dimensionality Reduction**). Unlike Feature Selection — which picks a subset of the original features — PCA creates brand-new features (Principal Components) as linear combinations of the original ones, ranked by how much variance in the data they explain.

## Project Overview

This project demonstrates the full pipeline of applying PCA before training a classification model:

1. Load and preprocess the Wine dataset (13 chemical measurement features, 3 target classes/customer segments).
2. Split data into training and test sets.
3. Apply **Feature Scaling** (`StandardScaler`) — a required step before PCA, since PCA is sensitive to the scale of each feature.
4. Apply **PCA** to reduce the 13 original features down to **2 Principal Components** (PC1, PC2).
5. Inspect the **Explained Variance Ratio** to understand how much information is retained.
6. (Bonus) Build a **Scree Plot** to determine the optimal number of components using cumulative explained variance.
7. Train a **Logistic Regression** classifier on the reduced 2D data.
8. Evaluate the model using a **Confusion Matrix** and **Accuracy Score**.
9. Visualize the **Decision Boundary** on both training and test sets.

## Why PCA?

- Reduces the number of dimensions, making high-dimensional data easier to visualize and interpret.
- Speeds up model training by reducing the number of input features.
- Removes multicollinearity between correlated features.
- Helps mitigate overfitting on high-dimensional data.

## Dataset

The `Wine.csv` dataset contains 13 chemical analysis measurements (e.g., Alcohol, Malic Acid, Ash, Hue, Proline...) for wine samples, along with a label indicating which of 3 customer segments (cultivars) each wine belongs to.

## Tech Stack

- Python 3
- NumPy
- Pandas
- Matplotlib
- Scikit-learn (`StandardScaler`, `PCA`, `LogisticRegression`, `confusion_matrix`, `accuracy_score`)

## Project Structure

```
.
├── Wine.csv                      # Dataset
├── pca_wine_classification.ipynb # Main notebook (Google Colab)
└── README.md                     # Project documentation
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/khaledAlzeer/pca-wine-classification.git
   cd pca-wine-classification
   ```
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib scikit-learn
   ```
3. Open `pca_wine_classification.ipynb` in Jupyter Notebook, JupyterLab, or upload it to [Google Colab](https://colab.research.google.com/).
4. Make sure `Wine.csv` is in the same directory (or uploaded to your Colab session), then run all cells in order.

## Key Concepts Covered

| Concept | Description |
|---|---|
| Feature Extraction vs. Feature Selection | PCA builds new features rather than selecting from existing ones |
| Feature Scaling | Required before PCA to prevent large-scale features from dominating |
| Principal Components | New uncorrelated axes that capture maximum variance in the data |
| Explained Variance Ratio | Measures how much information (variance) each component retains |
| Data Leakage Prevention | `fit_transform` on training data, `transform` only on test data |
| Decision Boundary Visualization | Made possible in 2D thanks to PCA reducing the feature space |

## Results

The notebook prints the confusion matrix and accuracy score of the Logistic Regression model trained on the PCA-reduced features, and visualizes the decision boundaries for both the training and test sets.

## License

This project is for educational purposes.
