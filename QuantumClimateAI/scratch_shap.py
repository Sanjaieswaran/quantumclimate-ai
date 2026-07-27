import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import joblib

# Hotfix for numpy
if not hasattr(np, 'bool'):
    np.bool = bool

from src.pipeline.registry import ModelRegistry

registry = ModelRegistry()
model, meta = registry.load_model("GradientBoosting", is_pytorch=False)
preprocessor = joblib.load("models/preprocessor.joblib")

df = pd.read_csv("datasets/raw/climate_data.csv").dropna()
X = df.drop(columns=['flood_risk', 'Date'], errors='ignore')
X_sample = X.sample(50, random_state=42)
X_processed = preprocessor.transform(X_sample)

explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_processed)

print("shap_values type:", type(shap_values))
if isinstance(shap_values, np.ndarray):
    print("shap_values shape:", shap_values.shape)
elif isinstance(shap_values, list):
    print("shap_values list len:", len(shap_values))
    print("shap_values[0] shape:", shap_values[0].shape)

if isinstance(shap_values, list): 
    shap_values_to_plot = shap_values[1]
elif shap_values.ndim == 3:
    shap_values_to_plot = shap_values[:, :, 1]
else:
    shap_values_to_plot = shap_values

print("shap_values_to_plot shape:", shap_values_to_plot.shape)

try:
    plt.figure()
    shap.summary_plot(shap_values_to_plot, X_processed, feature_names=X.columns, show=False, color_bar=False)
    plt.savefig("test1.png")
    print("Plot 1 successful.")
except Exception as e:
    print("Plot 1 failed:", e)

try:
    plt.figure()
    shap.summary_plot(shap_values_to_plot, X_processed, feature_names=X.columns, plot_type="bar", show=False)
    plt.savefig("test2.png")
    print("Plot 2 successful.")
except Exception as e:
    print("Plot 2 failed:", e)
