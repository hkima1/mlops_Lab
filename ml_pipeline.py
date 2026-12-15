from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PLOT_DIR = Path("artifacts/plots")
PLOT_DIR.mkdir(parents=True, exist_ok=True)

# Load Iris dataset
data = pd.read_csv('https://raw.githubusercontent.com/mwaskom/seaborn-data/master/iris.csv')
# Display the first few rows
print(data.head())

# Summary of the dataset
print(data.info())
print(data.describe())
print("Missing values in the dataset:\n", data.isnull().sum())

data.hist(figsize=(8, 6))
plt.savefig(PLOT_DIR / "iris_histograms.png", bbox_inches="tight")
plt.close()


import seaborn as sns
pairplot = sns.pairplot(data, hue='species', markers=["o", "s", "D"])
pairplot.savefig(PLOT_DIR / "iris_pairplot.png", bbox_inches="tight")
plt.close(pairplot.fig)

sns.boxplot(x='species', y='sepal_length', data=data)
plt.title('Sepal Length Distribution by Species')
plt.savefig(PLOT_DIR / "iris_sepal_length_boxplot.png", bbox_inches="tight")
plt.close()

sns.violinplot(x='species', y='petal_length', data=data)
plt.title('Petal Length Distribution by Species')
plt.savefig(PLOT_DIR / "iris_petal_length_violinplot.png", bbox_inches="tight")
plt.close()

# Create a new feature: sepal_area
data['sepal_area'] = data['sepal_length'] * data['sepal_width']
# Create a new feature: petal_area
data['petal_area'] = data['petal_length'] * data['petal_width']
# Display the new features
print(data[['sepal_area', 'petal_area']].head())

from sklearn.preprocessing import StandardScaler
# Select numerical columns
numerical_cols = ['sepal_length', 'sepal_width', 'petal_length',
'petal_width', 'sepal_area', 'petal_area']
# Apply Standard Scaling
scaler = StandardScaler()
data[numerical_cols] = scaler.fit_transform(data[numerical_cols])
# Display scaled features
print(data[numerical_cols].head())


from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
# Split data into features and target
X = data.drop('species', axis=1)
y = data['species']
# Split into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y,
test_size=0.2, random_state=42)
# Build an ML pipeline with preprocessing and model training steps
pipeline = Pipeline(steps=[
('classifier', RandomForestClassifier(n_estimators=100,
random_state=42))
])
# Train the pipeline
pipeline.fit(X_train, y_train)



from sklearn.metrics import accuracy_score, classification_report
# Predict on test set
y_pred = pipeline.predict(X_test)
# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Model Accuracy: {accuracy:.2f}")
# Classification report
print(classification_report(y_test, y_pred))