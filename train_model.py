import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib

# Load dataset
df = pd.read_csv("data/organizations-100.csv")

# Drop unnecessary columns
df = df.drop(columns=[
    "Index",
    "Organization Id",
    "Name",
    "Website",
    "Description"
])

# Separate features and target
X = df.drop("Industry", axis=1)
y = df["Industry"]

# Encode target labels
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(y)

# Define categorical columns
categorical_cols = ["Country"]

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ],
    remainder="passthrough"
)

# Create model pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Print evaluation
print("Model Evaluation:\n")
print(classification_report(y_test, y_pred))

# Save model
joblib.dump(model, "models/industry_classifier.pkl")

print("Model saved successfully.")