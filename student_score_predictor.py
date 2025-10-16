
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier  
from sklearn.ensemble import RandomForestClassifier

# Load the dataset
df = pd.read_csv("datasets.csv")




# Drop unused column
df = df.drop('PlaceofBirth', axis=1)


# Preprocessing

target = df.pop('Class')
X = pd.get_dummies(df)
le = LabelEncoder()
y = le.fit_transform(target)


# Train-test split


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)

# Feature selection with RandomForest


forest = RandomForestClassifier(n_estimators=1000, random_state=0, n_jobs=-1)
forest.fit(X_train, y_train)

# Select top features manually or by importance
selected_features = ['VisITedResources', 'raisedhands', 'AnnouncementsView',
                     'StudentAbsenceDays_Above-7', 'StudentAbsenceDays_Under-7', 'Discussion']
X_train_new = X_train[selected_features].copy()
X_test_new = X_test[selected_features].copy()

# Scale data
scaler = StandardScaler().fit(X_train_new)
X_train_scaled = scaler.transform(X_train_new)
X_test_scaled = scaler.transform(X_test_new)

# Train classifier model



final_model = GradientBoostingClassifier(random_state=7, n_estimators=400)
final_model.fit(X_train_scaled, y_train)

# Save model, scaler and label encoder
joblib.dump(final_model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model, Scaler, and LabelEncoder saved successfully.")
