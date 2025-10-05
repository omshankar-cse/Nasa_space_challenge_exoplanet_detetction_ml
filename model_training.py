import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

# --- 1. Load Data ---
file_path = 'processed_kepler_data.csv'
try:
    df = pd.read_csv(file_path)
    print("Processed data loaded successfully.")
except FileNotFoundError:
    print(f"File loading error: '{file_path}' not found.")
    exit() # Exit the script if the data isn't there

# --- 2. Separate Features (X) and Target (y) ---
y = df['is_exoplanet']
X = df.drop('is_exoplanet', axis=1)

# --- 3. Split Data into Training and Testing sets ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("Data split into training and testing sets.")

# --- 4. Scale the Feature Data ---
# Initialize the scaler
scaler = StandardScaler()
# Fit the scaler ONLY on the training data and then transform it
X_train_scaled = scaler.fit_transform(X_train)
# Use the SAME fitted scaler to transform the test data
X_test_scaled = scaler.transform(X_test)
print("Feature data has been scaled.")

# --- 5. Train the Model ---
# Initialize and train the model on the SCALED training data
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
print("Training the Random Forest model...")
rf_classifier.fit(X_train_scaled, y_train)
print("Model training complete.")

# --- 6. Evaluate the Model ---
# Make predictions on the SCALED test data
print("Making predictions on the test set...")
y_pred = rf_classifier.predict(X_test_scaled)

# Calculate and print the overall accuracy
accuracy = accuracy_score(y_test, y_pred)
print(f"\nOverall Model Accuracy: {accuracy:.4f}\n")

# Generate and print the detailed classification report
report = classification_report(y_test, y_pred, target_names=['Not Exoplanet', 'Exoplanet'])
print("Classification Report:")
print(report)

# Generate and visualize the confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Not Exoplanet', 'Exoplanet'],
            yticklabels=['Not Exoplanet', 'Exoplanet'])
plt.xlabel('Predicted Label')
plt.ylabel('True Label')
plt.title('Confusion Matrix')
plt.show()

# --- 7. Save the Necessary Artifacts ---
# This is the crucial step for the Streamlit app

# 1. Save the trained model
joblib.dump(rf_classifier, 'exoplanet_classifier.joblib')
# 2. Save the scaler object
joblib.dump(scaler, 'scaler.joblib')
# 3. Save the list of column names
model_columns = list(X.columns)
joblib.dump(model_columns, 'model_columns.joblib')

print("\nSuccess! Model, scaler, and column list have been saved.")
print("You can now run your Streamlit app.")
