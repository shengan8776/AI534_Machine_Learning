# -----------------
# Ensemble: k=[36,37,38], Manhattan Distance, MinMaxScaler(0,2)
# Focused ensemble on the lower k range that performed better on Kaggle
# -----------------

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter
import os

print("=" * 80)
print("MODEL: Ensemble k=[36,37,38], Manhattan, MinMaxScaler(0,2)")
print("=" * 80)

# Load data
train_df = pd.read_csv("income.train.5k.csv")
dev_df = pd.read_csv("income.dev.csv")
test_df = pd.read_csv("income.test.blind.csv")

X_train = train_df.drop(columns=['id', 'target'])
y_train = train_df['target']
X_dev = dev_df.drop(columns=['id', 'target'])
y_dev = dev_df['target']
X_test = test_df.drop(columns=['id'])

numerical_cols = ['age', 'hours']
categorical_cols = [col for col in X_train.columns if col not in numerical_cols]

# Preprocess
preprocessor = ColumnTransformer([
    ('num', MinMaxScaler(feature_range=(0, 2)), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
X_test_scaled = preprocessor.transform(X_test)
y_train_array = y_train.values

print(f"\nData shapes: Train={X_train_scaled.shape}, Dev={X_dev_scaled.shape}, Test={X_test_scaled.shape}")

# k-NN function
def my_knn_manhattan(X_train, y_train, X_test, k):
    predictions = []
    for i in range(len(X_test)):
        query_point = X_test[i]
        distances = np.sum(np.abs(X_train - query_point), axis=1)
        k_indices = np.argpartition(distances, k)[:k]
        k_nearest_labels = y_train[k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        predictions.append(most_common)
    return np.array(predictions)

# Ensemble function
def ensemble_knn(X_train, y_train, X_test, k_values):
    all_predictions = []
    for k in k_values:
        preds = my_knn_manhattan(X_train, y_train, X_test, k)
        all_predictions.append(preds)
    
    all_predictions = np.array(all_predictions)
    final_predictions = []
    
    for i in range(len(X_test)):
        votes = all_predictions[:, i]
        most_common = Counter(votes).most_common(1)[0][0]
        final_predictions.append(most_common)
    
    return np.array(final_predictions)

# Evaluate on dev
k_values = [36, 37, 38]
print(f"\nEvaluating ensemble {k_values} on dev set...")
dev_predictions = ensemble_knn(X_train_scaled, y_train_array, X_dev_scaled, k_values)
dev_error = np.mean(dev_predictions != y_dev.values)
dev_pos_rate = np.mean(dev_predictions == '>50K')

print(f"Dev error: {dev_error:.4f} ({dev_error*100:.2f}%)")
print(f"Dev pos rate: {dev_pos_rate:.4f} ({dev_pos_rate*100:.2f}%)")

# Predict on test
print(f"\nGenerating test predictions...")
test_predictions = ensemble_knn(X_train_scaled, y_train_array, X_test_scaled, k_values)
test_pos_rate = np.mean(test_predictions == '>50K')

print(f"Test pos rate: {test_pos_rate:.4f} ({test_pos_rate*100:.2f}%)")

# Save predictions
os.makedirs("predicted_results", exist_ok=True)
output_df = test_df.copy()
output_df['target'] = test_predictions
output_df.to_csv("predicted_results/test.predicted_ensemble_k36_37_38_manhattan.csv", index=False)

print(f"\n✅ Saved to: predicted_results/test.predicted_ensemble_k36_37_38_manhattan.csv")
print("=" * 80)

