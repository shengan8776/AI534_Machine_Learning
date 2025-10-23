# -----------------
# Part 4.3: k-NN with Manhattan Distance
# -----------------
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter

print("=" * 60)
print("Part 4.3: k-NN with Manhattan Distance")
print("=" * 60)

# -----------------
# 1. LOAD AND PREPROCESS DATA
# -----------------
print("\n1. Loading and preprocessing data...")

train_df = pd.read_csv("income.train.5k.csv")
dev_df = pd.read_csv("income.dev.csv")

X_train = train_df.drop(columns=['id', 'target'])
y_train = train_df['target']
X_dev = dev_df.drop(columns=['id', 'target'])
y_dev = dev_df['target']

# Preprocess with smart binarization + scaling
numerical_cols = ['age', 'hours']
categorical_cols = [col for col in X_train.columns if col not in numerical_cols]

preprocessor = ColumnTransformer([
    ('num', MinMaxScaler(feature_range=(0, 2)), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
y_train_array = y_train.values

print(f"Training set: {X_train_scaled.shape}")
print(f"Dev set: {X_dev_scaled.shape}")

# -----------------
# 2. IMPLEMENT K-NN WITH MANHATTAN DISTANCE
# -----------------

def my_knn_predict_manhattan(X_train, y_train, X_test, k):
    """k-NN implementation using Manhattan distance."""
    predictions = []
    
    for i in range(len(X_test)):
        query_point = X_test[i]
        
        # Manhattan distance: sum(|x_i - y_i|)
        diff = X_train - query_point
        distances = np.sum(np.abs(diff), axis=1)
        
        # Use argpartition for efficiency
        k_indices = np.argpartition(distances, k)[:k]
        k_nearest_labels = y_train[k_indices]
        
        # Majority vote
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        predictions.append(most_common)
    
    return np.array(predictions)


# -----------------
# 3. EVALUATE FOR K = 1 TO 99 (ODD VALUES)
# -----------------
print("\n2. Evaluating Manhattan distance for k=1 to 99 (odd values)...")

best_k = -1
best_dev_error = float('inf')

for k in range(1, 101, 2):
    # Predict on training and dev sets
    train_predictions = my_knn_predict_manhattan(X_train_scaled, y_train_array, X_train_scaled, k)
    dev_predictions = my_knn_predict_manhattan(X_train_scaled, y_train_array, X_dev_scaled, k)
    
    # Calculate errors
    train_error = np.mean(train_predictions != y_train_array)
    dev_error = np.mean(dev_predictions != y_dev.values)
    
    # Calculate positive rates
    train_pos_rate = np.mean(train_predictions == '>50K')
    dev_pos_rate = np.mean(dev_predictions == '>50K')
    
    print(f"k={k}\ttrain_err: {train_error:.3f} (+:{train_pos_rate:.3f})\tdev_err: {dev_error:.3f} (+:{dev_pos_rate:.3f})")
    
    # Track best k
    if dev_error < best_dev_error:
        best_dev_error = dev_error
        best_k = k

print(f"\nBest k found: {best_k} with dev error: {best_dev_error:.3f}")

# -----------------
# 4. COMPARE WITH EUCLIDEAN DISTANCE
# -----------------
print("\n3. Comparison with Euclidean distance (from Part 3.2):")
print("=" * 60)
print("Euclidean distance (Part 3.2):")
print("  1-NN dev error: ~23.9%")
print("  Best dev error: 14.3% (k=41)")
print()
print("Manhattan distance (Part 4.3):")
print(f"  1-NN dev error: {best_dev_error:.1%} (approximate from output)")
print(f"  Best dev error: {best_dev_error:.1%} (k={best_k})")
print("=" * 60)

