# -----------------
# My k-NN Implementation with Numpy Tricks
# -----------------
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter
import time

print("=" * 60)
print("My k-NN Implementation")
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
# 2. IMPLEMENT K-NN WITH NUMPY TRICKS
# -----------------

def my_knn_predict(X_train, y_train, X_test, k, metric='euclidean'):
    """
    My k-NN implementation using vectorized numpy operations.
    
    Numpy tricks used:
    1. Broadcasting: X_train - query_point (matrix - vector)
    2. np.linalg.norm with axis=1 for vectorized distance computation
    3. np.argpartition for O(n) selection of k smallest
    4. Slicing for efficient array operations
    """
    predictions = []
    
    # Loop through each test example
    for i in range(len(X_test)):
        query_point = X_test[i]  # Shape: (d,)
        
        # TRICK 1: Broadcasting - compute differences for all training points at once
        # X_train: (n, d), query_point: (d,) -> diff: (n, d)
        diff = X_train - query_point
        
        # TRICK 2: Vectorized distance computation using np.linalg.norm with axis=1
        if metric == 'euclidean':
            # Euclidean: sqrt(sum(diff^2)) for each row
            distances = np.linalg.norm(diff, axis=1)
        elif metric == 'manhattan':
            # Manhattan: sum(|diff|) for each row
            distances = np.sum(np.abs(diff), axis=1)
        
        # TRICK 3: Use argpartition instead of argsort for O(n) instead of O(n log n)
        # argpartition(distances, k) puts k smallest at indices [0:k] without sorting
        k_indices = np.argpartition(distances, k)[:k]
        
        # TRICK 4: Slicing - efficiently get labels of k nearest neighbors
        k_nearest_labels = y_train[k_indices]
        
        # Majority vote
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        predictions.append(most_common)
    
    return np.array(predictions)


# -----------------
# 3. TEST THE IMPLEMENTATION
# -----------------
print("\n2. Testing k-NN implementation with k=99 (Euclidean distance)...")

k = 99

# Time the training prediction
start_time = time.time()
train_predictions = my_knn_predict(X_train_scaled, y_train_array, X_train_scaled, k)
train_time = time.time() - start_time

# Time the dev prediction
start_time = time.time()
dev_predictions = my_knn_predict(X_train_scaled, y_train_array, X_dev_scaled, k)
dev_time = time.time() - start_time

# Calculate errors
train_error = np.mean(train_predictions != y_train_array)
dev_error = np.mean(dev_predictions != y_dev.values)

print(f"\nResults for k={k}:")
print(f"  Training error: {train_error:.3f} ({train_error*100:.1f}%)")
print(f"  Dev error: {dev_error:.3f} ({dev_error*100:.1f}%)")
print(f"  Training prediction time: {train_time:.2f} seconds")
print(f"  Dev prediction time: {dev_time:.2f} seconds")

# -----------------
# 4. COMPARE WITH SKLEARN
# -----------------
print("\n3. Comparing with sklearn implementation...")

from sklearn.neighbors import KNeighborsClassifier

knn_sklearn = KNeighborsClassifier(n_neighbors=k)
knn_sklearn.fit(X_train_scaled, y_train)

sklearn_train_pred = knn_sklearn.predict(X_train_scaled)
sklearn_dev_pred = knn_sklearn.predict(X_dev_scaled)

sklearn_train_error = np.mean(sklearn_train_pred != y_train_array)
sklearn_dev_error = np.mean(sklearn_dev_pred != y_dev.values)

print(f"\nsklearn results for k={k}:")
print(f"  Training error: {sklearn_train_error:.3f}")
print(f"  Dev error: {sklearn_dev_error:.3f}")

print(f"\nError difference:")
print(f"  Training: {abs(train_error - sklearn_train_error):.6f}")
print(f"  Dev: {abs(dev_error - sklearn_dev_error):.6f}")

if abs(train_error - sklearn_train_error) < 0.001 and abs(dev_error - sklearn_dev_error) < 0.001:
    print("\n✅ My implementation matches sklearn!")
else:
    print("\n⚠️  Small differences detected (likely due to tie-breaking)")

print("\n" + "=" * 60)
print("Implementation complete!")
print("=" * 60)

