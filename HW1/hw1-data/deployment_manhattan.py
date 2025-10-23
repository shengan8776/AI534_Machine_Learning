# -----------------
# Part 5: Deployment - Manhattan Distance k-NN (k=41)
# -----------------
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter

print("=" * 60)
print("Part 5: Deployment - Manhattan Distance k=41")
print("=" * 60)

# -----------------
# 1. LOAD AND PREPROCESS DATA
# -----------------
print("\n1. Loading and preprocessing data...")

train_df = pd.read_csv("income.train.5k.csv")
dev_df = pd.read_csv("income.dev.csv")
test_df = pd.read_csv("income.test.blind.csv")

X_train = train_df.drop(columns=['id', 'target'])
y_train = train_df['target']
X_dev = dev_df.drop(columns=['id', 'target'])
y_dev = dev_df['target']
X_test = test_df.drop(columns=['id'])

# Preprocess with smart binarization + scaling
numerical_cols = ['age', 'hours']
categorical_cols = [col for col in X_train.columns if col not in numerical_cols]

preprocessor = ColumnTransformer([
    ('num', MinMaxScaler(feature_range=(0, 2)), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
X_test_scaled = preprocessor.transform(X_test)
y_train_array = y_train.values

print(f"Training set: {X_train_scaled.shape}")
print(f"Dev set: {X_dev_scaled.shape}")
print(f"Test set: {X_test_scaled.shape}")

# -----------------
# 2. K-NN PREDICTION FUNCTION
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
# 3. PREDICT WITH BEST MODEL (k=41, Manhattan distance)
# -----------------
print("\n2. Using best model: k=41 with Manhattan distance...")

k = 41

# Predict on dev set to verify
dev_predictions = my_knn_predict_manhattan(X_train_scaled, y_train_array, X_dev_scaled, k)
dev_error = np.mean(dev_predictions != y_dev.values)
dev_pos_rate = np.mean(dev_predictions == '>50K')

print(f"\nDev set results (verification):")
print(f"  Dev error: {dev_error:.3f} ({dev_error*100:.1f}%)")
print(f"  Dev positive ratio: {dev_pos_rate:.3f} ({dev_pos_rate*100:.1f}%)")

# Predict on test set
print("\n3. Predicting on test set...")
test_predictions = my_knn_predict_manhattan(X_train_scaled, y_train_array, X_test_scaled, k)
test_pos_rate = np.mean(test_predictions == '>50K')

print(f"\nTest set results:")
print(f"  Test positive ratio: {test_pos_rate:.3f} ({test_pos_rate*100:.1f}%)")

# -----------------
# 4. GENERATE OUTPUT FILE
# -----------------
print("\n4. Generating 'income.test.predicted.csv'...")

# Create output dataframe with same format as train/dev
output_df = test_df.copy()
output_df['target'] = test_predictions

# Save to CSV
output_df.to_csv("income.test.predicted.csv", index=False)

print("\n✅ Success! 'income.test.predicted.csv' has been created.")

# -----------------
# 5. SUMMARY FOR PART 5 QUESTIONS
# -----------------
print("\n" + "=" * 60)
print("PART 5 ANSWERS:")
print("=" * 60)
print(f"Q1: Best model: k={k} with Manhattan distance")
print(f"Q2: Best dev error: {dev_error:.3f} ({dev_error*100:.1f}%)")
print(f"    Corresponding positive ratio: {dev_pos_rate:.3f} ({dev_pos_rate*100:.1f}%)")
print(f"Q3: Test positive ratio: {test_pos_rate:.3f} ({test_pos_rate*100:.1f}%)")
print("=" * 60)

print("\nNext steps:")
print("1. Validate: cat income.test.predicted.csv | python3 validate.py")
print("2. Submit to Kaggle")
print("3. Take screenshot of your rank")

