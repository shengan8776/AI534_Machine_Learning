# -----------------
# 0. IMPORT LIBRARIES
# -----------------
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

print("Script started: Smart Binarization with Scaling")

# -----------------
# 1. LOAD AND PREPROCESS DATA
# -----------------
print("Step 1: Loading and preprocessing data...")

# Load the datasets
try:
    train_df = pd.read_csv("income.train.5k.csv")
    dev_df = pd.read_csv("income.dev.csv")
    test_df = pd.read_csv("income.test.blind.csv")
except FileNotFoundError as e:
    print(f"Error: {e}. Make sure the data files are in the same directory as the script.")
    exit()

# Separate features (X) from labels (y)
X_train = train_df.drop(columns=['id', 'target'])
y_train = train_df['target']

X_dev = dev_df.drop(columns=['id', 'target'])
y_dev = dev_df['target']

# The test set has no 'target' column
X_test = test_df.drop(columns=['id'])

# Define numerical and categorical columns
numerical_cols = ['age', 'hours']
categorical_cols = [col for col in X_train.columns if col not in numerical_cols]

print(f"Numerical columns: {numerical_cols}")
print(f"Categorical columns: {categorical_cols}")

# Create preprocessor for smart binarization with scaling
# Scale numerical features to [0, 2] range, binarize categorical features
num_processor = MinMaxScaler(feature_range=(0, 2))
cat_processor = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

preprocessor = ColumnTransformer([
    ('num', num_processor, numerical_cols),
    ('cat', cat_processor, categorical_cols)
])

# Fit on training data and transform all three datasets
X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
X_test_scaled = preprocessor.transform(X_test)

print(f"Feature dimension after smart binarization with scaling: {X_train_scaled.shape[1]}")
print("Data preprocessing complete.")

# -----------------
# 2. FIND THE BEST K
# -----------------
print("\nStep 2: Finding the best k by evaluating on the dev set...")

best_k = -1
best_dev_error = float('inf')

# Iterate through odd values of k from 1 to 99
for k in range(1, 101, 2):
    # Initialize and train the k-NN classifier
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)

    # Make predictions
    y_train_pred = knn.predict(X_train_scaled)
    y_dev_pred = knn.predict(X_dev_scaled)

    # Calculate error rates (1 - accuracy)
    train_error = 1 - accuracy_score(y_train, y_train_pred)
    dev_error = 1 - accuracy_score(y_dev, y_dev_pred)
    
    # Calculate predicted positive rates
    train_pos_rate = np.mean(y_train_pred == '>50K')
    dev_pos_rate = np.mean(y_dev_pred == '>50K')

    print(f"k={k}\ttrain_err: {train_error:.3f} (+:{train_pos_rate:.3f})\tdev_err: {dev_error:.3f} (+:{dev_pos_rate:.3f})")

    # Keep track of the best k
    if dev_error < best_dev_error:
        best_dev_error = dev_error
        best_k = k

print(f"\nBest k found: {best_k} with dev error: {best_dev_error:.3f}")

# -----------------
# 3. PREDICT ON TEST SET
# -----------------
print(f"\nStep 3: Using k={best_k} to predict on the test set...")

# Initialize and train the final model with the best k
final_knn = KNeighborsClassifier(n_neighbors=best_k)
final_knn.fit(X_train_scaled, y_train)

# Predict labels for the blind test set
test_predictions = final_knn.predict(X_test_scaled)

print("Prediction on test set complete.")

# -----------------
# 4. GENERATE OUTPUT FILE
# -----------------
print("\nStep 4: Generating 'income.test.predicted_scaled.csv'...")

# Create a copy of the original test dataframe
output_df = test_df.copy()

# Add the predicted labels as the 'target' column
output_df['target'] = test_predictions

# Save the result to a CSV file, without the index column
output_df.to_csv("income.test.predicted_scaled.csv", index=False)

print("\n✅ Success! 'income.test.predicted_scaled.csv' has been created.")

