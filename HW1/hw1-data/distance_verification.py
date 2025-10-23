# -----------------
# Part 4.1: Distance Verification (Sanity Check)
# -----------------
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.neighbors import KNeighborsClassifier

print("=" * 60)
print("Part 4.1: Distance Verification")
print("=" * 60)

# -----------------
# 1. LOAD AND PREPROCESS DATA (same as Part 3.2)
# -----------------
print("\n1. Loading and preprocessing data with smart binarization + scaling...")

train_df = pd.read_csv("income.train.5k.csv")
dev_df = pd.read_csv("income.dev.csv")

X_train = train_df.drop(columns=['id', 'target'])
y_train = train_df['target']
X_dev = dev_df.drop(columns=['id', 'target'])
y_dev = dev_df['target']

# Define numerical and categorical columns
numerical_cols = ['age', 'hours']
categorical_cols = [col for col in X_train.columns if col not in numerical_cols]

# Create preprocessor with scaling
num_processor = MinMaxScaler(feature_range=(0, 2))
cat_processor = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

preprocessor = ColumnTransformer([
    ('num', num_processor, numerical_cols),
    ('cat', cat_processor, categorical_cols)
])

# Fit and transform
X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)

print(f"Training set shape: {X_train_scaled.shape}")
print(f"Dev set shape: {X_dev_scaled.shape}")

# -----------------
# 2. GET THE FIRST PERSON FROM DEV SET
# -----------------
print("\n2. First person in dev set:")
print(dev_df.iloc[0])
query_person = X_dev_scaled[0:1]  # Keep as 2D array
print(f"\nQuery person features (scaled): {query_person.shape}")

# -----------------
# 3. USE SKLEARN TO FIND TOP-3 CLOSEST NEIGHBORS
# -----------------
print("\n3. Using sklearn to find top-3 closest neighbors...")

# Euclidean distance (default)
knn_euclidean = KNeighborsClassifier(n_neighbors=3, metric='euclidean')
knn_euclidean.fit(X_train_scaled, y_train)

distances_euclidean, indices = knn_euclidean.kneighbors(query_person)
print(f"\nTop-3 closest neighbors (indices): {indices[0]}")
print(f"Euclidean distances (sklearn): {distances_euclidean[0]}")

# Manhattan distance
knn_manhattan = KNeighborsClassifier(n_neighbors=3, metric='manhattan')
knn_manhattan.fit(X_train_scaled, y_train)

distances_manhattan, _ = knn_manhattan.kneighbors(query_person)
print(f"Manhattan distances (sklearn): {distances_manhattan[0]}")

# -----------------
# 4. IMPLEMENT OWN DISTANCE CALCULATIONS
# -----------------
print("\n4. Verifying with our own implementation...")

# Get the top-3 neighbors
top3_indices = indices[0]
top3_neighbors = X_train_scaled[top3_indices]

# Our own Euclidean distance calculation
# Euclidean: sqrt(sum((x_i - y_i)^2))
diff = top3_neighbors - query_person
euclidean_own = np.sqrt(np.sum(diff**2, axis=1))

# Our own Manhattan distance calculation  
# Manhattan: sum(|x_i - y_i|)
manhattan_own = np.sum(np.abs(diff), axis=1)

print(f"\nEuclidean distances (our implementation): {euclidean_own}")
print(f"Manhattan distances (our implementation): {manhattan_own}")

# -----------------
# 5. VERIFY THEY MATCH
# -----------------
print("\n5. Verification Results:")
print("=" * 60)

print("\nFor the top-3 closest neighbors:")
for i, idx in enumerate(top3_indices):
    print(f"\nNeighbor #{i+1} (training index {idx}):")
    print(f"  Original data: {train_df.iloc[idx].to_dict()}")
    print(f"  Euclidean distance - sklearn: {distances_euclidean[0][i]:.6f}, ours: {euclidean_own[i]:.6f}")
    print(f"  Manhattan distance - sklearn: {distances_manhattan[0][i]:.6f}, ours: {manhattan_own[i]:.6f}")
    
    # Check if they match
    euc_match = np.isclose(distances_euclidean[0][i], euclidean_own[i])
    man_match = np.isclose(distances_manhattan[0][i], manhattan_own[i])
    print(f"  Match: Euclidean={euc_match}, Manhattan={man_match}")

print("\n" + "=" * 60)
print("✅ Distance verification complete!")
print("=" * 60)

