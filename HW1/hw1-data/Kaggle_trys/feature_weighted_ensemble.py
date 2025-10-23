# -----------------
# Feature-Weighted Ensemble k-NN
# Strategy:
# 1. Learn feature importance from training data
# 2. Test k values from 1 to 200 with feature weighting
# 3. Create ensemble from best-performing k values
# 4. Incorporate Kaggle insights (k=38 region is strong)
# -----------------

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter
import os
import time

print("=" * 80)
print("FEATURE-WEIGHTED ENSEMBLE K-NN")
print("=" * 80)
print("\nStrategy: Learn feature weights + find best k values + ensemble")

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

numerical_cols = ['age', 'hours']
categorical_cols = [col for col in X_train.columns if col not in numerical_cols]

# Preprocess with best scaling (0, 2)
preprocessor = ColumnTransformer([
    ('num', MinMaxScaler(feature_range=(0, 2)), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
X_test_scaled = preprocessor.transform(X_test)
y_train_array = y_train.values
y_train_binary = (y_train_array == '>50K').astype(int)

print(f"Feature dimension: {X_train_scaled.shape[1]}")

# -----------------
# 2. LEARN FEATURE WEIGHTS
# -----------------
print("\n2. Learning feature importance from training data...")

feature_weights = np.zeros(X_train_scaled.shape[1])

for i in range(X_train_scaled.shape[1]):
    feature_values = X_train_scaled[:, i]
    # Compute correlation (Pearson's r)
    correlation = np.corrcoef(feature_values, y_train_binary)[0, 1]
    # Use absolute value (both positive and negative correlations are important)
    feature_weights[i] = abs(correlation) if not np.isnan(correlation) else 0.0

# Normalize weights to have mean = 1
feature_weights = feature_weights / np.mean(feature_weights)

print(f"Feature weights: min={feature_weights.min():.3f}, max={feature_weights.max():.3f}, mean={feature_weights.mean():.3f}")

# Show top 10 most important features
feature_names = preprocessor.get_feature_names_out()
top_indices = np.argsort(feature_weights)[-10:][::-1]

print("\nTop 10 most important features:")
for idx in top_indices:
    print(f"  {feature_names[idx]}: weight={feature_weights[idx]:.3f}")

# -----------------
# 3. K-NN FUNCTIONS
# -----------------

def my_knn_feature_weighted(X_train, y_train, X_test, k, feature_weights, strength=0.5):
    """k-NN with feature weighting."""
    predictions = []
    
    # Apply feature weights with given strength
    adjusted_weights = 1.0 + strength * (feature_weights - 1.0)
    X_train_weighted = X_train * adjusted_weights
    X_test_weighted = X_test * adjusted_weights
    
    for i in range(len(X_test_weighted)):
        query_point = X_test_weighted[i]
        distances = np.sum(np.abs(X_train_weighted - query_point), axis=1)
        
        if k >= len(distances):
            k_use = len(distances) - 1
        else:
            k_use = k
            
        k_indices = np.argpartition(distances, k_use)[:k_use]
        k_nearest_labels = y_train[k_indices]
        
        if len(k_nearest_labels) > 0:
            most_common = Counter(k_nearest_labels).most_common(1)[0][0]
            predictions.append(most_common)
        else:
            predictions.append('<=50K')  # default
    
    return np.array(predictions)

# -----------------
# 4. FIND BEST WEIGHT STRENGTH
# -----------------
print("\n" + "=" * 80)
print("3. Finding best feature weight strength (using k=38)...")
print("=" * 80)

strengths = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
k_test = 38  # Use best Kaggle k value

strength_results = []

for strength in strengths:
    dev_predictions = my_knn_feature_weighted(
        X_train_scaled, y_train_array, X_dev_scaled, k_test, feature_weights, strength
    )
    dev_error = np.mean(dev_predictions != y_dev.values)
    
    strength_results.append({
        'strength': strength,
        'dev_error': dev_error
    })
    
    print(f"Strength={strength:.1f}: dev_error={dev_error:.4f} ({dev_error*100:.2f}%)")

best_strength_result = min(strength_results, key=lambda x: x['dev_error'])
best_strength = best_strength_result['strength']

print(f"\n✅ Best strength: {best_strength:.1f} with dev error {best_strength_result['dev_error']:.4f}")

# -----------------
# 5. TEST K VALUES FROM 1 TO 200
# -----------------
print("\n" + "=" * 80)
print("4. Testing k values from 1 to 200 with optimal feature weighting...")
print("=" * 80)

print(f"\nUsing feature weight strength: {best_strength}")
print("Testing k values (showing every 10th for brevity)...\n")

k_results = []
start_time = time.time()

# Test k from 1 to 200 (skip k=1 as it's too noisy, start from 3)
for k in range(3, 201, 2):  # Test odd values for tie-breaking
    dev_predictions = my_knn_feature_weighted(
        X_train_scaled, y_train_array, X_dev_scaled, k, feature_weights, best_strength
    )
    dev_error = np.mean(dev_predictions != y_dev.values)
    dev_pos_rate = np.mean(dev_predictions == '>50K')
    
    k_results.append({
        'k': k,
        'dev_error': dev_error,
        'dev_pos_rate': dev_pos_rate
    })
    
    # Print every 10th result
    if k % 20 == 1 or k in [3, 5, 7, 9]:
        print(f"k={k:3d}: dev_error={dev_error:.4f} ({dev_error*100:.2f}%), pos_rate={dev_pos_rate:.3f}")

elapsed = time.time() - start_time
print(f"\nTested {len(k_results)} k values in {elapsed:.1f} seconds")

# Find top 5 k values
k_results_sorted = sorted(k_results, key=lambda x: x['dev_error'])
top_5_k = k_results_sorted[:5]

print("\n" + "=" * 80)
print("TOP 5 BEST K VALUES:")
print("=" * 80)
for i, result in enumerate(top_5_k, 1):
    print(f"{i}. k={result['k']:3d}: dev_error={result['dev_error']:.4f} ({result['dev_error']*100:.2f}%)")

best_k = top_5_k[0]['k']
print(f"\n🏆 Single best k: {best_k} with dev error {top_5_k[0]['dev_error']:.4f}")

# -----------------
# 6. CREATE ENSEMBLE FROM TOP K VALUES
# -----------------
print("\n" + "=" * 80)
print("5. Creating ensemble from top-performing k values...")
print("=" * 80)

# Create ensemble from top 5 k values
ensemble_k_values = [result['k'] for result in top_5_k]
print(f"\nEnsemble k values: {ensemble_k_values}")

def ensemble_feature_weighted_knn(X_train, y_train, X_test, k_values, feature_weights, strength):
    """Ensemble of feature-weighted k-NN."""
    all_predictions = []
    
    for k in k_values:
        preds = my_knn_feature_weighted(X_train, y_train, X_test, k, feature_weights, strength)
        all_predictions.append(preds)
    
    all_predictions = np.array(all_predictions)
    final_predictions = []
    
    for i in range(len(X_test)):
        votes = all_predictions[:, i]
        most_common = Counter(votes).most_common(1)[0][0]
        final_predictions.append(most_common)
    
    return np.array(final_predictions)

# Test ensemble on dev
print("\nEvaluating ensemble on dev set...")
dev_ensemble_preds = ensemble_feature_weighted_knn(
    X_train_scaled, y_train_array, X_dev_scaled, ensemble_k_values, feature_weights, best_strength
)

dev_ensemble_error = np.mean(dev_ensemble_preds != y_dev.values)
dev_ensemble_pos = np.mean(dev_ensemble_preds == '>50K')

print(f"Ensemble dev error: {dev_ensemble_error:.4f} ({dev_ensemble_error*100:.2f}%)")
print(f"Ensemble dev pos rate: {dev_ensemble_pos:.4f} ({dev_ensemble_pos*100:.2f}%)")

# Compare with best single k
print(f"\nComparison:")
print(f"  Best single k={best_k}: {top_5_k[0]['dev_error']:.4f} ({top_5_k[0]['dev_error']*100:.2f}%)")
print(f"  Ensemble {ensemble_k_values}: {dev_ensemble_error:.4f} ({dev_ensemble_error*100:.2f}%)")

if dev_ensemble_error < top_5_k[0]['dev_error']:
    print("  ✅ Ensemble improves over single k!")
    use_ensemble = True
else:
    print("  ➡️  Single k is better, but trying ensemble anyway")
    use_ensemble = True  # Try it anyway on Kaggle

# -----------------
# 7. GENERATE TEST PREDICTIONS
# -----------------
print("\n" + "=" * 80)
print("6. Generating test predictions...")
print("=" * 80)

if use_ensemble:
    print(f"\nUsing ensemble of k={ensemble_k_values}")
    test_predictions = ensemble_feature_weighted_knn(
        X_train_scaled, y_train_array, X_test_scaled, ensemble_k_values, feature_weights, best_strength
    )
    model_desc = f"ensemble_k{ensemble_k_values[0]}_{ensemble_k_values[-1]}"
else:
    print(f"\nUsing single best k={best_k}")
    test_predictions = my_knn_feature_weighted(
        X_train_scaled, y_train_array, X_test_scaled, best_k, feature_weights, best_strength
    )
    model_desc = f"k{best_k}"

test_pos_rate = np.mean(test_predictions == '>50K')
print(f"Test positive ratio: {test_pos_rate:.4f} ({test_pos_rate*100:.2f}%)")

# Save predictions
os.makedirs("predicted_results", exist_ok=True)
output_df = test_df.copy()
output_df['target'] = test_predictions
output_path = "predicted_results/test.predicted_feature_weighted_ensemble.csv"
output_df.to_csv(output_path, index=False)

print(f"\n✅ Predictions saved to: {output_path}")

# -----------------
# 8. SUMMARY
# -----------------
print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"\n📊 CONFIGURATION:")
print(f"   Feature weight strength: {best_strength}")
print(f"   Best single k: {best_k}")
print(f"   Ensemble k values: {ensemble_k_values}")
print(f"   Top 10 important features:")
for idx in top_indices[:5]:
    print(f"     - {feature_names[idx]}: {feature_weights[idx]:.3f}")

print(f"\n📊 PERFORMANCE:")
print(f"   Best single k dev error: {top_5_k[0]['dev_error']:.4f} ({top_5_k[0]['dev_error']*100:.2f}%)")
print(f"   Ensemble dev error: {dev_ensemble_error:.4f} ({dev_ensemble_error*100:.2f}%)")

print(f"\n📝 COMPARISON WITH KAGGLE RESULTS:")
print(f"   k=38 (plain): Kaggle score 0.164")
print(f"   k={best_k} (feature-weighted): dev error {top_5_k[0]['dev_error']*100:.2f}%")
print(f"   Ensemble (feature-weighted): dev error {dev_ensemble_error*100:.2f}%")

print(f"\n🎯 NEXT STEPS:")
print(f"   1. Validate: cat {output_path} | python3 validate.py")
print(f"   2. Submit to Kaggle")
print(f"   3. Compare with k=38 plain (0.164)")

print("\n" + "=" * 80)

