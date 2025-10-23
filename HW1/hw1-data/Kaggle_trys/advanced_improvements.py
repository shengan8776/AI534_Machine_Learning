# -----------------
# Advanced k-NN Improvements
# Testing: different distance metrics, noise removal, and fine-tuned k
# -----------------

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler, RobustScaler
from collections import Counter
import time

print("=" * 80)
print("ADVANCED K-NN IMPROVEMENTS")
print("=" * 80)

# -----------------
# 1. LOAD DATA
# -----------------
print("\n1. Loading data...")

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

# Default preprocessing
preprocessor = ColumnTransformer([
    ('num', MinMaxScaler(feature_range=(0, 2)), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
X_test_scaled = preprocessor.transform(X_test)
y_train_array = y_train.values

print(f"Training: {X_train_scaled.shape}, Dev: {X_dev_scaled.shape}")

# -----------------
# 2. K-NN WITH MINKOWSKI DISTANCE
# -----------------

def my_knn_minkowski(X_train, y_train, X_test, k, p=2):
    """k-NN with Minkowski distance (p=1: Manhattan, p=2: Euclidean)."""
    predictions = []
    
    for i in range(len(X_test)):
        query_point = X_test[i]
        diff = X_train - query_point
        
        if p == 1:  # Manhattan (faster)
            distances = np.sum(np.abs(diff), axis=1)
        elif p == 2:  # Euclidean (faster)
            distances = np.sqrt(np.sum(diff**2, axis=1))
        else:  # General Minkowski
            distances = np.sum(np.abs(diff)**p, axis=1)**(1/p)
        
        k_indices = np.argpartition(distances, k)[:k]
        k_nearest_labels = y_train[k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        predictions.append(most_common)
    
    return np.array(predictions)

# -----------------
# 3. EXPERIMENT 1: FINE-TUNE K
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 1: Fine-Tuning k (Around k=41)")
print("=" * 80)

k_values = list(range(35, 48))  # Test k from 35 to 47
results_k = []

print("\nTesting k values...")
for k in k_values:
    dev_predictions = my_knn_minkowski(X_train_scaled, y_train_array, X_dev_scaled, k, p=1)
    dev_error = np.mean(dev_predictions != y_dev.values)
    dev_pos_rate = np.mean(dev_predictions == '>50K')
    
    results_k.append({
        'k': k,
        'dev_error': dev_error,
        'dev_pos_rate': dev_pos_rate
    })
    
    print(f"k={k:2d}: dev_error={dev_error:.4f} ({dev_error*100:.2f}%), pos_rate={dev_pos_rate:.3f}")

best_k = min(results_k, key=lambda x: x['dev_error'])
print(f"\n✅ BEST k: {best_k['k']} with dev error {best_k['dev_error']:.4f} ({best_k['dev_error']*100:.2f}%)")

# -----------------
# 4. EXPERIMENT 2: MINKOWSKI DISTANCE WITH DIFFERENT p
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 2: Minkowski Distance (Different p values)")
print("=" * 80)

p_values = [1.0, 1.2, 1.5, 1.8, 2.0, 2.5, 3.0]
results_p = []
k_best = best_k['k']

print(f"\nUsing k={k_best}, testing different p values...")
for p in p_values:
    start_time = time.time()
    dev_predictions = my_knn_minkowski(X_train_scaled, y_train_array, X_dev_scaled, k_best, p=p)
    elapsed = time.time() - start_time
    
    dev_error = np.mean(dev_predictions != y_dev.values)
    dev_pos_rate = np.mean(dev_predictions == '>50K')
    
    results_p.append({
        'p': p,
        'dev_error': dev_error,
        'dev_pos_rate': dev_pos_rate,
        'time': elapsed
    })
    
    dist_name = "Manhattan" if p == 1.0 else ("Euclidean" if p == 2.0 else f"Minkowski(p={p})")
    print(f"p={p:.1f} ({dist_name:20s}): dev_error={dev_error:.4f} ({dev_error*100:.2f}%), time={elapsed:.2f}s")

best_p = min(results_p, key=lambda x: x['dev_error'])
print(f"\n✅ BEST p: {best_p['p']} with dev error {best_p['dev_error']:.4f} ({best_p['dev_error']*100:.2f}%)")

# -----------------
# 5. EXPERIMENT 3: DIFFERENT SCALERS
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 3: Different Numerical Feature Scalers")
print("=" * 80)

scalers = [
    ('MinMaxScaler(0,2)', MinMaxScaler(feature_range=(0, 2))),
    ('StandardScaler', StandardScaler()),
    ('RobustScaler', RobustScaler()),
]

results_scaler = []

for scaler_name, scaler in scalers:
    print(f"\nTesting {scaler_name}...")
    
    preprocessor_test = ColumnTransformer([
        ('num', scaler, numerical_cols),
        ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
    ])
    
    X_train_test = preprocessor_test.fit_transform(X_train)
    X_dev_test = preprocessor_test.transform(X_dev)
    
    dev_predictions = my_knn_minkowski(X_train_test, y_train_array, X_dev_test, k_best, p=best_p['p'])
    dev_error = np.mean(dev_predictions != y_dev.values)
    dev_pos_rate = np.mean(dev_predictions == '>50K')
    
    results_scaler.append({
        'scaler': scaler_name,
        'dev_error': dev_error,
        'dev_pos_rate': dev_pos_rate
    })
    
    print(f"  Dev error: {dev_error:.4f} ({dev_error*100:.2f}%)")
    print(f"  Dev pos rate: {dev_pos_rate:.3f}")

best_scaler = min(results_scaler, key=lambda x: x['dev_error'])
print(f"\n✅ BEST SCALER: {best_scaler['scaler']} with dev error {best_scaler['dev_error']:.4f} ({best_scaler['dev_error']*100:.2f}%)")

# -----------------
# 6. EXPERIMENT 4: NOISE REMOVAL (EDITED NEAREST NEIGHBOR)
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 4: Noise Removal (Edited Nearest Neighbor)")
print("=" * 80)

print("\nIdentifying noisy training examples (misclassified by their own 5-NN)...")

# For each training example, predict using other training examples
noisy_indices = []

for i in range(len(X_train_scaled)):
    query_point = X_train_scaled[i]
    true_label = y_train_array[i]
    
    # Calculate distances to all other training points
    distances = np.sum(np.abs(X_train_scaled - query_point), axis=1)
    # The closest one will be itself (distance 0), so we get k+1 and skip the first
    k_test = 6  # Get 6 neighbors, skip self
    k_indices = np.argpartition(distances, k_test)[:k_test]
    
    # Remove self if it's in there (distance = 0)
    k_indices = k_indices[distances[k_indices] > 0][:5]
    
    if len(k_indices) > 0:
        k_nearest_labels = y_train_array[k_indices]
        predicted_label = Counter(k_nearest_labels).most_common(1)[0][0]
        
        if predicted_label != true_label:
            noisy_indices.append(i)

print(f"Found {len(noisy_indices)} noisy examples ({len(noisy_indices)/len(X_train_scaled)*100:.1f}% of training data)")

# Create clean training set
clean_mask = np.ones(len(X_train_scaled), dtype=bool)
clean_mask[noisy_indices] = False

X_train_clean = X_train_scaled[clean_mask]
y_train_clean = y_train_array[clean_mask]

print(f"Clean training set size: {len(X_train_clean)} (removed {len(noisy_indices)} examples)")

# Test with clean data
dev_predictions_clean = my_knn_minkowski(X_train_clean, y_train_clean, X_dev_scaled, k_best, p=best_p['p'])
dev_error_clean = np.mean(dev_predictions_clean != y_dev.values)
dev_pos_rate_clean = np.mean(dev_predictions_clean == '>50K')

print(f"\nWith noise removal:")
print(f"  Dev error: {dev_error_clean:.4f} ({dev_error_clean*100:.2f}%)")
print(f"  Dev pos rate: {dev_pos_rate_clean:.3f}")

# Compare with baseline
baseline_error = best_p['dev_error']
print(f"\nOriginal dev error: {baseline_error:.4f} ({baseline_error*100:.2f}%)")

if dev_error_clean < baseline_error:
    print(f"✅ Improvement: {(baseline_error - dev_error_clean)*100:.2f}%")
else:
    print(f"❌ No improvement: {(baseline_error - dev_error_clean)*100:.2f}%")

# -----------------
# 7. FINAL SUMMARY
# -----------------
print("\n" + "=" * 80)
print("FINAL SUMMARY")
print("=" * 80)

baseline_error = [r for r in results_k if r['k'] == 41][0]['dev_error']

print(f"\n📊 BASELINE (k=41, Manhattan, MinMaxScaler(0,2)):")
print(f"   Dev error: {baseline_error:.4f} ({baseline_error*100:.2f}%)")

print(f"\n📊 BEST k:")
print(f"   k={best_k['k']}")
print(f"   Dev error: {best_k['dev_error']:.4f} ({best_k['dev_error']*100:.2f}%)")
print(f"   Change: {(baseline_error - best_k['dev_error'])*100:.2f}%")

print(f"\n📊 BEST DISTANCE METRIC:")
print(f"   Minkowski p={best_p['p']}")
print(f"   Dev error: {best_p['dev_error']:.4f} ({best_p['dev_error']*100:.2f}%)")
print(f"   Change: {(baseline_error - best_p['dev_error'])*100:.2f}%")

print(f"\n📊 BEST SCALER:")
print(f"   {best_scaler['scaler']}")
print(f"   Dev error: {best_scaler['dev_error']:.4f} ({best_scaler['dev_error']*100:.2f}%)")
print(f"   Change: {(baseline_error - best_scaler['dev_error'])*100:.2f}%")

print(f"\n📊 WITH NOISE REMOVAL:")
print(f"   Dev error: {dev_error_clean:.4f} ({dev_error_clean*100:.2f}%)")
print(f"   Change: {(baseline_error - dev_error_clean)*100:.2f}%")

# Find overall best
all_results = [
    ('Baseline k=41', baseline_error),
    (f'Fine-tuned k={best_k["k"]}', best_k['dev_error']),
    (f'Best distance p={best_p["p"]}', best_p['dev_error']),
    (f'Best scaler: {best_scaler["scaler"]}', best_scaler['dev_error']),
    ('Noise removal', dev_error_clean)
]

overall_best = min(all_results, key=lambda x: x[1])

print(f"\n{'='*80}")
print(f"🏆 OVERALL BEST: {overall_best[0]}")
print(f"   Dev error: {overall_best[1]:.4f} ({overall_best[1]*100:.2f}%)")
print(f"   Improvement over baseline: {(baseline_error - overall_best[1])*100:.2f}%")
print(f"{'='*80}")

# -----------------
# 8. GENERATE PREDICTIONS IF IMPROVED
# -----------------
if overall_best[1] < baseline_error - 0.001:  # At least 0.1% improvement
    print("\n" + "=" * 80)
    print("GENERATING TEST PREDICTIONS WITH BEST CONFIGURATION")
    print("=" * 80)
    
    # Reconstruct best configuration
    if overall_best[0] == 'Noise removal':
        X_test_for_pred = X_test_scaled
        test_predictions = my_knn_minkowski(X_train_clean, y_train_clean, X_test_for_pred, k_best, p=best_p['p'])
    else:
        test_predictions = my_knn_minkowski(X_train_scaled, y_train_array, X_test_scaled, k_best, p=best_p['p'])
    
    test_pos_rate = np.mean(test_predictions == '>50K')
    print(f"\nTest positive ratio: {test_pos_rate:.4f} ({test_pos_rate*100:.2f}%)")
    
    # Save predictions
    output_df = test_df.copy()
    output_df['target'] = test_predictions
    output_df.to_csv("income.test.predicted_improved.csv", index=False)
    
    print("\n✅ Predictions saved to 'income.test.predicted_improved.csv'")
    print("\nNext steps:")
    print("1. Validate: cat income.test.predicted_improved.csv | python3 validate.py")
    print("2. Submit to Kaggle if better than your current best!")
else:
    print("\n💡 No significant improvement found.")
    print("   Your k=41 Manhattan model is already excellent!")

print("\n" + "=" * 80)

