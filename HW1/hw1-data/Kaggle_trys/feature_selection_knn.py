# -----------------
# Feature Selection for k-NN
# Test removing individual features and combinations to improve accuracy
# -----------------

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter
import time

print("=" * 80)
print("FEATURE SELECTION FOR K-NN IMPROVEMENT")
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

all_features = X_train.columns.tolist()
numerical_cols = ['age', 'hours']
categorical_cols = [col for col in all_features if col not in numerical_cols]

print(f"Total features available: {len(all_features)}")
print(f"Features: {all_features}")

# -----------------
# 2. K-NN PREDICTION FUNCTION
# -----------------

def my_knn_manhattan(X_train, y_train, X_test, k=41):
    """Standard k-NN with Manhattan distance."""
    predictions = []
    
    for i in range(len(X_test)):
        query_point = X_test[i]
        distances = np.sum(np.abs(X_train - query_point), axis=1)
        k_indices = np.argpartition(distances, k)[:k]
        k_nearest_labels = y_train[k_indices]
        most_common = Counter(k_nearest_labels).most_common(1)[0][0]
        predictions.append(most_common)
    
    return np.array(predictions)


def evaluate_feature_subset(features_to_use, k=41, verbose=False):
    """Evaluate k-NN with a specific subset of features."""
    
    # Separate numerical and categorical from selected features
    num_cols = [f for f in features_to_use if f in numerical_cols]
    cat_cols = [f for f in features_to_use if f in categorical_cols]
    
    if len(num_cols) == 0 and len(cat_cols) == 0:
        return None, None, None
    
    # Build preprocessor based on available feature types
    transformers = []
    if num_cols:
        transformers.append(('num', MinMaxScaler(feature_range=(0, 2)), num_cols))
    if cat_cols:
        transformers.append(('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols))
    
    preprocessor = ColumnTransformer(transformers)
    
    # Preprocess
    X_train_subset = X_train[features_to_use]
    X_dev_subset = X_dev[features_to_use]
    
    X_train_scaled = preprocessor.fit_transform(X_train_subset)
    X_dev_scaled = preprocessor.transform(X_dev_subset)
    
    # Predict
    y_train_array = y_train.values
    dev_predictions = my_knn_manhattan(X_train_scaled, y_train_array, X_dev_scaled, k)
    
    dev_error = np.mean(dev_predictions != y_dev.values)
    dev_pos_rate = np.mean(dev_predictions == '>50K')
    
    if verbose:
        print(f"  Features: {len(features_to_use)}, Dev error: {dev_error:.4f} ({dev_error*100:.2f}%)")
    
    return dev_error, dev_pos_rate, X_train_scaled.shape[1]

# -----------------
# 3. BASELINE WITH ALL FEATURES
# -----------------
print("\n" + "=" * 80)
print("BASELINE: All Features")
print("=" * 80)

baseline_error, baseline_pos, baseline_dim = evaluate_feature_subset(all_features, k=41, verbose=True)
print(f"\nBaseline (all features):")
print(f"  Feature dimension: {baseline_dim}")
print(f"  Dev error: {baseline_error:.4f} ({baseline_error*100:.2f}%)")
print(f"  Dev pos rate: {baseline_pos:.4f}")

# -----------------
# 4. EXPERIMENT 1: REMOVE ONE FEATURE AT A TIME
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 1: Remove Each Feature Individually (Ablation Study)")
print("=" * 80)

print("\nTesting removal of each feature...")
ablation_results = []

for feature_to_remove in all_features:
    features_subset = [f for f in all_features if f != feature_to_remove]
    
    dev_error, dev_pos, dim = evaluate_feature_subset(features_subset, k=41)
    
    improvement = (baseline_error - dev_error) * 100
    ablation_results.append({
        'removed': feature_to_remove,
        'dev_error': dev_error,
        'improvement': improvement,
        'dimension': dim
    })
    
    marker = "✅" if dev_error < baseline_error else "  "
    print(f"{marker} Remove '{feature_to_remove:15s}': error={dev_error:.4f} ({dev_error*100:.2f}%), change={improvement:+.2f}%")

# Sort by improvement
ablation_results.sort(key=lambda x: x['dev_error'])

print(f"\n{'='*80}")
print("TOP 5 FEATURES TO REMOVE (Best improvements):")
for i, result in enumerate(ablation_results[:5], 1):
    improvement = (baseline_error - result['dev_error']) * 100
    print(f"{i}. Remove '{result['removed']}': error={result['dev_error']:.4f}, improvement={improvement:+.2f}%")

best_removal = ablation_results[0]
if best_removal['dev_error'] < baseline_error:
    print(f"\n✅ Best single removal: '{best_removal['removed']}' → {best_removal['dev_error']:.4f} ({best_removal['dev_error']*100:.2f}%)")
else:
    print(f"\n❌ No single feature removal improves performance")

# -----------------
# 5. EXPERIMENT 2: REMOVE MULTIPLE LOW-IMPACT FEATURES
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 2: Remove Multiple Features That Hurt Performance")
print("=" * 80)

# Try removing top N features that hurt performance
features_that_help_when_removed = [r['removed'] for r in ablation_results if r['dev_error'] < baseline_error]

if len(features_that_help_when_removed) > 0:
    print(f"\nFound {len(features_that_help_when_removed)} feature(s) that improve performance when removed:")
    for f in features_that_help_when_removed:
        print(f"  - {f}")
    
    # Test removing combinations
    test_configs = []
    
    # Remove top 1
    if len(features_that_help_when_removed) >= 1:
        test_configs.append(features_that_help_when_removed[:1])
    
    # Remove top 2
    if len(features_that_help_when_removed) >= 2:
        test_configs.append(features_that_help_when_removed[:2])
    
    # Remove top 3
    if len(features_that_help_when_removed) >= 3:
        test_configs.append(features_that_help_when_removed[:3])
    
    # Remove all that help
    if len(features_that_help_when_removed) >= 1:
        test_configs.append(features_that_help_when_removed)
    
    combo_results = []
    
    for features_to_remove in test_configs:
        features_subset = [f for f in all_features if f not in features_to_remove]
        dev_error, dev_pos, dim = evaluate_feature_subset(features_subset, k=41)
        
        combo_results.append({
            'removed': features_to_remove,
            'num_removed': len(features_to_remove),
            'dev_error': dev_error,
            'dimension': dim
        })
        
        print(f"\nRemove {len(features_to_remove)} feature(s): {features_to_remove}")
        print(f"  Dev error: {dev_error:.4f} ({dev_error*100:.2f}%)")
        print(f"  Improvement: {(baseline_error - dev_error)*100:+.2f}%")
    
    best_combo = min(combo_results, key=lambda x: x['dev_error'])
    print(f"\n✅ BEST COMBINATION: Remove {best_combo['num_removed']} features")
    print(f"   Dev error: {best_combo['dev_error']:.4f} ({best_combo['dev_error']*100:.2f}%)")
    print(f"   Improvement: {(baseline_error - best_combo['dev_error'])*100:+.2f}%")
    
else:
    print("\n❌ No features improve performance when removed individually.")
    best_combo = {'dev_error': baseline_error, 'removed': []}

# -----------------
# 6. EXPERIMENT 3: TEST SPECIFIC HYPOTHESES
# -----------------
print("\n" + "=" * 80)
print("EXPERIMENT 3: Test Specific Feature Hypotheses")
print("=" * 80)

hypotheses = [
    {
        'name': 'Remove hours (your suggestion)',
        'features': [f for f in all_features if f != 'hours']
    },
    {
        'name': 'Remove age',
        'features': [f for f in all_features if f != 'age']
    },
    {
        'name': 'Remove both numerical features',
        'features': [f for f in all_features if f not in numerical_cols]
    },
    {
        'name': 'Keep only strongest features (marriage, age, education, occupation)',
        'features': ['marriage', 'age', 'edu', 'occupation']
    },
    {
        'name': 'Remove country (often not very predictive)',
        'features': [f for f in all_features if f != 'country']
    },
    {
        'name': 'Remove race (to reduce bias)',
        'features': [f for f in all_features if f != 'race']
    },
]

hypothesis_results = []

for hyp in hypotheses:
    print(f"\n{hyp['name']}:")
    dev_error, dev_pos, dim = evaluate_feature_subset(hyp['features'], k=41)
    
    if dev_error is not None:
        improvement = (baseline_error - dev_error) * 100
        hypothesis_results.append({
            'name': hyp['name'],
            'dev_error': dev_error,
            'improvement': improvement,
            'num_features': len(hyp['features']),
            'features': hyp['features']
        })
        
        print(f"  Dev error: {dev_error:.4f} ({dev_error*100:.2f}%)")
        print(f"  Improvement: {improvement:+.2f}%")
        print(f"  Features used: {len(hyp['features'])}")

# -----------------
# 7. FINAL COMPARISON
# -----------------
print("\n" + "=" * 80)
print("FINAL COMPARISON")
print("=" * 80)

all_methods = [
    ('Baseline (all features)', baseline_error, all_features)
]

if ablation_results[0]['dev_error'] < baseline_error:
    best_single = ablation_results[0]
    features_for_best_single = [f for f in all_features if f != best_single['removed']]
    all_methods.append((
        f"Remove '{best_single['removed']}'",
        best_single['dev_error'],
        features_for_best_single
    ))

if best_combo['dev_error'] < baseline_error:
    features_for_combo = [f for f in all_features if f not in best_combo['removed']]
    all_methods.append((
        f"Remove {best_combo['num_removed']} features",
        best_combo['dev_error'],
        features_for_combo
    ))

for hyp_result in hypothesis_results:
    if hyp_result['dev_error'] < baseline_error:
        all_methods.append((
            hyp_result['name'],
            hyp_result['dev_error'],
            hyp_result['features']
        ))

overall_best = min(all_methods, key=lambda x: x[1])

print(f"\n📊 BASELINE:")
print(f"   All {len(all_features)} features")
print(f"   Dev error: {baseline_error:.4f} ({baseline_error*100:.2f}%)")

for method_name, error, features in all_methods[1:]:
    improvement = (baseline_error - error) * 100
    print(f"\n📊 {method_name}:")
    print(f"   Dev error: {error:.4f} ({error*100:.2f}%)")
    print(f"   Improvement: {improvement:+.2f}%")

print(f"\n{'='*80}")
print(f"🏆 OVERALL BEST: {overall_best[0]}")
print(f"   Dev error: {overall_best[1]:.4f} ({overall_best[1]*100:.2f}%)")
print(f"   Improvement over baseline: {(baseline_error - overall_best[1])*100:+.2f}%")
print(f"   Number of features: {len(overall_best[2])}")
print(f"{'='*80}")

# -----------------
# 8. GENERATE PREDICTIONS IF IMPROVED
# -----------------
if overall_best[1] < baseline_error - 0.001:  # At least 0.1% improvement
    print("\n" + "=" * 80)
    print("GENERATING TEST PREDICTIONS WITH BEST FEATURE SUBSET")
    print("=" * 80)
    
    best_features = overall_best[2]
    print(f"\nUsing {len(best_features)} features:")
    print(f"  {best_features}")
    
    # Separate numerical and categorical
    num_cols_best = [f for f in best_features if f in numerical_cols]
    cat_cols_best = [f for f in best_features if f in categorical_cols]
    
    # Build preprocessor
    transformers = []
    if num_cols_best:
        transformers.append(('num', MinMaxScaler(feature_range=(0, 2)), num_cols_best))
    if cat_cols_best:
        transformers.append(('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), cat_cols_best))
    
    preprocessor_best = ColumnTransformer(transformers)
    
    # Preprocess all datasets
    X_train_best = X_train[best_features]
    X_dev_best = X_dev[best_features]
    X_test_best = X_test[best_features]
    
    X_train_scaled = preprocessor_best.fit_transform(X_train_best)
    X_dev_scaled = preprocessor_best.transform(X_dev_best)
    X_test_scaled = preprocessor_best.transform(X_test_best)
    
    y_train_array = y_train.values
    
    # Verify on dev
    dev_predictions = my_knn_manhattan(X_train_scaled, y_train_array, X_dev_scaled, k=41)
    dev_error_verify = np.mean(dev_predictions != y_dev.values)
    dev_pos_verify = np.mean(dev_predictions == '>50K')
    
    print(f"\nVerification on dev set:")
    print(f"  Dev error: {dev_error_verify:.4f} ({dev_error_verify*100:.2f}%)")
    print(f"  Dev pos rate: {dev_pos_verify:.4f} ({dev_pos_verify*100:.2f}%)")
    
    # Predict on test
    test_predictions = my_knn_manhattan(X_train_scaled, y_train_array, X_test_scaled, k=41)
    test_pos_rate = np.mean(test_predictions == '>50K')
    
    print(f"\nTest set predictions:")
    print(f"  Test positive ratio: {test_pos_rate:.4f} ({test_pos_rate*100:.2f}%)")
    
    # Save predictions
    output_df = test_df.copy()
    output_df['target'] = test_predictions
    output_df.to_csv("income.test.predicted_feature_selected.csv", index=False)
    
    print("\n✅ Predictions saved to 'income.test.predicted_feature_selected.csv'")
    print("\nNext steps:")
    print("1. Validate: cat income.test.predicted_feature_selected.csv | python3 validate.py")
    print("2. Submit to Kaggle if better!")
    
else:
    print("\n💡 Feature selection did not improve performance.")
    print("   Your model with all features is already optimal!")

print("\n" + "=" * 80)

