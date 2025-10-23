# -----------------
# Kaggle Try: Advanced Ensemble k-NN
# Strategy: Combine best k values (38-42) with confidence-weighted voting
# -----------------

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from collections import Counter

print("=" * 80)
print("KAGGLE TRY: ADVANCED CONFIDENCE-WEIGHTED ENSEMBLE k-NN")
print("=" * 80)
print("\nStrategy: Ensemble of k=38,39,40,41,42 with confidence weighting")
print("Confidence = vote margin (how decisive the k-NN vote was)")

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

# Use optimal preprocessing
preprocessor = ColumnTransformer([
    ('num', MinMaxScaler(feature_range=(0, 2)), numerical_cols),
    ('cat', OneHotEncoder(sparse_output=False, handle_unknown='ignore'), categorical_cols)
])

X_train_scaled = preprocessor.fit_transform(X_train)
X_dev_scaled = preprocessor.transform(X_dev)
X_test_scaled = preprocessor.transform(X_test)
y_train_array = y_train.values

print(f"Training: {X_train_scaled.shape}")
print(f"Dev: {X_dev_scaled.shape}")
print(f"Test: {X_test_scaled.shape}")

# -----------------
# 2. CONFIDENCE-WEIGHTED K-NN
# -----------------

def knn_predict_with_confidence(X_train, y_train, X_test, k):
    """
    k-NN that returns both prediction and confidence score.
    Confidence = (majority_count - minority_count) / k
    Higher confidence = more decisive vote
    """
    predictions = []
    confidences = []
    
    for i in range(len(X_test)):
        query_point = X_test[i]
        distances = np.sum(np.abs(X_train - query_point), axis=1)
        k_indices = np.argpartition(distances, k)[:k]
        k_nearest_labels = y_train[k_indices]
        
        # Count votes
        counter = Counter(k_nearest_labels)
        most_common = counter.most_common(2)
        
        prediction = most_common[0][0]
        majority_votes = most_common[0][1]
        minority_votes = most_common[1][1] if len(most_common) > 1 else 0
        
        # Confidence score: how decisive was the vote?
        confidence = (majority_votes - minority_votes) / k
        
        predictions.append(prediction)
        confidences.append(confidence)
    
    return np.array(predictions), np.array(confidences)


def ensemble_weighted_by_confidence(X_train, y_train, X_test, k_values, k_weights):
    """
    Ensemble k-NN where each k value's vote is weighted by:
    1. Its dev set performance (k_weights)
    2. Its confidence in the prediction
    """
    all_predictions = []
    all_confidences = []
    
    # Get predictions and confidences from each k value
    for k in k_values:
        preds, confs = knn_predict_with_confidence(X_train, y_train, X_test, k)
        all_predictions.append(preds)
        all_confidences.append(confs)
    
    # Convert to arrays
    all_predictions = np.array(all_predictions)  # shape: (num_k, num_examples)
    all_confidences = np.array(all_confidences)  # shape: (num_k, num_examples)
    
    # Final predictions
    final_predictions = []
    
    for i in range(len(X_test)):
        # For each test example, collect weighted votes
        weighted_votes = {'<=50K': 0.0, '>50K': 0.0}
        
        for j, k in enumerate(k_values):
            prediction = all_predictions[j, i]
            confidence = all_confidences[j, i]
            k_weight = k_weights[j]
            
            # Total weight = performance weight * confidence
            total_weight = k_weight * (1.0 + confidence)  # boost by confidence
            
            weighted_votes[prediction] += total_weight
        
        # Choose class with highest weighted vote
        final_pred = max(weighted_votes, key=weighted_votes.get)
        final_predictions.append(final_pred)
    
    return np.array(final_predictions)


# -----------------
# 3. DETERMINE K WEIGHTS FROM DEV PERFORMANCE
# -----------------
print("\n2. Evaluating individual k values on dev set...")

k_values = [38, 39, 40, 41, 42]
k_performances = []

for k in k_values:
    dev_preds, dev_confs = knn_predict_with_confidence(
        X_train_scaled, y_train_array, X_dev_scaled, k
    )
    dev_error = np.mean(dev_preds != y_dev.values)
    k_performances.append({
        'k': k,
        'dev_error': dev_error,
        'accuracy': 1 - dev_error
    })
    print(f"  k={k}: dev_error={dev_error:.4f} ({dev_error*100:.2f}%), accuracy={1-dev_error:.4f}")

# Convert accuracies to weights (better models get more weight)
accuracies = np.array([kp['accuracy'] for kp in k_performances])
k_weights = accuracies / np.sum(accuracies)  # normalize to sum to 1

print("\n3. K value weights (based on dev accuracy):")
for k, weight in zip(k_values, k_weights):
    print(f"  k={k}: weight={weight:.4f}")

# -----------------
# 4. TEST ENSEMBLE ON DEV SET
# -----------------
print("\n4. Testing confidence-weighted ensemble on dev set...")

dev_ensemble_preds = ensemble_weighted_by_confidence(
    X_train_scaled, y_train_array, X_dev_scaled, k_values, k_weights
)

dev_ensemble_error = np.mean(dev_ensemble_preds != y_dev.values)
dev_ensemble_pos = np.mean(dev_ensemble_preds == '>50K')

print(f"\nEnsemble results on dev:")
print(f"  Dev error: {dev_ensemble_error:.4f} ({dev_ensemble_error*100:.2f}%)")
print(f"  Dev pos rate: {dev_ensemble_pos:.4f} ({dev_ensemble_pos*100:.2f}%)")

# Compare with baseline k=41
baseline_preds, _ = knn_predict_with_confidence(
    X_train_scaled, y_train_array, X_dev_scaled, 41
)
baseline_error = np.mean(baseline_preds != y_dev.values)

print(f"\nBaseline k=41:")
print(f"  Dev error: {baseline_error:.4f} ({baseline_error*100:.2f}%)")

improvement = (baseline_error - dev_ensemble_error) * 100
if improvement > 0:
    print(f"\n✅ Ensemble improves by {improvement:.2f}%!")
elif improvement < 0:
    print(f"\n⚠️  Ensemble is {-improvement:.2f}% worse")
else:
    print(f"\n➡️  Ensemble matches baseline")

# -----------------
# 5. GENERATE TEST PREDICTIONS
# -----------------
print("\n" + "=" * 80)
print("5. Generating test predictions with ensemble...")
print("=" * 80)

test_ensemble_preds = ensemble_weighted_by_confidence(
    X_train_scaled, y_train_array, X_test_scaled, k_values, k_weights
)

test_pos_rate = np.mean(test_ensemble_preds == '>50K')

print(f"\nTest set predictions:")
print(f"  Test positive ratio: {test_pos_rate:.4f} ({test_pos_rate*100:.2f}%)")

# Save predictions
output_df = test_df.copy()
output_df['target'] = test_ensemble_preds

import os
os.makedirs("predicted_results", exist_ok=True)
output_path = "predicted_results/test.predicted_ensemble.csv"
output_df.to_csv(output_path, index=False)

print(f"\n✅ Predictions saved to '{output_path}'")

# -----------------
# 6. ALSO GENERATE SIMPLE k=38 AS BACKUP
# -----------------
print("\n" + "=" * 80)
print("6. Also generating k=38 predictions as backup...")
print("=" * 80)

test_k38_preds, _ = knn_predict_with_confidence(
    X_train_scaled, y_train_array, X_test_scaled, 38
)

output_df_k38 = test_df.copy()
output_df_k38['target'] = test_k38_preds
output_df_k38.to_csv("predicted_results/test.predicted_k38.csv", index=False)

test_k38_pos = np.mean(test_k38_preds == '>50K')
print(f"k=38 test positive ratio: {test_k38_pos:.4f} ({test_k38_pos*100:.2f}%)")
print(f"Saved to 'predicted_results/test.predicted_k38.csv'")

# -----------------
# 7. SUMMARY
# -----------------
print("\n" + "=" * 80)
print("SUMMARY & NEXT STEPS")
print("=" * 80)

print(f"\n📊 MODELS CREATED:")
print(f"   1. Confidence-weighted ensemble (k=38-42)")
print(f"      Dev error: {dev_ensemble_error:.4f} ({dev_ensemble_error*100:.2f}%)")
print(f"      File: predicted_results/test.predicted_ensemble.csv")

print(f"\n   2. Simple k=38 (second-best single model)")
print(f"      File: predicted_results/test.predicted_k38.csv")

print(f"\n   3. Your current best (k=41)")
print(f"      Dev error: {baseline_error:.4f} ({baseline_error*100:.2f}%)")
print(f"      File: income.test.predicted.csv (already exists)")

print(f"\n🎯 RECOMMENDATION:")
if dev_ensemble_error < baseline_error:
    print(f"   Try the ensemble! It shows {improvement:.2f}% improvement on dev.")
    print(f"   Submit: predicted_results/test.predicted_ensemble.csv")
elif dev_ensemble_error == baseline_error:
    print(f"   Ensemble matches baseline. Either could work!")
    print(f"   Try both and see which does better on Kaggle.")
else:
    print(f"   Ensemble is slightly worse on dev, but might still be worth trying!")
    print(f"   Different models can perform differently on test vs dev.")
    print(f"   Submit all three and compare Kaggle scores!")

print(f"\n📝 VALIDATION:")
print(f"   cat predicted_results/test.predicted_ensemble.csv | python3 validate.py")

print("\n" + "=" * 80)

