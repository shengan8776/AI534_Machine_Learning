
# 1. Import necessary libraries
import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# --- Main execution block ---
if __name__ == "__main__":
    
    # 2. Load the training dataset
    # Replace 'train.csv' with the actual name of your training data file.
    try:
        data = pd.read_csv("income.train.5k.csv")
    except FileNotFoundError:
        print("Error: 'income.train.5k.csv' not found.")
        print("Please make sure your training data file is in the same directory and named correctly.")
        exit()

    print("Successfully loaded the training data.")
    print(f"Original data has {data.shape[0]} rows and {data.shape[1]} columns.\n")

    # 3. Prepare the data for binarization
    # As per the instructions, we select all columns that are features.
    # We exclude 'id' and the 'target' column.
    feature_columns = [
        'age', 'sector', 'edu', 'marriage', 
        'occupation', 'race', 'sex', 'hours', 'country'
    ]
    features_df = data[feature_columns]
    
    # Note: The instructions specify treating numerical and categorical data equivalently.
    # OneHotEncoder requires all inputs to be strings for this to work robustly, 
    # so we convert all feature columns to string type.
    features_df = features_df.astype(str)

    print("Selected the following columns for binarization:")
    print(f"{list(features_df.columns)}\n")

    # 4. Binarization using Scikit-Learn's OneHotEncoder
    # Instantiate the encoder as specified in the homework note
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')

    # Fit the encoder to the training data and then transform it.
    # Note: encoder.fit_transform(features_df) combines these two steps.
    print("Fitting the OneHotEncoder to the training data...")
    encoder.fit(features_df)
    
    print("Transforming the training data...")
    binary_data = encoder.transform(features_df)

    # 5. Determine the feature dimension
    # The feature dimension is the number of columns in the new binarized dataset.
    feature_dimension = binary_data.shape[1]
    
    print("\n--- RESULT ---")
    print(f"After naive binarization, the feature dimension is: {feature_dimension}")
    
    # Optional: You can uncomment the line below to see all the new feature names
    # print("\nFirst 10 generated feature names:", encoder.get_feature_names_out()[:10])