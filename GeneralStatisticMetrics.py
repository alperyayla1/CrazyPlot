import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


def concordance_correlation_coefficient(y_true, y_pred):
    """Calculate Lin's Concordance Correlation Coefficient (CCC)"""
    # Pearson correlation coefficient
    cor = np.corrcoef(y_true, y_pred)[0, 1]

    # Mean of true and predicted values
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)

    # Variance of true and predicted values
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)

    # Standard deviations
    sd_true = np.sqrt(var_true)
    sd_pred = np.sqrt(var_pred)

    # CCC calculation
    numerator = 2 * cor * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2

    ccc = numerator / denominator
    return ccc


def calculate_statistics(measured_col, predicted_col):
    """Calculate all required statistics for LDL-C comparison"""
    # Remove any NaN values
    mask = ~(np.isnan(measured_col) | np.isnan(predicted_col))
    measured_clean = measured_col[mask]
    predicted_clean = predicted_col[mask]

    # Calculate statistics
    stats = {
        'n': len(measured_clean),
        'Mean measured LDL-C': np.mean(measured_clean),
        'Mean predicted LDL-C': np.mean(predicted_clean),
        'Bias (mean error)': np.mean(predicted_clean - measured_clean),
        'MAE': mean_absolute_error(measured_clean, predicted_clean),
        'RMSE': np.sqrt(mean_squared_error(measured_clean, predicted_clean)),
        'R²': r2_score(measured_clean, predicted_clean),
        'CCC': concordance_correlation_coefficient(measured_clean, predicted_clean)
    }

    return stats


def process_dataset(file_path, dataset_name):
    """Process a single dataset and calculate statistics"""
    print(f"\n{'=' * 80}")
    print(f"PROCESSING {dataset_name.upper()} DATASET")
    print(f"{'=' * 80}")

    df = pd.read_excel(file_path)

    print(f"Dataset shape: {df.shape}")

    # Find the measured LDL-C column
    measured_col = None
    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['ldl_measured', 'measured', 'ldl_c']):
            if 'predicted' not in col.lower():
                measured_col = col
                break

    if measured_col is None:
        print(f"ERROR: Could not find measured LDL-C column in {dataset_name}")
        print(f"Available columns: {df.columns.tolist()}")
        return None

    # Find prediction columns (Friedewald, Martin, Sampson, BQ-Novel)
    prediction_cols = []
    for col in df.columns:
        if any(formula in col for formula in ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel', 'BQ_Novel']):
            prediction_cols.append(col)

    print(f"Measured LDL-C column: {measured_col}")
    print(f"Prediction columns: {prediction_cols}")

    # Calculate statistics for each formula
    results = {}
    for pred_col in prediction_cols:
        print(f"\nCalculating statistics for {pred_col}...")
        try:
            stats = calculate_statistics(df[measured_col].values, df[pred_col].values)
            results[pred_col] = stats

            # Display results
            print(f"  n (sample size): {stats['n']}")
            print(f"  Mean measured LDL-C: {stats['Mean measured LDL-C']:.2f}")
            print(f"  Mean predicted LDL-C: {stats['Mean predicted LDL-C']:.2f}")
            print(f"  Bias (mean error): {stats['Bias (mean error)']:.2f}")
            print(f"  MAE: {stats['MAE']:.2f}")
            print(f"  RMSE: {stats['RMSE']:.2f}")
            print(f"  R²: {stats['R²']:.4f}")
            print(f"  CCC: {stats['CCC']:.4f}")

        except Exception as e:
            print(f"  Error calculating statistics for {pred_col}: {str(e)}")

    return results


def main():
    """
    Main function to calculate statistics for train, validation, and test datasets.
    """
    # SAVE TO DESKTOP - NOT ONEDRIVE!
    output_dir = r"C:\Users\alper\Desktop\BlandAltman_Output"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    # Input file paths
    base_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions"

    datasets = {
        'Train': os.path.join(base_path, 'train_with_predictions.xlsx'),
        'Validation': os.path.join(base_path, 'val_with_predictions.xlsx'),
        'Test': os.path.join(base_path, 'test_with_predictions.xlsx')
    }

    print("=" * 80)
    print("LDL-C FORMULA STATISTICS CALCULATOR - ALL DATASETS")
    print("=" * 80)

    # Process each dataset
    all_results = {}
    for dataset_name, file_path in datasets.items():
        if os.path.exists(file_path):
            results = process_dataset(file_path, dataset_name)

            if results:
                all_results[dataset_name] = results

                # Create DataFrame for this dataset
                results_df = pd.DataFrame(results).T  # Transpose to have formulas as rows
                results_df = results_df.round(4)

                # Replace Martin with Extended Martin in index
                results_df.index = results_df.index.str.replace('Martin', 'Extended Martin')

                # Save to Excel
                output_path = os.path.join(output_dir, f'LDL_formula_statistics_{dataset_name}.xlsx')

                with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                    results_df.to_excel(writer, sheet_name=dataset_name, index_label='Formula')

                print(f"\n{dataset_name} Dataset Results:")
                print(results_df)
                print(f"\n{'=' * 80}")
                print(f"✅ {dataset_name} statistics saved to: {output_path}")
                print(f"{'=' * 80}")
        else:
            print(f"\nWARNING: {file_path} not found!")

    print("\n" + "=" * 80)
    print(f"✅ ALL FILES SAVED TO DESKTOP: {output_dir}")
    print(f"   - LDL_formula_statistics_Train.xlsx")
    print(f"   - LDL_formula_statistics_Validation.xlsx")
    print(f"   - LDL_formula_statistics_Test.xlsx")
    print("=" * 80)


if __name__ == "__main__":
    main()