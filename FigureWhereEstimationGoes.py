import pandas as pd
import numpy as np
from scipy.stats import pearsonr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os

# ── Unit conversion factors ──────────────────────────────────────────────────
MGDL_TO_MMOL_LDL = 0.02586   # LDL-C / cholesterol: 1 mg/dL = 0.02586 mmol/L
MGDL_TO_MMOL_TG  = 0.01129   # Triglycerides:       1 mg/dL = 0.01129 mmol/L
# ─────────────────────────────────────────────────────────────────────────────


def concordance_correlation_coefficient(y_true, y_pred):
    """Calculate Lin's Concordance Correlation Coefficient (CCC).
    Dimensionless — no unit conversion needed."""
    cor      = np.corrcoef(y_true, y_pred)[0, 1]
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    var_true  = np.var(y_true)
    var_pred  = np.var(y_pred)
    sd_true   = np.sqrt(var_true)
    sd_pred   = np.sqrt(var_pred)
    numerator   = 2 * cor * sd_true * sd_pred
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    return numerator / denominator


def calculate_statistics(measured_col, predicted_col):
    """
    Calculate all required statistics for LDL-C comparison.
    Input arrays must already be in mmol/L.

    Unit notes:
    - Mean measured / Mean predicted / Bias / MAE / RMSE : mmol/L
    - R², CCC : dimensionless (no conversion needed)
    """
    mask = ~(np.isnan(measured_col) | np.isnan(predicted_col))
    measured_clean  = measured_col[mask]
    predicted_clean = predicted_col[mask]

    stats = {
        'Mean measured LDL-C (mmol/L)':  np.mean(measured_clean),
        'Mean predicted LDL-C (mmol/L)': np.mean(predicted_clean),
        'Bias (mean error) (mmol/L)':    np.mean(predicted_clean - measured_clean),
        'MAE (mmol/L)':                  mean_absolute_error(measured_clean, predicted_clean),
        'RMSE (mmol/L)':                 np.sqrt(mean_squared_error(measured_clean, predicted_clean)),
        'R²':                            r2_score(measured_clean, predicted_clean),
        'CCC':                           concordance_correlation_coefficient(measured_clean, predicted_clean),
    }
    return stats


def process_dataset(file_path, dataset_name):
    """Load, convert to mmol/L, and calculate statistics for a single dataset."""
    print(f"\n{'='*80}")
    print(f"PROCESSING {dataset_name.upper()} DATASET")
    print(f"{'='*80}")

    df = pd.read_excel(file_path)
    print(f"Dataset shape: {df.shape}")

    # Find the measured LDL-C column
    measured_col = None
    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['ldl_measured', 'measured', 'ldl_c']):
            measured_col = col
            break

    if measured_col is None:
        print(f"ERROR: Could not find measured LDL-C column in {dataset_name}")
        print(f"Available columns: {df.columns.tolist()}")
        return None

    # Find prediction columns
    prediction_cols = []
    for col in df.columns:
        if any(formula in col for formula in ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel', 'BQ_Novel']):
            prediction_cols.append(col)

    print(f"Measured LDL-C column: {measured_col}")
    print(f"Prediction columns: {prediction_cols}")

    # ── Convert mg/dL → mmol/L in place ─────────────────────────────────────
    df[measured_col] = pd.to_numeric(df[measured_col], errors='coerce') * MGDL_TO_MMOL_LDL

    for col in prediction_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce') * MGDL_TO_MMOL_LDL

    # TG column (if present)
    for col in df.columns:
        if ('tg' in col.lower() or 'triglyceride' in col.lower()) and 'predicted' not in col.lower():
            df[col] = pd.to_numeric(df[col], errors='coerce') * MGDL_TO_MMOL_TG
            print(f"TG column '{col}' converted with factor {MGDL_TO_MMOL_TG}")
    # ─────────────────────────────────────────────────────────────────────────

    print("All numeric LDL columns converted to mmol/L.")

    # Calculate statistics for each formula
    results = {}
    for pred_col in prediction_cols:
        print(f"\nCalculating statistics for {pred_col}...")
        try:
            stats = calculate_statistics(df[measured_col].values, df[pred_col].values)
            results[pred_col] = stats

            print(f"  Mean measured LDL-C:  {stats['Mean measured LDL-C (mmol/L)']:.4f} mmol/L")
            print(f"  Mean predicted LDL-C: {stats['Mean predicted LDL-C (mmol/L)']:.4f} mmol/L")
            print(f"  Bias (mean error):    {stats['Bias (mean error) (mmol/L)']:.4f} mmol/L")
            print(f"  MAE:                  {stats['MAE (mmol/L)']:.4f} mmol/L")
            print(f"  RMSE:                 {stats['RMSE (mmol/L)']:.4f} mmol/L")
            print(f"  R²:                   {stats['R²']:.4f}")
            print(f"  CCC:                  {stats['CCC']:.4f}")

        except Exception as e:
            print(f"  Error calculating statistics for {pred_col}: {str(e)}")

    return results


def main():
    output_dir = r"C:\Users\alper\Desktop\mmol"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    input_file = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    print("=" * 80)
    print("LDL-C FORMULA STATISTICS CALCULATOR (mmol/L) - VALIDATION ONLY")
    print("=" * 80)

    if os.path.exists(input_file):
        results = process_dataset(input_file, "Validation")

        if results:
            print(f"\n{'='*80}")
            print("SAVING RESULTS")
            print(f"{'='*80}")

            results_df = pd.DataFrame(results).T
            results_df = results_df.round(4)
            results_df.index = results_df.index.str.replace('Martin', 'Extended Martin')

            output_path = os.path.join(output_dir, 'LDL_formula_statistics_Validation.xlsx')

            with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
                results_df.to_excel(writer, sheet_name='Validation', index_label='Formula')

            print(f"\nValidation Dataset Results:")
            print(results_df.to_string())
            print(f"\n{'='*80}")
            print(f"✅ Statistics saved to: {output_path}")
            print(f"{'='*80}")
    else:
        print(f"\nWARNING: {input_file} not found!")

    print("\n" + "=" * 80)
    print(f"✅ FILES SAVED TO: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()