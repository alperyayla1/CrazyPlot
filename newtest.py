import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os


def bq_novel_v2_formula(TC, HDL, TG):
    """
    BQ-Novel formula (v2):
    LDL = 1.214*TC - 1.318*HDL - 0.0307*TC*sqrt(TG) + 0.00110*TC*HDL
          + 0.00226*HDL*TG - 0.0489*TG + 0.0000020*TG^2 - 2.672
    """
    return (1.214 * TC
            - 1.318 * HDL
            - 0.0307 * TC * np.sqrt(TG)
            + 0.00110 * TC * HDL
            + 0.00226 * HDL * TG
            - 0.0489 * TG
            + 0.0000020 * (TG ** 2)
            - 2.672)


def calculate_metrics(y_true, y_pred):
    """Calculate MAE, RMSE, and R²"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return mae, rmse, r2


def test_bq_novel_v2(dataset_path, dataset_name="Dataset"):
    """Test BQ-Novel-v2 formula on a dataset"""

    print(f"\n{'=' * 80}")
    print(f"TESTING BQ-NOVEL-V2 ON: {dataset_name}")
    print(f"{'=' * 80}")

    # Load data
    df = pd.read_excel(dataset_path)

    print(f"Total samples: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    # Check required columns
    required = ['TC', 'HDL', 'TG', 'LDL_measured']
    missing = [col for col in required if col not in df.columns]

    if missing:
        print(f"❌ Missing columns: {missing}")
        return None

    # Show data ranges
    print(f"\n📊 Data ranges (mg/dL):")
    print(f"  TC:  {df['TC'].min():.1f} - {df['TC'].max():.1f}")
    print(f"  HDL: {df['HDL'].min():.1f} - {df['HDL'].max():.1f}")
    print(f"  TG:  {df['TG'].min():.1f} - {df['TG'].max():.1f}")
    print(f"  LDL: {df['LDL_measured'].min():.1f} - {df['LDL_measured'].max():.1f}")

    # Calculate BQ-Novel-v2 predictions
    df['BQ-Novel-v2'] = bq_novel_v2_formula(df['TC'].values, df['HDL'].values, df['TG'].values)

    # Calculate metrics
    mae, rmse, r2 = calculate_metrics(df['LDL_measured'].values, df['BQ-Novel-v2'].values)

    # Print results
    print(f"\n{'=' * 80}")
    print("BQ-NOVEL-V2 PERFORMANCE METRICS")
    print(f"{'=' * 80}")
    print(f"MAE:  {mae:.3f} mg/dL")
    print(f"RMSE: {rmse:.3f} mg/dL")
    print(f"R²:   {r2:.4f}")
    print(f"{'=' * 80}")

    # Calculate errors
    df['Error'] = df['BQ-Novel-v2'] - df['LDL_measured']
    df['Abs_Error'] = np.abs(df['Error'])

    # Show error statistics
    print(f"\nERROR STATISTICS:")
    print(f"  Mean Error (Bias):    {df['Error'].mean():8.3f} mg/dL")
    print(f"  Median Abs Error:     {df['Abs_Error'].median():8.3f} mg/dL")
    print(f"  Max Abs Error:        {df['Abs_Error'].max():8.3f} mg/dL")
    print(f"  Std of Error:         {df['Error'].std():8.3f} mg/dL")

    # Percentage within ±5, ±10, ±15 mg/dL
    within_5 = (df['Abs_Error'] <= 5).sum() / len(df) * 100
    within_10 = (df['Abs_Error'] <= 10).sum() / len(df) * 100
    within_15 = (df['Abs_Error'] <= 15).sum() / len(df) * 100

    print(f"\nPREDICTION ACCURACY:")
    print(f"  Within ±5 mg/dL:     {within_5:6.2f}%")
    print(f"  Within ±10 mg/dL:    {within_10:6.2f}%")
    print(f"  Within ±15 mg/dL:    {within_15:6.2f}%")

    # Show worst predictions
    print(f"\n{'=' * 80}")
    print("WORST 5 PREDICTIONS (Highest Absolute Error)")
    print(f"{'=' * 80}")
    worst = df.nlargest(5, 'Abs_Error')[['LDL_measured', 'BQ-Novel-v2', 'Error', 'Abs_Error', 'TC', 'HDL', 'TG']]
    print(worst.to_string(index=False))

    # Show best predictions
    print(f"\n{'=' * 80}")
    print("BEST 5 PREDICTIONS (Lowest Absolute Error)")
    print(f"{'=' * 80}")
    best = df.nsmallest(5, 'Abs_Error')[['LDL_measured', 'BQ-Novel-v2', 'Error', 'Abs_Error', 'TC', 'HDL', 'TG']]
    print(best.to_string(index=False))

    # LDL range analysis
    print(f"\n{'=' * 80}")
    print("PERFORMANCE BY LDL RANGE")
    print(f"{'=' * 80}")

    ranges = [
        (0, 70, "< 70 mg/dL"),
        (70, 100, "70-100 mg/dL"),
        (100, 130, "100-130 mg/dL"),
        (130, 160, "130-160 mg/dL"),
        (160, 1000, "> 160 mg/dL")
    ]

    for low, high, label in ranges:
        mask = (df['LDL_measured'] >= low) & (df['LDL_measured'] < high)
        if mask.sum() > 0:
            subset_mae = df.loc[mask, 'Abs_Error'].mean()
            subset_r2 = r2_score(df.loc[mask, 'LDL_measured'], df.loc[mask, 'BQ-Novel-v2'])
            print(f"{label:15s}: n={mask.sum():4d}, MAE={subset_mae:6.2f}, R²={subset_r2:.4f}")

    return df


def main():
    # Test on all datasets
    train_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\train_with_predictions.xlsx"
    test_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\test_with_predictions.xlsx"
    val_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    print("=" * 80)
    print(" 🧪 BQ-NOVEL-V2 FORMULA TESTING")
    print(" Formula: LDL = 1.214*TC - 1.318*HDL - 0.0307*TC*sqrt(TG) + 0.00110*TC*HDL")
    print("               + 0.00226*HDL*TG - 0.0489*TG + 0.0000020*TG^2 - 2.672")
    print("=" * 80)

    # Test on train set
    if os.path.exists(train_path):
        df_train = test_bq_novel_v2(train_path, "TRAIN SET")

        # Save results
        if df_train is not None:
            output_path = train_path.replace('.xlsx', '_BQ_Novel_v2_results.xlsx')
            df_train.to_excel(output_path, index=False)
            print(f"\n✅ Results saved to: {output_path}")
    else:
        print(f"\n⚠️  Train file not found: {train_path}")

    # Test on test set
    if os.path.exists(test_path):
        df_test = test_bq_novel_v2(test_path, "TEST SET")

        # Save results
        if df_test is not None:
            output_path = test_path.replace('.xlsx', '_BQ_Novel_v2_results.xlsx')
            df_test.to_excel(output_path, index=False)
            print(f"\n✅ Results saved to: {output_path}")
    else:
        print(f"\n⚠️  Test file not found: {test_path}")

    # Test on validation set
    if os.path.exists(val_path):
        df_val = test_bq_novel_v2(val_path, "VALIDATION SET")

        # Save results
        if df_val is not None:
            output_path = val_path.replace('.xlsx', '_BQ_Novel_v2_results.xlsx')
            df_val.to_excel(output_path, index=False)
            print(f"\n✅ Results saved to: {output_path}")
    else:
        print(f"\n⚠️  Validation file not found: {val_path}")

    print(f"\n{'=' * 80}")
    print("✅ TESTING COMPLETE!")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()