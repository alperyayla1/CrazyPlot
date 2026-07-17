import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
import os


def calculate_group_statistics(measured_col, predicted_col):
    """Calculate statistics for a specific group"""
    mask = ~(np.isnan(measured_col) | np.isnan(predicted_col))
    measured_clean = measured_col[mask]
    predicted_clean = predicted_col[mask]

    if len(measured_clean) == 0:
        return None

    stats = {
        'n': len(measured_clean),
        'n (%)': None,  # Will be calculated later with total n
        'Mean measured': np.mean(measured_clean),
        'Mean predicted': np.mean(predicted_clean),
        'Bias': np.mean(predicted_clean - measured_clean),
        'MAE': mean_absolute_error(measured_clean, predicted_clean),
        'RMSE': np.sqrt(mean_squared_error(measured_clean, predicted_clean))
    }

    return stats


def define_ldl_groups():
    """Define LDL-C groups based on the image"""
    groups = {
        'LDL-C < 70': (0, 70),
        'LDL-C 70-99': (70, 100),
        'LDL-C 100-129': (100, 130),
        'LDL-C 130-159': (130, 160),
        'LDL-C 160-189': (160, 190),
        'LDL-C ≥ 190': (190, 9999)
    }
    return groups


def define_tg_groups():
    """Define TG groups based on the image"""
    groups = {
        'TG < 100': (0, 100),
        'TG 100-149': (100, 150),
        'TG 150-199': (150, 200),
        'TG 200-399': (200, 400),
        'TG ≥ 400': (400, 9999)
    }
    return groups


def process_dataset_by_groups(file_path, dataset_name, analysis_type='LDL-C'):
    """Process dataset and analyze by LDL-C or TG groups"""
    print(f"\n{'=' * 80}")
    print(f"PROCESSING {dataset_name.upper()} DATASET BY {analysis_type} GROUPS")
    print(f"{'=' * 80}")

    df = pd.read_excel(file_path)
    print(f"Total samples in dataset: {len(df)}")

    # Find measured column based on analysis type
    measured_col = None
    if analysis_type == 'LDL-C':
        for col in df.columns:
            if any(keyword in col.lower() for keyword in ['ldl_measured', 'measured', 'ldl_c', 'ldl-c']):
                if 'predicted' not in col.lower() and 'friedewald' not in col.lower() and 'martin' not in col.lower() and 'sampson' not in col.lower():
                    measured_col = col
                    break
    else:  # TG
        for col in df.columns:
            if 'tg' in col.lower() or 'triglyceride' in col.lower():
                if 'predicted' not in col.lower() and 'friedewald' not in col.lower() and 'martin' not in col.lower() and 'sampson' not in col.lower():
                    measured_col = col
                    break

    if measured_col is None:
        print(f"ERROR: Could not find measured {analysis_type} column")
        print(f"Available columns: {df.columns.tolist()}")
        return None, None

    # Find prediction columns (only for LDL-C analysis)
    prediction_cols = []
    if analysis_type == 'LDL-C':
        for col in df.columns:
            if any(formula in col for formula in ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel', 'BQ_Novel']):
                prediction_cols.append(col)

    print(f"Measured {analysis_type} column: {measured_col}")
    if prediction_cols:
        print(f"Prediction columns: {prediction_cols}")

    # Define groups based on analysis type
    groups = define_ldl_groups() if analysis_type == 'LDL-C' else define_tg_groups()

    # Initialize results storage
    all_results = {}
    group_distributions = {}

    # Calculate distribution for each group
    total_n = len(df[~df[measured_col].isna()])
    print(f"\n{analysis_type} GROUP DISTRIBUTION:")
    print("-" * 80)

    for group_name, (lower, upper) in groups.items():
        if lower == 0:
            mask = df[measured_col] < upper
        elif upper == 9999:
            mask = df[measured_col] >= lower
        else:
            mask = (df[measured_col] >= lower) & (df[measured_col] < upper)

        n_in_group = mask.sum()
        percentage = (n_in_group / total_n * 100) if total_n > 0 else 0
        group_distributions[group_name] = {
            'n': n_in_group,
            'percentage': percentage
        }

        print(f"{group_name:25s}: n = {n_in_group:5d} ({percentage:5.2f}%)")

    # Calculate statistics for each formula in each group (only for LDL-C)
    if analysis_type == 'LDL-C' and prediction_cols:
        print(f"\n{'=' * 80}")
        print("FORMULA PERFORMANCE BY LDL-C GROUP")
        print(f"{'=' * 80}")

        for pred_col in prediction_cols:
            formula_name = pred_col.replace('Martin', 'Extended Martin')
            print(f"\n{formula_name}")
            print("-" * 80)

            formula_results = {}

            for group_name, (lower, upper) in groups.items():
                # Create mask for this group
                if lower == 0:
                    mask = df[measured_col] < upper
                elif upper == 9999:
                    mask = df[measured_col] >= lower
                else:
                    mask = (df[measured_col] >= lower) & (df[measured_col] < upper)

                # Filter data for this group
                measured_group = df.loc[mask, measured_col].values
                predicted_group = df.loc[mask, pred_col].values

                # Calculate statistics
                stats = calculate_group_statistics(measured_group, predicted_group)

                if stats:
                    # Add percentage
                    stats['n (%)'] = f"{stats['n']} ({stats['n'] / total_n * 100:.1f}%)"
                    formula_results[group_name] = stats

                    print(
                        f"  {group_name:20s}: n={stats['n']:4d} | Bias={stats['Bias']:6.2f} | MAE={stats['MAE']:6.2f} | RMSE={stats['RMSE']:6.2f}")
                else:
                    print(f"  {group_name:20s}: No data available")

            all_results[formula_name] = formula_results

    return all_results, group_distributions


def create_summary_tables(all_datasets_results, all_distributions):
    """Create comprehensive summary tables"""
    summary_tables = {}

    for dataset_name, dataset_results in all_datasets_results.items():
        # Create a table for each metric
        metrics = ['n', 'n (%)', 'Mean measured', 'Mean predicted', 'Bias', 'MAE', 'RMSE', 'R²', 'CCC']

        for metric in metrics:
            rows = []
            for formula_name, group_results in dataset_results.items():
                row_data = {'Formula': formula_name}
                for group_name, stats in group_results.items():
                    if stats:
                        row_data[group_name] = stats.get(metric, np.nan)
                    else:
                        row_data[group_name] = np.nan
                rows.append(row_data)

            if rows:
                df_metric = pd.DataFrame(rows)
                df_metric = df_metric.set_index('Formula')
                summary_tables[f"{dataset_name}_{metric}"] = df_metric

    return summary_tables


def main():
    """Main function to analyze LDL-C and TG groups across all datasets"""
    # Output directory
    output_dir = r"C:\Users\alper\Desktop\LDL_TG_Group_Analysis"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    # Input file paths
    input_files = {
        'Train': r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\train_with_predictions.xlsx",
        'Test': r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\test_with_predictions.xlsx",
        'Validation': r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"
    }

    print("=" * 80)
    print("LDL-C AND TG GROUP ANALYSIS")
    print("=" * 80)

    # Process LDL-C groups
    print("\n" + "=" * 80)
    print("PART 1: LDL-C GROUP ANALYSIS")
    print("=" * 80)

    ldl_results = {}
    ldl_distributions = {}

    for dataset_name, file_path in input_files.items():
        if os.path.exists(file_path):
            results, distributions = process_dataset_by_groups(file_path, dataset_name, 'LDL-C')
            if results:
                ldl_results[dataset_name] = results
                ldl_distributions[dataset_name] = distributions
        else:
            print(f"\nWARNING: {file_path} not found!")

    # Process TG groups
    print("\n" + "=" * 80)
    print("PART 2: TG GROUP ANALYSIS")
    print("=" * 80)

    tg_results = {}
    tg_distributions = {}

    for dataset_name, file_path in input_files.items():
        if os.path.exists(file_path):
            _, distributions = process_dataset_by_groups(file_path, dataset_name, 'TG')
            if distributions:
                tg_distributions[dataset_name] = distributions
        else:
            print(f"\nWARNING: {file_path} not found!")

    # Save LDL-C results
    if ldl_results:
        print(f"\n{'=' * 80}")
        print("SAVING LDL-C RESULTS")
        print(f"{'=' * 80}")

        output_path = os.path.join(output_dir, 'LDL-C_Group_Analysis.xlsx')

        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Save distributions for all datasets in one sheet
            all_dist_data = []
            for dataset_name, distributions in ldl_distributions.items():
                for group_name, dist_info in distributions.items():
                    all_dist_data.append({
                        'Dataset': dataset_name,
                        'Group': group_name,
                        'n': dist_info['n'],
                        'Percentage (%)': round(dist_info['percentage'], 2)
                    })

            dist_df = pd.DataFrame(all_dist_data)
            dist_df.to_excel(writer, sheet_name='Distributions', index=False)
            print(f"  ✅ Saved: Distributions")

            # Create compact sheets for each dataset with all metrics
            for dataset_name, dataset_results in ldl_results.items():
                rows = []
                for formula_name, group_results in dataset_results.items():
                    for group_name, stats in group_results.items():
                        if stats:
                            row = {
                                'Formula': formula_name,
                                'Group': group_name,
                                'n': stats['n'],
                                'n (%)': stats['n (%)'],
                                'Bias': round(stats['Bias'], 2),
                                'MAE': round(stats['MAE'], 2),
                                'RMSE': round(stats['RMSE'], 2)
                            }
                            rows.append(row)

                if rows:
                    df = pd.DataFrame(rows)
                    df.to_excel(writer, sheet_name=dataset_name, index=False)
                    print(f"  ✅ Saved: {dataset_name}")

        print(f"\n✅ LDL-C analysis saved to: {output_path}")

    # Save TG results
    if tg_distributions:
        print(f"\n{'=' * 80}")
        print("SAVING TG RESULTS")
        print(f"{'=' * 80}")

        output_path = os.path.join(output_dir, 'TG_Group_Distribution.xlsx')

        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Save all TG distributions in one sheet
            all_tg_data = []
            for dataset_name, distributions in tg_distributions.items():
                for group_name, dist_info in distributions.items():
                    all_tg_data.append({
                        'Dataset': dataset_name,
                        'Group': group_name,
                        'n': dist_info['n'],
                        'Percentage (%)': round(dist_info['percentage'], 2)
                    })

            tg_df = pd.DataFrame(all_tg_data)
            tg_df.to_excel(writer, sheet_name='TG_Distributions', index=False)
            print(f"  ✅ Saved: TG_Distributions")

        print(f"\n✅ TG distribution saved to: {output_path}")

    # Print summary
    print(f"\n{'=' * 80}")
    print("SUMMARY")
    print(f"{'=' * 80}")

    print("\nLDL-C Group Distributions:")
    for dataset_name, distributions in ldl_distributions.items():
        print(f"\n{dataset_name}:")
        total = sum([d['n'] for d in distributions.values()])
        print(f"  Total: {total}")
        for group_name, dist_info in distributions.items():
            print(f"  {group_name:25s}: {dist_info['n']:5d} ({dist_info['percentage']:5.2f}%)")

    print("\n" + "-" * 80)
    print("\nTG Group Distributions:")
    for dataset_name, distributions in tg_distributions.items():
        print(f"\n{dataset_name}:")
        total = sum([d['n'] for d in distributions.values()])
        print(f"  Total: {total}")
        for group_name, dist_info in distributions.items():
            print(f"  {group_name:25s}: {dist_info['n']:5d} ({dist_info['percentage']:5.2f}%)")

    print("\n" + "=" * 80)
    print(f"✅ ALL FILES SAVED TO: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()