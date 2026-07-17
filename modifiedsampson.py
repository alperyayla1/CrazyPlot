import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os


def calculate_modified_sampson(tc, hdl, tg):
    """
    Calculate Modified Sampson LDL-C
    Modified Sampson formula from the literature
    """
    ldl_sampson = (tc / 0.948) - (hdl / 0.971) - (tg / 8.56 + (tg ** 2) * 0.00000025) - 9.44
    return ldl_sampson


def assign_interval(value, intervals):
    """Assign a value to an interval bin"""
    for i, (lower, upper) in enumerate(intervals):
        if lower <= value < upper:
            return i, f"{lower}-{upper - 1}"
        elif upper == 9999 and value >= lower:  # Last interval
            return i, f"≥{lower}"
    return None, None


def calculate_bias_by_intervals(data, measured_col, predicted_col, interval_col, intervals):
    """
    Calculate bias statistics for each interval

    Returns:
    --------
    dict with interval keys containing {'bias': mean_error, 'mae': mae, 'n': count}
    """
    results = {}

    for lower, upper in intervals:
        if upper == 9999:
            mask = data[interval_col] >= lower
            interval_name = f"≥{lower}"
        else:
            mask = (data[interval_col] >= lower) & (data[interval_col] < upper)
            interval_name = f"{lower}-{upper - 1}"

        subset = data[mask]

        if len(subset) > 0:
            measured = subset[measured_col].values
            predicted = subset[predicted_col].values

            # Remove NaN
            valid_mask = ~(np.isnan(measured) | np.isnan(predicted))
            measured_clean = measured[valid_mask]
            predicted_clean = predicted[valid_mask]

            if len(measured_clean) > 0:
                bias = np.mean(predicted_clean - measured_clean)
                mae = np.mean(np.abs(predicted_clean - measured_clean))

                results[interval_name] = {
                    'bias': bias,
                    'mae': mae,
                    'n': len(measured_clean),
                    'midpoint': (lower + (upper if upper != 9999 else lower + 100)) / 2
                }

    return results


def create_comparison_plot(file_path, output_dir, dataset_name="Validation"):
    """
    Create comparison plot comparing multiple LDL-C formulas
    """
    print(f"\n{'=' * 80}")
    print(f"CREATING COMPARISON PLOT FOR {dataset_name.upper()}")
    print(f"{'=' * 80}")

    # Load data
    df = pd.read_excel(file_path)
    print(f"Dataset loaded: {df.shape}")

    # Find columns
    measured_col = None
    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['ldl_measured', 'measured', 'ldl_c']):
            if 'predicted' not in col.lower():
                measured_col = col
                break

    # Find BQ-Novel column
    bq_novel_col = None
    for col in df.columns:
        if 'BQ-Novel' in col or 'BQ_Novel' in col:
            bq_novel_col = col
            break

    # Find Sampson column (not Modified)
    sampson_col = None
    for col in df.columns:
        if 'sampson' in col.lower() and 'modified' not in col.lower():
            sampson_col = col
            break

    # Find Extended Martin column
    martin_col = None
    for col in df.columns:
        if 'martin' in col.lower() or ('extended' in col.lower() and 'martin' in col.lower()):
            martin_col = col
            break

    # Find Friedewald column
    friedewald_col = None
    for col in df.columns:
        if 'friedewald' in col.lower():
            friedewald_col = col
            break

    # Find TC, HDL, TG columns
    tc_col = None
    hdl_col = None
    tg_col = None

    for col in df.columns:
        if 'tc' in col.lower() and 'ldl' not in col.lower():
            tc_col = col
        elif 'hdl' in col.lower() and 'predicted' not in col.lower():
            hdl_col = col
        elif 'tg' in col.lower() and 'predicted' not in col.lower():
            tg_col = col

    print(f"Measured LDL-C: {measured_col}")
    print(f"BQ-Novel: {bq_novel_col}")
    print(f"Sampson: {sampson_col}")
    print(f"Extended Martin: {martin_col}")
    print(f"Friedewald: {friedewald_col}")
    print(f"TC: {tc_col}, HDL: {hdl_col}, TG: {tg_col}")

    if not all([measured_col, bq_novel_col, tc_col, hdl_col, tg_col]):
        print("ERROR: Could not find all required columns")
        return None

    # Calculate Modified Sampson
    df['Modified_Sampson'] = calculate_modified_sampson(df[tc_col], df[hdl_col], df[tg_col])

    # Calculate Non-HDL-C
    df['NonHDL'] = df[tc_col] - df[hdl_col]

    # Define intervals
    tg_intervals = [
        (0, 50), (50, 100), (100, 150), (150, 200), (200, 250),
        (250, 300), (300, 400), (400, 600), (600, 800), (800, 9999)
    ]

    ldl_intervals = [
        (0, 50), (50, 100), (100, 150), (150, 200), (200, 250),
        (250, 300), (300, 9999)
    ]

    nonhdl_intervals = [
        (0, 50), (50, 100), (100, 150), (150, 200), (200, 250),
        (250, 300), (300, 9999)
    ]

    # Build list of formulas to compare
    formulas = [
        ('BQ-Novel', bq_novel_col, '#2ca02c', 'o'),  # Green, circle
        ('Modified Sampson', 'Modified_Sampson', '#1f77b4', 's'),  # Blue, square
    ]

    if sampson_col:
        formulas.append(('Sampson', sampson_col, '#ff7f0e', '^'))  # Orange, triangle

    if martin_col:
        formulas.append(('Extended Martin', martin_col, '#d62728', 'D'))  # Red, diamond

    if friedewald_col:
        formulas.append(('Friedewald', friedewald_col, '#9467bd', 'v'))  # Purple, triangle down

    print(f"\n✅ Comparing {len(formulas)} formulas:")
    for name, _, _, _ in formulas:
        print(f"   - {name}")

    # Calculate bias for each interval and formula
    print("\nCalculating bias by TG intervals...")
    tg_bias_results = {}
    for name, col, _, _ in formulas:
        tg_bias_results[name] = calculate_bias_by_intervals(df, measured_col, col, tg_col, tg_intervals)

    print("Calculating bias by LDL-C intervals...")
    ldl_bias_results = {}
    for name, col, _, _ in formulas:
        ldl_bias_results[name] = calculate_bias_by_intervals(df, measured_col, col, measured_col, ldl_intervals)

    print("Calculating bias by Non-HDL-C intervals...")
    nonhdl_bias_results = {}
    for name, col, _, _ in formulas:
        nonhdl_bias_results[name] = calculate_bias_by_intervals(df, measured_col, col, 'NonHDL', nonhdl_intervals)

    # Create figure with 3x2 layout
    fig = plt.figure(figsize=(16, 15))

    # Prepare TG data
    tg_labels = sorted(tg_bias_results[formulas[0][0]].keys(),
                       key=lambda x: tg_bias_results[formulas[0][0]][x]['midpoint'])
    tg_x = np.arange(len(tg_labels))
    tg_n_values = [tg_bias_results[formulas[0][0]][label]['n'] for label in tg_labels]

    # Prepare LDL-C data
    ldl_labels = sorted(ldl_bias_results[formulas[0][0]].keys(),
                        key=lambda x: ldl_bias_results[formulas[0][0]][x]['midpoint'])
    ldl_x = np.arange(len(ldl_labels))
    ldl_n_values = [ldl_bias_results[formulas[0][0]][label]['n'] for label in ldl_labels]

    # Prepare Non-HDL-C data
    nonhdl_labels = sorted(nonhdl_bias_results[formulas[0][0]].keys(),
                           key=lambda x: nonhdl_bias_results[formulas[0][0]][x]['midpoint'])
    nonhdl_x = np.arange(len(nonhdl_labels))
    nonhdl_n_values = [nonhdl_bias_results[formulas[0][0]][label]['n'] for label in nonhdl_labels]

    # Panel A (top-left): Bias by TG intervals
    ax1 = plt.subplot(3, 2, 1)
    for name, _, color, marker in formulas:
        tg_values = [tg_bias_results[name][label]['bias'] for label in tg_labels]
        ax1.plot(tg_x, tg_values, marker=marker, color=color, linewidth=3,
                 markersize=10, label=name, linestyle='-', alpha=0.8, zorder=3)

    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=2, zorder=1)
    ax1.set_xlabel('TG intervals (mg/dL)', fontsize=18)
    ax1.set_ylabel('Bias (mg/dL)', fontsize=18)
    ax1.set_title('A', fontsize=24, loc='left', pad=10)
    ax1.set_xticks(tg_x)
    ax1.set_xticklabels(tg_labels, rotation=45, ha='right', fontsize=13)
    ax1.tick_params(axis='both', labelsize=15)
    # Legend ONLY for panel A (top-left) with zorder=2 (below lines)
    legend1 = ax1.legend(loc='upper left', fontsize=13, framealpha=0.95, edgecolor='gray')
    legend1.set_zorder(2)
    ax1.grid(True, alpha=0.3, zorder=0)

    # Add n values
    y_min, y_max = ax1.get_ylim()
    y_offset = (y_max - y_min) * 0.15
    for i, (x, n) in enumerate(zip(tg_x, tg_n_values)):
        ax1.text(x, y_min - y_offset, f'n={n}', ha='center', va='top', fontsize=12)
    ax1.set_ylim(y_min - y_offset * 1.5, y_max)

    # Panel B (top-right): MAE by TG intervals
    ax2 = plt.subplot(3, 2, 2)
    for name, _, color, marker in formulas:
        tg_mae = [tg_bias_results[name][label]['mae'] for label in tg_labels]
        ax2.plot(tg_x, tg_mae, marker=marker, color=color, linewidth=3,
                 markersize=10, label=name, linestyle='-', alpha=0.8, zorder=3)

    ax2.set_xlabel('TG intervals (mg/dL)', fontsize=18)
    ax2.set_ylabel('MAE (mg/dL)', fontsize=18)
    ax2.set_title('B', fontsize=24, loc='left', pad=10)
    ax2.set_xticks(tg_x)
    ax2.set_xticklabels(tg_labels, rotation=45, ha='right', fontsize=13)
    ax2.tick_params(axis='both', labelsize=15)
    # Legend ONLY for panel B (top-right) with zorder=2 (below lines)
    legend2 = ax2.legend(loc='upper left', fontsize=13, framealpha=0.95, edgecolor='gray')
    legend2.set_zorder(2)
    ax2.grid(True, alpha=0.3, zorder=0)

    # Set MAE to start from 0
    y_max = ax2.get_ylim()[1]
    y_offset = y_max * 0.15
    ax2.set_ylim(0 - y_offset * 1.5, y_max)

    # Add n values
    for i, (x, n) in enumerate(zip(tg_x, tg_n_values)):
        ax2.text(x, 0 - y_offset, f'n={n}', ha='center', va='top', fontsize=12)

    # Panel C (middle-left): Bias by LDL-C intervals
    ax3 = plt.subplot(3, 2, 3)
    for name, _, color, marker in formulas:
        ldl_values = [ldl_bias_results[name][label]['bias'] for label in ldl_labels]
        ax3.plot(ldl_x, ldl_values, marker=marker, color=color, linewidth=3,
                 markersize=10, label=name, linestyle='-', alpha=0.8, zorder=3)

    ax3.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=2, zorder=1)
    ax3.set_xlabel('LDL-C intervals (mg/dL)', fontsize=18)
    ax3.set_ylabel('Bias (mg/dL)', fontsize=18)
    ax3.set_title('C', fontsize=24, loc='left', pad=10)
    ax3.set_xticks(ldl_x)
    ax3.set_xticklabels(ldl_labels, rotation=45, ha='right', fontsize=13)
    ax3.tick_params(axis='both', labelsize=15)
    # No legend for panel C
    ax3.grid(True, alpha=0.3, zorder=0)

    # Add n values
    y_min, y_max = ax3.get_ylim()
    y_offset = (y_max - y_min) * 0.15
    for i, (x, n) in enumerate(zip(ldl_x, ldl_n_values)):
        ax3.text(x, y_min - y_offset, f'n={n}', ha='center', va='top', fontsize=12)
    ax3.set_ylim(y_min - y_offset * 1.5, y_max)

    # Panel D (middle-right): MAE by LDL-C intervals
    ax4 = plt.subplot(3, 2, 4)
    for name, _, color, marker in formulas:
        ldl_mae = [ldl_bias_results[name][label]['mae'] for label in ldl_labels]
        ax4.plot(ldl_x, ldl_mae, marker=marker, color=color, linewidth=3,
                 markersize=10, label=name, linestyle='-', alpha=0.8, zorder=3)

    ax4.set_xlabel('LDL-C intervals (mg/dL)', fontsize=18)
    ax4.set_ylabel('MAE (mg/dL)', fontsize=18)
    ax4.set_title('D', fontsize=24, loc='left', pad=10)
    ax4.set_xticks(ldl_x)
    ax4.set_xticklabels(ldl_labels, rotation=45, ha='right', fontsize=13)
    ax4.tick_params(axis='both', labelsize=15)
    # No legend for panel D
    ax4.grid(True, alpha=0.3, zorder=0)

    # Set MAE to start from 0
    y_max = ax4.get_ylim()[1]
    y_offset = y_max * 0.15
    ax4.set_ylim(0 - y_offset * 1.5, y_max)

    # Add n values
    for i, (x, n) in enumerate(zip(ldl_x, ldl_n_values)):
        ax4.text(x, 0 - y_offset, f'n={n}', ha='center', va='top', fontsize=12)

    # Panel E (bottom-left): Bias by Non-HDL-C intervals
    ax5 = plt.subplot(3, 2, 5)
    for name, _, color, marker in formulas:
        nonhdl_values = [nonhdl_bias_results[name][label]['bias'] for label in nonhdl_labels]
        ax5.plot(nonhdl_x, nonhdl_values, marker=marker, color=color, linewidth=3,
                 markersize=10, label=name, linestyle='-', alpha=0.8, zorder=3)

    ax5.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=2, zorder=1)
    ax5.set_xlabel('Non-HDL-C intervals (mg/dL)', fontsize=18)
    ax5.set_ylabel('Bias (mg/dL)', fontsize=18)
    ax5.set_title('E', fontsize=24, loc='left', pad=10)
    ax5.set_xticks(nonhdl_x)
    ax5.set_xticklabels(nonhdl_labels, rotation=45, ha='right', fontsize=13)
    ax5.tick_params(axis='both', labelsize=15)
    # No legend for panel E
    ax5.grid(True, alpha=0.3, zorder=0)

    # Add n values
    y_min, y_max = ax5.get_ylim()
    y_offset = (y_max - y_min) * 0.15
    for i, (x, n) in enumerate(zip(nonhdl_x, nonhdl_n_values)):
        ax5.text(x, y_min - y_offset, f'n={n}', ha='center', va='top', fontsize=12)
    ax5.set_ylim(y_min - y_offset * 1.5, y_max)

    # Panel F (bottom-right): MAE by Non-HDL-C intervals
    ax6 = plt.subplot(3, 2, 6)
    for name, _, color, marker in formulas:
        nonhdl_mae = [nonhdl_bias_results[name][label]['mae'] for label in nonhdl_labels]
        ax6.plot(nonhdl_x, nonhdl_mae, marker=marker, color=color, linewidth=3,
                 markersize=10, label=name, linestyle='-', alpha=0.8, zorder=3)

    ax6.set_xlabel('Non-HDL-C intervals (mg/dL)', fontsize=18)
    ax6.set_ylabel('MAE (mg/dL)', fontsize=18)
    ax6.set_title('F', fontsize=24, loc='left', pad=10)
    ax6.set_xticks(nonhdl_x)
    ax6.set_xticklabels(nonhdl_labels, rotation=45, ha='right', fontsize=13)
    ax6.tick_params(axis='both', labelsize=15)
    # No legend for panel F
    ax6.grid(True, alpha=0.3, zorder=0)

    # Set MAE to start from 0
    y_max = ax6.get_ylim()[1]
    y_offset = y_max * 0.15
    ax6.set_ylim(0 - y_offset * 1.5, y_max)

    # Add n values
    for i, (x, n) in enumerate(zip(nonhdl_x, nonhdl_n_values)):
        ax6.text(x, 0 - y_offset, f'n={n}', ha='center', va='top', fontsize=12)

    plt.tight_layout(pad=2.0)

    # Save figure
    output_path = os.path.join(output_dir, f'AllFormulas_Comparison_{dataset_name}.jpg')
    plt.savefig(output_path, dpi=300, format='jpeg', bbox_inches='tight')
    plt.close()

    print(f"\n{'=' * 80}")
    print(f"✅ Comparison plot saved: {output_path}")
    print(f"{'=' * 80}")

    return True


def main():
    """Main function"""
    output_dir = r"C:\Users\alper\Desktop\BlandAltman_Output"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output directory: {output_dir}")

    input_file = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    print("=" * 80)
    print("MULTI-FORMULA LDL-C COMPARISON")
    print("=" * 80)

    if os.path.exists(input_file):
        create_comparison_plot(input_file, output_dir, "Validation")
    else:
        print(f"ERROR: {input_file} not found!")

    print(f"\n{'=' * 80}")
    print(f"✅ ANALYSIS COMPLETE")
    print(f"{'=' * 80}")


if __name__ == "__main__":
    main()