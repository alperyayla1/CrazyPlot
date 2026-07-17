import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
import warnings
import os

warnings.filterwarnings('ignore')

# ── Unit conversion factors ──────────────────────────────────────────────────
MGDL_TO_MMOL_LDL = 0.02586   # LDL-C / cholesterol: 1 mg/dL = 0.02586 mmol/L
MGDL_TO_MMOL_TG  = 0.01129   # Triglycerides:       1 mg/dL = 0.01129 mmol/L
# ─────────────────────────────────────────────────────────────────────────────

# X-axis compression breakpoint and range, converted from mg/dL
# Original: 0-400 normal, 400-800 compressed 2x
_TG_BREAK   = 400 * MGDL_TO_MMOL_TG   # 400 mg/dL → 4.516 mmol/L
_TG_MAX_RAW = 800 * MGDL_TO_MMOL_TG   # 800 mg/dL → 9.032 mmol/L


def load_data(filepath):
    """Load the Excel file, convert all relevant columns to mmol/L."""
    df = pd.read_excel(filepath)
    print(f"Loaded {len(df)} samples")
    print(f"Columns: {list(df.columns)}")

    # ── Convert mg/dL → mmol/L in place ─────────────────────────────────────
    # Reference LDL column
    if 'LDL_measured' in df.columns:
        df['LDL_measured'] = pd.to_numeric(df['LDL_measured'], errors='coerce') * MGDL_TO_MMOL_LDL

    # Formula columns
    for col in ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce') * MGDL_TO_MMOL_LDL

    # TG column
    if 'TG' in df.columns:
        df['TG'] = pd.to_numeric(df['TG'], errors='coerce') * MGDL_TO_MMOL_TG
    # ─────────────────────────────────────────────────────────────────────────

    print("All numeric columns converted to mmol/L.")
    return df


def _compress_tg(tg_values):
    """
    Apply the 2x compression for TG values above the breakpoint (4.516 mmol/L).
    Values 0–4.516 mmol/L → plotted as-is.
    Values 4.516–9.032 mmol/L → compressed to half visual width.
    """
    return np.where(
        tg_values <= _TG_BREAK,
        tg_values,
        _TG_BREAK + (tg_values - _TG_BREAK) / 2
    )


def create_ldl_comparison_plot(df, figsize=(12, 8), output_dir=None):
    """
    Create a scatter plot comparing LDL-C formulas vs triglyceride levels.
    All values are in mmol/L.
    """

    formulas        = ['Friedewald', 'Extended Martin', 'Sampson', 'BQ-Novel']
    formula_columns = ['Friedewald', 'Martin',          'Sampson', 'BQ-Novel']
    colors          = ['#8B5CF6', '#F59E0B', '#10B981', '#EF4444']

    fig, ax = plt.subplots(figsize=figsize)
    stats = {}

    for i, (formula_display, formula_col) in enumerate(zip(formulas, formula_columns)):
        differences   = df[formula_col] - df['LDL_measured']
        triglycerides = df['TG']

        mask       = ~(np.isnan(differences) | np.isnan(triglycerides))
        diff_clean = differences[mask]
        tg_clean   = triglycerides[mask]

        stats[formula_display] = {
            'mean':   np.mean(diff_clean),
            'std':    np.std(diff_clean),
            'median': np.median(diff_clean),
            'count':  len(diff_clean)
        }

        tg_transformed = _compress_tg(tg_clean)

        ax.scatter(tg_transformed, diff_clean,
                   color=colors[i], alpha=0.4, s=8, label=formula_display)

        if len(tg_clean) > 10:
            sorted_indices       = np.argsort(tg_clean)
            tg_sorted            = tg_clean.iloc[sorted_indices]
            diff_sorted          = diff_clean.iloc[sorted_indices]
            tg_sorted_transformed = _compress_tg(tg_sorted)

            n_bins = min(50, len(tg_sorted) // 20)
            if n_bins > 5:
                bin_edges  = np.linspace(tg_sorted_transformed.min(),
                                         tg_sorted_transformed.max(), n_bins)
                bin_centers, bin_means = [], []

                for j in range(len(bin_edges) - 1):
                    bin_mask = ((tg_sorted_transformed >= bin_edges[j]) &
                                (tg_sorted_transformed <  bin_edges[j + 1]))
                    if np.sum(bin_mask) > 0:
                        bin_centers.append((bin_edges[j] + bin_edges[j + 1]) / 2)
                        bin_means.append(np.mean(diff_sorted[bin_mask]))

                if len(bin_centers) > 3:
                    tg_trend   = np.array(bin_centers)
                    diff_trend = np.array(bin_means)

                    if len(diff_trend) > 5:
                        window_size = max(3, len(diff_trend) // 10)
                        if window_size % 2 == 0:
                            window_size += 1
                        diff_smooth = uniform_filter1d(diff_trend, size=window_size)
                        ax.plot(tg_trend, diff_smooth,
                                color=colors[i], linewidth=3, alpha=0.8)

    ax.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.7)

    # ── X-axis ticks in mmol/L ────────────────────────────────────────────────
    # Original mg/dL ticks: 0, 100, 200, 300, 400, 500, 600, 700, 800
    # Converted to mmol/L then compressed
    original_mgdl   = [0, 100, 200, 300, 400, 500, 600, 700, 800]
    original_mmol   = [v * MGDL_TO_MMOL_TG for v in original_mgdl]
    transformed_ticks = [_compress_tg(np.array([v]))[0] for v in original_mmol]
    tick_labels     = [f'{v:.2f}' for v in original_mmol]

    ax.set_xticks(transformed_ticks)
    ax.set_xticklabels(tick_labels, fontsize=9)

    # X-axis limits: 800 mg/dL → compressed position = _TG_BREAK + (_TG_MAX_RAW - _TG_BREAK)/2
    x_right = _TG_BREAK + (_TG_MAX_RAW - _TG_BREAK) / 2
    x_left  = -20 * MGDL_TO_MMOL_TG   # small left padding
    ax.set_xlim(x_left, x_right + 0.05)
    # ─────────────────────────────────────────────────────────────────────────

    ax.set_xlabel('Triglyceride (mmol/L)', fontsize=14)
    ax.set_ylabel('Difference to LDL-C (mmol/L)\n(Formula − Measured)', fontsize=14)

    ax.grid(True, alpha=0.3)
    ax.set_facecolor('white')

    legend = ax.legend(frameon=True, fancybox=True, shadow=True,
                       loc='upper left', markerscale=2, fontsize=12)
    for handle in legend.legend_handles:
        handle.set_sizes([100])

    y_range   = ax.get_ylim()
    y_padding = (y_range[1] - y_range[0]) * 0.05
    ax.set_ylim(y_range[0] - y_padding, y_range[1] + y_padding)

    # Vertical line at breakpoint (4.516 mmol/L, compressed position = itself)
    ax.axvline(x=_TG_BREAK, color='gray', linestyle=':', linewidth=0.8, alpha=0.5)

    plt.tight_layout()

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        output_path_jpg = os.path.join(output_dir, 'LDL_Formula_Comparison_vs_Triglycerides.jpg')
        print(f"\n{'='*80}")
        print(f"🔍 SAVING TG COMPARISON PLOT...")
        print(f"  File path: {output_path_jpg}")
        print(f"{'='*80}")
        fig.savefig(output_path_jpg, dpi=300, format='jpeg', bbox_inches='tight')
        print(f"✅ Plot saved: {output_path_jpg}")

    return fig, stats


def print_statistics(stats):
    """Print performance statistics for each formula (values in mmol/L)."""
    print("\n" + "=" * 80)
    print("FORMULA PERFORMANCE STATISTICS (mmol/L)")
    print("=" * 80)
    print(f"{'Formula':<15} {'Mean Diff':<12} {'Std Dev':<12} {'Median Diff':<15} {'Count':<10}")
    print("-" * 80)

    for formula, stat in stats.items():
        print(f"{formula:<15} {stat['mean']:<12.4f} {stat['std']:<12.4f} "
              f"{stat['median']:<15.4f} {stat['count']:<10}")

    print("\n⚠️  NOTE: Data may not be normally distributed.")
    print("   Consider using median and IQR instead of mean and std for reporting.")
    print("\nInterpretation:")
    print("• Positive values: Formula overestimates LDL-C")
    print("• Negative values: Formula underestimates LDL-C")
    print("• Values near zero: Better agreement with measured LDL-C")
    print("• Lower standard deviation: More consistent performance")


def main():
    output_dir = r"C:\Users\alper\Desktop\mmol"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    filepath = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    print("=" * 80)
    print("LDL-C vs TRIGLYCERIDE COMPARISON (mmol/L) - VALIDATION ONLY")
    print("=" * 80)

    df = load_data(filepath)
    fig1, stats = create_ldl_comparison_plot(df, output_dir=output_dir)
    print_statistics(stats)

    print("\n" + "=" * 80)
    print(f"✅ FILES SAVED TO: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()