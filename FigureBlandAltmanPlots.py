import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import os

# ── Unit conversion factors ──────────────────────────────────────────────────
MGDL_TO_MMOL_LDL = 0.02586   # LDL-C / cholesterol: 1 mg/dL = 0.02586 mmol/L
MGDL_TO_MMOL_TG  = 0.01129   # Triglycerides:       1 mg/dL = 0.01129 mmol/L
# ─────────────────────────────────────────────────────────────────────────────


class LDLBlandAltmanByTG:
    def __init__(self, file_path):
        """
        Initialize the Bland-Altman analysis class with TG grouping.

        Parameters:
        -----------
        file_path : str
            Path to the Excel file containing measured and predicted LDL-C values
        """
        self.file_path = file_path
        self.data = None
        self.measured_col = None
        self.tg_col = None
        self.formula_cols = []

        # TG group thresholds are expressed in mmol/L (converted from mg/dL below)
        # Original mg/dL boundaries: 100, 150, 200, 400
        _b = [t * MGDL_TO_MMOL_TG for t in [100, 150, 200, 400]]
        self.tg_groups = {
            f'TG < {_b[0]:.2f}':                    (0,      _b[0], '#3498db'),
            f'TG {_b[0]:.2f}-{_b[1]:.2f}':         (_b[0],  _b[1], '#1abc9c'),
            f'TG {_b[1]:.2f}-{_b[2]:.2f}':         (_b[1],  _b[2], '#f39c12'),
            f'TG {_b[2]:.2f}-{_b[3]:.2f}':         (_b[2],  _b[3], '#e67e22'),
            f'TG ≥ {_b[3]:.2f}':                    (_b[3],  9999,  '#e74c3c'),
        }

        # Load and prepare data
        self.load_data()

    def load_data(self):
        """
        Load the dataset, convert all relevant columns to mmol/L,
        and identify measured, TG, and formula columns.
        """
        self.data = pd.read_excel(self.file_path)
        print("Dataset columns:", self.data.columns.tolist())
        print("Dataset shape:", self.data.shape)

        # Find measured LDL-C column
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['ldl_measured', 'measured', 'actual', 'true', 'ldl_c']):
                if 'predicted' not in col.lower():
                    self.measured_col = col
                    break

        # Find TG column
        for col in self.data.columns:
            if 'tg' in col.lower() or 'triglyceride' in col.lower():
                if 'predicted' not in col.lower():
                    self.tg_col = col
                    break

        if self.measured_col is None:
            print("Warning: Could not automatically identify measured LDL-C column.")
            return
        if self.tg_col is None:
            print("Warning: Could not automatically identify TG column.")
            return

        # Find formula columns
        self.formula_cols = []
        for col in self.data.columns:
            if any(formula in col for formula in ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel', 'BQ_Novel']):
                if pd.api.types.is_numeric_dtype(self.data[col]):
                    self.formula_cols.append(col)

        # ── Convert mg/dL → mmol/L in place ─────────────────────────────────
        # LDL-C measured column
        self.data[self.measured_col] = pd.to_numeric(
            self.data[self.measured_col], errors='coerce') * MGDL_TO_MMOL_LDL

        # TG column
        self.data[self.tg_col] = pd.to_numeric(
            self.data[self.tg_col], errors='coerce') * MGDL_TO_MMOL_TG

        # Formula columns
        for col in self.formula_cols:
            self.data[col] = pd.to_numeric(self.data[col], errors='coerce') * MGDL_TO_MMOL_LDL
        # ─────────────────────────────────────────────────────────────────────

        print(f"Measured LDL-C column: {self.measured_col}")
        print(f"TG column: {self.tg_col}")
        print(f"Formula columns: {self.formula_cols}")
        print("All numeric columns converted to mmol/L.")

    def assign_tg_group(self, tg_value):
        for group_name, (lower, upper, color) in self.tg_groups.items():
            if lower <= tg_value < upper or (upper == 9999 and tg_value >= lower):
                return group_name, color
        return None, None

    def create_bland_altman_plot_by_tg(self, x, y, tg_values, ax, title, formula_name):
        x_numeric = pd.to_numeric(x, errors='coerce')
        y_numeric = pd.to_numeric(y, errors='coerce')
        tg_numeric = pd.to_numeric(tg_values, errors='coerce')

        mask = ~(np.isnan(x_numeric) | np.isnan(y_numeric) | np.isnan(tg_numeric))
        x_clean = x_numeric[mask]
        y_clean = y_numeric[mask]
        tg_clean = tg_numeric[mask]

        diff = y_clean - x_clean
        mean = (y_clean + x_clean) / 2

        mean_diff = np.mean(diff)
        sd_diff   = np.std(diff, ddof=1)
        upper_loa = mean_diff + 1.96 * sd_diff
        lower_loa = mean_diff - 1.96 * sd_diff

        plotted_groups = set()
        for mean_val, diff_val, tg_val in zip(mean, diff, tg_clean):
            group_name, color = self.assign_tg_group(tg_val)
            if group_name:
                if group_name not in plotted_groups:
                    ax.scatter(mean_val, diff_val, alpha=0.7, s=15, c=color, label=group_name)
                    plotted_groups.add(group_name)
                else:
                    ax.scatter(mean_val, diff_val, alpha=0.7, s=15, c=color)

        ax.axhline(y=mean_diff, color='blue',  linestyle='-',  linewidth=2,
                   label=f'Mean: {mean_diff:.4f}')
        ax.axhline(y=upper_loa, color='green', linestyle='--', linewidth=2,
                   label=f'Upper LoA: {upper_loa:.4f}')
        ax.axhline(y=lower_loa, color='green', linestyle='--', linewidth=2,
                   label=f'Lower LoA: {lower_loa:.4f}')
        ax.axhline(y=0, color='gray', linestyle=':', alpha=0.7, linewidth=1)

        display_title = title.replace('Martin', 'Extended Martin') if 'Martin' in title else title
        ax.set_title(f'{display_title}\n(n={len(x_clean)})', fontsize=18, fontweight='normal')
        ax.set_xlabel('Mean LDL-C (mmol/L)', fontsize=16)
        ax.set_ylabel('Difference (mmol/L)', fontsize=16)

        x_max = np.max(mean) * 1.05
        ax.set_xlim(0, x_max)
        # y-axis limits converted: ±100 mg/dL × 0.02586
        ax.set_ylim(-100 * MGDL_TO_MMOL_LDL, 100 * MGDL_TO_MMOL_LDL)

        ax.tick_params(axis='both', which='major', labelsize=14)
        ax.grid(True, alpha=0.3)

        handles, labels = ax.get_legend_handles_labels()
        tg_order = list(self.tg_groups.keys())
        tg_dict, stat_handles, stat_labels = {}, [], []
        for h, l in zip(handles, labels):
            if 'TG' in l:
                tg_dict[l] = h
            else:
                stat_handles.append(h)
                stat_labels.append(l)
        tg_handles = [tg_dict[k] for k in tg_order if k in tg_dict]
        tg_labels  = [k for k in tg_order if k in tg_dict]
        ax.legend(tg_handles + stat_handles, tg_labels + stat_labels,
                  loc='upper right', fontsize=10, frameon=True,
                  facecolor='white', framealpha=0.95, ncol=1,
                  bbox_to_anchor=(0.995, 0.995), borderaxespad=0)

        try:
            z = np.polyfit(mean, diff, 1)
            p = np.poly1d(z)
            ax.plot(mean, p(mean), "orange", linestyle="--", alpha=0.8, linewidth=1.5)
        except Exception:
            pass

        group_stats = {}
        for group_name, (lower, upper, color) in self.tg_groups.items():
            if lower == 0:
                group_mask = tg_clean < upper
            elif upper == 9999:
                group_mask = tg_clean >= lower
            else:
                group_mask = (tg_clean >= lower) & (tg_clean < upper)
            if group_mask.sum() > 0:
                group_diff = diff[group_mask]
                group_stats[group_name] = {
                    'n': group_mask.sum(),
                    'mean_diff': np.mean(group_diff),
                    'sd_diff': np.std(group_diff, ddof=1) if len(group_diff) > 1 else 0,
                }

        return {
            'mean_diff': mean_diff,
            'sd_diff': sd_diff,
            'upper_loa': upper_loa,
            'lower_loa': lower_loa,
            'n_samples': len(x_clean),
            'group_stats': group_stats,
        }

    def generate_bland_altman_plots(self, output_dir=None, dataset_name="Dataset"):
        if self.data is None or self.measured_col is None or self.tg_col is None:
            print("Error: Data not loaded properly.")
            return None

        if output_dir is None:
            output_dir = os.path.dirname(self.file_path)

        print(f"\n🔍 DEBUG: Creating/checking output directory...")
        print(f"   Directory path: {output_dir}")
        os.makedirs(output_dir, exist_ok=True)
        print(f"   Directory exists: {os.path.exists(output_dir)}")

        measured_values = self.data[self.measured_col].values
        tg_values       = self.data[self.tg_col].values

        n_formulas = len(self.formula_cols)
        if n_formulas == 0:
            print("Error: No formula columns found.")
            return None

        n_cols = 2
        n_rows = 2
        fig = plt.figure(figsize=(n_cols * 6, n_rows * 5))
        gs  = GridSpec(n_rows, n_cols, figure=fig, wspace=0.4, hspace=0.3)
        stats = {}

        for idx, formula_col in enumerate(self.formula_cols):
            if idx >= 4:
                break
            row = idx // n_cols
            col = idx % n_cols
            ax  = plt.subplot(gs[row, col])

            formula_values = self.data[formula_col].values
            plot_stats = self.create_bland_altman_plot_by_tg(
                measured_values, formula_values, tg_values, ax, formula_col, formula_col
            )

            if col != 0:
                ax.set_ylabel('')
            if row != 1:
                ax.set_xlabel('')

            stats[formula_col] = plot_stats
            display_name = formula_col.replace('Martin', 'Extended Martin') if 'Martin' in formula_col else formula_col
            print(f"\nGenerated Bland-Altman plot for {display_name}")
            print(f"  Overall mean difference: {plot_stats['mean_diff']:.4f} mmol/L")
            print(f"  Overall 95% LoA: ({plot_stats['lower_loa']:.4f}, {plot_stats['upper_loa']:.4f}) mmol/L")
            print(f"  Total sample size: {plot_stats['n_samples']}")
            print(f"\n  Statistics by TG group:")
            for gname, gs_ in plot_stats['group_stats'].items():
                print(f"    {gname}: n={gs_['n']}, mean diff={gs_['mean_diff']:.4f}, SD={gs_['sd_diff']:.4f}")

        output_path_jpg = os.path.join(output_dir, f'LDL_BlandAltman_ByTG_{dataset_name}.jpg')
        print(f"\n{'='*80}")
        print(f"🔍 DEBUG: ATTEMPTING TO SAVE FILE")
        print(f"{'='*80}")
        print(f"  Full file path: {output_path_jpg}")
        print(f"  Directory is writable: {os.access(output_dir, os.W_OK)}")

        try:
            plt.savefig(output_path_jpg, dpi=300, format='jpeg', bbox_inches='tight')
            print(f"\n✅ SUCCESS! plt.savefig() executed without error")
            import time; time.sleep(0.5)
            if os.path.exists(output_path_jpg):
                file_size = os.path.getsize(output_path_jpg)
                print(f"  ✅ File exists! Size: {file_size:,} bytes ({file_size/1024:.2f} KB)")
            else:
                print("  ❌ File does NOT exist after save!")
        except Exception as e:
            import traceback
            print(f"\n❌ ERROR: {type(e).__name__}: {e}")
            traceback.print_exc()

        plt.close()
        return stats

    def print_summary_statistics(self, stats, dataset_name="Dataset"):
        print("\n" + "=" * 80)
        print(f"BLAND-ALTMAN ANALYSIS BY TG GROUPS (mmol/L) - {dataset_name.upper()}")
        print("=" * 80)
        for formula_name, metrics in stats.items():
            display_name = formula_name.replace('Martin', 'Extended Martin') if 'Martin' in formula_name else formula_name
            print(f"\n{display_name}:")
            print(f"  Overall Statistics:")
            print(f"    Sample size (n): {metrics['n_samples']}")
            print(f"    Mean difference (bias): {metrics['mean_diff']:.4f} mmol/L")
            print(f"    Standard deviation: {metrics['sd_diff']:.4f} mmol/L")
            print(f"    95% Limits of Agreement:")
            print(f"      Lower: {metrics['lower_loa']:.4f} mmol/L")
            print(f"      Upper: {metrics['upper_loa']:.4f} mmol/L")
            print(f"\n  Statistics by TG Group:")
            for group_name, gs_ in metrics['group_stats'].items():
                print(f"    {group_name}:")
                print(f"      n: {gs_['n']}")
                print(f"      Mean difference: {gs_['mean_diff']:.4f} mmol/L")
                print(f"      SD: {gs_['sd_diff']:.4f} mmol/L")


def main():
    # Output klasörü — Desktop altında "mmol" adlı klasör
    base_path = r"C:\Users\alper\Desktop\mmol"
    os.makedirs(base_path, exist_ok=True)
    print(f"✅ Output will be saved to: {base_path}")

    input_file = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    datasets = {'Validation': input_file}

    print("=" * 80)
    print("LDL-C BLAND-ALTMAN ANALYSIS BY TG GROUPS - mmol/L - VALIDATION ONLY")
    print("=" * 80)

    for dataset_name, file_path in datasets.items():
        if os.path.exists(file_path):
            print(f"\n{'='*80}")
            print(f"PROCESSING {dataset_name.upper()} DATASET")
            print(f"{'='*80}")
            analyzer = LDLBlandAltmanByTG(file_path)
            stats = analyzer.generate_bland_altman_plots(output_dir=base_path, dataset_name=dataset_name)
            if stats:
                analyzer.print_summary_statistics(stats, dataset_name=dataset_name)
        else:
            print(f"\nWARNING: {file_path} not found!")

    print("\n" + "=" * 80)
    print(f"✅ FILE SAVED TO: {base_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()