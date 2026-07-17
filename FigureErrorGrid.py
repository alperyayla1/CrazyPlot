import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os

# ── Unit conversion factors ──────────────────────────────────────────────────
MGDL_TO_MMOL_LDL = 0.02586   # LDL-C / cholesterol: 1 mg/dL = 0.02586 mmol/L
MGDL_TO_MMOL_TG  = 0.01129   # Triglycerides:       1 mg/dL = 0.01129 mmol/L
# ─────────────────────────────────────────────────────────────────────────────


class LDLErrorGridAnalysis:
    def __init__(self, data_path, output_dir):
        """
        Initialize the Error Grid Analysis class.

        Parameters:
        -----------
        data_path : str
            Path to the Excel file containing LDL data
        output_dir : str
            Directory to save output files
        """
        self.data_path = data_path
        self.output_dir = output_dir

        # Error grid parameters — converted from mg/dL to mmol/L
        self.low_ldl_cutpoint  = 70  * MGDL_TO_MMOL_LDL   # 70  mg/dL → 1.8102 mmol/L
        self.high_ldl_cutpoint = 190 * MGDL_TO_MMOL_LDL   # 190 mg/dL → 4.9134 mmol/L
        self.allowed_error_percent = 12                     # % — dimensionless, unchanged
        self.max_val = 350 * MGDL_TO_MMOL_LDL              # 350 mg/dL → 9.051  mmol/L

        # Formula mapping (display name -> column name)
        self.formulas = {
            'Friedewald': 'Friedewald',
            'Extended Martin': 'Martin',
            'Sampson': 'Sampson',
            'BQ-Novel': 'BQ-Novel'
        }

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

        # Load data
        self.load_data()

    def load_data(self):
        """Load and prepare the Excel data, converting all values to mmol/L."""
        print("Loading data...")
        self.df = pd.read_excel(self.data_path)

        print(f"Available columns: {self.df.columns.tolist()}")

        # Identify the reference LDL column
        ref_columns = ['LDL_measured', 'LDL_C', 'alt_measur', 'Reference', 'Measured', 'BQ']
        self.ref_column = None
        for col in ref_columns:
            if col in self.df.columns:
                self.ref_column = col
                break

        if self.ref_column is None:
            raise ValueError(f"Could not find reference LDL column. Available columns: {self.df.columns.tolist()}")

        print(f"Using '{self.ref_column}' as reference LDL measurement")
        print(f"Loaded {len(self.df)} samples")

        # Check formula columns
        formula_columns = ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel']
        available_formulas = [col for col in formula_columns if col in self.df.columns]
        if not available_formulas:
            raise ValueError(f"No formula columns found in data. Expected: {formula_columns}")
        print(f"Found formula columns: {available_formulas}")

        # ── Convert mg/dL → mmol/L in place ─────────────────────────────────
        # Reference LDL column
        self.df[self.ref_column] = pd.to_numeric(
            self.df[self.ref_column], errors='coerce') * MGDL_TO_MMOL_LDL

        # Formula columns
        for col in available_formulas:
            self.df[col] = pd.to_numeric(self.df[col], errors='coerce') * MGDL_TO_MMOL_LDL

        # TG column (if present — used by caller scripts)
        for col in self.df.columns:
            if ('tg' in col.lower() or 'triglyceride' in col.lower()) and 'predicted' not in col.lower():
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce') * MGDL_TO_MMOL_TG
                print(f"TG column '{col}' converted with factor {MGDL_TO_MMOL_TG}")
        # ─────────────────────────────────────────────────────────────────────

        print("All numeric LDL columns converted to mmol/L.")

    def classify_point(self, measured, predicted):
        """
        Classify a point into error grid zones based on clinical and analytical criteria.
        All thresholds are in mmol/L (pre-converted in __init__).

        Zones:
        - Zone A: Within ±12% error, predicted <= measured
        - Zone B: Within ±12% error, predicted > measured
        - Zone C: Outside ±12% error, predicted <= measured, no clinical misclassification
        - Zone D: Outside ±12% error, predicted > measured, no clinical misclassification
        - Zone E: Clinical error — measured >= 4.9134 mmol/L, predicted < 4.9134
        - Zone F: Clinical error — measured < 4.9134 mmol/L, predicted >= 4.9134
        - Zone G: Clinical error — measured >= 1.8102 mmol/L, predicted < 1.8102
        - Zone H: Clinical error — measured < 1.8102 mmol/L, predicted >= 1.8102
        """
        # Round to 4 decimal places (mmol/L equivalent of rounding to 1 mg/dL)
        measured  = np.round(measured,  4)
        predicted = np.round(predicted, 4)

        error_limit = measured * self.allowed_error_percent / 100
        within_error_limit = abs(predicted - measured) <= error_limit

        if within_error_limit:
            return 'Zone A' if predicted <= measured else 'Zone B'
        else:
            if measured >= self.high_ldl_cutpoint and predicted < self.high_ldl_cutpoint:
                return 'Zone E'
            elif measured < self.high_ldl_cutpoint and predicted >= self.high_ldl_cutpoint:
                return 'Zone F'
            elif measured >= self.low_ldl_cutpoint and predicted < self.low_ldl_cutpoint:
                return 'Zone G'
            elif measured < self.low_ldl_cutpoint and predicted >= self.low_ldl_cutpoint:
                return 'Zone H'
            else:
                return 'Zone C' if predicted <= measured else 'Zone D'

    def analyze_formula(self, formula_display_name, formula_column, ax):
        """
        Analyze a single formula and create error grid plot on given axis.
        All axis values are in mmol/L.
        """
        print(f"\nAnalyzing {formula_display_name}...")

        mask = ~(self.df[self.ref_column].isna() | self.df[formula_column].isna())
        measured  = self.df.loc[mask, self.ref_column].values
        predicted = self.df.loc[mask, formula_column].values

        print(f"Valid data points: {len(measured)}")

        zones = [self.classify_point(m, p) for m, p in zip(measured, predicted)]
        zone_counts = pd.Series(zones).value_counts().to_dict()

        lo  = self.low_ldl_cutpoint
        hi  = self.high_ldl_cutpoint
        mx  = self.max_val

        zones_patches = [
            # Zone E: Measured >= hi, Predicted < hi
            ((hi, 0),   (mx - hi, hi),      'pink',      'Zone E'),
            # Zone F: Measured < hi, Predicted >= hi
            ((0,  hi),  (hi, mx - hi),      'tan',       'Zone F'),
            # Zone G: Measured >= lo, Predicted < lo
            ((lo, 0),   (hi - lo, lo),      'gold',      'Zone G'),
            # Zone H: Measured < lo, Predicted >= lo
            ((0,  lo),  (lo, hi - lo),      'lightblue', 'Zone H'),
        ]

        for (x, y), (width, height), color, label in zones_patches:
            ax.add_patch(patches.Rectangle((x, y), width, height, alpha=0.3, color=color))

        ax.plot([0, mx], [0, mx], 'k--', alpha=0.8, linewidth=2, zorder=3)

        upper_band = np.array([0, mx])
        ax.plot(upper_band, upper_band * (1 + self.allowed_error_percent / 100),
                'g-', alpha=0.6, linewidth=1.5, zorder=3)
        ax.plot(upper_band, upper_band * (1 - self.allowed_error_percent / 100),
                'g-', alpha=0.6, linewidth=1.5, zorder=3)

        ax.axhline(y=lo, color='r', linestyle='--', alpha=0.8, linewidth=2, zorder=3)
        ax.axhline(y=hi, color='r', linestyle='--', alpha=0.8, linewidth=2, zorder=3)
        ax.axvline(x=lo, color='r', linestyle='--', alpha=0.8, linewidth=2, zorder=3)
        ax.axvline(x=hi, color='r', linestyle='--', alpha=0.8, linewidth=2, zorder=3)

        zone_colors = {
            'Zone A': 'green',    'Zone B': 'lightgreen',
            'Zone C': 'orange',   'Zone D': 'darkorange',
            'Zone E': 'red',      'Zone F': 'darkred',
            'Zone G': 'crimson',  'Zone H': 'indianred'
        }

        for zone_type in ['Zone A', 'Zone B', 'Zone C', 'Zone D', 'Zone E', 'Zone F', 'Zone G', 'Zone H']:
            zone_mask = np.array(zones) == zone_type
            if np.any(zone_mask):
                color = zone_colors.get(zone_type, 'gray')
                ax.scatter(measured[zone_mask], predicted[zone_mask],
                           c=color, alpha=0.6, s=30, edgecolors='black', linewidth=0.5, zorder=4)

        # Tick spacing in mmol/L — ~50 mg/dL × 0.02586 ≈ 1.293, rounded to 1.0 for cleanliness
        tick_spacing = 1.0
        x_ticks = np.arange(0, mx + tick_spacing, tick_spacing)
        y_ticks = np.arange(0, mx + tick_spacing, tick_spacing)
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        ax.tick_params(axis='both', which='major', labelsize=16)

        ax.set_title(f'{formula_display_name}\n(n={len(measured)})',
                     fontsize=20, fontweight='normal', pad=20)
        ax.set_xlim(0, mx)
        ax.set_ylim(0, mx)
        ax.grid(True, alpha=0.3, zorder=1)

        return zone_counts

    def create_error_histogram(self, all_results, dataset_name):
        """
        Create modern 1x3 panel histogram with CORRECT zone definitions.
        Zone grouping is dimensionless (percentages), no conversion needed.
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))

        panel_titles = [
            'TE12% Accuracy (a+b)',
            'Analytical Errors (c+d)',
            'Clinical Errors (e+f+g+h)'
        ]

        formulas_list   = []
        te12_accuracy   = []
        analytical_error = []
        clinical_error  = []

        for display_name, column_name in self.formulas.items():
            if column_name not in self.df.columns:
                continue

            measured  = self.df[self.ref_column].values
            predicted = self.df[column_name].values

            zones = [self.classify_point(m, p) for m, p in zip(measured, predicted)]
            zone_counts = pd.Series(zones).value_counts().to_dict()

            total = len(zones)
            if total == 0:
                continue

            zone_a = zone_counts.get('Zone A', 0)
            zone_b = zone_counts.get('Zone B', 0)
            zone_c = zone_counts.get('Zone C', 0)
            zone_d = zone_counts.get('Zone D', 0)
            zone_e = zone_counts.get('Zone E', 0)
            zone_f = zone_counts.get('Zone F', 0)
            zone_g = zone_counts.get('Zone G', 0)
            zone_h = zone_counts.get('Zone H', 0)

            te12_pct       = ((zone_a + zone_b) / total) * 100
            analytical_pct = ((zone_c + zone_d) / total) * 100
            clinical_pct   = ((zone_e + zone_f + zone_g + zone_h) / total) * 100

            formulas_list.append(display_name)
            te12_accuracy.append(te12_pct)
            analytical_error.append(analytical_pct)
            clinical_error.append(clinical_pct)

            print(f"\n{display_name}:")
            print(f"  TE12% (a+b): {te12_pct:.1f}%")
            print(f"  Analytical (c+d): {analytical_pct:.1f}%")
            print(f"  Clinical (e+f+g+h): {clinical_pct:.1f}%")
            print(f"  TOTAL: {te12_pct + analytical_pct + clinical_pct:.1f}%")

        colors = ['#5B8DEE', '#42B6D6', '#3ECEA8', '#A8E6CF']
        x = np.arange(len(formulas_list))

        for ax, data, title in zip(
            axes,
            [te12_accuracy, analytical_error, clinical_error],
            panel_titles
        ):
            bars = ax.bar(x, data, color=colors[:len(formulas_list)], edgecolor='none', width=0.7)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2., height + 2,
                        f'{height:.1f}%', ha='center', va='bottom', fontsize=16,
                        fontweight='bold', color='#2C3E50')
            ax.set_title(title, fontsize=18, fontweight='bold', pad=15, color='#2C3E50')
            ax.set_xticks(x)
            ax.set_xticklabels(formulas_list, fontsize=14, color='#34495E')
            ax.set_ylim(0, 110)
            ax.set_yticks([])
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_color('#BDC3C7')
            ax.spines['bottom'].set_linewidth(1.5)
            ax.tick_params(bottom=False)

        fig.patch.set_facecolor('white')

        histogram_path = os.path.join(self.output_dir, f'Error_Distribution_Histogram_{dataset_name}.jpg')
        plt.tight_layout(pad=2.0)
        plt.savefig(histogram_path, dpi=300, format='jpeg', bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        plt.close()
        print(f"\n✅ Modern error histogram saved: {histogram_path}")

    def run_analysis(self, dataset_name="Dataset"):
        """Run analysis for all formulas and save results."""
        print("=" * 80)
        print(f"LDL-C ERROR GRID ANALYSIS (mmol/L) - {dataset_name.upper()}")
        print("=" * 80)

        all_results = {}

        fig = plt.figure(figsize=(16, 14))
        from matplotlib.gridspec import GridSpec
        gs = GridSpec(2, 2, figure=fig, wspace=0.3, hspace=0.3)

        plot_idx = 0
        for display_name, column_name in self.formulas.items():
            if column_name not in self.df.columns:
                print(f"\nWARNING: Column '{column_name}' not found in data. Skipping {display_name}.")
                continue
            if plot_idx >= 4:
                break

            row = plot_idx // 2
            col = plot_idx % 2
            ax  = plt.subplot(gs[row, col])

            zone_counts = self.analyze_formula(display_name, column_name, ax)
            all_results[display_name] = zone_counts

            if row != 1:
                ax.set_xlabel('')
            else:
                ax.set_xlabel('Measured LDL-C (mmol/L)', fontsize=18)

            if col != 0:
                ax.set_ylabel('')
            else:
                ax.set_ylabel('Predicted LDL-C (mmol/L)', fontsize=18)

            plot_idx += 1

        output_path_jpg = os.path.join(self.output_dir, f'Error_Grid_All_Formulas_{dataset_name}.jpg')
        print(f"\n{'='*80}")
        print(f"🔍 SAVING ERROR GRID PLOT...")
        print(f"  File path: {output_path_jpg}")
        print(f"{'='*80}")
        plt.savefig(output_path_jpg, dpi=300, format='jpeg', bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✅ Combined plot saved: {output_path_jpg}")

        print("\nCreating error percentage histogram with CORRECTED zone definitions...")
        self.create_error_histogram(all_results, dataset_name)

        # Summary DataFrame
        summary_df = pd.DataFrame(all_results).fillna(0).astype(int)
        summary_df = summary_df.T
        summary_df['Total'] = summary_df.sum(axis=1)
        preferred_order = ['Zone A', 'Zone B', 'Zone C', 'Zone D', 'Zone E', 'Zone F', 'Zone G', 'Zone H', 'Total']
        column_order = [col for col in preferred_order if col in summary_df.columns]
        summary_df = summary_df[column_order]

        excel_path = os.path.join(self.output_dir, f'Error_Grid_Zone_Counts_{dataset_name}.xlsx')

        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            summary_df.to_excel(writer, sheet_name='Zone Counts Summary')

            for display_name, column_name in self.formulas.items():
                if column_name not in self.df.columns:
                    continue

                mask = ~(self.df[self.ref_column].isna() | self.df[column_name].isna())
                detailed_df = pd.DataFrame({
                    'Patient_ID': self.df.loc[mask, 'Patient_ID'].values if 'Patient_ID' in self.df.columns else range(1, sum(mask) + 1),
                    'Measured_LDL_mmol': self.df.loc[mask, self.ref_column].values,
                    f'{display_name}_Predicted_mmol': self.df.loc[mask, column_name].values,
                    'Difference_mmol': self.df.loc[mask, column_name].values - self.df.loc[mask, self.ref_column].values,
                    'Error_Percent': (
                        (self.df.loc[mask, column_name].values - self.df.loc[mask, self.ref_column].values) /
                        self.df.loc[mask, self.ref_column].values * 100),
                    'Zone': [self.classify_point(m, p) for m, p in
                             zip(self.df.loc[mask, self.ref_column].values, self.df.loc[mask, column_name].values)]
                })
                sheet_name = display_name.replace(' ', '_')[:31]
                detailed_df.to_excel(writer, sheet_name=sheet_name, index=False)

        print(f"\n{'='*80}")
        print(f"✅ Excel results saved to: {excel_path}")
        print(f"{'='*80}")

        print("\nZONE COUNTS SUMMARY:")
        print("=" * 80)
        print(summary_df.to_string())
        print("=" * 80)

        print("\nZONE PERCENTAGES:")
        print("=" * 80)
        percentage_df = summary_df.copy()
        for col in percentage_df.columns:
            if col != 'Total':
                percentage_df[col] = (percentage_df[col] / percentage_df['Total'] * 100).round(2)
        print(percentage_df.to_string())
        print("=" * 80)

        return summary_df


def main():
    """Main function to run the error grid analysis on validation dataset only."""
    output_dir = r"C:\Users\alper\Desktop\mmol"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    input_file = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    print("=" * 80)
    print("LDL-C ERROR GRID ANALYSIS (mmol/L) - VALIDATION ONLY (CORRECTED ZONES)")
    print("=" * 80)a

    if os.path.exists(input_file):
        print(f"\n{'='*80}")
        print(f"PROCESSING VALIDATION DATASET")
        print(f"{'='*80}")
        analyzer = LDLErrorGridAnalysis(input_file, output_dir)
        results = analyzer.run_analysis(dataset_name="Validation")
    else:
        print(f"\nWARNING: {input_file} not found!")

    print("\n" + "=" * 80)
    print(f"✅ FILES SAVED TO: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()