import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import os

# ── Unit conversion factors ──────────────────────────────────────────────────
MGDL_TO_MMOL_LDL = 0.02586   # LDL-C / cholesterol: 1 mg/dL = 0.02586 mmol/L
MGDL_TO_MMOL_TG  = 0.01129   # Triglycerides:       1 mg/dL = 0.01129 mmol/L
# ─────────────────────────────────────────────────────────────────────────────

# Category boundaries converted from mg/dL to mmol/L
# Original mg/dL: 0, 70, 100, 130, 160, 190, 1000
_B = [v * MGDL_TO_MMOL_LDL for v in [0, 70, 100, 130, 160, 190, 1000]]
# _B: 0.000, 1.8102, 2.586, 3.3618, 4.1376, 4.9134, 25.86


class LDLReclassificationHeatmap:
    def __init__(self, file_path):
        """
        Initialize the Clinical Reclassification heatmap class with the dataset file path.

        Parameters:
        -----------
        file_path : str
            Path to the Excel file containing measured and predicted LDL-C values
        """
        self.file_path = file_path
        self.data = None
        self.measured_col = None
        self.formula_cols = []

        # Clinical LDL-C categories in mmol/L (converted from mg/dL)
        self.ldl_categories = {
            f'<{_B[1]:.2f}':               (_B[0], _B[1]),
            f'{_B[1]:.2f}-{_B[2]:.2f}':   (_B[1], _B[2]),
            f'{_B[2]:.2f}-{_B[3]:.2f}':   (_B[2], _B[3]),
            f'{_B[3]:.2f}-{_B[4]:.2f}':   (_B[3], _B[4]),
            f'{_B[4]:.2f}-{_B[5]:.2f}':   (_B[4], _B[5]),
            f'≥{_B[5]:.2f}':               (_B[5], _B[6]),
        }

        self.category_labels = list(self.ldl_categories.keys())

        # Load and prepare data
        self.load_data()

    def load_data(self):
        """
        Load the dataset, convert to mmol/L, and identify measured and formula columns.
        """
        self.data = pd.read_excel(self.file_path)
        print("Dataset columns:", self.data.columns.tolist())
        print("Dataset shape:", self.data.shape)

        # Find the measured LDL-C column
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['ldl_measured', 'measured', 'actual', 'true', 'ldl_c']):
                self.measured_col = col
                break

        if self.measured_col is None:
            print("Warning: Could not automatically identify measured LDL-C column.")
            return

        # Find formula columns
        self.formula_cols = []
        for col in self.data.columns:
            if any(formula in col for formula in ['Friedewald', 'Martin', 'Sampson', 'BQ-Novel', 'BQ_Novel']):
                if pd.api.types.is_numeric_dtype(self.data[col]):
                    self.formula_cols.append(col)

        # ── Convert mg/dL → mmol/L in place ─────────────────────────────────
        self.data[self.measured_col] = pd.to_numeric(
            self.data[self.measured_col], errors='coerce') * MGDL_TO_MMOL_LDL

        for col in self.formula_cols:
            self.data[col] = pd.to_numeric(self.data[col], errors='coerce') * MGDL_TO_MMOL_LDL

        # TG column (if present)
        for col in self.data.columns:
            if ('tg' in col.lower() or 'triglyceride' in col.lower()) and 'predicted' not in col.lower():
                self.data[col] = pd.to_numeric(self.data[col], errors='coerce') * MGDL_TO_MMOL_TG
                print(f"TG column '{col}' converted with factor {MGDL_TO_MMOL_TG}")
        # ─────────────────────────────────────────────────────────────────────

        print(f"Measured LDL-C column: {self.measured_col}")
        print(f"Formula columns: {self.formula_cols}")
        print("All numeric LDL columns converted to mmol/L.")

    def categorize_ldl(self, ldl_values):
        """
        Categorize LDL-C values (in mmol/L) into clinical categories.
        """
        categories = []
        for value in ldl_values:
            if pd.isna(value):
                categories.append('Unknown')
                continue

            categorized = False
            for category_name, (low, high) in self.ldl_categories.items():
                if low <= value < high:
                    categories.append(category_name)
                    categorized = True
                    break

            if not categorized:
                categories.append('Unknown')

        return categories

    def create_reclassification_matrix(self, measured_categories, predicted_categories):
        """
        Create a reclassification matrix comparing measured vs predicted categories.
        Returns percentage and count matrices.
        """
        df = pd.DataFrame({
            'Measured':  measured_categories,
            'Predicted': predicted_categories
        })
        df = df[(df['Measured'] != 'Unknown') & (df['Predicted'] != 'Unknown')]

        matrix = pd.crosstab(df['Measured'], df['Predicted'], margins=False)

        for category in self.category_labels:
            if category not in matrix.index:
                matrix.loc[category] = 0
            if category not in matrix.columns:
                matrix[category] = 0

        matrix = matrix.reindex(index=self.category_labels, columns=self.category_labels, fill_value=0)

        total_patients = matrix.values.sum()
        percentage_matrix = (matrix / total_patients * 100)

        return percentage_matrix, matrix

    def create_beautiful_heatmap(self, formula_name, percentage_matrix, count_matrix, ax,
                                 show_xlabel=True, show_ylabel=True, show_cbar=True):
        """
        Create a beautiful heatmap for the reclassification matrix.
        Axis labels reflect mmol/L units.
        """
        cmap = sns.color_palette("Blues", as_cmap=True)

        sns.heatmap(percentage_matrix,
                    annot=True,
                    fmt='.1f',
                    cmap=cmap,
                    square=True,
                    linewidths=0.5,
                    linecolor='white',
                    cbar=show_cbar,
                    cbar_kws={'label': '', 'shrink': 0.8} if show_cbar else None,
                    xticklabels=self.category_labels,
                    yticklabels=self.category_labels,
                    annot_kws={'fontsize': 16},
                    ax=ax)

        display_name = formula_name.replace('Martin', 'Extended Martin') if 'Martin' in formula_name else formula_name
        ax.set_title(f'{display_name}', fontsize=22, fontweight='normal', pad=15)

        if show_xlabel:
            ax.set_xlabel('Predicted LDL-C Category (mmol/L)', fontsize=18, fontweight='normal')
        else:
            ax.set_xlabel('')

        if show_ylabel:
            ax.set_ylabel('Measured LDL-C Category (mmol/L)', fontsize=18, fontweight='normal')
        else:
            ax.set_ylabel('')

        ax.set_xticklabels(ax.get_xticklabels(), rotation=0, ha='center', fontsize=16)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, va='center', fontsize=16)

        if show_cbar:
            cbar = ax.collections[0].colorbar
            cbar.ax.tick_params(labelsize=14)

        agreement_percent = np.diag(percentage_matrix.values).sum()
        ax.text(0.02, 0.98, f'Agreement: {agreement_percent:.1f}%',
                transform=ax.transAxes, fontsize=16, fontweight='normal',
                verticalalignment='top',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.8))

    def generate_beautiful_heatmaps(self, output_dir=None, dataset_name="Dataset"):
        """
        Generate beautiful reclassification heatmaps for all formulas.
        """
        if self.data is None or self.measured_col is None:
            print("Error: Data not loaded properly.")
            return None

        if output_dir is None:
            output_dir = os.path.dirname(self.file_path)
        os.makedirs(output_dir, exist_ok=True)

        measured_values     = self.data[self.measured_col].values
        measured_categories = self.categorize_ldl(measured_values)

        plt.style.use('default')
        sns.set_style("whitegrid")

        fig, axes = plt.subplots(2, 2, figsize=(18, 14))
        axes = axes.ravel()

        all_results = {}

        for idx, formula_col in enumerate(self.formula_cols):
            if idx >= 4:
                break

            row = idx // 2
            col = idx % 2

            predicted_values     = self.data[formula_col].values
            predicted_categories = self.categorize_ldl(predicted_values)

            percentage_matrix, count_matrix = self.create_reclassification_matrix(
                measured_categories, predicted_categories)

            show_xlabel = (row == 1)
            show_ylabel = (col == 0)
            show_cbar   = (col == 1)

            self.create_beautiful_heatmap(
                formula_col, percentage_matrix, count_matrix, axes[idx],
                show_xlabel=show_xlabel, show_ylabel=show_ylabel, show_cbar=show_cbar)

            all_results[formula_col] = {
                'percentage_matrix': percentage_matrix,
                'count_matrix':      count_matrix,
            }

            display_name  = formula_col.replace('Martin', 'Extended Martin') if 'Martin' in formula_col else formula_col
            total_patients = count_matrix.values.sum()
            agreement      = np.diag(percentage_matrix.values).sum()
            print(f"\n{display_name}:")
            print(f"  Total patients: {total_patients}")
            print(f"  Agreement: {agreement:.1f}%")

        plt.tight_layout()
        plt.subplots_adjust(hspace=0.25, wspace=0.15)

        output_path_jpg = os.path.join(
            output_dir, f'LDL_Clinical_Reclassification_Heatmaps_{dataset_name}.jpg')

        print(f"\n{'='*80}")
        print(f"🔍 SAVING RECLASSIFICATION HEATMAP...")
        print(f"  File path: {output_path_jpg}")
        print(f"{'='*80}")

        plt.savefig(output_path_jpg, dpi=300, format='jpeg', bbox_inches='tight', facecolor='white')
        plt.close()
        print(f"✅ Reclassification heatmaps saved: {output_path_jpg}")

        return all_results


def main():
    output_dir = r"C:\Users\alper\Desktop\mmol"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    input_file = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"

    print("=" * 80)
    print("LDL-C CLINICAL RECLASSIFICATION ANALYSIS (mmol/L) - VALIDATION ONLY")
    print("=" * 80)

    if os.path.exists(input_file):
        print(f"\n{'='*80}")
        print(f"PROCESSING VALIDATION DATASET")
        print(f"{'='*80}")
        analyzer = LDLReclassificationHeatmap(input_file)
        results  = analyzer.generate_beautiful_heatmaps(output_dir=output_dir, dataset_name="Validation")
    else:
        print(f"\nWARNING: {input_file} not found!")

    print("\n" + "=" * 80)
    print(f"✅ FILES SAVED TO: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()