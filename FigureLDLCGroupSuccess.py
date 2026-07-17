import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches
import os

# ── Unit conversion factors ──────────────────────────────────────────────────
MGDL_TO_MMOL_LDL = 0.02586   # LDL-C / cholesterol: 1 mg/dL = 0.02586 mmol/L
MGDL_TO_MMOL_TG  = 0.01129   # Triglycerides:       1 mg/dL = 0.01129 mmol/L
# ─────────────────────────────────────────────────────────────────────────────

# Category boundaries converted from mg/dL to mmol/L
# Original mg/dL: 0, 70, 100, 130, 160, 190, inf
_C = [v * MGDL_TO_MMOL_LDL for v in [0, 70, 100, 130, 160, 190]]
# _C[0]=0.000, _C[1]=1.8102, _C[2]=2.586, _C[3]=3.3618, _C[4]=4.1376, _C[5]=4.9134


class LDLCategorizationAnalysis:
    def __init__(self, filepath):
        """Initialize with the validation dataset with predictions"""
        self.filepath = filepath
        self.df = None

        # Categories in mmol/L (converted from mg/dL boundaries)
        self.categories = [
            (_C[0], _C[1],        f"1: <{_C[1]:.2f} mmol/L"),
            (_C[1], _C[2], f"2: {_C[1]:.2f}-{_C[2]:.2f} mmol/L"),
            (_C[2], _C[3], f"3: {_C[2]:.2f}-{_C[3]:.2f} mmol/L"),
            (_C[3], _C[4], f"4: {_C[3]:.2f}-{_C[4]:.2f} mmol/L"),
            (_C[4], _C[5], f"5: {_C[4]:.2f}-{_C[5]:.2f} mmol/L"),
            (_C[5], float('inf'),  f"6: ≥{_C[5]:.2f} mmol/L"),
        ]
        self.formulas = ['Friedewald', 'Sampson', 'Martin', 'BQ-Novel']

    def load_data(self):
        """Load the validation dataset and convert all LDL columns to mmol/L."""
        try:
            self.df = pd.read_excel(self.filepath)
            print(f"Dataset loaded successfully: {len(self.df)} samples")
            print(f"Available columns: {list(self.df.columns)}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return False

        # ── Convert mg/dL → mmol/L in place ─────────────────────────────────
        # Reference column
        if 'LDL_measured' in self.df.columns:
            self.df['LDL_measured'] = pd.to_numeric(
                self.df['LDL_measured'], errors='coerce') * MGDL_TO_MMOL_LDL

        # Formula columns
        for col in self.formulas:
            if col in self.df.columns:
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce') * MGDL_TO_MMOL_LDL

        # TG column (if present)
        for col in self.df.columns:
            if ('tg' in col.lower() or 'triglyceride' in col.lower()) and 'predicted' not in col.lower():
                self.df[col] = pd.to_numeric(self.df[col], errors='coerce') * MGDL_TO_MMOL_TG
                print(f"TG column '{col}' converted with factor {MGDL_TO_MMOL_TG}")
        # ─────────────────────────────────────────────────────────────────────

        print("All numeric LDL columns converted to mmol/L.")
        return True

    def categorize_ldl(self, ldl_values):
        """Categorize LDL values (in mmol/L) into predefined categories"""
        categories = np.zeros(len(ldl_values), dtype=int)

        for i, (min_val, max_val, _) in enumerate(self.categories):
            if max_val == float('inf'):
                mask = ldl_values >= min_val
            else:
                mask = (ldl_values >= min_val) & (ldl_values < max_val)
            categories[mask] = i

        return categories

    def calculate_concordance_matrix(self):
        """Calculate concordance matrix for all formulas against measured LDL"""
        results = {}

        measured_ldl = self.df['LDL_measured'].values
        measured_categories = self.categorize_ldl(measured_ldl)

        for formula in self.formulas:
            if formula in self.df.columns:
                predicted_ldl = self.df[formula].values
                predicted_categories = self.categorize_ldl(predicted_ldl)

                concordance_matrix = np.zeros((len(self.categories), len(self.categories)))

                for i in range(len(self.categories)):
                    measured_in_cat = measured_categories == i
                    if np.sum(measured_in_cat) > 0:
                        predicted_for_measured = predicted_categories[measured_in_cat]
                        for j in range(len(self.categories)):
                            concordance_matrix[i, j] = np.sum(predicted_for_measured == j)

                row_sums = concordance_matrix.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1
                concordance_percentages = (concordance_matrix / row_sums) * 100

                results[formula] = {
                    'matrix': concordance_matrix,
                    'percentages': concordance_percentages,
                    'counts': [np.sum(measured_categories == i) for i in range(len(self.categories))]
                }
            else:
                print(f"Warning: {formula} not found in dataset")

        return results

    def create_ldl_categorization_figure(self, results, save_path=None):
        """Create the LDL categorization figure with proper bar scaling"""

        plt.style.use('default')
        fig, axes = plt.subplots(len(self.categories), 1, figsize=(12, 10))

        colors = {
            '≥3 Categories over':  '#8B4513',
            '2 Categories over':   '#CD853F',
            '1 Category over':     '#DEB887',
            'Concordant':          '#90EE90',
            '1 Category under':    '#D3D3D3',
            '2 Categories under':  '#A9A9A9',
            '≥3 Categories under': '#696969'
        }

        legend_patches = [mpatches.Patch(color=color, alpha=0.6, label=label)
                          for label, color in colors.items()]

        for cat_idx, (min_val, max_val, cat_label) in enumerate(self.categories):
            ax = axes[cat_idx]
            sample_count = results[self.formulas[0]]['counts'][cat_idx]
            bar_height = 0.8

            # ── Build title text (mmol/L) ────────────────────────────────────
            if cat_idx == 0:
                title_text = (f"LDL-C category {cat_idx + 1}: "
                              f"<{_C[1]:.2f} mmol/L (n={sample_count})")
            elif cat_idx == len(self.categories) - 1:
                title_text = (f"LDL-C category {cat_idx + 1}: "
                              f"≥{_C[5]:.2f} mmol/L (n={sample_count})")
            else:
                title_text = (f"LDL-C category {cat_idx + 1}: "
                              f"{min_val:.2f}-{max_val:.2f} mmol/L (n={sample_count})")
            # ────────────────────────────────────────────────────────────────

            if sample_count == 0:
                for i in range(len(self.formulas)):
                    ax.barh(i, 20, left=-10, height=bar_height,
                            color='lightgray', alpha=0.6, edgecolor='black', linewidth=0.2)
            else:
                for i, formula in enumerate(self.formulas):
                    if formula in results:
                        percentages = results[formula]['percentages'][cat_idx]

                        category_sums = {}
                        for j in range(len(self.categories)):
                            diff = j - cat_idx
                            if diff <= -3:
                                category_name = '≥3 Categories under'
                            elif diff == -2:
                                category_name = '2 Categories under'
                            elif diff == -1:
                                category_name = '1 Category under'
                            elif diff == 0:
                                category_name = 'Concordant'
                            elif diff == 1:
                                category_name = '1 Category over'
                            elif diff == 2:
                                category_name = '2 Categories over'
                            else:
                                category_name = '≥3 Categories over'
                            category_sums[category_name] = category_sums.get(category_name, 0) + percentages[j]

                        concordant_pct = category_sums.get('Concordant', 0)
                        under_3_pct   = category_sums.get('≥3 Categories under', 0)
                        under_2_pct   = category_sums.get('2 Categories under', 0)
                        under_1_pct   = category_sums.get('1 Category under', 0)
                        over_1_pct    = category_sums.get('1 Category over', 0)
                        over_2_pct    = category_sums.get('2 Categories over', 0)
                        over_3_pct    = category_sums.get('≥3 Categories over', 0)

                        under_total = under_1_pct + under_2_pct + under_3_pct
                        over_total  = over_1_pct  + over_2_pct  + over_3_pct

                        concordant_width = concordant_pct
                        concordant_start = -concordant_width / 2

                        if concordant_width > 0:
                            ax.barh(i, concordant_width, left=concordant_start,
                                    color=colors['Concordant'], alpha=0.6, height=bar_height,
                                    edgecolor='black', linewidth=0.3)
                            if concordant_pct > 8:
                                ax.text(0, i, f'{concordant_pct:.0f}%',
                                        ha='center', va='center', fontsize=7)

                        current_pos = concordant_start
                        for pct, key in [(under_1_pct, '1 Category under'),
                                         (under_2_pct, '2 Categories under'),
                                         (under_3_pct, '≥3 Categories under')]:
                            if pct > 0:
                                current_pos -= pct
                                ax.barh(i, pct, left=current_pos, color=colors[key], alpha=0.6,
                                        height=bar_height, edgecolor='black', linewidth=0.3)
                                if pct > 5:
                                    ax.text(current_pos + pct / 2, i, f'{pct:.0f}%',
                                            ha='center', va='center', fontsize=6)

                        current_pos = concordant_start + concordant_width
                        for pct, key in [(over_1_pct, '1 Category over'),
                                         (over_2_pct, '2 Categories over'),
                                         (over_3_pct, '≥3 Categories over')]:
                            if pct > 0:
                                ax.barh(i, pct, left=current_pos, color=colors[key], alpha=0.6,
                                        height=bar_height, edgecolor='black', linewidth=0.3)
                                if pct > 5:
                                    ax.text(current_pos + pct / 2, i, f'{pct:.0f}%',
                                            ha='center', va='center', fontsize=6)
                                current_pos += pct

                        if under_total > 0:
                            ax.text(-110, i, f'{under_total:.0f}%', ha='center', va='center',
                                    fontsize=8, color='navy')
                        if over_total > 0:
                            ax.text(110, i, f'{over_total:.0f}%', ha='center', va='center',
                                    fontsize=8, color='darkred')

            # Setup subplot
            ax.set_yticks(range(len(self.formulas)))
            ax.set_yticklabels(
                [f.replace('Martin', 'Extended Martin/Hopkins') for f in self.formulas],
                fontsize=9)
            ax.set_xlim(-120, 120)
            ax.set_ylim(-0.4, len(self.formulas) - 0.6)
            ax.text(-140, len(self.formulas) - 0.3, title_text, fontsize=9, ha='left')

            if cat_idx == len(self.categories) - 1:
                ax.set_xticks([-100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100])
                ax.set_xlabel('Patients, %', fontsize=10)
                ax.set_xticklabels(['100', '80', '60', '40', '20', '0', '20', '40', '60', '80', '100'])
                ax.tick_params(axis='x', pad=5)
            else:
                ax.set_xticks([-100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100])
                ax.set_xticklabels([])

            ax.spines['bottom'].set_visible(True)
            ax.spines['bottom'].set_position(('data', -0.5))
            ax.spines['bottom'].set_linewidth(0.6)
            ax.spines['bottom'].set_color('black')

            if cat_idx < len(self.categories) - 1:
                ax.axhline(y=-0.6, color='black', linewidth=0.8)
            if cat_idx == len(self.categories) - 1:
                ax.axhline(y=-0.6, color='black', linewidth=0.8)

            ax.axvline(x=-120, color='black', linewidth=0.8)
            ax.axvline(x=0, color='gray', linestyle='-', alpha=0.4, linewidth=0.8)

            for pos in [-100, -80, -60, -40, -20, 20, 40, 60, 80, 100]:
                ax.axvline(x=pos, color='gray', linestyle='-', alpha=0.1, linewidth=0.5)

            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.tick_params(left=False, bottom=True, labelsize=8)

        fig.legend(handles=legend_patches[:4], loc='upper center', bbox_to_anchor=(0.5, 0.97),
                   ncol=4, fontsize=8, frameon=True, edgecolor='black')
        fig.legend(handles=legend_patches[4:], loc='upper center', bbox_to_anchor=(0.5, 0.94),
                   ncol=3, fontsize=8, frameon=True, edgecolor='black')

        plt.subplots_adjust(top=0.85, bottom=0.08, left=0.25, right=0.98, hspace=0.4)

        if save_path:
            print(f"\n{'='*80}")
            print(f"🔍 SAVING CATEGORIZATION PLOT...")
            print(f"  File path: {save_path}")
            print(f"{'='*80}")
            plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
            print(f"✅ Figure saved as PNG: {save_path}")

            pkl_path = save_path.replace('.png', '.pkl')
            import pickle
            with open(pkl_path, 'wb') as f:
                pickle.dump(fig, f)
            print(f"✅ Figure also saved as pickle for editing: {pkl_path}")

        plt.close()

    def run_analysis(self, save_path=None):
        """Run the complete LDL categorization analysis"""
        print("LDL-C CATEGORIZATION ANALYSIS (mmol/L) - VALIDATION DATASET")
        print("=" * 80)

        if not self.load_data():
            return

        print("Calculating concordance matrices...")
        results = self.calculate_concordance_matrix()

        if not results:
            print("No valid formula results found!")
            return

        print("\nSummary Statistics:")
        for formula in self.formulas:
            if formula in results:
                total_concordant = 0
                total_samples    = 0
                for i in range(len(self.categories)):
                    concordant    = results[formula]['percentages'][i, i]
                    count         = results[formula]['counts'][i]
                    total_concordant += (concordant * count / 100)
                    total_samples    += count
                overall_concordance = (total_concordant / total_samples) * 100 if total_samples > 0 else 0
                print(f"{formula}: {overall_concordance:.1f}% overall concordance")

        print("\nCreating LDL categorization figure...")
        self.create_ldl_categorization_figure(results, save_path)


def main():
    output_dir = r"C:\Users\alper\Desktop\mmol"
    os.makedirs(output_dir, exist_ok=True)

    filepath  = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"
    save_path = os.path.join(output_dir, "LDL_Categorization_Validation.png")

    print(f"✅ Output will be saved to: {output_dir}")
    print("=" * 80)

    analyzer = LDLCategorizationAnalysis(filepath)
    analyzer.run_analysis(save_path=save_path)

    print("\n" + "=" * 80)
    print(f"✅ FILES SAVED TO: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()