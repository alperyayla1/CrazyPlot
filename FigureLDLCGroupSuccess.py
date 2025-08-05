import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches


class LDLCategorizationAnalysis:
    def __init__(self, filepath):
        """Initialize with the validation dataset with predictions"""
        self.filepath = filepath
        self.df = None
        self.categories = [
            (0, 40, "1: <40 mg/dL"),
            (40, 70, "2: 40-69 mg/dL"),
            (70, 100, "3: 70-99 mg/dL"),
            (100, 130, "4: 100-129 mg/dL"),
            (130, 160, "5: 130-159 mg/dL"),
            (160, 190, "6: 160-189 mg/dL"),
            (190, float('inf'), "7: ≥190 mg/dL")
        ]
        self.formulas = ['Friedewald', 'Sampson', 'Martin', 'BQ-Novel']

    def load_data(self):
        """Load the validation dataset with predictions"""
        try:
            self.df = pd.read_excel(self.filepath)
            print(f"Dataset loaded successfully: {len(self.df)} samples")
            print(f"Available columns: {list(self.df.columns)}")
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return False
        return True

    def categorize_ldl(self, ldl_values):
        """Categorize LDL values into predefined categories"""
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

        # Get measured LDL categories
        measured_ldl = self.df['LDL_measured'].values
        measured_categories = self.categorize_ldl(measured_ldl)

        for formula in self.formulas:
            if formula in self.df.columns:
                predicted_ldl = self.df[formula].values
                predicted_categories = self.categorize_ldl(predicted_ldl)

                # Calculate concordance matrix
                concordance_matrix = np.zeros((len(self.categories), len(self.categories)))

                for i in range(len(self.categories)):
                    measured_in_cat = measured_categories == i
                    if np.sum(measured_in_cat) > 0:
                        predicted_for_measured = predicted_categories[measured_in_cat]
                        for j in range(len(self.categories)):
                            concordance_matrix[i, j] = np.sum(predicted_for_measured == j)

                # Convert to percentages
                row_sums = concordance_matrix.sum(axis=1, keepdims=True)
                row_sums[row_sums == 0] = 1  # Avoid division by zero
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

        # Set up the figure
        plt.style.use('default')
        fig, axes = plt.subplots(len(self.categories), 1, figsize=(12, 12))

        # Define colors with light gray to dark gray for under estimates
        colors = {
            '≥3 Categories over': '#8B4513',
            '2 Categories over': '#CD853F',
            '1 Category over': '#DEB887',
            'Concordant': '#90EE90',
            '1 Category under': '#D3D3D3',  # Very light gray
            '2 Categories under': '#A9A9A9',  # Medium gray
            '≥3 Categories under': '#696969'  # Dark gray
        }

        # Create legend patches with transparency
        legend_patches = [mpatches.Patch(color=color, alpha=0.6, label=label) for label, color in colors.items()]

        for cat_idx, (min_val, max_val, cat_label) in enumerate(self.categories):
            ax = axes[cat_idx]

            # Get sample count for this category
            sample_count = results[self.formulas[0]]['counts'][cat_idx]

            # Create bars
            bar_height = 0.8

            if sample_count == 0:
                # Empty state
                for i in range(len(self.formulas)):
                    ax.barh(i, 20, left=-10, height=bar_height,
                            color='lightgray', alpha=0.6, edgecolor='black', linewidth=0.2)

                if cat_idx == 0:
                    title_text = f"LDL-C category {cat_idx + 1}: <40 mg/dL (n=0)"
                elif cat_idx == len(self.categories) - 1:
                    title_text = f"LDL-C category {cat_idx + 1}: ≥190 mg/dL (n=0)"
                else:
                    title_text = f"LDL-C category {cat_idx + 1}: {min_val}-{max_val - 1} mg/dL (n=0)"
            else:
                for i, formula in enumerate(self.formulas):
                    if formula in results:
                        percentages = results[formula]['percentages'][cat_idx]

                        # Group categories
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

                        # Get individual percentages
                        concordant_pct = category_sums.get('Concordant', 0)
                        under_3_pct = category_sums.get('≥3 Categories under', 0)
                        under_2_pct = category_sums.get('2 Categories under', 0)
                        under_1_pct = category_sums.get('1 Category under', 0)
                        over_1_pct = category_sums.get('1 Category over', 0)
                        over_2_pct = category_sums.get('2 Categories over', 0)
                        over_3_pct = category_sums.get('≥3 Categories over', 0)

                        under_total = under_1_pct + under_2_pct + under_3_pct
                        over_total = over_1_pct + over_2_pct + over_3_pct

                        # Use actual percentage values as bar widths (no scaling down)
                        concordant_width = concordant_pct
                        concordant_start = -concordant_width / 2

                        # Draw concordant (center)
                        if concordant_width > 0:
                            ax.barh(i, concordant_width, left=concordant_start,
                                    color=colors['Concordant'], alpha=0.6, height=bar_height,
                                    edgecolor='black', linewidth=0.3)
                            if concordant_pct > 8:
                                ax.text(0, i, f'{concordant_pct:.0f}%',
                                        ha='center', va='center', fontsize=7)

                        # Draw under categories (left of concordant)
                        current_pos = concordant_start

                        if under_1_pct > 0:
                            width = under_1_pct
                            current_pos -= width
                            ax.barh(i, width, left=current_pos, color=colors['1 Category under'], alpha=0.6,
                                    height=bar_height, edgecolor='black', linewidth=0.3)
                            if under_1_pct > 5:
                                ax.text(current_pos + width / 2, i, f'{under_1_pct:.0f}%',
                                        ha='center', va='center', fontsize=6)

                        if under_2_pct > 0:
                            width = under_2_pct
                            current_pos -= width
                            ax.barh(i, width, left=current_pos, color=colors['2 Categories under'], alpha=0.6,
                                    height=bar_height, edgecolor='black', linewidth=0.3)
                            if under_2_pct > 5:
                                ax.text(current_pos + width / 2, i, f'{under_2_pct:.0f}%',
                                        ha='center', va='center', fontsize=6)

                        if under_3_pct > 0:
                            width = under_3_pct
                            current_pos -= width
                            ax.barh(i, width, left=current_pos, color=colors['≥3 Categories under'], alpha=0.6,
                                    height=bar_height, edgecolor='black', linewidth=0.3)
                            if under_3_pct > 5:
                                ax.text(current_pos + width / 2, i, f'{under_3_pct:.0f}%',
                                        ha='center', va='center', fontsize=6)

                        # Draw over categories (right of concordant)
                        current_pos = concordant_start + concordant_width

                        if over_1_pct > 0:
                            width = over_1_pct
                            ax.barh(i, width, left=current_pos, color=colors['1 Category over'], alpha=0.6,
                                    height=bar_height, edgecolor='black', linewidth=0.3)
                            if over_1_pct > 5:
                                ax.text(current_pos + width / 2, i, f'{over_1_pct:.0f}%',
                                        ha='center', va='center', fontsize=6)
                            current_pos += width

                        if over_2_pct > 0:
                            width = over_2_pct
                            ax.barh(i, width, left=current_pos, color=colors['2 Categories over'], alpha=0.6,
                                    height=bar_height, edgecolor='black', linewidth=0.3)
                            if over_2_pct > 5:
                                ax.text(current_pos + width / 2, i, f'{over_2_pct:.0f}%',
                                        ha='center', va='center', fontsize=6)
                            current_pos += width

                        if over_3_pct > 0:
                            width = over_3_pct
                            ax.barh(i, width, left=current_pos, color=colors['≥3 Categories over'], alpha=0.6,
                                    height=bar_height, edgecolor='black', linewidth=0.3)
                            if over_3_pct > 5:
                                ax.text(current_pos + width / 2, i, f'{over_3_pct:.0f}%',
                                        ha='center', va='center', fontsize=6)

                        # Side percentages at the very edges
                        if under_total > 0:
                            ax.text(-110, i, f'{under_total:.0f}%', ha='center', va='center',
                                    fontsize=8, color='navy')

                        if over_total > 0:
                            ax.text(110, i, f'{over_total:.0f}%', ha='center', va='center',
                                    fontsize=8, color='darkred')

                # Format title
                if cat_idx == 0:
                    title_text = f"LDL-C category {cat_idx + 1}: <40 mg/dL (n={sample_count})"
                elif cat_idx == len(self.categories) - 1:
                    title_text = f"LDL-C category {cat_idx + 1}: ≥190 mg/dL (n={sample_count})"
                else:
                    title_text = f"LDL-C category {cat_idx + 1}: {min_val}-{max_val - 1} mg/dL (n={sample_count})"

            # Setup subplot
            ax.set_yticks(range(len(self.formulas)))
            ax.set_yticklabels([f.replace('Martin', 'Extended Martin/Hopkins') for f in self.formulas],
                               fontsize=9)
            ax.set_xlim(-120, 120)  # Wider range for full percentage bars
            ax.set_ylim(-0.4, len(self.formulas) - 0.6)

            # Title
            ax.text(-140, len(self.formulas) - 0.3, title_text, fontsize=9, ha='left')

            # X-axis only on last plot with 20-unit intervals
            if cat_idx == len(self.categories) - 1:
                ax.set_xticks([-100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100])
                ax.set_xlabel('Patients, %', fontsize=10)
                ax.set_xticklabels(['100', '80', '60', '40', '20', '0', '20', '40', '60', '80', '100'])
                ax.tick_params(axis='x', pad=5)
            else:
                # Add invisible x-axis ticks for proper spacing but visible line
                ax.set_xticks([-100, -80, -60, -40, -20, 0, 20, 40, 60, 80, 100])
                ax.set_xticklabels([])  # No labels, just the line

            # Add x-axis line under the 4th bar for ALL plots using spines
            ax.spines['bottom'].set_visible(True)
            ax.spines['bottom'].set_position(('data', -0.5))  # Position under 4th bar
            ax.spines['bottom'].set_linewidth(0.6)  # Thinner line, not bold
            ax.spines['bottom'].set_color('black')

            # Lines and styling
            if cat_idx < len(self.categories) - 1:
                ax.axhline(y=-0.6, color='black', linewidth=0.8)

            # Add vertical line after all plots (at the end of last category)
            if cat_idx == len(self.categories) - 1:
                ax.axhline(y=-0.6, color='black', linewidth=0.8)

            # Main vertical lines
            ax.axvline(x=-120, color='black', linewidth=0.8)
            ax.axvline(x=0, color='gray', linestyle='-', alpha=0.4, linewidth=0.8)

            # Add very transparent vertical grid lines
            grid_positions = [-100, -80, -60, -40, -20, 20, 40, 60, 80, 100]
            for pos in grid_positions:
                ax.axvline(x=pos, color='gray', linestyle='-', alpha=0.1, linewidth=0.5)

            # Clean axes - but keep bottom spine for x-axis line
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            # bottom spine is handled above
            ax.tick_params(left=False, bottom=True, labelsize=8)

        # Legend in 2 rows
        fig.legend(handles=legend_patches[:4], loc='upper center', bbox_to_anchor=(0.5, 0.97),
                   ncol=4, fontsize=8, frameon=True, edgecolor='black')
        fig.legend(handles=legend_patches[4:], loc='upper center', bbox_to_anchor=(0.5, 0.94),
                   ncol=3, fontsize=8, frameon=True, edgecolor='black')

        # Layout
        plt.subplots_adjust(top=0.85, bottom=0.08, left=0.25, right=0.98, hspace=0.4)

        # Save figure if path provided
        if save_path:
            # Save as pickle (Python figure format)
            if save_path.endswith('.png'):
                save_path = save_path.replace('.png', '.pkl')

            import pickle
            with open(save_path, 'wb') as f:
                pickle.dump(fig, f)
            print(f"Figure saved as Python figure format: {save_path}")

            # Also save as PNG for viewing
            png_path = save_path.replace('.pkl', '.png')
            plt.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white', edgecolor='none')
            print(f"Figure also saved as PNG: {png_path}")

        plt.show()

    def run_analysis(self, save_path=None):
        """Run the complete LDL categorization analysis"""
        print("LDL-C CATEGORIZATION ANALYSIS")
        print("=" * 50)

        # Load data
        if not self.load_data():
            return

        # Calculate concordance matrices
        print("Calculating concordance matrices...")
        results = self.calculate_concordance_matrix()

        if not results:
            print("No valid formula results found!")
            return

        # Print summary statistics
        print("\nSummary Statistics:")
        for formula in self.formulas:
            if formula in results:
                total_concordant = 0
                total_samples = 0
                for i in range(len(self.categories)):
                    concordant = results[formula]['percentages'][i, i]
                    count = results[formula]['counts'][i]
                    total_concordant += (concordant * count / 100)
                    total_samples += count

                overall_concordance = (total_concordant / total_samples) * 100 if total_samples > 0 else 0
                print(f"{formula}: {overall_concordance:.1f}% overall concordance")

        # Create the figure
        print("Creating LDL categorization figure...")
        self.create_ldl_categorization_figure(results, save_path)


def main():
    # File path to validation dataset with predictions
    filepath = r"C:\Users\alper\OneDrive\Masaüstü\BetaQuantification\Datasets\validation_dataset_with_predictions.xlsx"

    # Output path for the figure (will be saved as .pkl)
    save_path = r"C:\Users\alper\OneDrive\Masaüstü\BetaQuantification\ldl_categorization_analysis.pkl"

    # Initialize and run analysis
    analyzer = LDLCategorizationAnalysis(filepath)
    analyzer.run_analysis(save_path=save_path)


if __name__ == "__main__":
    main()