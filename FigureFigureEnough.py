import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import linregress
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
import os


def lowess_smooth(x, y, frac=0.3):
    """
    LOWESS (LOcally WEighted Scatter-plot Smoother) implementation

    Parameters:
    -----------
    x : array-like
        Independent variable (measured LDL-C)
    y : array-like
        Dependent variable (predicted LDL-C)
    frac : float
        Fraction of data points to use in each local regression (default 0.3)

    Returns:
    --------
    x_smooth : array
        Sorted x values for smooth line
    y_smooth : array
        Smoothed y values
    """
    # Remove NaN values
    valid_idx = ~(np.isnan(x) | np.isnan(y))
    x_clean = x[valid_idx]
    y_clean = y[valid_idx]

    if len(x_clean) < 10:  # Not enough points for smoothing
        return x_clean, y_clean

    # Sort by x values
    sorted_idx = np.argsort(x_clean)
    x_sorted = x_clean[sorted_idx]
    y_sorted = y_clean[sorted_idx]

    n = len(x_sorted)
    window_size = max(int(frac * n), 10)  # Minimum window size of 10

    x_smooth = []
    y_smooth = []

    # Create smoothed points
    for i in range(0, n, max(1, n // 100)):  # Create ~100 points for smooth line
        center_x = x_sorted[i]

        # Find points within window
        distances = np.abs(x_sorted - center_x)
        window_idx = np.argsort(distances)[:window_size]

        x_window = x_sorted[window_idx]
        y_window = y_sorted[window_idx]

        # Calculate weights (tricubic)
        max_dist = np.max(distances[window_idx])
        if max_dist > 0:
            weights = (1 - (distances[window_idx] / max_dist) ** 3) ** 3
        else:
            weights = np.ones(len(window_idx))

        # Weighted linear regression
        try:
            # Weighted least squares
            W = np.diag(weights)
            X = np.column_stack([np.ones(len(x_window)), x_window])
            coeffs = np.linalg.solve(X.T @ W @ X, X.T @ W @ y_window)

            # Predict at center point
            y_pred = coeffs[0] + coeffs[1] * center_x

            x_smooth.append(center_x)
            y_smooth.append(y_pred)

        except np.linalg.LinAlgError:
            # Fallback to simple mean if regression fails
            x_smooth.append(center_x)
            y_smooth.append(np.average(y_window, weights=weights))

    return np.array(x_smooth), np.array(y_smooth)


class LDLLowessPlot:
    def __init__(self, file_path, output_dir):
        """
        Initialize the LDL LOWESS visualization class.
        """
        self.file_path = file_path
        self.output_dir = output_dir
        self.data = None
        self.measured_col = None
        self.formula_cols = []

        # Load and prepare data
        self.load_data()

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

    def load_data(self):
        """Load the dataset and identify measured and formula columns."""
        self.data = pd.read_excel(self.file_path)
        print("Dataset loaded successfully")
        print(f"Total samples: {len(self.data)}")
        print(f"Available columns: {list(self.data.columns)}")

        # Find the measured LDL-C column
        for col in self.data.columns:
            if any(keyword in col.lower() for keyword in ['measured', 'actual', 'true', 'bq', 'reference']):
                self.measured_col = col
                break

        # Find formula columns
        self.formula_cols = [col for col in self.data.columns if col != self.measured_col and
                             not any(keyword in col.lower() for keyword in
                                     ['id', 'patient', 'age', 'sex', 'gender', 'tc', 'hdl', 'tg', 'total',
                                      'triglyceride', 'source'])]

        # Filter to only include numeric columns
        numeric_formula_cols = []
        for col in self.formula_cols:
            if pd.api.types.is_numeric_dtype(self.data[col]):
                numeric_formula_cols.append(col)
        self.formula_cols = numeric_formula_cols

        print(f"Measured LDL-C column identified: {self.measured_col}")
        print(f"Formula columns identified: {self.formula_cols}")

    def create_lowess_plot(self):
        """Create LOWESS smoothed line plot for LDL-C formulas."""
        if self.data is None or self.measured_col is None:
            print("Error: Data not properly loaded.")
            return None

        # Filter by TG 0-800 if TG column exists
        filtered_data = self.data.copy()
        if 'TG' in filtered_data.columns:
            tg_mask = (filtered_data['TG'] >= 0) & (filtered_data['TG'] <= 800)
            filtered_data = filtered_data[tg_mask].reset_index(drop=True)
            print(f"Data filtered by TG 0-800 mg/dL: {len(filtered_data)} samples")

        # Get measured values
        measured_values = filtered_data[self.measured_col].values

        # Create figure
        plt.figure(figsize=(12, 10))

        # Define colors for formulas
        colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']

        # Plot identity line first (y=x)
        max_val = max(np.nanmax(measured_values),
                      max([np.nanmax(filtered_data[col].values) for col in self.formula_cols]))
        plt.plot([0, max_val], [0, max_val], 'k--', alpha=0.7, linewidth=2, label='Identity line (y=x)')

        print("\nLOWESS Smoothed Line Analysis Results:")
        print("=" * 60)

        # Process each formula
        for idx, formula_col in enumerate(self.formula_cols):
            if idx >= len(colors):
                break

            # Get formula predictions
            predicted_values = filtered_data[formula_col].values

            # Remove NaN values for analysis
            valid_mask = ~(np.isnan(measured_values) | np.isnan(predicted_values))
            measured_clean = measured_values[valid_mask]
            predicted_clean = predicted_values[valid_mask]

            if len(measured_clean) < 10:
                print(f"Insufficient data for {formula_col} (n={len(measured_clean)})")
                continue

            # Calculate LOWESS smoothed line
            x_smooth, y_smooth = lowess_smooth(measured_clean, predicted_clean, frac=0.3)

            # Plot smoothed line
            display_name = formula_col.replace('Martin', 'Extended Martin') if 'Martin' in formula_col else formula_col
            plt.plot(x_smooth, y_smooth, color=colors[idx], linewidth=3, alpha=0.8, label=display_name)

            # Calculate correlation and basic statistics
            correlation = np.corrcoef(measured_clean, predicted_clean)[0, 1]
            mean_bias = np.mean(predicted_clean - measured_clean)
            rmse = np.sqrt(np.mean((predicted_clean - measured_clean) ** 2))

            # Calculate mean absolute percentage error
            mape = np.mean(np.abs((predicted_clean - measured_clean) / measured_clean)) * 100

            # Print analysis results
            print(f"\n{display_name}:")
            print(f"  Sample size: {len(measured_clean)}")
            print(f"  Pearson correlation (r): {correlation:.4f}")
            print(f"  Mean bias: {mean_bias:.2f} mg/dL")
            print(f"  RMSE: {rmse:.2f} mg/dL")
            print(f"  MAPE: {mape:.2f}%")

            # Analyze performance in different LDL-C ranges
            ranges = [(0, 70), (70, 100), (100, 130), (130, 160), (160, 190), (190, 1000)]
            range_names = ['<70', '70-99', '100-129', '130-159', '160-189', '≥190']

            print(f"  Performance by LDL-C ranges:")
            for (low, high), range_name in zip(ranges, range_names):
                if high == 1000:
                    range_mask = measured_clean >= low
                else:
                    range_mask = (measured_clean >= low) & (measured_clean < high)

                if np.sum(range_mask) > 5:  # At least 5 points
                    range_bias = np.mean(predicted_clean[range_mask] - measured_clean[range_mask])
                    range_count = np.sum(range_mask)
                    print(f"    {range_name} mg/dL (n={range_count}): bias = {range_bias:.2f} mg/dL")

        # Formatting
        plt.xlabel('Measured LDL-C (mg/dL)', fontsize=14, fontweight='bold')
        plt.ylabel('Predicted LDL-C (mg/dL)', fontsize=14, fontweight='bold')
        plt.legend(fontsize=11, loc='upper left')
        plt.grid(True, alpha=0.3)

        # Set axis limits
        plt.xlim(0, max_val * 1.05)
        plt.ylim(0, max_val * 1.05)

        # Add tick marks
        tick_spacing = 50
        ticks = np.arange(0, max_val + tick_spacing, tick_spacing)
        plt.xticks(ticks)
        plt.yticks(ticks)

        plt.tight_layout()

        # Save plot
        output_path_jpg = os.path.join(self.output_dir, 'LDL_LOWESS_Smoothed_Lines.jpg')
        output_path_pdf = os.path.join(self.output_dir, 'LDL_LOWESS_Smoothed_Lines.pdf')

        plt.savefig(output_path_jpg, dpi=300, format='jpeg', bbox_inches='tight', facecolor='white')
        plt.savefig(output_path_pdf, format='pdf', bbox_inches='tight', facecolor='white')
        plt.show()

        print(f"\nLOWESS smoothed line plot saved to:")
        print(f"  {output_path_jpg}")
        print(f"  {output_path_pdf}")

        print("\nPlot Interpretation:")
        print("=" * 40)
        print("• LOWESS lines show locally weighted smooth trends")
        print("• Lines closer to identity line (y=x) indicate better accuracy")
        print("• Deviations from identity line reveal systematic bias patterns")
        print("• Curved patterns indicate non-linear performance across LDL-C ranges")
        print("• Steeper slopes suggest over-estimation, flatter slopes suggest under-estimation")


def main():
    """Main function to create LOWESS smoothed line plot."""
    # Set file paths - FIXED to match actual file location
    file_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions\val_with_predictions.xlsx"
    output_dir = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions"

    # Create analyzer instance
    analyzer = LDLLowessPlot(file_path, output_dir)

    # Generate LOWESS plot
    analyzer.create_lowess_plot()

    print("\nLOWESS smoothed line analysis completed!")


if __name__ == "__main__":
    main()