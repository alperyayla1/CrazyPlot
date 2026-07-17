import pandas as pd
import numpy as np
import os


class DatasetDemographicsAnalyzer:
    def __init__(self, datasets_path):
        """
        Initialize the analyzer with the path to datasets folder
        """
        self.datasets_path = datasets_path
        self.train_df = None
        self.test_df = None
        self.val_df = None

    def load_datasets(self):
        """Load train, test, and validation datasets"""
        try:
            train_path = os.path.join(self.datasets_path, 'train_with_predictions.xlsx')
            test_path = os.path.join(self.datasets_path, 'test_with_predictions.xlsx')
            val_path = os.path.join(self.datasets_path, 'val_with_predictions.xlsx')

            self.train_df = pd.read_excel(train_path)
            self.test_df = pd.read_excel(test_path)
            self.val_df = pd.read_excel(val_path)

            print("Datasets loaded successfully!")
            print(f"Training: {len(self.train_df)} samples")
            print(f"Test: {len(self.test_df)} samples")
            print(f"Validation: {len(self.val_df)} samples")

        except Exception as e:
            print(f"Error loading datasets: {e}")

    def calculate_median_iqr(self, values):
        """Calculate median and IQR for a given array of values"""
        values = values.dropna()  # Remove NaN values
        median = np.median(values)
        q25 = np.percentile(values, 25)
        q75 = np.percentile(values, 75)

        return median, q25, q75

    def calculate_range(self, values):
        """Calculate min and max range for values"""
        values = values.dropna()
        return np.min(values), np.max(values)

    def format_median_iqr(self, median, q25, q75):
        """Format median and IQR in the required format: median (Q25-Q75)"""
        return f"{median:.2f}\n({q25:.2f}-{q75:.2f})"

    def format_range(self, min_val, max_val):
        """Format range as min-max"""
        return f"{min_val:.2f}-{max_val:.2f}"

    def analyze_source_distribution(self):
        """Analyze patient distribution by source across all datasets"""
        print("\n" + "=" * 80)
        print("PATIENT DISTRIBUTION BY SOURCE")
        print("=" * 80)

        # Combine all datasets for total counts
        all_data = pd.concat([self.train_df, self.test_df, self.val_df], ignore_index=True)
        total_patients = len(all_data)

        # Get unique sources
        sources = all_data['Source'].unique()

        # Create summary table
        summary_data = []

        for source in sources:
            # Total counts
            total_source = len(all_data[all_data['Source'] == source])
            total_pct = (total_source / total_patients) * 100

            # Train counts
            train_source = len(self.train_df[self.train_df['Source'] == source])
            train_total = len(self.train_df)
            train_pct = (train_source / train_total) * 100

            # Test counts
            test_source = len(self.test_df[self.test_df['Source'] == source])
            test_total = len(self.test_df)
            test_pct = (test_source / test_total) * 100

            # Validation counts
            val_source = len(self.val_df[self.val_df['Source'] == source])
            val_total = len(self.val_df)
            val_pct = (val_source / val_total) * 100

            summary_data.append({
                'Source': source,
                'Total_Count': total_source,
                'Total_Percentage': total_pct,
                'Train_Count': train_source,
                'Train_Percentage': train_pct,
                'Test_Count': test_source,
                'Test_Percentage': test_pct,
                'Val_Count': val_source,
                'Val_Percentage': val_pct
            })

        # Create DataFrame
        summary_df = pd.DataFrame(summary_data)

        # Display results
        print(f"\nTotal Patients: {total_patients}")
        print(f"Training Set: {train_total} ({(train_total / total_patients) * 100:.1f}%)")
        print(f"Test Set: {test_total} ({(test_total / total_patients) * 100:.1f}%)")
        print(f"Validation Set: {val_total} ({(val_total / total_patients) * 100:.1f}%)")

        print(f"\n{'Source':<20} {'Total':<20} {'Train':<20} {'Test':<20} {'Validation':<20}")
        print("-" * 100)

        for _, row in summary_df.iterrows():
            print(f"{row['Source']:<20} "
                  f"{row['Total_Count']} ({row['Total_Percentage']:.1f}%)"[:19].ljust(20) + " "
                                                                                            f"{row['Train_Count']} ({row['Train_Percentage']:.1f}%)"[
                                                                                            :19].ljust(20) + " "
                                                                                                             f"{row['Test_Count']} ({row['Test_Percentage']:.1f}%)"[
                                                                                                             :19].ljust(
                20) + " "
                      f"{row['Val_Count']} ({row['Val_Percentage']:.1f}%)")

        return summary_df

    def analyze_clinical_parameters(self):
        """Analyze clinical parameters (TC, HDL, TG, LDL) with median, IQR, and range"""
        print("\n" + "=" * 80)
        print("CLINICAL PARAMETERS ANALYSIS")
        print("=" * 80)

        # Parameters to analyze
        parameters = ['TC', 'HDL', 'TG', 'LDL_measured']
        parameter_names = ['CHOL', 'HDL', 'TG', 'LDL']

        # Combine all datasets
        all_data = pd.concat([self.train_df, self.test_df, self.val_df], ignore_index=True)

        print("\nClinical Parameters Summary (All Data Combined)")
        print("-" * 60)

        results = {}

        for param, name in zip(parameters, parameter_names):
            if param in all_data.columns:
                values = all_data[param]

                # Calculate statistics
                median, q25, q75 = self.calculate_median_iqr(values)
                min_val, max_val = self.calculate_range(values)

                # Format results
                median_iqr_str = self.format_median_iqr(median, q25, q75)
                range_str = self.format_range(min_val, max_val)

                results[name] = {
                    'median': median,
                    'q25': q25,
                    'q75': q75,
                    'min': min_val,
                    'max': max_val,
                    'median_iqr': median_iqr_str,
                    'range': range_str
                }

                print(f"\n{name} median (IQR):")
                print(f"{median_iqr_str}")
                print(f"Range: {range_str}")

        return results

    def create_formatted_table(self):
        """Create a formatted table similar to the image provided"""
        print("\n" + "=" * 80)
        print("FORMATTED CLINICAL PARAMETERS TABLE")
        print("=" * 80)

        # Parameters to analyze
        parameters = ['TC', 'HDL', 'TG', 'LDL_measured']
        parameter_names = ['CHOL', 'HDL', 'TG', 'LDL']

        # Analyze by dataset
        datasets = {'Train': self.train_df, 'Test': self.test_df, 'Validation': self.val_df}

        print(f"\n{'Parameter':<12} {'Train':<25} {'Test':<25} {'Validation':<25}")
        print("-" * 90)

        for param, name in zip(parameters, parameter_names):
            row_data = []

            for dataset_name, df in datasets.items():
                if param in df.columns:
                    values = df[param]
                    median, q25, q75 = self.calculate_median_iqr(values)
                    formatted = f"{median:.2f} ({q25:.2f}-{q75:.2f})"
                    row_data.append(formatted)
                else:
                    row_data.append("N/A")

            print(f"{name:<12} {row_data[0]:<25} {row_data[1]:<25} {row_data[2]:<25}")

        # Also create combined table
        print(f"\n\nCOMBINED DATA TABLE")
        print("-" * 50)

        all_data = pd.concat([self.train_df, self.test_df, self.val_df], ignore_index=True)

        for param, name in zip(parameters, parameter_names):
            if param in all_data.columns:
                values = all_data[param]
                median, q25, q75 = self.calculate_median_iqr(values)
                min_val, max_val = self.calculate_range(values)

                print(f"\n{name} median (IQR):")
                print(f"{median:.2f}")
                print(f"({q25:.2f}-{q75:.2f})")
                print(f"Range: {min_val:.2f}-{max_val:.2f}")

    def save_results_to_excel(self, output_path):
        """Save all analysis results to Excel file"""
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            # Source distribution
            all_data = pd.concat([self.train_df, self.test_df, self.val_df], ignore_index=True)
            sources = all_data['Source'].unique()
            summary_data = []

            for source in sources:
                total_source = len(all_data[all_data['Source'] == source])
                total_pct = (total_source / len(all_data)) * 100

                train_source = len(self.train_df[self.train_df['Source'] == source])
                train_pct = (train_source / len(self.train_df)) * 100

                test_source = len(self.test_df[self.test_df['Source'] == source])
                test_pct = (test_source / len(self.test_df)) * 100

                val_source = len(self.val_df[self.val_df['Source'] == source])
                val_pct = (val_source / len(self.val_df)) * 100

                summary_data.append({
                    'Source': source,
                    'Total_Count': total_source,
                    'Total_Percentage': total_pct,
                    'Train_Count': train_source,
                    'Train_Percentage': train_pct,
                    'Test_Count': test_source,
                    'Test_Percentage': test_pct,
                    'Val_Count': val_source,
                    'Val_Percentage': val_pct
                })

            source_df = pd.DataFrame(summary_data)
            source_df.to_excel(writer, sheet_name='Source_Distribution', index=False)

            # Clinical parameters by dataset
            datasets = {'Train': self.train_df, 'Test': self.test_df, 'Validation': self.val_df}
            parameters = ['TC', 'HDL', 'TG', 'LDL_measured']

            clinical_summary = []

            for dataset_name, df in datasets.items():
                for param in parameters:
                    if param in df.columns:
                        values = df[param]
                        median, q25, q75 = self.calculate_median_iqr(values)
                        min_val, max_val = self.calculate_range(values)

                        clinical_summary.append({
                            'Dataset': dataset_name,
                            'Parameter': param,
                            'Count': len(values.dropna()),
                            'Median': median,
                            'Q25': q25,
                            'Q75': q75,
                            'Min': min_val,
                            'Max': max_val,
                            'Median_IQR_Format': f"{median:.2f} ({q25:.2f}-{q75:.2f})",
                            'Range_Format': f"{min_val:.2f}-{max_val:.2f}"
                        })

            clinical_df = pd.DataFrame(clinical_summary)
            clinical_df.to_excel(writer, sheet_name='Clinical_Parameters', index=False)

            # Combined data summary
            combined_summary = []

            for param in parameters:
                if param in all_data.columns:
                    values = all_data[param]
                    median, q25, q75 = self.calculate_median_iqr(values)
                    min_val, max_val = self.calculate_range(values)

                    combined_summary.append({
                        'Parameter': param,
                        'Count': len(values.dropna()),
                        'Median': median,
                        'Q25': q25,
                        'Q75': q75,
                        'Min': min_val,
                        'Max': max_val,
                        'Median_IQR_Format': f"{median:.2f} ({q25:.2f}-{q75:.2f})",
                        'Range_Format': f"{min_val:.2f}-{max_val:.2f}"
                    })

            combined_df = pd.DataFrame(combined_summary)
            combined_df.to_excel(writer, sheet_name='Combined_Summary', index=False)

        print(f"\n✅ Results saved to: {output_path}")

    def run_complete_analysis(self, output_dir):
        """Run complete demographic and clinical analysis"""
        print("=" * 80)
        print("DATASET DEMOGRAPHICS AND CLINICAL ANALYSIS")
        print("=" * 80)

        # Load datasets
        self.load_datasets()

        if self.train_df is None:
            print("Error: Could not load datasets. Please check file paths.")
            return

        # Run analyses
        self.analyze_source_distribution()
        self.analyze_clinical_parameters()
        self.create_formatted_table()

        # Save results
        output_path = os.path.join(output_dir, 'dataset_demographics_analysis.xlsx')
        self.save_results_to_excel(output_path)

        print("\n" + "=" * 80)
        print("ANALYSIS COMPLETE!")
        print("=" * 80)


def main():
    """
    Main function to run demographics analysis on all datasets (train/test/val).
    Saves output to Desktop instead of OneDrive.
    """
    # Input path (where datasets are located)
    datasets_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions"

    # SAVE TO DESKTOP - NOT ONEDRIVE!
    output_dir = r"C:\Users\alper\Desktop\BlandAltman_Output"
    os.makedirs(output_dir, exist_ok=True)
    print(f"✅ Output will be saved to: {output_dir}")

    print("=" * 80)
    print("DEMOGRAPHICS AND CLINICAL ANALYSIS - ALL DATASETS")
    print("=" * 80)

    # Initialize analyzer
    analyzer = DatasetDemographicsAnalyzer(datasets_path)

    # Run complete analysis
    analyzer.run_complete_analysis(output_dir)

    print("\n" + "=" * 80)
    print(f"✅ FILES SAVED TO DESKTOP: {output_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()