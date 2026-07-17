import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import os
import warnings

warnings.filterwarnings('ignore')


class EnhancedBQFormulaComparison:
    def __init__(self):
        self.martin_data = self.create_martin_table()

    def load_and_split_data(self, filepath):
        """Load data and split 60% train, 20% test, 20% validation - NO CLEANING"""
        df = pd.read_excel(filepath)

        # Drop rows with any empty values
        df = df.dropna()

        print(f"\n{'=' * 60}")
        print("DATA LOADING (NO CLEANING)")
        print(f"{'=' * 60}")
        print(f"Total samples: {len(df)}")
        print(f"Columns: {list(df.columns)}")

        # Rename columns for consistency
        column_mapping = {}
        for col in df.columns:
            col_lower = col.lower().strip().replace(' ', '_').replace('-', '_')
            if 'total' in col_lower and ('chol' in col_lower or col_lower == 'tc'):
                column_mapping[col] = 'TC'
            elif col_lower in ['ldl_c', 'ldlc', 'ldl_measured', 'ldl']:
                column_mapping[col] = 'LDL_measured'
            elif 'hdl' in col_lower:
                column_mapping[col] = 'HDL'
            elif 'trig' in col_lower or col_lower == 'tg':
                column_mapping[col] = 'TG'

        if column_mapping:
            df = df.rename(columns=column_mapping)

        required = ['TC', 'HDL', 'TG', 'LDL_measured']
        missing = [col for col in required if col not in df.columns]

        if missing:
            print(f"\n❌ Missing columns: {missing}")
            return None, None, None

        print(f"\n📊 Data ranges (mg/dL):")
        print(f"  TC: {df['TC'].min():.1f} - {df['TC'].max():.1f}")
        print(f"  HDL: {df['HDL'].min():.1f} - {df['HDL'].max():.1f}")
        print(f"  TG: {df['TG'].min():.1f} - {df['TG'].max():.1f}")
        print(f"  LDL: {df['LDL_measured'].min():.1f} - {df['LDL_measured'].max():.1f}")

        # Check if Source column exists
        has_source = 'Source' in df.columns and df['Source'].notna().any()

        if has_source:
            print(f"\n{'=' * 60}")
            print("SPLITTING BY SOURCE (60/20/20)")
            print(f"{'=' * 60}")

            train_dfs, test_dfs, val_dfs = [], [], []
            sources = df['Source'].unique()

            for source in sources:
                source_df = df[df['Source'] == source].copy()

                if len(source_df) < 5:
                    train_dfs.append(source_df)
                    continue

                train_temp, temp = train_test_split(source_df, test_size=0.4, random_state=333)
                test_temp, val_temp = train_test_split(temp, test_size=0.5, random_state=333)

                train_dfs.append(train_temp)
                test_dfs.append(test_temp)
                val_dfs.append(val_temp)

                print(f"{source}: Train={len(train_temp)}, Test={len(test_temp)}, Val={len(val_temp)}")

            train_df = pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
            test_df = pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
            val_df = pd.concat(val_dfs, ignore_index=True) if val_dfs else pd.DataFrame()

        else:
            print(f"\n{'=' * 60}")
            print("SIMPLE RANDOM SPLIT (60/20/20)")
            print(f"{'=' * 60}")
            train_df, temp = train_test_split(df, test_size=0.4, random_state=333)
            test_df, val_df = train_test_split(temp, test_size=0.5, random_state=333)

        print(f"\n{'=' * 60}")
        print(f"FINAL SIZES")
        print(f"{'=' * 60}")
        total = len(train_df) + len(test_df) + len(val_df)
        print(f"Train: {len(train_df)} ({100 * len(train_df) / total:.1f}%)")
        print(f"Test:  {len(test_df)} ({100 * len(test_df) / total:.1f}%)")
        print(f"Val:   {len(val_df)} ({100 * len(val_df) / total:.1f}%)")

        return train_df, test_df, val_df

    def add_predictions(self, df):
        """Add all formula predictions to a dataframe"""
        # Extract values for calculations
        TC = df['TC'].values
        HDL = df['HDL'].values
        TG = df['TG'].values

        # Add all formula predictions
        df['Friedewald'] = self.friedewald_formula(TC, HDL, TG)
        df['Martin'] = self.extended_martin_formula(TC, HDL, TG)
        df['Sampson'] = self.sampson_formula(TC, HDL, TG)
        df['BQ-Novel'] = self.bq_novel_formula(TC, HDL, TG)

        return df

    def friedewald_formula(self, TC, HDL, TG):
        """Friedewald formula"""
        return TC - HDL - (TG / 5.0)

    def sampson_formula(self, TC, HDL, TG):
        """Sampson formula"""
        return (TC / 0.948) - (HDL / 0.971) - (TG / 8.56 + TG * (TC - HDL) / 2140 - (TG ** 2) / 16100) - 9.44

    def bq_novel_formula(self, TC, HDL, TG):
        """
        BQ-Novel formula (updated):
        LDL = 1.211*TC - 1.283*HDL - 0.053*TG - 0.029*sqrt(TG)*TC + 0.001*HDL*TC + 0.002*TG*HDL - 2.764
        """
        return (1.211 * TC +
                -1.283 * HDL +
                -0.053 * TG +
                -0.029 * np.sqrt(TG) * TC +
                0.001 * HDL * TC +
                0.002 * TG * HDL +
                -2.764)
    def extended_martin_formula(self, TC, HDL, TG):
        """Extended Martin formula"""
        martin_ldl = np.zeros(len(TC))
        for i in range(len(TC)):
            non_hdl = TC[i] - HDL[i]
            divisor = self.martin_constant(TG[i], non_hdl)
            martin_ldl[i] = TC[i] - HDL[i] - (TG[i] / divisor)
        return martin_ldl

    def create_martin_table(self):
        """Martin lookup table"""
        martin_data = np.array([
            [0, 99, 129, 159, 189, 219, 220],
            [49, 3.5, 3.4, 3.3, 3.3, 3.2, 3.1],
            [56, 4.0, 3.9, 3.7, 3.6, 3.6, 3.4],
            [61, 4.3, 4.1, 4.0, 3.9, 3.8, 3.6],
            [66, 4.5, 4.3, 4.1, 4.0, 3.9, 3.9],
            [71, 4.7, 4.4, 4.3, 4.2, 4.1, 3.9],
            [75, 4.8, 4.6, 4.4, 4.2, 4.2, 4.1],
            [79, 4.9, 4.6, 4.5, 4.3, 4.3, 4.2],
            [83, 5.0, 4.8, 4.6, 4.4, 4.3, 4.2],
            [87, 5.1, 4.8, 4.6, 4.5, 4.4, 4.3],
            [92, 5.2, 4.9, 4.7, 4.6, 4.4, 4.3],
            [96, 5.3, 5.0, 4.8, 4.7, 4.5, 4.4],
            [100, 5.4, 5.1, 4.8, 4.7, 4.5, 4.3],
            [105, 5.5, 5.2, 5.0, 4.7, 4.6, 4.5],
            [110, 5.6, 5.3, 5.0, 4.8, 4.6, 4.5],
            [115, 5.7, 5.4, 5.1, 4.9, 4.7, 4.5],
            [120, 5.8, 5.5, 5.2, 5.0, 4.8, 4.6],
            [126, 6.0, 5.5, 5.3, 5.0, 4.8, 4.6],
            [132, 6.1, 5.7, 5.3, 5.1, 4.9, 4.7],
            [138, 6.2, 5.8, 5.4, 5.2, 5.0, 4.7],
            [146, 6.3, 5.9, 5.6, 5.3, 5.0, 4.8],
            [154, 6.5, 6.0, 5.7, 5.4, 5.1, 4.8],
            [163, 6.7, 6.2, 5.8, 5.4, 5.2, 4.9],
            [173, 6.8, 6.3, 5.9, 5.5, 5.3, 5.0],
            [185, 7.0, 6.5, 6.0, 5.7, 5.4, 5.1],
            [201, 7.3, 6.7, 6.2, 5.8, 5.5, 5.2],
            [220, 7.6, 6.9, 6.4, 6.0, 5.6, 5.3],
            [247, 8.0, 7.2, 6.6, 6.2, 5.9, 5.4],
            [292, 8.5, 7.6, 7.0, 6.5, 6.1, 5.6],
            [399, 9.5, 8.3, 7.5, 7.0, 6.5, 5.9],
            [409, 10.4, 8.7, 7.9, 7.3, 6.7, 6.1],
            [419, 10.7, 8.9, 7.9, 7.3, 6.7, 6.0],
            [429, 10.3, 8.9, 7.9, 7.4, 6.8, 6.0],
            [439, 11.2, 8.9, 8.0, 7.3, 6.8, 6.0],
            [449, 12.0, 9.0, 8.0, 7.5, 6.9, 6.0],
            [459, 11.3, 9.3, 8.2, 7.4, 7.0, 6.0],
            [469, 12.3, 9.2, 8.3, 7.7, 6.9, 6.1],
            [479, 10.6, 9.3, 8.3, 7.6, 7.0, 6.0],
            [489, 11.7, 9.3, 8.4, 7.6, 7.1, 6.1],
            [499, 11.6, 9.6, 8.4, 7.6, 7.2, 6.2],
            [509, 12.1, 9.2, 8.4, 7.5, 7.1, 6.2],
            [519, 12.3, 9.9, 8.5, 7.9, 7.1, 6.3],
            [529, 12.0, 9.8, 8.7, 7.7, 7.1, 6.3],
            [539, 12.0, 9.8, 8.7, 7.8, 7.2, 6.3],
            [549, 11.3, 10.0, 8.8, 7.8, 7.4, 6.3],
            [559, 12.2, 10.2, 8.8, 8.0, 7.4, 6.2],
            [569, 13.8, 10.2, 8.7, 8.1, 7.2, 6.2],
            [579, 15.4, 10.4, 8.9, 8.0, 7.3, 6.2],
            [589, 12.7, 10.5, 9.1, 8.3, 7.3, 6.4],
            [599, 12.5, 10.5, 9.2, 8.3, 7.2, 5.9],
            [609, 13.7, 10.5, 8.9, 8.2, 7.6, 6.3],
            [619, 15.4, 10.5, 9.1, 8.4, 7.5, 6.4],
            [629, 16.4, 11.3, 9.2, 8.5, 7.5, 6.4],
            [639, 14.1, 11.6, 9.4, 8.2, 7.3, 6.2],
            [649, 14.8, 11.0, 9.1, 8.1, 7.5, 6.6],
            [659, 14.2, 11.0, 9.2, 8.3, 7.5, 6.4],
            [669, 15.0, 10.9, 9.2, 8.3, 7.5, 6.5],
            [679, 14.2, 11.0, 9.3, 8.6, 7.6, 6.7],
            [689, 16.7, 11.5, 9.8, 8.3, 7.4, 6.7],
            [699, 15.0, 11.6, 9.8, 8.4, 7.8, 6.5],
            [709, 16.6, 11.5, 9.5, 8.5, 7.8, 6.9],
            [719, 14.5, 10.9, 9.7, 8.5, 7.8, 6.4],
            [729, 16.5, 11.7, 9.5, 8.5, 7.6, 6.6],
            [739, 18.2, 12.2, 9.9, 8.9, 8.2, 6.6],
            [749, 17.5, 11.7, 9.9, 8.5, 7.9, 6.6],
            [759, 17.5, 12.9, 10.2, 8.8, 8.1, 6.4],
            [769, 19.2, 11.4, 9.9, 8.7, 8.3, 6.5],
            [779, 17.3, 13.4, 10.4, 8.6, 8.2, 6.7],
            [789, 23.9, 12.3, 10.4, 9.1, 7.9, 6.7],
            [800, 15.6, 13.0, 10.7, 8.7, 8.0, 6.7]
        ])
        return martin_data

    def martin_constant(self, tgl_value, non_hdl_value):
        """Find divisor from Martin's table"""
        tg_values = self.martin_data[1:, 0]
        non_hdl_values = self.martin_data[0, 1:]

        row_idx = len(tg_values) - 1
        for i, tg in enumerate(tg_values):
            if tgl_value <= tg:
                row_idx = i
                break

        col_idx = len(non_hdl_values) - 1
        for i, non_hdl in enumerate(non_hdl_values):
            if non_hdl_value <= non_hdl:
                col_idx = i
                break

        return self.martin_data[row_idx + 1, col_idx + 1]

    def save_all_datasets(self, train_df, test_df, val_df, save_path):
        """Save all datasets with predictions"""
        os.makedirs(save_path, exist_ok=True)

        # Sort each by LDL_measured
        train_df = train_df.sort_values('LDL_measured', ascending=True).reset_index(drop=True)
        test_df = test_df.sort_values('LDL_measured', ascending=True).reset_index(drop=True)
        val_df = val_df.sort_values('LDL_measured', ascending=True).reset_index(drop=True)

        # Save individual splits
        train_path = os.path.join(save_path, 'train_with_predictions.xlsx')
        test_path = os.path.join(save_path, 'test_with_predictions.xlsx')
        val_path = os.path.join(save_path, 'val_with_predictions.xlsx')

        train_df.to_excel(train_path, index=False)
        test_df.to_excel(test_path, index=False)
        val_df.to_excel(val_path, index=False)

        # Combine all and save
        all_df = pd.concat([train_df, test_df, val_df], ignore_index=True)
        all_df = all_df.sort_values('LDL_measured', ascending=True).reset_index(drop=True)
        all_path = os.path.join(save_path, 'all_data_with_predictions.xlsx')
        all_df.to_excel(all_path, index=False)

        print(f"\n{'=' * 60}")
        print("SAVED FILES")
        print(f"{'=' * 60}")
        print(f"✓ Train: {train_path}")
        print(
            f"  Samples: {len(train_df)}, LDL range: {train_df['LDL_measured'].min():.2f} - {train_df['LDL_measured'].max():.2f}")
        print(f"\n✓ Test: {test_path}")
        print(
            f"  Samples: {len(test_df)}, LDL range: {test_df['LDL_measured'].min():.2f} - {test_df['LDL_measured'].max():.2f}")
        print(f"\n✓ Validation: {val_path}")
        print(
            f"  Samples: {len(val_df)}, LDL range: {val_df['LDL_measured'].min():.2f} - {val_df['LDL_measured'].max():.2f}")
        print(f"\n✓ All data: {all_path}")
        print(
            f"  Total samples: {len(all_df)}, LDL range: {all_df['LDL_measured'].min():.2f} - {all_df['LDL_measured'].max():.2f}")
        print(f"{'=' * 60}\n")

        return train_df, test_df, val_df, all_df


def main():
    # File path - UPDATED TO USE CleanedDataDrobnik.xlsx
    filepath = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\CleanedDatasets\CleanedDataDrobnik.xlsx"

    # Save path for the output datasets - SAME AS PARAMETRIC OPTIMIZATION
    save_path = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions"

    print("=" * 80)
    print(" 📊 BQ FORMULA COMPARISON WITH TRAIN/TEST/VAL SPLIT")
    print(" ⚠️  NO DATA CLEANING - Using raw data as-is")
    print(" Formulas: Friedewald, Martin, Sampson, BQ-Novel")
    print(" New BQ-Novel: 1.146*TC - 0.891*HDL - 0.018*(sqrt(TG)^1.251 * TC^0.925)/1.073 - 12.492")
    print("=" * 80)

    # Initialize
    bq = EnhancedBQFormulaComparison()

    # Load and split data
    print("\nLoading and splitting dataset...")
    train_df, test_df, val_df = bq.load_and_split_data(filepath)

    if train_df is None:
        print("Failed to load data!")
        return

    # Add predictions to each split
    print(f"\n{'=' * 60}")
    print("ADDING PREDICTIONS TO ALL SPLITS")
    print(f"{'=' * 60}")

    print("Adding predictions to training set...")
    train_df = bq.add_predictions(train_df)

    print("Adding predictions to test set...")
    test_df = bq.add_predictions(test_df)

    print("Adding predictions to validation set...")
    val_df = bq.add_predictions(val_df)

    # Save all datasets
    train_df, test_df, val_df, all_df = bq.save_all_datasets(train_df, test_df, val_df, save_path)

    # Show preview of each dataset
    print("\n" + "=" * 80)
    print("PREVIEW: TRAIN SET (First 5 lowest LDL)")
    print("=" * 80)
    print(train_df.head()[['LDL_measured', 'Friedewald', 'Martin', 'Sampson', 'BQ-Novel']].round(2))

    print("\n" + "=" * 80)
    print("PREVIEW: TEST SET (First 5 lowest LDL)")
    print("=" * 80)
    print(test_df.head()[['LDL_measured', 'Friedewald', 'Martin', 'Sampson', 'BQ-Novel']].round(2))

    print("\n" + "=" * 80)
    print("PREVIEW: VALIDATION SET (First 5 lowest LDL)")
    print("=" * 80)
    print(val_df.head()[['LDL_measured', 'Friedewald', 'Martin', 'Sampson', 'BQ-Novel']].round(2))

    print("\n" + "=" * 80)
    print("✅ COMPLETE - All datasets saved with predictions!")
    print("=" * 80)


if __name__ == "__main__":
    main()