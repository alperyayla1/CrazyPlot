import pandas as pd
import numpy as np
import os
import warnings

warnings.filterwarnings('ignore')


class MasterDataCleaner:
    """
    Master data cleaner implementing ALL Nature article criteria:
    - Initial NaN removal (all lipids NaN)
    - ALL criteria applied to original data simultaneously
    """

    def __init__(self):
        # Nature article thresholds (mg/dL)
        self.TC_MIN, self.TC_MAX = 67.67, 773.4
        self.HDL_MIN, self.HDL_MAX = 15.47, 193.35
        self.LDL_MIN, self.LDL_MAX = 19.34, 580.05

        # CRMLN error margins
        self.TC_ERROR = 0.089  # ±8.9%
        self.HDL_ERROR = 0.13  # ±13%
        self.LDL_ERROR = 0.12  # ±12%

        # Exclusion tracking
        self.exclusion_tracker = {
            'initial_count': 0,
            'nan_removal': 0,
            'tg_above_800': 0,
            'tc_range': 0,
            'hdl_range': 0,
            'ldl_range': 0,
            'tc_hdl_impossible': 0,
            'tc_ldl_impossible': 0,
            'crmln_violation': 0,
            'total_excluded': 0,
            'final_count': 0
        }

        self.source_stats = {
            'LURIC': {'initial': 0, 'excluded': 0, 'final': 0},
            'Hollstein_Before': {'initial': 0, 'excluded': 0, 'final': 0},
            'Hollstein_After': {'initial': 0, 'excluded': 0, 'final': 0},
            'PCSK9i': {'initial': 0, 'excluded': 0, 'final': 0}
        }

    def load_raw_data(self, input_file):
        """Load raw data from DataDrobnik.xlsx"""
        print(f"\n{'=' * 80}")
        print("📂 LOADING RAW DATA FROM DATADROBNIK.XLSX")
        print(f"{'=' * 80}")

        input_file = input_file.replace('\\', '/')
        all_sheets = pd.read_excel(input_file, sheet_name=None)
        extracted_data = []

        # Process LURIC
        if 'LURIC ' in all_sheets:
            luric_df = all_sheets['LURIC ']
            luric_df = luric_df.dropna(subset=['ID', 'ech', 'ldlch', 'hdlch', 'etg'])
            self.source_stats['LURIC']['initial'] = len(luric_df)

            for _, row in luric_df.iterrows():
                patient_data = {
                    'Source': 'LURIC',
                    'Patient_ID': f"LURIC_{row['ID']}",
                    'TC': row['ech'],
                    'LDL_measured': row['ldlch'],
                    'HDL': row['hdlch'],
                    'TG': row['etg']
                }
                extracted_data.append(patient_data)

        # Process Hollstein
        if 'Hollstein' in all_sheets:
            hollstein_df = all_sheets['Hollstein']
            hollstein_df = hollstein_df.dropna(
                subset=['ID', 'Chol_A', 'LDLCh_A', 'HDLCh_A', 'Trig_A', 'Chol_P', 'LDLCh_P', 'HDLCh_P', 'Trig_P'])
            self.source_stats['Hollstein_Before']['initial'] = len(hollstein_df)
            self.source_stats['Hollstein_After']['initial'] = len(hollstein_df)

            for _, row in hollstein_df.iterrows():
                # Before
                patient_data_before = {
                    'Source': 'Hollstein_Before',
                    'Patient_ID': f"Hollstein_{str(row['ID']).strip()}_Before",
                    'TC': row['Chol_A'],
                    'LDL_measured': row['LDLCh_A'],
                    'HDL': row['HDLCh_A'],
                    'TG': row['Trig_A']
                }
                extracted_data.append(patient_data_before)

                # After
                patient_data_after = {
                    'Source': 'Hollstein_After',
                    'Patient_ID': f"Hollstein_{str(row['ID']).strip()}_After",
                    'TC': row['Chol_P'],
                    'LDL_measured': row['LDLCh_P'],
                    'HDL': row['HDLCh_P'],
                    'TG': row['Trig_P']
                }
                extracted_data.append(patient_data_after)

        # Process PCSK9i
        if 'PCSK9i study' in all_sheets:
            pcsk9_df = all_sheets['PCSK9i study']
            pcsk9_data = pcsk9_df.iloc[3:].copy()

            expected_cols = ['Sample', 'Box', 'Well', 'SCHOL', 'STRI', 'SLPA', 'SAPOA1', 'SAPOB',
                             'SAPOE', 'VCH', 'VTG', 'LCH', 'LTG', 'LAPOB', 'HCH']
            num_cols = min(len(expected_cols), pcsk9_data.shape[1])
            pcsk9_data.columns = expected_cols[:num_cols]
            pcsk9_data = pcsk9_data.reset_index(drop=True)

            for col in ['SCHOL', 'STRI', 'LCH', 'HCH']:
                if col in pcsk9_data.columns:
                    pcsk9_data[col] = pcsk9_data[col].astype(str).str.replace(',', '.', regex=False)
                    pcsk9_data[col] = pd.to_numeric(pcsk9_data[col], errors='coerce')

            pcsk9_data = pcsk9_data.dropna(subset=['Sample', 'SCHOL', 'STRI', 'LCH', 'HCH'])
            self.source_stats['PCSK9i']['initial'] = len(pcsk9_data)

            for idx, row in pcsk9_data.iterrows():
                patient_data = {
                    'Source': 'PCSK9i',
                    'Patient_ID': f"PCSK9i_{row.get('Sample', idx)}",
                    'TC': row.get('SCHOL', np.nan),
                    'LDL_measured': row.get('LCH', np.nan),
                    'HDL': row.get('HCH', np.nan),
                    'TG': row.get('STRI', np.nan)
                }
                extracted_data.append(patient_data)

        df = pd.DataFrame(extracted_data)
        self.exclusion_tracker['initial_count'] = len(df)

        print(f"Initial records loaded: {len(df)}")
        for source, stats in self.source_stats.items():
            if stats['initial'] > 0:
                print(f"  {source}: {stats['initial']}")

        return df

    def clean_data(self, df):
        """Apply all cleaning criteria to original data"""
        print(f"\n{'=' * 80}")
        print("🧹 APPLYING ALL CLEANING CRITERIA TO ORIGINAL DATA")
        print(f"{'=' * 80}")

        original_df = df.copy()

        # ============ INITIAL: NaN Removal ============
        print(f"\n{'─' * 80}")
        print("INITIAL: Remove rows where ALL lipid values are NaN")
        print(f"{'─' * 80}")

        value_cols = ['TC', 'LDL_measured', 'HDL', 'TG']
        nan_mask = original_df[value_cols].isna().all(axis=1)
        nan_removed = nan_mask.sum()

        print(f"Rows with all NaN: {nan_removed}")
        working_df = original_df[~nan_mask].copy()
        self.exclusion_tracker['nan_removal'] = nan_removed

        print(f"\nWorking with {len(working_df)} records after NaN removal")
        print(f"{'─' * 80}")

        # ============ CHECK ALL CRITERIA ON WORKING DATA ============
        print(f"\n{'─' * 80}")
        print("CHECKING ALL EXCLUSION CRITERIA (independent counts)")
        print(f"{'─' * 80}\n")

        # TG > 800
        tg_mask = working_df['TG'] > 800
        tg_count = tg_mask.sum()
        print(f"TG > 800 mg/dL:                                      {tg_count:>6}")
        self.exclusion_tracker['tg_above_800'] = tg_count

        # TC range
        tc_range_mask = (working_df['TC'] < self.TC_MIN) | (working_df['TC'] > self.TC_MAX)
        tc_count = tc_range_mask.sum()
        print(f"TC out of range [{self.TC_MIN:.1f}-{self.TC_MAX:.1f}]:        {tc_count:>6}")
        self.exclusion_tracker['tc_range'] = tc_count

        # HDL range
        hdl_range_mask = (working_df['HDL'] < self.HDL_MIN) | (working_df['HDL'] > self.HDL_MAX)
        hdl_count = hdl_range_mask.sum()
        print(f"HDL out of range [{self.HDL_MIN:.1f}-{self.HDL_MAX:.1f}]:      {hdl_count:>6}")
        self.exclusion_tracker['hdl_range'] = hdl_count

        # LDL range
        ldl_range_mask = (working_df['LDL_measured'] < self.LDL_MIN) | (working_df['LDL_measured'] > self.LDL_MAX)
        ldl_count = ldl_range_mask.sum()
        print(f"LDL out of range [{self.LDL_MIN:.1f}-{self.LDL_MAX:.1f}]:      {ldl_count:>6}")
        self.exclusion_tracker['ldl_range'] = ldl_count

        # TC < HDL
        tc_hdl_mask = working_df['TC'] < working_df['HDL']
        tc_hdl_count = tc_hdl_mask.sum()
        print(f"TC < HDL (impossible):                               {tc_hdl_count:>6}")
        self.exclusion_tracker['tc_hdl_impossible'] = tc_hdl_count

        # TC < LDL
        tc_ldl_mask = working_df['TC'] < working_df['LDL_measured']
        tc_ldl_count = tc_ldl_mask.sum()
        print(f"TC < LDL (impossible):                               {tc_ldl_count:>6}")
        self.exclusion_tracker['tc_ldl_impossible'] = tc_ldl_count

        # CRMLN violation
        crmln_mask = pd.Series(False, index=working_df.index)
        for idx, row in working_df.iterrows():
            tc, ldl, hdl = row['TC'], row['LDL_measured'], row['HDL']
            if pd.notna(tc) and pd.notna(ldl) and pd.notna(hdl):
                max_error = tc * self.TC_ERROR + ldl * self.LDL_ERROR + hdl * self.HDL_ERROR
                if (ldl + hdl) > (tc + max_error):
                    crmln_mask[idx] = True

        crmln_count = crmln_mask.sum()
        print(f"CRMLN violation (LDL+HDL > TC+error):                {crmln_count:>6}")
        self.exclusion_tracker['crmln_violation'] = crmln_count

        # ============ COMBINE ALL EXCLUSIONS ============
        print(f"\n{'─' * 80}")
        print("COMBINED EXCLUSION")
        print(f"{'─' * 80}")

        combined_mask = tg_mask | tc_range_mask | hdl_range_mask | ldl_range_mask | tc_hdl_mask | tc_ldl_mask | crmln_mask
        total_excluded = combined_mask.sum()

        individual_sum = tg_count + tc_count + hdl_count + ldl_count + tc_hdl_count + tc_ldl_count + crmln_count

        print(f"\nIndividual criterion sum: {individual_sum}")
        print(f"Actual unique exclusions: {total_excluded}")
        print(f"Overlapping violations:   {individual_sum - total_excluded}")

        # Apply combined exclusion
        clean_df = working_df[~combined_mask].copy()

        self.exclusion_tracker['total_excluded'] = total_excluded
        self.exclusion_tracker['final_count'] = len(clean_df)

        # Update source stats
        for source in clean_df['Source'].unique():
            self.source_stats[source]['final'] = (clean_df['Source'] == source).sum()
            self.source_stats[source]['excluded'] = (
                    self.source_stats[source]['initial'] - self.source_stats[source]['final']
            )

        return clean_df

    def print_summary(self):
        """Print comprehensive cleaning summary"""
        print(f"\n{'=' * 80}")
        print("📊 CLEANING SUMMARY")
        print(f"{'=' * 80}\n")

        initial = self.exclusion_tracker['initial_count']
        final = self.exclusion_tracker['final_count']
        total_excluded = self.exclusion_tracker['total_excluded']
        nan_removed = self.exclusion_tracker['nan_removal']

        print(f"Initial records:                               {initial:>6}")
        print(f"{'─' * 60}")
        print(f"  NaN removal (all lipids NaN):                {nan_removed:>6}")
        print(f"\n  Individual criterion violations:")
        print(f"    • TG > 800 mg/dL:                          {self.exclusion_tracker['tg_above_800']:>6}")
        print(f"    • TC out of range:                         {self.exclusion_tracker['tc_range']:>6}")
        print(f"    • HDL out of range:                        {self.exclusion_tracker['hdl_range']:>6}")
        print(f"    • LDL out of range:                        {self.exclusion_tracker['ldl_range']:>6}")
        print(f"    • TC < HDL (impossible):                   {self.exclusion_tracker['tc_hdl_impossible']:>6}")
        print(f"    • TC < LDL (impossible):                   {self.exclusion_tracker['tc_ldl_impossible']:>6}")
        print(f"    • CRMLN violation:                         {self.exclusion_tracker['crmln_violation']:>6}")
        print(f"\n  Total unique records excluded:               {total_excluded:>6}")
        print(f"{'─' * 60}")
        print(f"Final clean records:                           {final:>6} ({100 * final / initial:.2f}%)")

        print(f"\n{'=' * 80}")
        print("BY SOURCE BREAKDOWN")
        print(f"{'=' * 80}\n")

        for source, stats in self.source_stats.items():
            if stats['initial'] > 0:
                print(f"{source}:")
                print(f"  Initial:  {stats['initial']:>6}")
                print(f"  Excluded: {stats['excluded']:>6}")
                print(f"  Final:    {stats['final']:>6} ({100 * stats['final'] / stats['initial']:.1f}%)")
                print()

    def save_clean_data(self, clean_df, output_dir):
        """Save cleaned data to new directory"""
        os.makedirs(output_dir, exist_ok=True)

        output_path = os.path.join(output_dir, 'CleanedDataDrobnik.xlsx')
        clean_df.to_excel(output_path, index=False)

        print(f"\n{'=' * 80}")
        print(f"✅ CLEAN DATA SAVED")
        print(f"{'=' * 80}")
        print(f"Output file: {output_path}")
        print(f"Total records: {len(clean_df)}")
        print(f"Columns: {list(clean_df.columns)}")
        print(f"{'=' * 80}\n")

        return output_path


def main():
    # Input file (original DataDrobnik.xlsx)
    input_file = "C:/Users/alper/OneDrive/Masaüstü/MethodComparison/BetaQuantification/Datasets/DataDrobnik.xlsx"

    # Output directory (NEW folder for cleaned data)
    output_dir = "C:/Users/alper/OneDrive/Masaüstü/MethodComparison/BetaQuantification/Datasets/CleanedDatasets"

    print("=" * 80)
    print(" 🧹 MASTER DATA CLEANER")
    print(" All Criteria Applied to Original Data Simultaneously")
    print("=" * 80)

    # Initialize cleaner
    cleaner = MasterDataCleaner()

    # Load raw data
    df = cleaner.load_raw_data(input_file)

    # Clean data
    clean_df = cleaner.clean_data(df)

    # Print summary
    cleaner.print_summary()

    # Save cleaned data
    output_path = cleaner.save_clean_data(clean_df, output_dir)

    print(f"\n{'=' * 80}")
    print("✅ MASTER CLEANING COMPLETE!")
    print(f"{'=' * 80}")
    print(f"\nUse this cleaned file for all subsequent analyses:")
    print(f"  {output_path}")
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()