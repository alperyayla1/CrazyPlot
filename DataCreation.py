import pandas as pd
import numpy as np


def extract_cholesterol_data_multisheet(input_file, output_file, tg_threshold=800):
    input_file = input_file.replace('\\', '/')
    all_sheets = pd.read_excel(input_file, sheet_name=None)
    extracted_data = []

    exclusion_stats = {
        'LURIC':            {'initial': 0, 'tg_excluded': 0, 'tc_range': 0, 'hdl_range': 0, 'ldl_range': 0, 'crmln_invalid': 0, 'final': 0},
        'Hollstein_Before': {'initial': 0, 'tg_excluded': 0, 'tc_range': 0, 'hdl_range': 0, 'ldl_range': 0, 'crmln_invalid': 0, 'final': 0},
        'Hollstein_After':  {'initial': 0, 'tg_excluded': 0, 'tc_range': 0, 'hdl_range': 0, 'ldl_range': 0, 'crmln_invalid': 0, 'final': 0},
        'PCSK9i':           {'initial': 0, 'tg_excluded': 0, 'tc_range': 0, 'hdl_range': 0, 'ldl_range': 0, 'crmln_invalid': 0, 'final': 0},
    }

    CHOL_CONVERSION = 38.67
    TC_MIN  = 1.75 * CHOL_CONVERSION
    TC_MAX  = 20   * CHOL_CONVERSION
    HDL_MIN = 0.4  * CHOL_CONVERSION
    HDL_MAX = 5    * CHOL_CONVERSION
    LDL_MIN = 0.5  * CHOL_CONVERSION
    LDL_MAX = 15   * CHOL_CONVERSION

    TC_ERROR  = 0.089
    HDL_ERROR = 0.13
    LDL_ERROR = 0.12

    def validate_row(tc, ldl, hdl, source_key):
        if pd.notna(tc):
            if tc < TC_MIN or tc > TC_MAX or (pd.notna(hdl) and tc < hdl):
                exclusion_stats[source_key]['tc_range'] += 1
                return False
        if pd.notna(hdl):
            if hdl < HDL_MIN or hdl > HDL_MAX:
                exclusion_stats[source_key]['hdl_range'] += 1
                return False
        if pd.notna(ldl):
            if ldl < LDL_MIN or ldl > LDL_MAX:
                exclusion_stats[source_key]['ldl_range'] += 1
                return False
        if pd.notna(tc) and pd.notna(ldl) and pd.notna(hdl):
            tc_upper  = tc  * (1 + TC_ERROR)
            ldl_lower = ldl * (1 - LDL_ERROR)
            hdl_lower = hdl * (1 - HDL_ERROR)
            if (ldl_lower + hdl_lower) > tc_upper:
                exclusion_stats[source_key]['crmln_invalid'] += 1
                return False
        return True

    # LURIC
    if 'LURIC ' in all_sheets:
        luric_df = all_sheets['LURIC ']
        exclusion_stats['LURIC']['initial'] = len(luric_df)
        luric_filtered = luric_df[luric_df['etg'] <= tg_threshold].copy()
        exclusion_stats['LURIC']['tg_excluded'] = len(luric_df) - len(luric_filtered)
        for _, row in luric_filtered.iterrows():
            tc, ldl, hdl, tg = row['ech'], row['ldlch'], row['hdlch'], row['etg']
            if validate_row(tc, ldl, hdl, 'LURIC'):
                extracted_data.append({'Source': 'LURIC', 'Patient_ID': f"LURIC_{row['ID']}",
                    'Total_Cholesterol': tc, 'LDL_C': ldl, 'HDL_C': hdl, 'Triglycerides': tg})
                exclusion_stats['LURIC']['final'] += 1

    # Hollstein
    if 'Hollstein' in all_sheets:
        hollstein_df = all_sheets['Hollstein']
        exclusion_stats['Hollstein_Before']['initial'] = len(hollstein_df)
        exclusion_stats['Hollstein_After']['initial']  = len(hollstein_df)
        hollstein_filtered = hollstein_df[hollstein_df['Trig_A'] <= tg_threshold].copy()
        tg_ex = len(hollstein_df) - len(hollstein_filtered)
        exclusion_stats['Hollstein_Before']['tg_excluded'] = tg_ex
        exclusion_stats['Hollstein_After']['tg_excluded']  = tg_ex
        for _, row in hollstein_filtered.iterrows():
            tc_b, ldl_b, hdl_b, tg_b = row['Chol_A'], row['LDLCh_A'], row['HDLCh_A'], row['Trig_A']
            if validate_row(tc_b, ldl_b, hdl_b, 'Hollstein_Before'):
                extracted_data.append({'Source': 'Hollstein_Before',
                    'Patient_ID': f"Hollstein_{str(row['ID']).strip()}_Before",
                    'Total_Cholesterol': tc_b, 'LDL_C': ldl_b, 'HDL_C': hdl_b, 'Triglycerides': tg_b})
                exclusion_stats['Hollstein_Before']['final'] += 1
            tc_a, ldl_a, hdl_a, tg_a = row['Chol_P'], row['LDLCh_P'], row['HDLCh_P'], row['Trig_P']
            if validate_row(tc_a, ldl_a, hdl_a, 'Hollstein_After'):
                extracted_data.append({'Source': 'Hollstein_After',
                    'Patient_ID': f"Hollstein_{str(row['ID']).strip()}_After",
                    'Total_Cholesterol': tc_a, 'LDL_C': ldl_a, 'HDL_C': hdl_a, 'Triglycerides': tg_a})
                exclusion_stats['Hollstein_After']['final'] += 1

    # PCSK9i
    if 'PCSK9i study' in all_sheets:
        pcsk9_df   = all_sheets['PCSK9i study']
        pcsk9_data = pcsk9_df.iloc[3:].copy()
        expected_cols = ['Sample', 'Box', 'Well', 'SCHOL', 'STRI', 'SLPA', 'SAPOA1', 'SAPOB', 'SAPOE',
                         'VCH', 'VTG', 'LCH', 'LTG', 'LAPOB', 'HCH']
        num_cols = min(len(expected_cols), pcsk9_data.shape[1])
        pcsk9_data.columns = expected_cols[:num_cols]
        pcsk9_data = pcsk9_data.reset_index(drop=True)
        for col in ['SCHOL', 'STRI', 'LCH', 'HCH']:
            if col in pcsk9_data.columns:
                pcsk9_data[col] = pcsk9_data[col].astype(str).str.replace(',', '.', regex=False)
                pcsk9_data[col] = pd.to_numeric(pcsk9_data[col], errors='coerce')
        if 'STRI' in pcsk9_data.columns:
            pcsk9_valid = pcsk9_data.dropna(subset=['STRI'])
            exclusion_stats['PCSK9i']['initial'] = len(pcsk9_valid)
            pcsk9_filtered = pcsk9_valid[pcsk9_valid['STRI'] <= tg_threshold].copy()
            exclusion_stats['PCSK9i']['tg_excluded'] = len(pcsk9_valid) - len(pcsk9_filtered)
            for idx, row in pcsk9_filtered.iterrows():
                tc  = row.get('SCHOL', np.nan)
                ldl = row.get('LCH',   np.nan)
                hdl = row.get('HCH',   np.nan)
                tg  = row.get('STRI',  np.nan)
                if validate_row(tc, ldl, hdl, 'PCSK9i'):
                    extracted_data.append({'Source': 'PCSK9i',
                        'Patient_ID': f"PCSK9i_{row.get('Sample', idx)}",
                        'Total_Cholesterol': tc, 'LDL_C': ldl, 'HDL_C': hdl, 'Triglycerides': tg})
                    exclusion_stats['PCSK9i']['final'] += 1

    if not extracted_data:
        print("No data extracted!")
        return None

    result_df = pd.DataFrame(extracted_data)

    # ── DETAYLI RAPOR ─────────────────────────────────────────────────────────
    print(f"\n{'=' * 90}")
    print("DATA EXCLUSION REPORT — Nature Article-Compliant Criteria")
    print(f"{'=' * 90}")
    print(f"Exclusion criteria:")
    print(f"  Stage 0 : TG > {tg_threshold} mg/dL")
    print(f"  Stage 1 : TC out of range [67.7–773.4], HDL [15.5–193.4], LDL [19.3–580.1] mg/dL | TC < HDL")
    print(f"  Stage 2 : CRMLN — (LDL*0.88 + HDL*0.87) > TC*1.089")

    print(f"\n{'─' * 90}")
    print(f"{'Source':<22} {'Initial':>8} {'TG>800':>8} {'TC range':>10} {'HDL range':>10} "
          f"{'LDL range':>10} {'CRMLN':>8} {'Excluded':>10} {'Final':>8} {'Ret%':>6}")
    print(f"{'─' * 90}")

    g = {'initial': 0, 'tg': 0, 'tc': 0, 'hdl': 0, 'ldl': 0, 'crmln': 0, 'excluded': 0, 'final': 0}

    for source, s in exclusion_stats.items():
        if s['initial'] == 0:
            continue
        excluded = s['initial'] - s['final']
        retained = 100 * s['final'] / s['initial']
        print(f"{source:<22} {s['initial']:>8} {s['tg_excluded']:>8} {s['tc_range']:>10} "
              f"{s['hdl_range']:>10} {s['ldl_range']:>10} {s['crmln_invalid']:>8} "
              f"{excluded:>10} {s['final']:>8} {retained:>5.1f}%")
        g['initial']  += s['initial']
        g['tg']       += s['tg_excluded']
        g['tc']       += s['tc_range']
        g['hdl']      += s['hdl_range']
        g['ldl']      += s['ldl_range']
        g['crmln']    += s['crmln_invalid']
        g['excluded'] += excluded
        g['final']    += s['final']

    grand_ret = 100 * g['final'] / g['initial']
    print(f"{'─' * 90}")
    print(f"{'TOTAL':<22} {g['initial']:>8} {g['tg']:>8} {g['tc']:>10} "
          f"{g['hdl']:>10} {g['ldl']:>10} {g['crmln']:>8} "
          f"{g['excluded']:>10} {g['final']:>8} {grand_ret:>5.1f}%")
    print(f"{'=' * 90}")

    print(f"\n{'─' * 90}")
    print("MANUSCRIPT SUMMARY")
    print(f"{'─' * 90}")
    print(
        f"A total of {g['initial']:,} samples were initially available across three datasets "
        f"(LURIC, n={exclusion_stats['LURIC']['initial']:,}; "
        f"Hollstein pre-treatment, n={exclusion_stats['Hollstein_Before']['initial']:,}; "
        f"Hollstein post-treatment, n={exclusion_stats['Hollstein_After']['initial']:,}; "
        f"PCSK9 inhibitor study, n={exclusion_stats['PCSK9i']['initial']:,}). "
        f"After sequential application of exclusion criteria, {g['excluded']:,} samples "
        f"({100*g['excluded']/g['initial']:.1f}%) were removed: {g['tg']:,} with TG > {tg_threshold} mg/dL, "
        f"{g['tc'] + g['hdl'] + g['ldl']:,} with implausible lipid concentrations "
        f"(TC, HDL, or LDL outside physiological range), "
        f"and {g['crmln']:,} failing the CRMLN internal consistency check "
        f"(LDL + HDL irreconcilable with TC given measurement uncertainty). "
        f"The final analytical dataset comprised {g['final']:,} samples "
        f"({grand_ret:.1f}% retention rate)."
    )
    print(f"{'─' * 90}")

    result_df.to_excel(output_file, index=False)
    print(f"\n✓ Saved: {output_file}  ({len(result_df):,} records)")
    return result_df


if __name__ == "__main__":
    input_file  = "C:/Users/alper/OneDrive/Masaüstü/MethodComparison/BetaQuantification/Datasets/DataDrobnik.xlsx"
    output_file = "C:/Users/alper/OneDrive/Masaüstü/MethodComparison/BetaQuantification/Datasets/CompactFilteredBQDataset.xlsx"
    try:
        result = extract_cholesterol_data_multisheet(input_file, output_file, tg_threshold=800)
        if result is not None:
            print(f"\nFinal dataset shape: {result.shape}")
            print("Done!")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()