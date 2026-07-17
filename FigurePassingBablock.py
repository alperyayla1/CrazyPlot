import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import differential_evolution, basinhopping
import os
import warnings

warnings.filterwarnings('ignore')

INPUT_FILE = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\CompactFilteredBQDataset.xlsx"
SAVE_PATH  = r"C:\Users\alper\OneDrive\Masaüstü\MethodComparison\BetaQuantification\Datasets\Predictions"

COLUMN_RENAME = {
    'Total_Cholesterol': 'TC',
    'LDL_C':             'LDL_measured',
    'HDL_C':             'HDL',
    'Triglycerides':     'TG',
}


def passing_bablok_slope(x, y, max_pairs=500):
    """PB slope — sadece raporlama için."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = len(x)
    if n > max_pairs:
        rng = np.random.default_rng(333)
        idx = rng.choice(n, size=max_pairs, replace=False)
        x, y = x[idx], y[idx]
        n = max_pairs
    slopes = []
    for i in range(n):
        for j in range(i + 1, n):
            dx = x[j] - x[i]
            if abs(dx) > 1e-10:
                slopes.append((y[j] - y[i]) / dx)
    if not slopes:
        return 1.0
    slopes = np.array(slopes)
    slopes = slopes[slopes > 0]
    return float(np.median(slopes)) if len(slopes) > 0 else 1.0


def slope_proxy(y_true, y_pred):
    """OLS slope proxy for PB slope — O(n)."""
    cov = np.cov(y_true, y_pred)
    var = np.var(y_true)
    if var < 1e-10:
        return 1.0
    return float(cov[0, 1] / var)


def intercept_proxy(y_true, y_pred):
    """OLS intercept proxy for PB intercept — O(n)."""
    sp = slope_proxy(y_true, y_pred)
    return float(np.mean(y_pred) - sp * np.mean(y_true))


class ParametricOptimizationLDL:
    def __init__(self):
        self.parametric_best_params  = None
        self.parametric_best_version = None

    def load_and_split_data(self, filepath):
        df = pd.read_excel(filepath)
        df = df.rename(columns=COLUMN_RENAME)
        required = ['TC', 'HDL', 'TG', 'LDL_measured']
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Eksik kolonlar: {missing}  |  Mevcut: {list(df.columns)}")
        df = df.dropna(subset=required)

        print(f"\n{'=' * 60}")
        print("VERİ YÜKLEME (filtreleme yok — zaten temiz veri)")
        print(f"{'=' * 60}")
        print(f"Toplam örnek : {len(df)}")

        train_dfs, test_dfs, val_dfs = [], [], []
        if 'Source' in df.columns and df['Source'].notna().any():
            print(f"\nKaynak bazlı split (60/20/20):")
            for source in df['Source'].unique():
                sdf = df[df['Source'] == source].copy()
                if len(sdf) < 5:
                    train_dfs.append(sdf); continue
                tr, tmp = train_test_split(sdf, test_size=0.4, random_state=333)
                te, va  = train_test_split(tmp, test_size=0.5, random_state=333)
                train_dfs.append(tr); test_dfs.append(te); val_dfs.append(va)
                print(f"  {source}: Train={len(tr)}, Test={len(te)}, Val={len(va)}")
        else:
            tr, tmp = train_test_split(df, test_size=0.4, random_state=333)
            te, va  = train_test_split(tmp, test_size=0.5, random_state=333)
            train_dfs.append(tr); test_dfs.append(te); val_dfs.append(va)

        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df  = pd.concat(test_dfs,  ignore_index=True)
        val_df   = pd.concat(val_dfs,   ignore_index=True)
        total = len(train_df) + len(test_df) + len(val_df)
        print(f"Toplam: Train={len(train_df)} ({100*len(train_df)/total:.0f}%)  "
              f"Test={len(test_df)} ({100*len(test_df)/total:.0f}%)  "
              f"Val={len(val_df)} ({100*len(val_df)/total:.0f}%)")
        return train_df, test_df, val_df

    # ── Formüller ─────────────────────────────────────────────────────────────
    def friedewald_formula(self, TC, HDL, TG):
        return TC - HDL - TG / 5.0

    def sampson_formula(self, TC, HDL, TG):
        return (TC/0.948 - HDL/0.971
                - (TG/8.56 + TG*(TC-HDL)/2140 - TG**2/16100) - 9.44)

    def bq_novel_formula(self, TC, HDL, TG):
        return (1.211*TC - 1.283*HDL - 0.053*TG
                - 0.029*np.sqrt(np.maximum(TG, 0))*TC
                + 0.001*HDL*TC + 0.002*TG*HDL - 2.764)

    def extended_martin_formula(self, TC, HDL, TG):
        martin_data = self._martin_table()
        result = np.zeros(len(TC))
        for i in range(len(TC)):
            result[i] = TC[i] - HDL[i] - TG[i] / self._martin_constant(martin_data, TG[i], TC[i]-HDL[i])
        return result

    def parametric_formula_v1(self, TC, HDL, TG, params):
        p0,p1,p2,p3,p4,p5,p6 = params
        try:
            r = p0*TC + p1*HDL + p2*(np.power(np.maximum(TG,1e-10),p3/2)*np.power(np.maximum(np.abs(TC),1e-10),p4))/max(abs(p5),1e-10) + p6
            return np.where(np.isfinite(r), r, 1e10)
        except: return np.full_like(TC, 1e10, dtype=float)

    def parametric_formula_v2(self, TC, HDL, TG, params):
        p0,p1,p2,p3,p4,p5,p6,p7,p8 = params
        try:
            r = (p0*np.power(np.maximum(np.abs(TC),1e-10),p1)
                 + p2*np.power(np.maximum(np.abs(HDL),1e-10),p3)
                 + p4*(np.power(np.maximum(TG,1e-10),p5)*np.power(np.maximum(np.abs(TC),1e-10),p6))/max(abs(p7),1e-10)
                 + p8)
            return np.where(np.isfinite(r), r, 1e10)
        except: return np.full_like(TC, 1e10, dtype=float)

    def parametric_formula_v3(self, TC, HDL, TG, params):
        p0,p1,p2,p3,p4,p5,p6 = params
        try:
            r = (p0*TC + p1*HDL + p2*TG
                 + p3*np.sqrt(np.maximum(TG,1e-10))*TC
                 + p4*HDL*TC + p5*TG*HDL + p6)
            return np.where(np.isfinite(r), r, 1e10)
        except: return np.full_like(TC, 1e10, dtype=float)

    def _predict(self, df, params, version):
        TC=df['TC'].values; HDL=df['HDL'].values; TG=df['TG'].values
        if version==1: return self.parametric_formula_v1(TC,HDL,TG,params)
        if version==2: return self.parametric_formula_v2(TC,HDL,TG,params)
        if version==3: return self.parametric_formula_v3(TC,HDL,TG,params)

    # ── Objective: MAE + low-LDL + PB proxy slope penaltisi ──────────────────
    def objective_function(self, params, TC, HDL, TG, y_true, version, pb_weight=0.45):
        params = np.round(params, 3)
        if version==1:   yp = self.parametric_formula_v1(TC,HDL,TG,params)
        elif version==2: yp = self.parametric_formula_v2(TC,HDL,TG,params)
        elif version==3: yp = self.parametric_formula_v3(TC,HDL,TG,params)
        else: return 1e10
        if np.any(~np.isfinite(yp)): return 1e10

        # ── 1. Genel MAE ──────────────────────────────────────────────────────
        mae = np.mean(np.abs(y_true - yp))

        # ── 2. Düşük LDL odağı (<70) ─────────────────────────────────────────
        low = y_true < 70
        if low.sum() > 0:
            mae_low = np.mean(np.abs(y_true[low] - yp[low]))
            mae = 0.65*mae + 0.35*mae_low

        # ── 3. PB proxy: slope → 1, intercept → 0 ────────────────────────────
        sp     = slope_proxy(y_true, yp)
        ip     = intercept_proxy(y_true, yp)
        # slope sapması: LDL range ~400 mg/dL, 0.1 slope → ~40 mg/dL sistematik hata
        slope_pen     = abs(sp - 1.0) * 20.0
        # intercept sapması: 5 mg/dL sapma → penalty 1.0
        intercept_pen = abs(ip) / 5.0

        pb_pen = slope_pen + intercept_pen

        # ── 4. TG gruplarında eşit hata (yüksek TG'de sapma cezası) ─────────
        tg_groups = [(0, 150), (150, 400), (400, 999)]
        tg_maes   = []
        for lo, hi in tg_groups:
            mask = (TG >= lo) & (TG < hi)
            if mask.sum() > 5:
                tg_maes.append(np.mean(np.abs(y_true[mask] - yp[mask])))
        tg_consistency = np.std(tg_maes) if len(tg_maes) > 1 else 0.0

        # ── 5. L2 regularizasyon ─────────────────────────────────────────────
        l2 = 0.0001 * np.sum(params**2)

        # ── Toplam objective ──────────────────────────────────────────────────
        # mae_weight + pb_weight + tg_weight = 1.0
        mae_weight = 1 - pb_weight - 0.10
        return mae_weight*mae + pb_weight*pb_pen + 0.10*tg_consistency + l2

    def train(self, train_df, version=3):
        TC=train_df['TC'].values; HDL=train_df['HDL'].values
        TG=train_df['TG'].values; y=train_df['LDL_measured'].values

        print(f"\n{'=' * 70}")
        print(f"PARAMETRİK OPTİMİZASYON — V{version}")
        print(f"Objective: MAE(w=0.45) + PB slope+intercept(w=0.45) + TG consistency(w=0.10)")
        print(f"{'=' * 70}")

        if version==1:
            bounds=[(-5,5),(-5,5),(-1000,1000),(0.1,3),(0.1,3),(1,1000),(-100,100)]
        elif version==2:
            bounds=[(-10,10),(0.1,3),(-10,10),(0.1,3),(-1000,1000),(0.1,3),(0.1,3),(1,1000),(-100,100)]
        elif version==3:
            bounds=[(0.5,2.0),(-2.0,-0.5),(-0.2,0.2),(-0.1,0.1),(-0.01,0.01),(-0.01,0.01),(-50,50)]

        print(f"Eğitim örnekleri: {len(y)}")
        print(f"Differential Evolution çalışıyor...  (maxiter=500, popsize=20)")

        res_de = differential_evolution(
            self.objective_function, bounds,
            args=(TC, HDL, TG, y, version),
            maxiter=500, popsize=20, seed=333,
            disp=True, atol=0.005, tol=0.005,
            workers=1, polish=True
        )
        best_params = np.round(res_de.x, 3)
        print(f"  DE tamamlandı: loss={res_de.fun:.5f}")

        print(f"Basin Hopping çalışıyor...  (niter=80)")
        res_bh = basinhopping(
            self.objective_function, best_params.copy(),
            minimizer_kwargs={'method':'L-BFGS-B','bounds':bounds,
                              'args':(TC,HDL,TG,y,version)},
            niter=80, seed=333
        )
        params_bh = np.round(res_bh.x, 3)

        if res_bh.fun < res_de.fun:
            best_params = params_bh
            print(f"  BH seçildi: loss={res_bh.fun:.5f}")
        else:
            print(f"  DE korundu: loss={res_de.fun:.5f}")

        yp   = self._predict(train_df, best_params, version)
        mae  = mean_absolute_error(y, yp)
        sp   = slope_proxy(y, yp)
        ip   = intercept_proxy(y, yp)
        print(f"  Train MAE     : {mae:.4f} mg/dL")
        print(f"  Slope proxy   : {sp:.4f}  (ideal=1.000)")
        print(f"  Intercept proxy: {ip:.4f} mg/dL  (ideal=0.000)")

        return best_params, min(res_de.fun, res_bh.fun)

    def add_predictions(self, df):
        TC=df['TC'].values; HDL=df['HDL'].values; TG=df['TG'].values
        df = df.copy()
        df['Friedewald'] = self.friedewald_formula(TC,HDL,TG)
        df['Martin']     = self.extended_martin_formula(TC,HDL,TG)
        df['Sampson']    = self.sampson_formula(TC,HDL,TG)
        df['BQ-Novel']   = self.bq_novel_formula(TC,HDL,TG)
        if self.parametric_best_params is not None:
            df[f'BQ_Parametric_V{self.parametric_best_version}'] = \
                self._predict(df, self.parametric_best_params, self.parametric_best_version)
        return df

    def save_all(self, train_df, test_df, val_df, save_path):
        os.makedirs(save_path, exist_ok=True)
        for name, df in [('train',train_df),('test',test_df),('val',val_df)]:
            df = df.sort_values('LDL_measured').reset_index(drop=True)
            path = os.path.join(save_path, f'{name}_with_predictions.xlsx')
            df.to_excel(path, index=False)
            print(f"  ✓ {path}  ({len(df)} satır)")
        all_df = pd.concat([train_df,test_df,val_df],ignore_index=True)
        all_df = all_df.sort_values('LDL_measured').reset_index(drop=True)
        all_df.to_excel(os.path.join(save_path,'all_data_with_predictions.xlsx'),index=False)
        print(f"  ✓ all_data_with_predictions.xlsx  ({len(all_df)} satır)")

    def evaluate(self, df, label=""):
        y_true = df['LDL_measured'].values
        cols   = [c for c in ['Friedewald','Martin','Sampson','BQ-Novel',
                               f'BQ_Parametric_V{self.parametric_best_version}']
                  if c in df.columns]
        print(f"\n{'─'*72}")
        print(f"{'Formül':<30} {'MAE':>8} {'RMSE':>8} {'R²':>8} {'PB slope':>10}")
        print(f"{'─'*72}")
        for col in cols:
            yp    = df[col].values
            valid = np.isfinite(yp)
            if valid.sum()==0: continue
            mae   = mean_absolute_error(y_true[valid], yp[valid])
            rmse  = np.sqrt(mean_squared_error(y_true[valid], yp[valid]))
            r2    = r2_score(y_true[valid], yp[valid])
            slope = passing_bablok_slope(y_true[valid], yp[valid])
            print(f"{col:<30} {mae:>8.3f} {rmse:>8.3f} {r2:>8.4f} {slope:>10.4f}")

    def _martin_table(self):
        return np.array([
            [0,99,129,159,189,219,220],
            [49,3.5,3.4,3.3,3.3,3.2,3.1],[56,4.0,3.9,3.7,3.6,3.6,3.4],
            [61,4.3,4.1,4.0,3.9,3.8,3.6],[66,4.5,4.3,4.1,4.0,3.9,3.9],
            [71,4.7,4.4,4.3,4.2,4.1,3.9],[75,4.8,4.6,4.4,4.2,4.2,4.1],
            [79,4.9,4.6,4.5,4.3,4.3,4.2],[83,5.0,4.8,4.6,4.4,4.3,4.2],
            [87,5.1,4.8,4.6,4.5,4.4,4.3],[92,5.2,4.9,4.7,4.6,4.4,4.3],
            [96,5.3,5.0,4.8,4.7,4.5,4.4],[100,5.4,5.1,4.8,4.7,4.5,4.3],
            [105,5.5,5.2,5.0,4.7,4.6,4.5],[110,5.6,5.3,5.0,4.8,4.6,4.5],
            [115,5.7,5.4,5.1,4.9,4.7,4.5],[120,5.8,5.5,5.2,5.0,4.8,4.6],
            [126,6.0,5.5,5.3,5.0,4.8,4.6],[132,6.1,5.7,5.3,5.1,4.9,4.7],
            [138,6.2,5.8,5.4,5.2,5.0,4.7],[146,6.3,5.9,5.6,5.3,5.0,4.8],
            [154,6.5,6.0,5.7,5.4,5.1,4.8],[163,6.7,6.2,5.8,5.4,5.2,4.9],
            [173,6.8,6.3,5.9,5.5,5.3,5.0],[185,7.0,6.5,6.0,5.7,5.4,5.1],
            [201,7.3,6.7,6.2,5.8,5.5,5.2],[220,7.6,6.9,6.4,6.0,5.6,5.3],
            [247,8.0,7.2,6.6,6.2,5.9,5.4],[292,8.5,7.6,7.0,6.5,6.1,5.6],
            [399,9.5,8.3,7.5,7.0,6.5,5.9],[409,10.4,8.7,7.9,7.3,6.7,6.1],
            [800,15.6,13.0,10.7,8.7,8.0,6.7]
        ])

    def _martin_constant(self, martin_data, tg, non_hdl):
        tg_vals      = martin_data[1:, 0]
        non_hdl_vals = martin_data[0, 1:]
        row = len(tg_vals) - 1
        for i, t in enumerate(tg_vals):
            if tg <= t: row = i; break
        col = len(non_hdl_vals) - 1
        for i, n in enumerate(non_hdl_vals):
            if non_hdl <= n: col = i; break
        return martin_data[row+1, col+1]


def main():
    print("=" * 70)
    print("PARAMETRİK OPTİMİZASYON — CompactFilteredBQDataset")
    print("Objective: MAE + low-LDL + PB proxy slope")
    print("PB slope gerçek hesabı sadece final raporda")
    print("=" * 70)

    trainer = ParametricOptimizationLDL()
    train_df, test_df, val_df = trainer.load_and_split_data(INPUT_FILE)

    all_results = {}
    for version in [1, 2, 3]:
        params, loss = trainer.train(train_df, version=version)
        if params is not None:
            yp       = trainer._predict(test_df, params, version)
            test_mae = mean_absolute_error(test_df['LDL_measured'].values, yp)
            test_pb  = passing_bablok_slope(test_df['LDL_measured'].values, yp)
            all_results[version] = {'params': params, 'test_mae': test_mae, 'test_pb': test_pb}
            print(f"  V{version}: TEST MAE={test_mae:.4f}  PB slope={test_pb:.4f}")

    best_version = min(all_results, key=lambda v: all_results[v]['test_mae'])
    trainer.parametric_best_params  = all_results[best_version]['params']
    trainer.parametric_best_version = best_version

    print(f"\n>>> Seçilen versiyon: V{best_version}")
    print(f"    Parametreler: {trainer.parametric_best_params}")

    train_df = trainer.add_predictions(train_df)
    test_df  = trainer.add_predictions(test_df)
    val_df   = trainer.add_predictions(val_df)

    print("\n=== TEST SETİ ===")
    trainer.evaluate(test_df)

    print("\nKaydediliyor...")
    trainer.save_all(train_df, test_df, val_df, SAVE_PATH)
    print("\n✓ Tamamlandı.")


if __name__ == "__main__":
    main()