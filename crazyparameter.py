import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.optimize import differential_evolution, basinhopping
from gplearn.genetic import SymbolicRegressor
from gplearn.functions import make_function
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
    cov = np.cov(y_true, y_pred)
    var = np.var(y_true)
    if var < 1e-10:
        return 1.0
    return float(cov[0, 1] / var)


def intercept_proxy(y_true, y_pred):
    sp = slope_proxy(y_true, y_pred)
    return float(np.mean(y_pred) - sp * np.mean(y_true))


class LDLOptimizer:
    def __init__(self):
        self.bq_novel2_params = None
        self.symbolic_model   = None

    def load_and_split_data(self, filepath):
        df = pd.read_excel(filepath)
        df = df.rename(columns=COLUMN_RENAME)
        required = ['TC', 'HDL', 'TG', 'LDL_measured']
        missing  = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"Eksik: {missing}  |  Mevcut: {list(df.columns)}")
        df = df.dropna(subset=required)

        print(f"\n{'='*60}")
        print("VERİ YÜKLEME")
        print(f"{'='*60}")
        print(f"Toplam: {len(df)}")

        train_dfs, test_dfs, val_dfs = [], [], []
        if 'Source' in df.columns and df['Source'].notna().any():
            for source in df['Source'].unique():
                sdf = df[df['Source'] == source].copy()
                if len(sdf) < 5:
                    train_dfs.append(sdf); continue
                tr, tmp = train_test_split(sdf, test_size=0.4, random_state=333)
                te, va  = train_test_split(tmp, test_size=0.5, random_state=333)
                train_dfs.append(tr); test_dfs.append(te); val_dfs.append(va)
        else:
            tr, tmp = train_test_split(df, test_size=0.4, random_state=333)
            te, va  = train_test_split(tmp, test_size=0.5, random_state=333)
            train_dfs.append(tr); test_dfs.append(te); val_dfs.append(va)

        train_df = pd.concat(train_dfs, ignore_index=True)
        test_df  = pd.concat(test_dfs,  ignore_index=True)
        val_df   = pd.concat(val_dfs,   ignore_index=True)
        total = len(train_df) + len(test_df) + len(val_df)
        print(f"Train={len(train_df)} ({100*len(train_df)/total:.0f}%)  "
              f"Test={len(test_df)} ({100*len(test_df)/total:.0f}%)  "
              f"Val={len(val_df)} ({100*len(val_df)/total:.0f}%)")
        return train_df, test_df, val_df

    # ── Sabit formüller ───────────────────────────────────────────────────────
    def friedewald(self, TC, HDL, TG):
        return TC - HDL - TG / 5.0

    def sampson(self, TC, HDL, TG):
        return (TC/0.948 - HDL/0.971
                - (TG/8.56 + TG*(TC-HDL)/2140 - TG**2/16100) - 9.44)

    def bq_novel(self, TC, HDL, TG):
        return (1.211*TC - 1.283*HDL - 0.053*TG
                - 0.029*np.sqrt(np.maximum(TG, 0))*TC
                + 0.001*HDL*TC + 0.002*TG*HDL - 2.764)

    def martin(self, TC, HDL, TG):
        md = self._martin_table()
        r  = np.zeros(len(TC))
        for i in range(len(TC)):
            r[i] = TC[i] - HDL[i] - TG[i] / self._martin_constant(md, TG[i], TC[i]-HDL[i])
        return r

    def bq_novel2_formula(self, TC, HDL, TG, params):
        p0,p1,p2,p3,p4,p5,p6 = params
        r = (p0*TC + p1*HDL + p2*TG
             + p3*np.sqrt(np.maximum(TG,1e-10))*TC
             + p4*HDL*TC + p5*TG*HDL + p6)
        return np.where(np.isfinite(r), r, 1e10)

    # ── BQ-Novel2: saf MAE, slope 1'e yakın bounds ───────────────────────────
    def train_bq_novel2(self, train_df):
        TC=train_df['TC'].values; HDL=train_df['HDL'].values
        TG=train_df['TG'].values; y=train_df['LDL_measured'].values

        print(f"\n{'='*70}")
        print("BQ-NOVEL2 — Saf MAE + hafif slope penaltisi")
        print(f"{'='*70}")

        def objective(params, TC, HDL, TG, y):
            params = np.round(params, 4)
            yp = self.bq_novel2_formula(TC, HDL, TG, params)
            if np.any(~np.isfinite(yp)): return 1e10

            mae = np.mean(np.abs(y - yp))
            low = y < 70
            if low.sum() > 0:
                mae = 0.7*mae + 0.3*np.mean(np.abs(y[low]-yp[low]))

            # Hafif slope penaltisi — ağır değil
            sp     = slope_proxy(y, yp)
            sp_pen = abs(sp - 1.0) * 5.0

            l2 = 0.0001 * np.sum(params**2)
            return 0.80*mae + 0.15*sp_pen + l2

        # BQ-Novel parametrelerini başlangıç noktası olarak kullan
        # Geniş bounds — daha iyi keşif
        bounds = [
            (0.8,  1.6),     # p0: TC
            (-2.0, -0.8),    # p1: HDL
            (-0.15, 0.05),   # p2: TG
            (-0.08, 0.01),   # p3: sqrt(TG)*TC
            (-0.005, 0.015), # p4: HDL*TC
            (-0.005, 0.015), # p5: TG*HDL
            (-30, 15),       # p6: intercept
        ]

        print(f"DE çalışıyor...  (maxiter=800, popsize=30)")
        res_de = differential_evolution(
            objective, bounds,
            args=(TC, HDL, TG, y),
            maxiter=800, popsize=30, seed=333,
            disp=True, atol=0.0005, tol=0.0005,
            workers=1, polish=True
        )
        best = np.round(res_de.x, 4)
        print(f"  DE: loss={res_de.fun:.5f}")

        print(f"BH çalışıyor...  (niter=150)")
        res_bh = basinhopping(
            objective, best.copy(),
            minimizer_kwargs={'method':'L-BFGS-B','bounds':bounds,
                              'args':(TC,HDL,TG,y)},
            niter=150, seed=333
        )
        if res_bh.fun < res_de.fun:
            best = np.round(res_bh.x, 4)
            print(f"  BH seçildi: loss={res_bh.fun:.5f}")
        else:
            print(f"  DE korundu: loss={res_de.fun:.5f}")

        self.bq_novel2_params = best

        yp  = self.bq_novel2_formula(TC, HDL, TG, best)
        mae = mean_absolute_error(y, yp)
        sp  = slope_proxy(y, yp)
        ip  = intercept_proxy(y, yp)
        p   = best
        print(f"\n  Train MAE       : {mae:.4f} mg/dL")
        print(f"  Slope proxy     : {sp:.4f}")
        print(f"  Intercept proxy : {ip:.4f} mg/dL")
        print(f"\n  BQ-Novel2 formülü:")
        print(f"  LDL = {p[0]:.4f}*TC + ({p[1]:.4f})*HDL + ({p[2]:.4f})*TG")
        print(f"        + ({p[3]:.4f})*sqrt(TG)*TC + {p[4]:.4f}*HDL*TC")
        print(f"        + {p[5]:.4f}*TG*HDL + ({p[6]:.4f})")

    # ── Symbolic Regression ───────────────────────────────────────────────────
    def train_symbolic(self, train_df, test_df):
        TC=train_df['TC'].values; HDL=train_df['HDL'].values
        TG=train_df['TG'].values; y=train_df['LDL_measured'].values

        print(f"\n{'='*70}")
        print("SYMBOLIC REGRESSION — gplearn")
        print("Overfitting önlemi: yüksek parsimony + test seti kontrolü")
        print(f"{'='*70}")

        X_train = np.column_stack([TC, HDL, TG])

        def protected_sqrt(x):
            return np.sqrt(np.abs(x))

        def protected_div(x1, x2):
            with np.errstate(divide='ignore', invalid='ignore'):
                return np.where(np.abs(x2) > 0.001, np.divide(x1, x2), 1.0)

        sqrt_fn = make_function(function=protected_sqrt, name='sqrt', arity=1)
        div_fn  = make_function(function=protected_div,  name='div',  arity=2)

        # Sklearn compat patch
        from sklearn.utils.validation import check_X_y, check_array
        if not hasattr(SymbolicRegressor, '_validate_data'):
            def _validate_data(self, X, y=None, **kw):
                return check_array(X, **kw) if y is None else check_X_y(X, y, **kw)
            SymbolicRegressor._validate_data = _validate_data

        orig_fit = SymbolicRegressor.fit
        def patched_fit(self, X, y, sample_weight=None):
            if not hasattr(self, 'n_features_in_'):
                self.n_features_in_ = X.shape[1]
            return orig_fit(self, X, y, sample_weight)
        SymbolicRegressor.fit = patched_fit

        self.symbolic_model = SymbolicRegressor(
            population_size=10000,
            generations=25,
            stopping_criteria=0.85,
            p_crossover=0.7,
            p_subtree_mutation=0.1,
            p_hoist_mutation=0.05,
            p_point_mutation=0.1,
            max_samples=0.9,
            verbose=1,
            parsimony_coefficient=0.25,  # Yüksek — overfitting önler
            function_set=['add', 'sub', 'mul', div_fn, sqrt_fn],
            random_state=333,
            n_jobs=-1,
            init_depth=(3, 6),
            const_range=(-50, 50),
            metric='mean absolute error',
            feature_names=['TC', 'HDL', 'TG']
        )

        print(f"Eğitim örnekleri: {len(y)}")
        print("Evrim başlıyor...")
        self.symbolic_model.fit(X_train, y)

        prog = self.symbolic_model._program
        formula_str = str(prog).replace('X0','TC').replace('X1','HDL').replace('X2','TG')

        y_train_pred = self.symbolic_model.predict(X_train)
        train_mae    = mean_absolute_error(y, y_train_pred)

        X_test    = np.column_stack([test_df['TC'].values,
                                     test_df['HDL'].values,
                                     test_df['TG'].values])
        y_test    = test_df['LDL_measured'].values
        y_test_pred = self.symbolic_model.predict(X_test)
        test_mae    = mean_absolute_error(y_test, y_test_pred)

        print(f"\n  Keşfedilen formül: LDL = {formula_str}")
        print(f"  Uzunluk: {prog.length_}  Derinlik: {prog.depth_}")
        print(f"  Train MAE: {train_mae:.4f}  Test MAE: {test_mae:.4f}")

        overfit_ratio = train_mae / test_mae if test_mae > 0 else 0
        if overfit_ratio < 0.85:
            print(f"  ⚠ Overfit var (train/test ratio={overfit_ratio:.2f})")
        else:
            print(f"  ✓ Overfit yok (train/test ratio={overfit_ratio:.2f})")

    # ── Tahmin ve kaydetme ────────────────────────────────────────────────────
    def add_predictions(self, df):
        TC=df['TC'].values; HDL=df['HDL'].values; TG=df['TG'].values
        df = df.copy()
        df['Friedewald']  = self.friedewald(TC, HDL, TG)
        df['Martin']      = self.martin(TC, HDL, TG)
        df['Sampson']     = self.sampson(TC, HDL, TG)
        df['BQ-Novel']    = self.bq_novel(TC, HDL, TG)
        if self.bq_novel2_params is not None:
            df['BQ-Novel2'] = self.bq_novel2_formula(TC, HDL, TG, self.bq_novel2_params)
        if self.symbolic_model is not None:
            X = np.column_stack([TC, HDL, TG])
            df['BQ-Symbolic'] = self.symbolic_model.predict(X)
        return df

    def save_all(self, train_df, test_df, val_df, save_path):
        os.makedirs(save_path, exist_ok=True)
        for name, df in [('train',train_df),('test',test_df),('val',val_df)]:
            df = df.sort_values('LDL_measured').reset_index(drop=True)
            path = os.path.join(save_path, f'{name}_with_predictions.xlsx')
            df.to_excel(path, index=False)
            print(f"  ✓ {path}  ({len(df)} satır)")
        all_df = pd.concat([train_df,test_df,val_df],ignore_index=True)
        all_df.sort_values('LDL_measured').reset_index(drop=True).to_excel(
            os.path.join(save_path,'all_data_with_predictions.xlsx'), index=False)
        print(f"  ✓ all_data_with_predictions.xlsx")

    def evaluate(self, df, label="TEST"):
        y_true = df['LDL_measured'].values
        cols   = [c for c in ['Friedewald','Martin','Sampson',
                               'BQ-Novel','BQ-Novel2','BQ-Symbolic']
                  if c in df.columns]
        print(f"\n=== {label} ===")
        print(f"{'─'*72}")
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

    # ── Martin tablosu ────────────────────────────────────────────────────────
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

    def _martin_constant(self, md, tg, non_hdl):
        tv = md[1:,0]; nv = md[0,1:]
        row = len(tv)-1
        for i,t in enumerate(tv):
            if tg<=t: row=i; break
        col = len(nv)-1
        for i,n in enumerate(nv):
            if non_hdl<=n: col=i; break
        return md[row+1, col+1]


def main():
    print("="*70)
    print("LDL OPTİMİZASYON — BQ-Novel2 + Symbolic Regression")
    print("="*70)

    opt = LDLOptimizer()
    train_df, test_df, val_df = opt.load_and_split_data(INPUT_FILE)

    # 1. BQ-Novel2
    opt.train_bq_novel2(train_df)

    # 2. Symbolic Regression
    opt.train_symbolic(train_df, test_df)

    # 3. Tahminleri ekle
    train_df = opt.add_predictions(train_df)
    test_df  = opt.add_predictions(test_df)
    val_df   = opt.add_predictions(val_df)

    # 4. Sadece test seti değerlendir
    opt.evaluate(test_df, "TEST SETİ")

    # 5. Kaydet
    print("\nKaydediliyor...")
    opt.save_all(train_df, test_df, val_df, SAVE_PATH)
    print("\n✓ Tamamlandı.")


if __name__ == "__main__":
    main()