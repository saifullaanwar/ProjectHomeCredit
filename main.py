try:
    import pandas as pd  # type: ignore
except ImportError:
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "pandas"])
    import importlib
    importlib.invalidate_caches()
    import pandas as pd  # type: ignore

import gc
import os

# PATH_DATA: optional environment variable to prefix data files; defaults to current working directory.
# Set PATH_DATA to a folder path ending with a trailing slash if needed, e.g. "D:/data/".
PATH_DATA = os.environ.get('PATH_DATA', '../data/')

def load_data():
    """
    Load application_train.csv and application_test.csv from PATH_DATA and return:
    - df_all: concatenated train+test (TARGET removed)
    - y: training target series
    - test_sk_id: SK_ID_CURR series for test set
    """
    train_path = PATH_DATA + 'application_train.csv'
    test_path = PATH_DATA + 'application_test.csv'

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        raise FileNotFoundError(f"Required files not found: {train_path}, {test_path}")

    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)

    if 'TARGET' not in df_train.columns:
        raise KeyError("application_train.csv must contain a 'TARGET' column")

    y = df_train['TARGET'].reset_index(drop=True).copy()
    test_sk_id = df_test['SK_ID_CURR'].reset_index(drop=True).copy()

    df_train = df_train.drop(columns=['TARGET'])
    df_all = pd.concat([df_train, df_test], axis=0, ignore_index=True, sort=False)

    return df_all, y, test_sk_id

##Fungsi 3.1: Feature Engineering POS_CASH_balance

def feature_engineer_pos_cash(df_all):
    """Feature Engineering dari POS_CASH_balance.csv"""
    print("Feature Engineering: POS_CASH_BALANCE...")
    df_pos = pd.read_csv(PATH_DATA + 'POS_CASH_balance.csv')

    # Fitur Kunci: DAYS_ENTRY_CALENDAR (Seberapa lama riwayat klien)
    df_pos['POS_MONTHS_DIFF'] = df_pos['MONTHS_BALANCE'] * -1 
    
    # Fitur Kunci: Keterlambatan pembayaran (SK_DPD)
    df_pos['DPD_RATIO'] = df_pos['SK_DPD'] / df_pos['CNT_INSTALMENT_FUTURE']

    # One-Hot Encoding status (untuk menghitung jumlah status)
    df_pos = pd.get_dummies(df_pos, columns=['NAME_CONTRACT_STATUS'], dummy_na=True)

    # Agregasi Berdasarkan SK_ID_CURR
    pos_agg = df_pos.groupby('SK_ID_CURR').agg({
        'POS_MONTHS_DIFF': ['max', 'mean', 'count'],
        'SK_DPD': ['mean', 'max', 'sum'],
        'DPD_RATIO': ['mean', 'max'],
        'NAME_CONTRACT_STATUS_Completed': ['sum', 'mean'],
        'NAME_CONTRACT_STATUS_Active': ['sum', 'mean'],
    })
    pos_agg.columns = ['POS_' + '_'.join(col).upper() for col in pos_agg.columns.ravel()]
    
    # Gabungkan ke df_all
    df_all = df_all.merge(pos_agg, on='SK_ID_CURR', how='left')
    
    del df_pos, pos_agg; gc.collect()
    print(f"Dimensi setelah Agregasi POS: {df_all.shape}")
    return df_all

##Fungsi 3.2: Feature Engineering Credit_Card_Balance

def feature_engineer_cc_balance(df_all):
    """Feature Engineering dari credit_card_balance.csv"""
    print("Feature Engineering: CREDIT_CARD_BALANCE...")
    df_cc = pd.read_csv(PATH_DATA + 'credit_card_balance.csv')

    # Fitur Kunci: Rasio Batas Kredit yang Digunakan (Utilization Rate)
    df_cc['UTILIZATION_RATIO'] = df_cc['AMT_BALANCE'] / df_cc['AMT_CREDIT_LIMIT_ACTUAL']

    # Fitur Kunci: DAYS_PAST_DUE (keterlambatan pembayaran)
    df_cc['CC_PAST_DUE'] = df_cc['SK_DPD'] + df_cc['SK_DPD_DEF'] # Gabungkan dua jenis DPD
    
    # Agregasi Berdasarkan SK_ID_CURR
    cc_agg = df_cc.groupby('SK_ID_CURR').agg({
        'UTILIZATION_RATIO': ['mean', 'max', 'min'],
        'CC_PAST_DUE': ['mean', 'max', 'sum'],
        'AMT_PAYMENT_TOTAL_CURRENT': ['sum', 'mean'],
        'CNT_DRAWINGS_ATM_CURRENT': ['sum', 'mean'],
        'MONTHS_BALANCE': ['max', 'min']
    })
    cc_agg.columns = ['CC_' + '_'.join(col).upper() for col in cc_agg.columns.ravel()]
    
    # Gabungkan ke df_all
    df_all = df_all.merge(cc_agg, on='SK_ID_CURR', how='left')
    
    del df_cc, cc_agg; gc.collect()
    print(f"Dimensi setelah Agregasi CC: {df_all.shape}")
    return df_all

## Modifikasi Fungsi Main

def feature_engineer_app(df_all):
    """Basic application-level feature engineering that is safe when columns are missing."""
    print("Feature Engineering: APPLICATION...")
    # simple overall missing count per row
    try:
        df_all['APP_MISSING_CNT'] = df_all.isna().sum(axis=1)
    except Exception:
        # fallback: ensure function never crashes
        df_all['APP_MISSING_CNT'] = 0

    # map common binary flags if present
    if 'FLAG_OWN_CAR' in df_all.columns:
        df_all['APP_OWN_CAR'] = df_all['FLAG_OWN_CAR'].map({'Y': 1, 'N': 0})
    if 'FLAG_OWN_REALTY' in df_all.columns:
        df_all['APP_OWN_REALTY'] = df_all['FLAG_OWN_REALTY'].map({'Y': 1, 'N': 0})

    return df_all

def feature_engineer_installments(df_all):
    """Feature Engineering dari installments_payments.csv (safe defaults)."""
    print("Feature Engineering: INSTALLMENTS_PAYMENTS...")
    inst_path = PATH_DATA + 'installments_payments.csv'
    if not os.path.exists(inst_path):
        # if file missing, return df_all unchanged (prevents crash in environments without all files)
        print(f"File not found, skipping installments features: {inst_path}")
        return df_all

    df_inst = pd.read_csv(inst_path)

    # Avoid division by zero by replacing 0 instalment with 1 for ratio calculation
    df_inst['PAYMENT_RATIO'] = df_inst['AMT_PAYMENT'] / df_inst['AMT_INSTALMENT'].replace(0, 1)

    # Aggregate by SK_ID_CURR
    inst_agg = df_inst.groupby('SK_ID_CURR').agg({
        'AMT_PAYMENT': ['sum', 'mean'],
        'AMT_INSTALMENT': ['sum', 'mean'],
        'DAYS_ENTRY_PAYMENT': ['min', 'max', 'mean'],
        'NUM_INSTALMENT_VERSION': ['nunique'],
        'PAYMENT_RATIO': ['mean', 'max']
    })
    inst_agg.columns = ['INST_' + '_'.join(col).upper() for col in inst_agg.columns.ravel()]

    # Merge back to df_all
    df_all = df_all.merge(inst_agg, on='SK_ID_CURR', how='left')

    del df_inst, inst_agg; gc.collect()
    print(f"Dimensi setelah Agregasi INSTALLMENTS: {df_all.shape}")
    return df_all

def main():
    # 1. Muat Data
    df_all, y, test_sk_id = load_data()

    # 2. Feature Engineering
    df_all = feature_engineer_app(df_all)
    # *Tambahkan Feature Engineering BUREAU dan PREV di sini jika belum*
    # df_all = feature_engineer_bureau(df_all) 
    # df_all = feature_engineer_previous_app(df_all) 
    
    df_all = feature_engineer_installments(df_all) 
    df_all = feature_engineer_pos_cash(df_all)  # <-- FUNGSI BARU 1
    df_all = feature_engineer_cc_balance(df_all) # <-- FUNGSI BARU 2
    
     # 3. Pisahkan Data Akhir
    df_train_final = df_all.iloc[:len(y)].copy()
    X = df_train_final
    X_test = df_all.iloc[len(y):].copy()

    # 🔧 Tambahkan bagian ini (encoding untuk kolom kategori)
    print("Melakukan encoding kolom kategori...")
    X = pd.get_dummies(X, drop_first=True)
    X_test = pd.get_dummies(X_test, drop_first=True)

    # Samakan kolom antara train dan test
    X, X_test = X.align(X_test, join='left', axis=1, fill_value=0)

    # 🔧 Bersihkan data dari inf / NaN
    import numpy as np
    X = X.replace([np.inf, -np.inf], np.nan)
    X_test = X_test.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)
    X_test = X_test.fillna(0)

    # 4. Pemodelan dan Evaluasi (Poin 4)
    train_model(X, y, X_test, test_sk_id)

# ... (lanjutan script train_model)
def _import_sklearn():
    """
    Lazily import scikit-learn components and install the package if missing.
    Returns (train_test_split, RandomForestClassifier, roc_auc_score)
    """
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import roc_auc_score
        return train_test_split, RandomForestClassifier, roc_auc_score
    except Exception:
        import subprocess
        import sys
        # install scikit-learn then import and return the required symbols
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "scikit-learn"])
        from sklearn.model_selection import train_test_split
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import roc_auc_score
        return train_test_split, RandomForestClassifier, roc_auc_score

def train_model(X, y, X_test, test_sk_id):
    print("Training model dengan RandomForest...")

    # ensure scikit-learn is available and import components locally
    train_test_split, RandomForestClassifier, roc_auc_score = _import_sklearn()

    # 1. Bagi data train-valid
    X_train, X_valid, y_train, y_valid = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 2. Inisialisasi model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        n_jobs=-1,
        random_state=42
    )

    # 3. Training
    model.fit(X_train, y_train)

    # 4. Evaluasi pada validation set
    preds_valid = model.predict_proba(X_valid)[:, 1]
    auc = roc_auc_score(y_valid, preds_valid)
    print(f"Validation ROC-AUC: {auc:.4f}")

    # 5. Prediksi pada test set
    preds_test = model.predict_proba(X_test)[:, 1]

    # 6. Simpan hasil submission
    submission = pd.DataFrame({
        'SK_ID_CURR': test_sk_id,
        'TARGET': preds_test
    })
    out_path = PATH_DATA + 'submission_rf.csv'
    submission.to_csv(out_path, index=False)
    print(f"Saved model submission to {out_path}")

if __name__ == '__main__':
    main()