"""
predict_pipeline.py
重构的信用风险预测管线（模块化、带 CLI、支持 --quick 快速运行模式）
用法示例:
    python predict_pipeline.py --train PATH_TO_TRAIN.xlsx --test PATH_TO_TEST.xlsx --out PATH_TO_OUTPUT.xlsx
    python predict_pipeline.py --train train.xlsx --test test.xlsx --out out.xlsx --quick
"""
import argparse
import logging
import sys
import pandas as pd
import numpy as np
import re
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from imblearn.over_sampling import SMOTE
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
import joblib
import os

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s', stream=sys.stdout)


def load_data(train_path, test_path):
    train_df = pd.read_excel(train_path)
    test_df = pd.read_excel(test_path)
    logging.info(f"Loaded train {train_df.shape}, test {test_df.shape}")
    return train_df, test_df


def _find_column(df, pattern):
    for col in df.columns:
        if re.search(pattern, col):
            return col
    return None


def preprocess_data(train_df, test_df):
    """返回 X_train, y_train, X_test_df, ids, scaler, feature_columns"""
    X_train = train_df.drop(columns=['SeriousDlqin2yrs'])
    y_train = train_df['SeriousDlqin2yrs']
    ids = test_df['Id'] if 'Id' in test_df.columns else pd.Series(range(len(test_df)))
    X_test = test_df.drop(columns=['Id']) if 'Id' in test_df.columns else test_df.copy()

    # normalize column names
    X_train.columns = X_train.columns.str.replace('-', '_')
    X_test.columns = X_test.columns.str.replace('-', '_')

    # basic feature engineering
    if 'MonthlyIncome' in X_train.columns and 'DebtRatio' in X_train.columns:
        X_train['Income_Debt_Ratio'] = X_train['MonthlyIncome'] / (X_train['DebtRatio'] + 1e-5)
        X_test['Income_Debt_Ratio'] = X_test['MonthlyIncome'] / (X_test['DebtRatio'] + 1e-5)

    col_30_59 = _find_column(X_train, r'30[-_]59')
    col_60_89 = _find_column(X_train, r'60[-_]89')
    col_90 = _find_column(X_train, r'(^|_)90($|_)') or _find_column(X_train, r'90Days')

    if col_30_59 and col_60_89 and col_90:
        X_train['Total_PastDue'] = X_train[col_30_59] + X_train[col_60_89] + X_train[col_90]
        X_test['Total_PastDue'] = X_test.get(col_30_59, 0) + X_test.get(col_60_89, 0) + X_test.get(col_90, 0)
    else:
        logging.warning('Some past-due columns not found; Total_PastDue will be omitted or partial.')

    # fill missing with median
    X_train = X_train.fillna(X_train.median())
    X_test = X_test.fillna(X_train.median())

    # align columns
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    feature_columns = X_train.columns.tolist()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, y_train.values, X_test_scaled, ids, scaler, feature_columns


def build_nn(input_dim, lr=1e-3):
    model = Sequential()
    model.add(Dense(128, input_dim=input_dim, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(64, activation='relu'))
    model.add(Dropout(0.2))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(optimizer=Adam(learning_rate=lr), loss='binary_crossentropy', metrics=['accuracy'])
    return model


def get_models(quick=False, random_state=42):
    if quick:
        return {
            'logistic': LogisticRegression(max_iter=1000, random_state=random_state),
            'rf': RandomForestClassifier(n_estimators=50, random_state=random_state, n_jobs=1)
        }
    return {
        'logistic': LogisticRegression(max_iter=1000, random_state=random_state),
        'rf': RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=1),
        'xgb': XGBClassifier(eval_metric='logloss', use_label_encoder=False, n_jobs=1),
        'lgbm': LGBMClassifier(n_jobs=1)
    }


def train_and_evaluate(X, y, quick=False, random_state=42):
    # split train/val
    X_tr, X_val, y_tr, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=random_state)

    # optional resampling
    sm = SMOTE(random_state=random_state)
    X_tr_res, y_tr_res = sm.fit_resample(X_tr, y_tr)

    models = get_models(quick=quick, random_state=random_state)
    metrics = {}
    best_model = None
    best_auc = -1

    for name, model in models.items():
        logging.info(f'Training {name}')
        model.fit(X_tr_res, y_tr_res)
        if hasattr(model, 'predict_proba'):
            y_val_prob = model.predict_proba(X_val)[:, 1]
        else:
            # fallback
            y_val_prob = model.decision_function(X_val)
        y_val_pred = (y_val_prob > 0.5).astype(int)
        auc = roc_auc_score(y_val, y_val_prob)
        metrics[name] = {
            'auc': float(auc),
            'accuracy': float(accuracy_score(y_val, y_val_pred))
        }
        logging.info(f'{name} val AUC={auc:.4f}')
        if auc > best_auc:
            best_auc = auc
            best_model = model

    # train a small NN if not quick
    nn_model = None
    if not quick:
        try:
            nn_model = build_nn(X.shape[1])
            nn_model.fit(X_tr_res, y_tr_res, epochs=10, batch_size=64, verbose=0, validation_data=(X_val, y_val))
            y_val_prob = nn_model.predict(X_val).flatten()
            auc = roc_auc_score(y_val, y_val_prob)
            metrics['nn'] = {'auc': float(auc)}
            logging.info(f'NN val AUC={auc:.4f}')
            if auc > best_auc:
                best_auc = auc
                best_model = nn_model
        except Exception as e:
            logging.warning(f'NN training failed: {e}')

    return best_model, best_auc, metrics


def predict_and_save(best_model, scaler, X_test, ids, feature_columns, out_path):
    # prepare test
    if isinstance(best_model, Sequential):
        y_prob = best_model.predict(X_test).flatten()
        y_pred = (y_prob > 0.5).astype(int)
    else:
        X_test_df = pd.DataFrame(X_test, columns=feature_columns)
        y_pred = best_model.predict(X_test_df)
        if hasattr(best_model, 'predict_proba'):
            y_prob = best_model.predict_proba(X_test_df)[:, 1]
        else:
            y_prob = best_model.decision_function(X_test_df)

    out_df = pd.DataFrame({'id': ids, 'prob': y_prob, 'pred': y_pred})
    out_df.to_excel(out_path, index=False)
    logging.info(f'Results saved to {out_path}')


def main(args):
    train_df, test_df = load_data(args.train, args.test)
    X_train, y_train, X_test, ids, scaler, feature_columns = preprocess_data(train_df, test_df)

    best_model, best_auc, metrics = train_and_evaluate(X_train, y_train, quick=args.quick)
    logging.info(f'Best val AUC: {best_auc:.4f}')

    # save model and scaler
    if isinstance(best_model, Sequential):
        best_model.save('best_model.h5')
    else:
        joblib.dump(best_model, 'best_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')

    predict_and_save(best_model, scaler, X_test, ids, feature_columns, args.out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', required=True)
    parser.add_argument('--test', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--quick', action='store_true', help='quick mode: fewer models / fewer epochs')
    args = parser.parse_args()
    main(args)
