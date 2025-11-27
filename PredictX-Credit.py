import pandas as pd
import numpy as np
import re
import faulthandler
faulthandler.enable()
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
import lightgbm as lgb  # 添加这行
from lightgbm import LGBMClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                           f1_score, roc_auc_score, confusion_matrix, 
                           precision_recall_curve, average_precision_score,
                           classification_report,roc_curve,auc)
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
import joblib
import logging
import sys
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import seaborn as sns
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense, Dropout
from keras.optimizers import Adam
from keras.metrics import AUC
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.regularizers import l1_l2, l2
from sklearn.inspection import permutation_importance, DecisionBoundaryDisplay
from sklearn.utils.class_weight import compute_class_weight
import shap
import lime
import lime.lime_tabular
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
# 新增在文件开头导入
import psutil
from sklearn.base import clone
import time
from functools import wraps
import os
import platform
import matplotlib as mpl
import threading
import matplotlib.pyplot as plt
from concurrent.futures import TimeoutError as TimeoutException

# 字体配置（使用默认英文字体）
plt.rcParams['font.sans-serif'] = ['Arial']  # 使用Arial作为默认字体
plt.rcParams['axes.unicode_minus'] = False  # 修复负号显示

# 在import语句后添加以下配置
plt.rcParams['figure.dpi'] = 600  # 设置全局DPI
plt.rcParams['savefig.dpi'] = 600  # 保存图像DPI
plt.rcParams['font.family'] = 'Arial'  # 确保使用矢量字体

class TimeoutException(Exception):
    pass

def run_with_timeout(func, timeout, *args, **kwargs):
    """
    在指定超时时间内运行函数，超时则抛出 TimeoutException。
    """
    result = [None]
    exception = [None]

    def target():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            exception[0] = e

    thread = threading.Thread(target=target)
    thread.start()
    thread.join(timeout)

    if thread.is_alive():
        raise TimeoutException("Function execution exceeded timeout")
    if exception[0]:
        raise exception[0]
    return result[0]

class EarlyStoppingRF(RandomForestClassifier):
    def __init__(self, early_stopping_rounds=5, batch_size=10000, **kwargs):
        kwargs.setdefault('warm_start', True)
        kwargs.setdefault('n_jobs', -1)  # 强制并行
        super().__init__(**kwargs)
        self.batch_size = batch_size
        self.early_stopping_rounds = early_stopping_rounds

    def fit(self, X, y, X_val=None, y_val=None):
        self.best_score_ = -np.inf
        self.no_improvement_count_ = 0
        
        # 分批次训练
        for i in range(1, self.n_estimators + 1):
            super().set_params(n_estimators=i)
            
            # 首次训练用部分数据，后续增量
            if i == 1 or not self.warm_start:
                idx = np.random.choice(len(X), size=self.batch_size, replace=False)
                super().fit(X[idx], y[idx])
            else:
                super().fit(X, y)
                
            # 验证逻辑
            if X_val is not None:
                y_pred = self.predict_proba(X_val)[:, 1]
                current_score = roc_auc_score(y_val, y_pred)
                if (current_score > self.best_score_):
                    self.best_score_ = current_score
                    self.no_improvement_count_ = 0
                    self.best_model_ = clone(self)
                else:
                    self.no_improvement_count_ += 1
                
                if self.no_improvement_count_ >= self.early_stopping_rounds:
                    self.__dict__ = self.best_model_.__dict__
                    logging.info(f"Early stopping at {i} trees")
                    break
        return self
    
# 新增装饰器（放在ModelExplainer类之前）
def memory_monitor(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        process = psutil.Process()
        start_mem = process.memory_info().rss / 1024 / 1024
        start_time = time.time()
        logging.info(f"Function {func.__name__} started | Initial memory: {start_mem:.2f} MB")
        
        result = func(*args, **kwargs)
        
        end_mem = process.memory_info().rss / 1024 / 1024
        logging.info(
            f"Function {func.__name__} finished | "
            f"Memory used: {end_mem-start_mem:.2f} MB | "
            f"Time elapsed: {time.time()-start_time:.2f}s"
        )
        return result
    return wrapper

# 设置日志
logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(levelname)s - %(message)s', 
                   stream=sys.stdout, 
                   force=True)

# 新增可解释性分析类
class ModelExplainer:
    def __init__(self, model, X_train, feature_names, class_names=['No Risk', 'Risk']):
        self.model = model
        self.X_train = X_train
        self.feature_names = feature_names
        self.class_names = class_names
        
        # 初始化SHAP解释器
        import matplotlib
        matplotlib.use('Agg')  # 使用非交互式后端
        import matplotlib.pyplot as plt
        
        # 初始化SHAP解释器（限制样本量）
        sample_size = min(1000, len(X_train))
        background = shap.sample(X_train, sample_size)
        
        if isinstance(model, (XGBClassifier, LGBMClassifier, RandomForestClassifier)):
            self.explainer = shap.TreeExplainer(model, background)
        else:
            self.explainer = shap.KernelExplainer(model.predict_proba, background)
        # 初始化LIME解释器
        self.lime_explainer = lime.lime_tabular.LimeTabularExplainer(
            training_data=X_train,
            feature_names=feature_names,
            class_names=class_names,
            mode='classification',
            discretize_continuous=True
        )
    
      # +++ 添加MLP支持 +++
        if isinstance(model, Sequential):
            self.explainer = shap.KernelExplainer(self.mlp_predict_wrapper, background)
            
    def mlp_predict_wrapper(self, X):
        """Wrapper for MLP prediction"""
        if len(X.shape) == 1:
            X = X.reshape(1, -1)
        return self.model.predict(X)
    
    def explain_mlp(self, X_sample, y_sample):
        """MLP解释入口"""
        self.shap_analysis(X_sample, model_type='mlp')
        self.permutation_importance(X_sample, y_sample)

    def shap_analysis(self, X, sample_idx=None, plot_type='summary', max_display=20):
        """增强版SHAP分析"""
        try:
            # 安全采样
            sample_size = min(500, len(X))
            X_sample = X[:sample_size] if not isinstance(X, pd.DataFrame) else X.iloc[:sample_size]
            
            # 计算SHAP值
            shap_values = self.explainer.shap_values(X_sample)
            
            # 确保SHAP值是二维数组
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # 取正类的SHAP值
            
            plt.figure(figsize=(12, 8))
            
            if plot_type == 'summary':
                shap.summary_plot(shap_values, X_sample, 
                                feature_names=self.feature_names,
                                max_display=max_display,
                                show=False)
                plt.title('SHAP Feature Importance', fontsize=14)
            elif sample_idx is not None:
                if plot_type == 'force':
                    shap.force_plot(self.explainer.expected_value,
                                shap_values[sample_idx,:],
                                X_sample[sample_idx,:],
                                feature_names=self.feature_names,
                                matplotlib=True,
                                show=False)
                elif plot_type == 'waterfall':
                    shap.plots.waterfall(self.explainer.expected_value[1],
                                        shap_values[sample_idx,:],
                                        feature_names=self.feature_names)
            
            plt.tight_layout()
            plt.savefig(f'shap_{plot_type}.png', dpi=300, bbox_inches='tight')
            plt.close()
            logging.info(f"SHAP {plot_type} plot saved to shap_{plot_type}.png")
            
        except Exception as e:
            logging.error(f"SHAP analysis failed: {str(e)}")
    
    def lime_analysis(self, X, sample_idx, num_features=5):
        """
        LIME个体样本解释
        :param X: 要分析的数据
        :param sample_idx: 样本索引
        :param num_features: 显示的最重要特征数量
        """
        exp = self.lime_explainer.explain_instance(
            X[sample_idx], 
            self.model.predict_proba, 
            num_features=num_features
        )
        
        plt.figure(figsize=(10, 6))
        exp.as_pyplot_figure()
        plt.title(f'LIME Explanation for Sample {sample_idx}')
        plt.tight_layout()
        plt.savefig(f'lime_explanation_{sample_idx}.png')
        plt.show()
        return exp
    
    def permutation_importance(self, X, y, n_repeats=10, random_state=42):
        """
        排列特征重要性分析
        """
        result = permutation_importance(
            self.model, X, y, 
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=-1
        )
        
        sorted_idx = result.importances_mean.argsort()[::-1]
        
        plt.figure(figsize=(10, 6))
        plt.boxplot(
            result.importances[sorted_idx].T,
            vert=False, 
            labels=np.array(self.feature_names)[sorted_idx]
        )
        plt.title("Permutation Importance")
        plt.tight_layout()
        plt.savefig('permutation_importance.png')
        plt.show()
        return result
#加载数据
def load_data(train_path, test_path):
    try:
        logging.info(f"正在加载训练数据: {train_path}")
        train_df = pd.read_excel(train_path)
        logging.info(f"训练数据加载成功！数据形状: {train_df.shape}")

        logging.info(f"正在加载测试数据: {test_path}")
        test_df = pd.read_excel(test_path)
        logging.info(f"测试数据加载成功！数据形状: {test_df.shape}")

        return train_df, test_df
    except Exception as e:
        logging.error(f"数据加载失败: {e}")
        raise

# 增强的数据预处理函数
def preprocess_data(train_df, test_df):
    try:
        logging.info("开始数据预处理...")
        
        # 分离特征和目标
        X_train = train_df.drop(columns=['SeriousDlqin2yrs'])
        y_train = train_df['SeriousDlqin2yrs']
        ids = test_df["Id"]
        X_test = test_df.drop(columns=["Id"])
        
        # 标准化列名
        X_train.columns = X_train.columns.str.replace('-', '_')
        X_test.columns = X_test.columns.str.replace('-', '_')
        
        # 特征工程 - 添加新特征
        X_train['Income_Debt_Ratio'] = X_train['MonthlyIncome'] / (X_train['DebtRatio'] + 1e-5)  # 避免除零
        X_test['Income_Debt_Ratio'] = X_test['MonthlyIncome'] / (X_test['DebtRatio'] + 1e-5)  # 避免除零
        
        X_train['Utilization_Ratio'] = X_train['RevolvingUtilizationOfUnsecuredLines'] / (X_train['DebtRatio'] + 1e-5)  # 避免除零
        X_test['Utilization_Ratio'] = X_test['RevolvingUtilizationOfUnsecuredLines'] / (X_test['DebtRatio'] + 1e-5)  # 避免除零
        
        # 定义查找列名的辅助函数
        def find_column(df, pattern):
            for col in df.columns:
                if re.search(pattern, col):
                    return col
            return None
        
        # 计算逾期总额
        col_30_59 = find_column(X_train, r'30[-_]59')
        col_60_89 = find_column(X_train, r'60[-_]89')
        col_90 = find_column(X_train, r'90')
        
        if (col_30_59 and col_60_89 and col_90):
            X_train['Total_PastDue'] = X_train[col_30_59] + X_train[col_60_89] + X_train[col_90]
            X_test['Total_PastDue'] = X_test[col_30_59] + X_test[col_60_89] + X_test[col_90]
        else:
            raise KeyError("Required columns not found in the dataset.")
        
        # 处理缺失值
        logging.info("Handling missing values...")
        X_train.fillna(X_train.median(), inplace=True)
        X_test.fillna(X_test.median(), inplace=True)
        
        # 确保测试集与训练集特征一致
        logging.info("Aligning test columns with train columns...")
        X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
        
        # 记录特征列（移除 'Id'）和目标列）
        feature_columns = [col for col in X_train.columns if col not in ["Id", "SeriousDlqin2yrs"]]
        
        # 数据标准化
        logging.info("Standardizing data...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train[feature_columns])  # 仅标准化特征列
        X_test_scaled = scaler.transform(X_test[feature_columns])
        
        logging.info("Data preprocessing completed.")
        return X_train_scaled, y_train, X_test_scaled, ids, scaler, feature_columns, X_train
    
    except Exception as e:
        logging.error(f"数据预处理失败: {e}")
        raise

#神经网络优化为MLP
def build_mlp_model(input_dim):
    model = Sequential([
        Dense(512, input_dim=input_dim, activation='relu', 
              kernel_regularizer=l1_l2(l1=0.001, l2=0.001)),
        Dropout(0.3),
        Dense(256, activation='relu', 
              kernel_regularizer=l1_l2(l1=0.001, l2=0.001)),
        Dropout(0.2),
        Dense(128, activation='relu'),
        Dense(1, activation='sigmoid')
    ])
    
    optimizer = Adam(
        learning_rate=0.0001,
        beta_1=0.9,
        beta_2=0.999,
        amsgrad=True
    )
    
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=[
            'accuracy',
            AUC(name='auc', curve='ROC'),
            AUC(name='pr_auc', curve='PR')  # 新增PR AUC指标
        ]
    )
    return model

# ======== 修改训练配置 ========
early_stopping = EarlyStopping(
    monitor='val_pr_auc',  # 监控PR AUC
    patience=15,
    mode='max',
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=5,
    min_lr=1e-6,
    verbose=1
)
# 超参数调优函数
def tune_hyperparameters(X_train, y_train, model_type='xgb', timeout=300):
    model_type = model_type.lower()
    if model_type in ['random_forest', 'randomforest']:
        model_type = 'rf'
    elif model_type in ['xgboost']:
        model_type = 'xgb'
    elif model_type in ['lightgbm']:
        model_type = 'lgbm'
    elif model_type in ['lr']:
        model_type = 'logistic'
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    opt = None

    try:
        def hyperparameter_tuning():
            nonlocal opt
# 在 tune_hyperparameters 函数中找到XGBoost部分，替换为以下代码
            if model_type == 'xgb':
                param_space = {
                    'n_estimators': Integer(50, 100),
                    'max_depth': Integer(3, 6),
                    'learning_rate': Real(0.05, 0.2, 'log-uniform'),
                    'subsample': Real(0.6, 0.9),
                    'colsample_bytree': Real(0.6, 0.9),
                    'reg_alpha': Real(1e-4, 1.0, 'log-uniform'),
                    'reg_lambda': Real(1e-4, 1.0, 'log-uniform'),
                    'min_child_weight': Integer(1, 5)
                }
                model = XGBClassifier(
                    eval_metric='logloss',
                    tree_method='hist',
                    n_jobs=-1,
                    enable_categorical=False
                    # 移除use_label_encoder参数
                )
                opt = BayesSearchCV(
                    model,
                    param_space,
                    n_iter=10,  # 减少迭代次数以加快速度
                    cv=3,
                    scoring='roc_auc',
                    n_jobs=-1,
                    random_state=42
                )
            # 在 tune_hyperparameters 函数中找到LightGBM部分，替换为以下代码
            elif model_type == 'lgbm':
                param_space = {
                    'num_leaves': Integer(20, 40),
                    'learning_rate': Real(0.01, 0.2, 'log-uniform'),
                    'min_child_samples': Integer(10, 50),
                    'subsample': Real(0.7, 1.0),
                    'colsample_bytree': Real(0.7, 1.0),
                    'reg_alpha': Real(1e-4, 1.0, 'log-uniform'),
                    'reg_lambda': Real(1e-4, 1.0, 'log-uniform')
                }
                model = LGBMClassifier(
                    boosting_type='gbdt',  # 固定参数移至构造函数
                    objective='binary',
                    metric='binary_logloss',
                    force_col_wise=True,
                    max_bin=255,
                    verbosity=-1,
                    random_state=42,
                    n_jobs=-1  # 并行加速
                )
                opt = BayesSearchCV(
                    model,
                    param_space,
                    n_iter=20,  # 减少迭代次数
                    cv=3,
                    scoring='roc_auc',
                    n_jobs=-1,
                    random_state=42
                )
# 在 tune_hyperparameters 函数中找到Random Forest部分，替换为以下代码
# ==== 在 tune_hyperparameters 函数中找到Random Forest部分，替换为以下代码 ====
            elif model_type == 'rf':
                # 优化后的参数分布（组合数减少60%）
                param_dist = {
                    'n_estimators': [100],  # 固定为常用值
                    'max_depth': [10, None],  # 减少选项
                    'min_samples_split': [50, 100],  # 保持原有
                    'min_samples_leaf': [20, 50],
                    'max_features': ['sqrt'],
                    'max_samples': [0.6, 0.8],  # 合并采样比例
                    'bootstrap': [True]
                }
                
                model = RandomForestClassifier(
                    bootstrap=True,
                    oob_score=True,  # 关闭OOB加速
                    random_state=42,
                    n_jobs=-1  # 强制并行
                )
                
                # 使用随机搜索替代网格搜索
                opt = RandomizedSearchCV(
                    model,
                    param_dist,
                    n_iter=10,  # 仅随机搜索10组参数
                    cv=StratifiedKFold(n_splits=2, shuffle=True, random_state=42),  # 2折验证
                    scoring='roc_auc',
                    n_jobs=-1,  # 并行运行
                    verbose=1,
                    random_state=42
                )
            elif model_type == 'logistic':
                param_grid = {
                    'C': np.logspace(-3, 3, 7),
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear'],
                    'class_weight': [None, 'balanced']
                }
                model = LogisticRegression()
                opt = GridSearchCV(
                    model,
                    param_grid,
                    cv=cv,
                    scoring='roc_auc',
                    n_jobs=-1
                )
            else:
                raise ValueError(f"不支持的模型类型: {model_type}. 支持的模型类型: 'xgb', 'lgbm', 'rf', 'logistic'")
            
            if opt is None:
                raise ValueError("优化器初始化失败")
            
            logging.info(f"开始超参数调优: {model_type}...")
            opt.fit(X_train, y_train)
            logging.info(f"最佳参数 ({model_type}): {opt.best_params_}")
            logging.info(f"最佳交叉验证分数 ({model_type}): {opt.best_score_:.4f}")
            return opt.best_estimator_

        return run_with_timeout(hyperparameter_tuning, timeout)

    except TimeoutException:
        logging.warning(f"超参数调优超时 ({model_type})，使用默认参数")
    except Exception as e:
        logging.error(f"超参数调优失败 ({model_type}): {str(e)}")

# 在default_models定义中修改为：
    default_models = {
        "logistic": LogisticRegression(),
        "xgb": XGBClassifier(
            eval_metric='logloss',
            n_jobs=-1,
            enable_categorical=False
            # 移除use_label_encoder
        ),
        "lgbm": LGBMClassifier(n_jobs=-1),
        "rf": RandomForestClassifier(n_jobs=-1)
    }
    
    if model_type in default_models:
        logging.warning(f"使用默认参数的 {model_type} 模型")
        return default_models[model_type]
    else:
        raise ValueError(f"无法创建默认模型: 未知模型类型 {model_type}")


# ========== 在全局作用域定义 ==========
def plot_roc_pr_curves(y_true, y_prob, model_name):
    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} ROC Curve')
    plt.legend(loc="lower right")
    
    # PR曲线
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{model_name} Precision-Recall Curve')
    plt.legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

# 在 train_and_evaluate_models 函数中，确保使用正确的模型类型标识符
def train_and_evaluate_models(X_train, y_train, feature_columns):
    try:
        # 初始化变量
        convergence_history = {}  # 修复未定义问题
        metrics_dict = {}
        best_model = None
        best_auc = 0.0

        # 划分训练集和验证集
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train, test_size=0.3, random_state=42, stratify=y_train
        )

        # 定义模型及其对应的实例
        tuned_models = {  # 修复未定义问题
            "XGBoost": tune_hyperparameters(X_train_split, y_train_split, model_type="xgb"),
            "LightGBM": tune_hyperparameters(X_train_split, y_train_split, model_type="lgbm"),
            "RandomForest": tune_hyperparameters(X_train_split, y_train_split, model_type="rf"),
            "LogisticRegression": tune_hyperparameters(X_train_split, y_train_split, model_type="logistic")
        }

        # 绘制总的ROC和PR曲线
        curve_data = {
            name: model.predict_proba(X_val)[:, 1] if model and hasattr(model, "predict_proba") else None
            for name, model in tuned_models.items()
        }
        plot_combined_curves(curve_data, y_val, 'all_models')

        for name, model in tuned_models.items():
            if (model is None) or (not hasattr(model, "predict")):
                logging.error(f"无效模型：{name}")
                continue
            
            model_history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}

            try:
                # ==== XGBoost ====
                if isinstance(model, XGBClassifier):
                    model.set_params(eval_metric="auc")  # 将 eval_metric 设置为模型参数
                    model.fit(
                        X_train_split, y_train_split,
                        eval_set=[(X_train_split, y_train_split), (X_val, y_val)],
                        verbose=False
                    )
                    results = model.evals_result()
                    model_history['loss'] = results['validation_0']['auc']  # 修复键名为 'auc'
                    model_history['val_loss'] = results['validation_1']['auc']  # 修复键名为 'auc'
                    model_history['accuracy'] = results['validation_0']['auc']
                    model_history['val_accuracy'] = results['validation_1']['auc']
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # ==== LightGBM ====
                elif isinstance(model, LGBMClassifier):
                    model.fit(
                        X_train_split, y_train_split,
                        eval_set=[(X_train_split, y_train_split), (X_val, y_val)],
                        eval_metric='auc',
                        callbacks=[lgb.log_evaluation(20), lgb.early_stopping(30)]
                    )
                    results = model.evals_result_
                    model_history['loss'] = results['training']['binary_logloss']  # 修复键名
                    model_history['val_loss'] = results['valid_1']['binary_logloss']
                    model_history['accuracy'] = results['training']['auc']
                    model_history['val_accuracy'] = results['valid_1']['auc']
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # ==== 随机森林 ====
                elif isinstance(model, RandomForestClassifier):
                    model.set_params(warm_start=False)  # 禁用 warm_start
                    model.fit(X_train_split, y_train_split)
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # ==== 逻辑回归 ====
                elif isinstance(model, LogisticRegression):
                    model.fit(X_train_split, y_train_split)
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # 记录到全局历史
                convergence_history[name] = model_history
                
            except Exception as e:
                logging.error(f"{name}训练失败: {str(e)}")
                continue


        def plot_convergence(history, model_name):
            """绘制单个模型的训练收敛曲线"""
            plt.figure(figsize=(12, 5))
            
            # 损失曲线
            plt.subplot(1, 2, 1)
            if 'loss' in history and len(history['loss']) > 0:
                plt.plot(history['loss'], label='Train Loss')
            if 'val_loss' in history and len(history['val_loss']) > 0:
                plt.plot(history['val_loss'], '--', label='Validation Loss')
            plt.title(f'{model_name} Loss Convergence')
            plt.ylabel('Loss')
            plt.xlabel('Iterations')
            plt.legend(loc='best')  # 确保图例显示
            
            # 准确率曲线
            plt.subplot(1, 2, 2)
            if 'accuracy' in history and len(history['accuracy']) > 0:
                plt.plot(history['accuracy'], label='Train Accuracy')
            if 'val_accuracy' in history and len(history['val_accuracy']) > 0:
                plt.plot(history['val_accuracy'], '--', label='Validation Accuracy')
            plt.title(f'{model_name} Accuracy Convergence')
            plt.ylabel('Accuracy')
            plt.xlabel('Iterations')
            plt.legend(loc='best')  # 确保图例显示
            
            plt.tight_layout()
            plt.savefig(f'{model_name.replace(" ", "_")}_convergence.png', dpi=300, bbox_inches='tight')
            plt.close()

        # 修改模型训练循环部分
        for name, model in tuned_models.items():
            model_history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
            
            try:
                # ==== XGBoost ====
                if isinstance(model, XGBClassifier):
                    model.set_params(eval_metric="auc")  # 将 eval_metric 设置为模型参数
                    model.fit(
                        X_train_split, y_train_split,
                        eval_set=[(X_train_split, y_train_split), (X_val, y_val)],
                        verbose=False
                    )
                    results = model.evals_result()
                    model_history['loss'] = results['validation_0']['auc']  # 修复键名为 'auc'
                    model_history['val_loss'] = results['validation_1']['auc']  # 修复键名为 'auc'
                    model_history['accuracy'] = results['validation_0']['auc']
                    model_history['val_accuracy'] = results['validation_1']['auc']
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                

                # ==== LightGBM训练部分修改 ====
                elif isinstance(model, LGBMClassifier):
                    model.fit(
                        X_train_split, y_train_split,
                        eval_set=[(X_train_split, y_train_split), (X_val, y_val)],  # 显式包含训练集评估
                        eval_metric='auc',  # 明确指定评估指标
                        callbacks=[lgb.log_evaluation(20), lgb.early_stopping(30)]
                    )
                    results = model.evals_result_
                    # 修复键名错误（training对应训练集，valid_0对应第一个验证集）
                    model_history['loss'] = results['training']['binary_logloss']
                    model_history['val_loss'] = results['valid_1']['binary_logloss']
                    model_history['accuracy'] = results['training']['auc']
                    model_history['val_accuracy'] = results['valid_1']['auc']
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # ==== 随机森林 ====
                elif isinstance(model, RandomForestClassifier):
                    model.set_params(warm_start=False)  # 禁用 warm_start
                    model.fit(X_train_split, y_train_split)
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # ==== 逻辑回归 ====
                elif isinstance(model, LogisticRegression):
                    model.fit(X_train_split, y_train_split)
                    plot_roc_pr_curves(y_val, model.predict_proba(X_val)[:, 1], name)
                
                # 记录历史并绘制曲线
                convergence_history[name] = model_history
                plot_convergence(model_history, name)

                # ==== 新增：绘制训练过程曲线 ====
                if isinstance(model, (XGBClassifier, LGBMClassifier)):
                    plt.figure(figsize=(12, 6))
                    
                    # 绘制 logloss 曲线
                    plt.subplot(1, 2, 1)
                    plt.plot(model_history['loss'], label='Train Logloss')
                    plt.plot(model_history['val_loss'], '--', label='Validation Logloss')
                    plt.title(f'{name} Logloss Convergence')
                    plt.xlabel('Iterations')
                    plt.ylabel('Logloss')
                    plt.legend()
                    
                    # 绘制 auc 曲线
                    plt.subplot(1, 2, 2)
                    plt.plot(model_history['accuracy'], label='Train AUC')
                    plt.plot(model_history['val_accuracy'], '--', label='Validation AUC')
                    plt.title(f'{name} AUC Convergence')
                    plt.xlabel('Iterations')
                    plt.ylabel('AUC')
                    plt.legend()
                    
                    plt.tight_layout()
                    plt.savefig(f'{name}_training_curves.png', dpi=300, bbox_inches='tight')
                    plt.close()

            except Exception as e:
                logging.error(f"{name}训练过程记录失败: {str(e)}")
                continue

            if not hasattr(model, "predict"):
                                logging.error(f"无效模型：{name}")
                                continue

            y_train_pred = model.predict(X_train_split)

            # --- 原有评估逻辑 ---
            try:
                y_train_pred = model.predict(X_train_split)
                y_train_prob = model.predict_proba(X_train_split)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_train_split)
                
                y_val_pred = model.predict(X_val)
                y_val_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else model.decision_function(X_val)

                train_metrics = {
                    'accuracy': accuracy_score(y_train_split, y_train_pred),
                    'precision': precision_score(y_train_split, y_train_pred),
                    'recall': recall_score(y_train_split, y_train_pred),
                    'f1': f1_score(y_train_split, y_train_pred),
                    'roc_auc': roc_auc_score(y_train_split, y_train_prob),
                    'pr_auc': average_precision_score(y_train_split, y_train_prob)
                }

                val_metrics = {
                    'accuracy': accuracy_score(y_val, y_val_pred),
                    'precision': precision_score(y_val, y_val_pred),
                    'recall': recall_score(y_val, y_val_pred),
                    'f1': f1_score(y_val, y_val_pred),
                    'roc_auc': roc_auc_score(y_val, y_val_prob),
                    'pr_auc': average_precision_score(y_val, y_val_prob)
                }

                metrics_dict[name] = {
                    'train': train_metrics,
                    'validation': val_metrics
                }

                if val_metrics['roc_auc'] > best_auc:
                    best_auc = val_metrics['roc_auc']
                    best_model = model  # 更新best_model

                plot_roc_pr_curves(y_val, y_val_prob, name)
                
                if hasattr(model, 'feature_importances_'):
                    plot_feature_importance(model, feature_columns, name)
                # ==== 在模型评估部分添加 ====
                if isinstance(model, RandomForestClassifier):
                    try:
                        # 确保只记录存在的指标
                        val_metrics['oob_score'] = model.oob_score_ if hasattr(model, 'oob_score_') else np.nan
                        logging.info(f"[{name}] OOB Score: {val_metrics['oob_score']:.4f}")
                    except Exception as e:
                        logging.warning(f"[{name}] OOB score获取失败: {str(e)}")
            except Exception as e:
                logging.error(f"{name}训练失败: {str(e)}")
                continue
        

        

        # ==== MLP训练部分 ====
        logging.info("Training MLP model...")
        convergence_history = {}  # Initialize convergence_history as an empty dictionary

        metrics_dict = {}  # Initialize metrics_dict as an empty dictionary

               # ==== 训练MLP ====
        # ==== MLP 训练与评估 ====
        try:
            nn_model = build_mlp_model(X_train.shape[1])
            history = nn_model.fit(
                X_train_split, y_train_split,
                validation_data=(X_val, y_val),
                epochs=100,
                batch_size=64,
                callbacks=[early_stopping, reduce_lr],
                verbose=1
            )

            # --- 预测验证集 ---
            y_val_prob_nn = nn_model.predict(X_val).flatten()  # 确保预测步骤在此处完成
            y_val_pred_nn = (y_val_prob_nn > 0.5).astype(int)

            # --- 评估模型 ---
            mlp_metrics = classification_report(y_val, y_val_pred_nn, output_dict=True)
            logging.info(
                f"MLP 模型评分:\n"
                f"Precision: {mlp_metrics['weighted avg']['precision']:.4f}\n"
                f"Recall: {mlp_metrics['weighted avg']['recall']:.4f}\n"
                f"F1-score: {mlp_metrics['weighted avg']['f1-score']:.4f}\n"
                f"Accuracy: {mlp_metrics['accuracy']:.4f}"
            )

        except Exception as e:
            logging.error(f"MLP 训练或评估失败: {str(e)}")
            y_val_prob_nn = None  # 显式初始化防止未定义

            # MLP特征重要性分析
            try:
                sample_size = min(1000, len(X_val))
                perm_result = permutation_importance(
                    nn_model, X_val[:sample_size], y_val[:sample_size],
                    n_repeats=3,
                    random_state=42,
                    n_jobs=-1
                )

                plt.figure(figsize=(12, 6))
                sorted_idx = perm_result.importances_mean.argsort()[::-1]
                plt.boxplot(
                    perm_result.importances[sorted_idx].T,
                    vert=False,
                    labels=np.array(feature_columns)[sorted_idx]
                )
                plt.title("MLP Permutation Importance")
                plt.tight_layout()
                plt.savefig('mlp_feature_importance.png', dpi=300, bbox_inches='tight')
                plt.close()
                
            except Exception as e:
                logging.error(f"MLP特征重要性分析失败: {str(e)}")

            # 评估MLP
            y_train_prob_nn = nn_model.predict(X_train_split).flatten()
            y_val_prob_nn = nn_model.predict(X_val).flatten()
            
            metrics_dict["MLP"] = {
                'train': {
                    'accuracy': accuracy_score(y_train_split, y_train_prob_nn > 0.5),
                    'roc_auc': roc_auc_score(y_train_split, y_train_prob_nn),
                    'pr_auc': average_precision_score(y_train_split, y_train_prob_nn)
                },
                'validation': {
                    'accuracy': accuracy_score(y_val, y_val_prob_nn > 0.5),
                    'roc_auc': roc_auc_score(y_val, y_val_prob_nn),
                    'pr_auc': average_precision_score(y_val, y_val_prob_nn)
                }
            }

            if metrics_dict["MLP"]['validation']['roc_auc'] > best_auc:
                best_auc = metrics_dict["MLP"]['validation']['roc_auc']
                best_model = nn_model

        except Exception as e:
            logging.error(f"MLP训练失败: {str(e)}")
            raise

        # ==== 绘制全局收敛曲线 ====
        try:
            plt.figure(figsize=(14, 6))
            colors = plt.cm.tab10.colors
            for idx, (name, history) in enumerate(convergence_history.items()):
                if 'loss' in history:
                    plt.plot(history['loss'], color=colors[idx], label=f'{name} Train')
                if 'val_loss' in history:
                    plt.plot(history['val_loss'], '--', color=colors[idx], label=f'{name} Val')
            plt.title('Training Loss Convergence')
            plt.ylabel('Loss')
            plt.xlabel('Iterations')
            plt.legend(bbox_to_anchor=(1.05, 1))
            plt.tight_layout()
            plt.savefig('all_models_convergence.png', dpi=300, bbox_inches='tight')
            plt.close()
        except Exception as e:
            logging.error(f"全局收敛曲线生成失败: {str(e)}")

        curve_data = {
            "XGBoost": model.predict_proba(X_val)[:, 1],
            "LightGBM": model.predict_proba(X_val)[:, 1],
            "RandomForest": model.predict_proba(X_val)[:, 1],
            "LogisticRegression": model.predict_proba(X_val)[:, 1],
            "MLP": y_val_prob_nn
        }

        return (best_model, best_auc, metrics_dict, convergence_history,
                tuned_models, X_train_split, y_train_split, X_val, y_val, curve_data)
    except Exception as e:
            logging.error(f"模型训练失败: {str(e)}", exc_info=True)
            # 返回默认模型防止崩溃
            default_model = LogisticRegression().fit(X_train, y_train)
            return default_model, 0.5, {}, {}

def plot_convergence(history, model_name):
    """增强容错性的绘图函数"""
    plt.figure(figsize=(12, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    has_train_loss = 'loss' in history and len(history['loss']) > 0
    has_val_loss = 'val_loss' in history and len(history['val_loss']) > 0
    
    if has_train_loss:
        plt.plot(history['loss'], label='Train Loss')
    if has_val_loss:
        plt.plot(history['val_loss'], '--', label='Validation Loss')
    
    if has_train_loss or has_val_loss:
        plt.title(f'{model_name} Loss Convergence')
        plt.ylabel('Loss')
        plt.xlabel('Iterations')
        plt.legend(loc='best')  # 确保图例显示
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    has_train_acc = 'accuracy' in history and len(history['accuracy']) > 0
    has_val_acc = 'val_accuracy' in history and len(history['val_accuracy']) > 0
    
    if has_train_acc:
        plt.plot(history['accuracy'], label='Train Accuracy')
    if has_val_acc:
        plt.plot(history['val_accuracy'], '--', label='Validation Accuracy')
    
    if has_train_acc or has_val_acc:
        plt.title(f'{model_name} Accuracy Convergence')
        plt.ylabel('Accuracy')
        plt.xlabel('Iterations')
        plt.legend(loc='best')  # 确保图例显示
    
    # 当没有任何数据时跳过保存
    if has_train_loss or has_val_loss or has_train_acc or has_val_acc:
        plt.tight_layout()
        plt.savefig(f'{model_name.replace(" ", "_")}_convergence.png', dpi=300, bbox_inches='tight')
    plt.close()

# 可视化函数
def plot_roc_pr_curves(y_true, y_prob, model_name):
    # ROC曲线
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Guess')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} ROC Curve')
    plt.legend(loc="lower right")
    
    # PR曲线
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    pr_auc = average_precision_score(y_true, y_prob)
    
    plt.subplot(1, 2, 2)
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (area = {pr_auc:.2f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title(f'{model_name} Precision-Recall Curve')
    plt.legend(loc="upper right")
    
    plt.tight_layout()
    plt.savefig(f'{model_name}_curves.png', dpi=300, bbox_inches='tight')
    plt.show()

def plot_feature_importance(model, feature_names, model_name):
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        plt.figure(figsize=(12, 6))
        plt.title(f"{model_name} Feature Importance")
        plt.bar(range(len(importances)), importances[indices], align="center")
        plt.xticks(range(len(importances)), np.array(feature_names)[indices], rotation=90)  # 确保与 bar 的位置一致
        plt.xlim([-1, len(importances)])
        plt.tight_layout()
        plt.savefig(f'{model_name}_feature_importance.png')
        plt.show()

def safe_sampling(data, size):
    """通用的安全采样函数"""
    try:
        size = min(size, len(data))
        if hasattr(data, 'iloc'):  # Pandas对象
            return data.iloc[np.random.choice(len(data), size=size, replace=False)]
        else:  # Numpy数组
            return data[np.random.choice(len(data), size=size, replace=False)]
    except Exception as e:
        logging.error(f"采样失败: {str(e)}")
        return data[:size] if hasattr(data, '__getitem__') else data

def plot_combined_curves(curve_data, y_true, filename_prefix='combined'):
    """
    绘制所有模型的ROC和PR曲线对比图（排除MLP）。
    """
    try:
        plt.figure(figsize=(14, 6))
        
        # ROC曲线
        plt.subplot(1, 2, 1)
        colors = plt.cm.tab10.colors
        has_valid_curve = False  # 检查是否有有效曲线
        for idx, (name, y_prob) in enumerate(curve_data.items()):
            if y_prob is None or name == "MLP":  # 跳过MLP
                continue
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, color=colors[idx], lw=2, label=f'{name} (AUC={roc_auc:.2f})')
            has_valid_curve = True
        
        plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random Guess')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curve Comparison')
        if has_valid_curve:
            plt.legend(loc="lower right")

        # PR曲线
        plt.subplot(1, 2, 2)
        has_valid_curve = False  # 重置检查标志
        for idx, (name, y_prob) in enumerate(curve_data.items()):
            if y_prob is None or name == "MLP":  # 跳过MLP
                continue
            precision, recall, _ = precision_recall_curve(y_true, y_prob)
            pr_auc = average_precision_score(y_true, y_prob)
            plt.plot(recall, precision, color=colors[idx], lw=2, label=f'{name} (AP={pr_auc:.2f})')
            has_valid_curve = True
        
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('PR Curve Comparison')
        if has_valid_curve:
            plt.legend(loc="upper right")

        plt.tight_layout()
        plt.savefig(f'{filename_prefix}_roc_pr_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
        logging.info(f"Combined ROC and PR curves saved as {filename_prefix}_roc_pr_curves.png")
    except Exception as e:
        logging.error(f"Failed to plot combined curves: {str(e)}")

def plot_enhanced_tsne(X, y, feature_names=None, 
                      title="t-SNE Visualization",
                      perplexity=None, learning_rate=200,filename='tsne_result.png', 
                      n_iter=1500, sample_size=2000,
                      random_state=42, figsize=(12, 8)):
    """
    增强版t-SNE可视化（解决点密集问题）
    
    参数:
        X: 特征矩阵
        y: 目标标签
        feature_names: 特征名称列表
        title: 图表标题
        perplexity: t-SNE困惑度
        learning_rate: 学习率
        n_iter: 迭代次数
        sample_size: 采样大小
        random_state: 随机种子
        figsize: 图像尺寸
    """
    try:
        # ===== 1. 数据准备 =====
        # 智能采样（保持类别比例）
        if X.shape[0] > sample_size:
            X_sample, _, y_sample, _ = train_test_split(
                X, y, train_size=sample_size, 
                stratify=y, random_state=random_state)
        else:
            X_sample, y_sample = X, y
        
        # 标准化
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_sample)
        
        # ===== 2. 降维处理 =====
        # PCA预降维（加速计算）
        n_components = min(30, X_scaled.shape[1])
        pca = PCA(n_components=n_components, random_state=random_state)
        X_pca = pca.fit_transform(X_scaled)
        
        # 自动设置perplexity
        final_perplexity = min(50, max(5, int(np.sqrt(len(X_sample))))) if perplexity is None else perplexity
        
        # t-SNE降维
        tsne = TSNE(
            n_components=2,
            perplexity=final_perplexity,
            learning_rate=learning_rate,
            n_iter=n_iter,
            random_state=random_state,
            n_jobs=-1,
            method='barnes_hut',
            angle=0.5
        )
        X_tsne = tsne.fit_transform(X_pca)
        
        # ===== 3. 可视化增强 =====
        plt.figure(figsize=figsize, dpi=120)
        
        # 动态调整可视化参数
        colors = ['#E74C3C', '#3498DB']  # 红/蓝高对比
        markers = ['o', 's']  # 圆形/方形区分类别
        class_names = ['Class 0', 'Class 1']
        
        for i, cls in enumerate(np.unique(y_sample)):
            mask = (y_sample == cls)
            plt.scatter(
                X_tsne[mask, 0], X_tsne[mask, 1],
                c=colors[i],
                label=class_names[i],
                alpha=0.7,  # 透明度
                edgecolors='w',  # 白色轮廓
                linewidths=0.5,  # 轮廓线宽
                s=50 + 30*i,  # 类别差异化大小
                marker=markers[i]  # 差异化标记
            )
        
        # 添加决策边界
        try:
            lr = LogisticRegression(max_iter=1000).fit(X_tsne, y_sample)
            DecisionBoundaryDisplay.from_estimator(
                lr, X_tsne, response_method="predict",
                alpha=0.2, grid_resolution=1000,
                cmap=ListedColormap(colors), ax=plt.gca()
            )
        except Exception as e:
            print(f"Decision boundary error: {str(e)}")
        
        # ===== 4. 图表装饰 =====
        # 标题和标签
        short_features = ', '.join(feature_names[:3]) + '...' if feature_names else ''
        plt.title(f"{title}\nFeatures: {short_features}", pad=20)
        plt.xlabel("t-SNE Dimension 1", labelpad=10)
        plt.ylabel("t-SNE Dimension 2", labelpad=10)
        
        # 添加类别分布信息
        class_counts = np.bincount(y_sample)
        plt.legend(
            title=f"Class Distribution\n0: {class_counts[0]} ({class_counts[0]/len(y_sample):.1%})\n1: {class_counts[1]} ({class_counts[1]/len(y_sample):.1%})",
            loc='upper right'
        )
        
        # 网格和背景
        plt.grid(True, linestyle='--', alpha=0.3)
        plt.gca().set_facecolor('#f5f5f5')
        # ===== 4. 图表装饰 =====
        # ...（保持原有的装饰代码不变）...

        plt.tight_layout()

        # ==== 新增：图像保存 ====
        plt.savefig(filename, dpi=300, bbox_inches='tight')  # 使用传入的filename参数
        plt.close()  # 关键！释放内存

        return X_tsne  # 依然返回数据
        
    except Exception as e:
        print(f"t-SNE visualization failed: {str(e)}")
        raise

def plot_feature_correlation(X, feature_columns, figsize=(12, 10)):
    """
    安全优化版（完全兼容原代码）
    修改点：
    1. 添加annot=True显示数值
    2. 自动处理字体重叠
    3. 保留所有原有参数
    """
    try:
        corr_matrix = pd.DataFrame(X, columns=feature_columns).corr()
        
        plt.figure(figsize=figsize)
        
        # 自动调整字体大小（根据特征数量）
        annot_size = 8 if len(feature_columns) > 15 else 10
        
        sns.heatmap(
            corr_matrix,
            annot=True,                  # 关键修改：显示数值
            annot_kws={"size": annot_size}, # 动态字体
            fmt=".2f",                   # 统一两位小数
            cmap='coolwarm',             # 保持原颜色
            center=0,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8}     # 保持原颜色条
        )
        
        # 保持原标签处理方式
        plt.xticks(rotation=45, ha='right', fontsize=10)
        plt.yticks(fontsize=10)
        plt.title('Feature Correlation Heatmap', fontsize=12)
        
        plt.tight_layout()
        plt.savefig('feature_correlation.png', bbox_inches='tight')
        plt.show()
        
    except Exception as e:
        logging.error(f"Plot correlation failed: {e}")
        raise

def plot_learning_curves(history, filename):
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Train Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['auc'], label='Train AUC')  # 确保与compile中的name一致
    plt.plot(history.history['val_auc'], label='Validation AUC')
    plt.title('Model AUC')
    plt.ylabel('AUC')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.show()

# +++ 新增函数：绘制所有模型的收敛曲线 +++
def plot_all_convergence(history_dict, model_names, filename='all_convergence.png'):
    """
    绘制所有模型的收敛曲线对比图
    """
    plt.figure(figsize=(14, 6))
    
    # 损失对比
    plt.subplot(1, 2, 1)
    for name in model_names:
        if 'loss' in history_dict[name]:
            plt.plot(history_dict[name]['loss'], label=f'{name} Train')
        if 'val_loss' in history_dict[name]:
            plt.plot(history_dict[name]['val_loss'], '--', label=f'{name} Val')
    plt.title('Loss Convergence Comparison')
    plt.ylabel('Loss')
    plt.xlabel('Epoch/Iteration')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # 准确率对比
    plt.subplot(1, 2, 2)
    for name in model_names:
        if 'accuracy' in history_dict[name]:
            plt.plot(history_dict[name]['accuracy'], label=f'{name} Train')
        if 'val_accuracy' in history_dict[name]:
            plt.plot(history_dict[name]['val_accuracy'], '--', label=f'{name} Val')
    plt.title('Accuracy Convergence Comparison')
    plt.ylabel('Accuracy')
    plt.xlabel('Epoch/Iteration')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

# +++ 新增函数：MLP特征重要性分析 +++
def plot_mlp_feature_importance(model, feature_names, X_sample, y_sample, filename='mlp_feature_importance.png'):
    """
    MLP特征重要性分析（排列重要性 + 权重分析）
    """
    # 排列重要性
    perm_result = permutation_importance(
        model, X_sample, y_sample,
        n_repeats=5,
        random_state=42,
        n_jobs=-1
    )
    
    # 权重重要性（第一层）
    weights = np.abs(model.layers[0].get_weights()[0])
    weight_importance = np.mean(weights, axis=1)
    
    # 可视化
    plt.figure(figsize=(14, 6))
    
    # 排列重要性
    plt.subplot(1, 2, 1)
    sorted_idx = perm_result.importances_mean.argsort()[::-1]
    plt.boxplot(
        perm_result.importances[sorted_idx].T,
        vert=False,
        labels=np.array(feature_names)[sorted_idx]
    )
    plt.title("Permutation Importance")
    
    # 权重重要性
    plt.subplot(1, 2, 2)
    sorted_idx_w = weight_importance.argsort()[::-1]
    plt.barh(
        np.array(feature_names)[sorted_idx_w],
        weight_importance[sorted_idx_w]
    )
    plt.title("First Layer Weight Importance")
    
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()

def plot_training_history(history):
    plt.figure(figsize=(14, 5))
    
    # Loss curve
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss Curve')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend()
    
    # AUC curve
    plt.subplot(1, 2, 2)
    plt.plot(history.history['auc'], label='Training AUC')
    plt.plot(history.history['val_auc'], label='Validation AUC')
    plt.title('Model AUC Curve')
    plt.ylabel('AUC')
    plt.xlabel('Epoch')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('mlp_training_history.png')
    plt.show()

def visualize_metrics(metrics_dict):
    # 准备数据
    models = list(metrics_dict.keys())
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc', 'pr_auc']
    
    # 创建训练和验证指标的数据框
    train_data = []
    val_data = []
    for model in models:
        train_data.append([metrics_dict[model]['train'][m] for m in metrics])
        val_data.append([metrics_dict[model]['validation'][m] for m in metrics])
    
    train_df = pd.DataFrame(train_data, index=models, columns=metrics)
    val_df = pd.DataFrame(val_data, index=models, columns=metrics)
    
    # 绘制训练指标
    plt.figure(figsize=(14, 6))
    train_df.plot(kind='bar', rot=45, ax=plt.gca())
    plt.title('Training Metrics Comparison')
    plt.ylabel('Score')
    plt.ylim(0, 1.1)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig('train_metrics_comparison.png')
    plt.show()
    
    # 绘制验证指标
    plt.figure(figsize=(14, 6))
    val_df.plot(kind='bar', rot=45, ax=plt.gca())
    plt.title('Validation Metrics Comparison')
    plt.ylabel('Score')
    plt.ylim(0, 1.1)
    plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.tight_layout()
    plt.savefig('val_metrics_comparison.png')
    plt.show()
    
    # 绘制过拟合分析图
    overfit_scores = {}
    for model in models:
        overfit_scores[model] = metrics_dict[model]['train']['roc_auc'] - metrics_dict[model]['validation']['roc_auc']
    
    plt.figure(figsize=(10, 5))
    plt.bar(overfit_scores.keys(), overfit_scores.values())
    plt.title('Overfitting Analysis (Train AUC - Validation AUC)')
    plt.ylabel('Overfitting Score')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('overfitting_analysis.png')
    plt.show()

def plot_convergence(history, model_name):
    """通用收敛曲线绘制函数"""
    plt.figure(figsize=(12, 5))
    
    # 损失曲线
    plt.subplot(1, 2, 1)
    if 'loss' in history and len(history['loss']) > 0:
        plt.plot(history['loss'], label='Train Loss')
    if 'val_loss' in history and len(history['val_loss']) > 0:
        plt.plot(history['val_loss'], '--', label='Validation Loss')
    plt.title(f'{model_name} Loss Convergence')
    plt.ylabel('Loss')
    plt.xlabel('Iterations/Epochs')
    plt.legend()
    
    # 准确率曲线
    plt.subplot(1, 2, 2)
    if 'accuracy' in history and len(history['accuracy']) > 0:
        plt.plot(history['accuracy'], label='Train Accuracy')
    if 'val_accuracy' in history and len(history['val_accuracy']) > 0:
        plt.plot(history['val_accuracy'], '--', label='Validation Accuracy')
    plt.title(f'{model_name} Accuracy Convergence')
    plt.ylabel('Accuracy')
    plt.xlabel('Iterations/Epochs')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(f'{model_name.replace(" ", "_")}_convergence.png', dpi=300, bbox_inches='tight')
    plt.close()

def plot_all_convergence(history_dict):
    """所有模型收敛对比图"""
    plt.figure(figsize=(14, 6))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
    
    for idx, (name, history) in enumerate(history_dict.items()):
        if 'loss' in history:
            plt.plot(history['loss'], color=colors[idx], label=f'{name} Train')
        if 'val_loss' in history:
            plt.plot(history['val_loss'], color=colors[idx], linestyle='--', label=f'{name} Val')
    
    plt.title('Training Loss Convergence Comparison')
    plt.ylabel('Loss')
    plt.xlabel('Training Iterations')
    plt.legend(bbox_to_anchor=(1.05, 1))
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig('all_models_convergence.png', dpi=300, bbox_inches='tight')
    plt.close()

def save_results(ids, y_test_prob, y_test_pred, test_df, output_path):
    try:
        test_df['Total_PastDue'] = (
            test_df['NumberOfTime30-59DaysPastDueNotWorse'] + 
            test_df['NumberOfTime60-89DaysPastDueNotWorse'] + 
            test_df['NumberOfTimes90DaysLate']
        )
        test_df['Income_Debt_Ratio'] = test_df['MonthlyIncome'] / (test_df['DebtRatio'] + 1e-5)
        
        output = pd.DataFrame({
            "id": ids,
            "SeriousDlqin2yrs_Probability": y_test_prob,
            "SeriousDlqin2yrs_Prediction": y_test_pred,
            "Total_PastDue": test_df["Total_PastDue"],
            "Income_Debt_Ratio": test_df["Income_Debt_Ratio"]
        })
        
        # 添加风险等级
        output['Risk_Level'] = pd.cut(
            output['SeriousDlqin2yrs_Probability'],
            bins=[0, 0.2, 0.5, 0.8, 1],
            labels=['Low', 'Medium', 'High', 'Very High'],
            include_lowest=True
        )
        
        output.to_excel(output_path, index=False)
        logging.info(f"预测结果已保存到 {output_path}")
        
        # 保存概率分布图
        plt.figure(figsize=(10, 6))
        sns.histplot(output['SeriousDlqin2yrs_Probability'], bins=50, kde=True)
        plt.title('Predicted Probability Distribution')
        plt.xlabel('Probability of Serious Delinquency')
        plt.ylabel('Count')
        plt.tight_layout()
        plt.savefig('probability_distribution.png')
        plt.show()
        
    except Exception as e:
        logging.error(f"保存结果失败: {e}")
        raise

def main():
    try:
        # 1. 初始化配置
        train_path = r"C:\Users\lenovo\Desktop\cs-cleaningtraining.xlsx"
        test_path = r"C:\Users\lenovo\Desktop\cs-cleaningtest.xlsx"
        output_path = r"C:\Users\lenovo\Desktop\cs-predictions.xlsx"
        
        # 2. 数据加载与预处理
        train_df, test_df = load_data(train_path, test_path)
        logging.info(f"训练数据形状: {train_df.shape} | 测试数据形状: {test_df.shape}")
        
        X_train, y_train, X_test, ids, scaler, feature_columns, X_train_raw = preprocess_data(train_df, test_df)
        
        # 3. 处理类别不平衡
        smote = SMOTE(random_state=42)
        X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
        logging.info(f"SMOTE处理后数据形状: {X_train_res.shape}")

        # 4. 数据可视化
        visualize_data(X_train_res, y_train_res, feature_columns)

        # 5. 模型训练与评估
        best_model, best_auc, metrics_dict, convergence_history, tuned_models, X_train_split, y_train_split, X_val, y_val, y_val_prob_nn = train_and_evaluate_models(
            X_train_res, y_train_res, feature_columns
        )
        logging.info(f"最佳模型: {type(best_model).__name__} | 验证AUC: {best_auc:.4f}")

        # 绘制全局收敛曲线
        if convergence_history:  # 确保字典不为空
            plot_all_convergence(convergence_history)
        
        # 定义 curve_data，包含每个模型的预测概率
        curve_data = {
            "XGBoost": tuned_models["XGBoost"].predict_proba(X_val)[:, 1] if "XGBoost" in tuned_models and tuned_models["XGBoost"] else None,
            "LightGBM": tuned_models["LightGBM"].predict_proba(X_val)[:, 1] if "LightGBM" in tuned_models and tuned_models["LightGBM"] else None,
            "RandomForest": tuned_models["RandomForest"].predict_proba(X_val)[:, 1] if "RandomForest" in tuned_models and tuned_models["RandomForest"] else None,
            "LogisticRegression": tuned_models["LogisticRegression"].predict_proba(X_val)[:, 1] if "LogisticRegression" in tuned_models and tuned_models["LogisticRegression"] else None,
            "MLP": y_val_prob_nn if 'y_val_prob_nn' in locals() else None
        }

        # 确保至少有一个模型的预测概率可用
        if any(curve_data.values()):
            # 绘制所有模型的ROC和PR曲线
            plot_combined_curves(curve_data, y_val, 'all_models')
        else:
            logging.warning("No valid predictions available for combined curve plotting.")
            
    except Exception as e:
        logging.error(f"主流程错误: {str(e)}", exc_info=True)
        # 尝试在可用时保存与解释模型；任何错误都只记录，不再次遮蔽原始异常
        try:
            if 'best_model' in locals():
                try:
                    save_and_explain_model(best_model, scaler, X_train_res, feature_columns)
                except Exception as ee:
                    logging.error(f"保存/解释模型失败: {ee}", exc_info=True)

                try:
                    y_test_prob, y_test_pred = predict_test_set(best_model, X_test, feature_columns)
                    save_results(ids, y_test_prob, y_test_pred, test_df, output_path)
                    logging.info("流程执行完毕！结果已保存至: " + output_path)
                except Exception as ee:
                    logging.error(f"测试集预测或结果保存失败: {ee}", exc_info=True)
        except Exception:
            logging.error("在错误处理路径中发生未处理异常", exc_info=True)
        # 重新抛出原始异常，调用者可以决定如何处理
        raise

    return best_model, best_auc, metrics_dict, convergence_history, tuned_models, X_train_split, y_train_split, X_val, y_val

# ========== 辅助函数 ==========
def visualize_data(X_train_res, y_train_res, feature_columns):
    """数据可视化模块"""
    try:
        # 采样数据用于可视化
        sample_size = min(5000, len(X_train_res))
        X_sample, y_sample = safe_sampling(X_train_res, sample_size), safe_sampling(y_train_res, sample_size)
        
        # t-SNE可视化
        plot_enhanced_tsne(
            X_sample, y_sample,
            feature_names=feature_columns,
            title="Credit Risk t-SNE",
            filename='credit_risk_tsne.png',
            perplexity=35,
            n_iter=2000
        )
        
        # 特征相关性热力图
        plot_feature_correlation(X_sample, feature_columns)
        
    except Exception as e:
        logging.warning(f"数据可视化跳过: {str(e)}")

def save_and_explain_model(model, scaler, X_train, feature_columns):
    """模型保存与解释模块"""
    try:
        # 模型保存
        if isinstance(model, Sequential):
            model.save('best_model.h5')
        else:
            joblib.dump(model, 'best_model.pkl')
        joblib.dump(scaler, 'scaler.pkl')
        
        # 模型解释
        explainer = ModelExplainer(model, X_train[:1000], feature_columns)
        
        if isinstance(model, Sequential):
            # MLP特征重要性分析
            explainer.mlp_feature_importance(
                X_train[:500], 
                np.random.randint(0, 2, size=500),  # 模拟标签
                filename='mlp_global_importance.png'
            )
        else:
            # 传统模型解释
            explainer.shap_analysis(X_train[:500], plot_type='summary')
            for idx in [10, 50, 100]:
                if idx < len(X_train):
                    explainer.lime_analysis(X_train, sample_idx=idx)
                    
    except Exception as e:
        logging.error(f"模型解释失败: {str(e)}")

def predict_test_set(model, X_test, feature_columns):
    """测试集预测模块"""
    try:
        if isinstance(model, Sequential):
            y_prob = model.predict(X_test).flatten()
            y_pred = (y_prob > 0.5).astype(int)
        else:
            X_test_df = pd.DataFrame(X_test, columns=feature_columns)
            y_pred = model.predict(X_test_df)
            y_prob = model.predict_proba(X_test_df)[:, 1]
        return y_prob, y_pred
    except Exception as e:
        logging.error(f"预测失败: {str(e)}")
        raise

# ========== 主程序入口 ==========
if __name__ == "__main__":
    # 初始化日志和内存监控
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levellevel)s - %(message)s',
        handlers=[
            logging.FileHandler('credit_risk.log'),
            logging.StreamHandler()
        ]
    )
    
    try:
        logging.info(f"初始内存使用: {psutil.Process().memory_info().rss/1024/1024:.2f} MB")
        # 调用主函数并接收返回值
        best_model, best_auc, metrics_dict, convergence_history, tuned_models, X_train_split, y_train_split, X_val, y_val = main()
        
        # 修复逻辑回归和随机森林训练过程曲线未显示的问题
        for name, model in tuned_models.items():
            model_history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
            
            try:
                # ==== 逻辑回归 ====
                if isinstance(model, LogisticRegression):
                    model.fit(X_train_split, y_train_split)
                    if hasattr(model, 'loss_curve_'):
                        model_history['loss'] = model.loss_curve_
                    # 添加伪验证损失（逻辑回归无验证损失记录）
                    model_history['val_loss'] = [np.nan] * len(model_history['loss'])
                    model_history['accuracy'] = [np.nan] * len(model_history['loss'])
                    model_history['val_accuracy'] = [np.nan] * len(model_history['loss'])

                # ==== 随机森林 ====
                elif isinstance(model, RandomForestClassifier):
                    model.set_params(warm_start=False)  # 禁用 warm_start
                    model.fit(X_train_split, y_train_split)
                    # 随机森林无训练过程记录，手动填充伪数据
                    model_history['loss'] = [np.nan] * 10
                    model_history['val_loss'] = [np.nan] * 10
                    model_history['accuracy'] = [np.nan] * 10
                    model_history['val_accuracy'] = [np.nan] * 10

                # 记录历史并绘制曲线
                convergence_history[name] = model_history
                plot_convergence(model_history, name)

            except Exception as e:
                logging.error(f"{name}训练过程记录失败: {str(e)}")
                continue

    except Exception as e:
        logging.critical(f"程序崩溃: {str(e)}", exc_info=True)
    finally:
        logging.info(f"最终内存使用: {psutil.Process().memory_info().rss/1024/1024:.2f} MB")
        logging.info("程序结束！")

        logging.info("程序结束！")

# 修复逻辑回归和随机森林训练过程曲线未显示的问题
for name, model in tuned_models.items():
    model_history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
    
    try:
        # ==== 逻辑回归 ====
        if isinstance(model, LogisticRegression):
            model.fit(X_train_split, y_train_split)
            if hasattr(model, 'loss_curve_'):
                model_history['loss'] = model.loss_curve_
            # 添加伪验证损失（逻辑回归无验证损失记录）
            model_history['val_loss'] = [np.nan] * len(model_history['loss'])
            model_history['accuracy'] = [np.nan] * len(model_history['loss'])
            model_history['val_accuracy'] = [np.nan] * len(model_history['loss'])

        # ==== 随机森林 ====
        elif isinstance(model, RandomForestClassifier):
            model.set_params(warm_start=False)  # 禁用 warm_start
            model.fit(X_train_split, y_train_split)
            # 随机森林无训练过程记录，手动填充伪数据
            model_history['loss'] = [np.nan] * 10
            model_history['val_loss'] = [np.nan] * 10
            model_history['accuracy'] = [np.nan] * 10
            model_history['val_accuracy'] = [np.nan] * 10

        # 记录历史并绘制曲线
        convergence_history[name] = model_history
        plot_convergence(model_history, name)

    except Exception as e:
        logging.error(f"{name}训练过程记录失败: {str(e)}")
        continue

# 输出 MLP 模型的评分
try:
    # 确保 y_val_prob_nn 已定义
    if 'y_val_prob_nn' not in locals():
        y_val_prob_nn = best_model.predict(X_val).flatten() if isinstance(best_model, Sequential) else None

    # 评估 MLP 模型
    if y_val_prob_nn is not None:
        y_val_pred_nn = (y_val_prob_nn > 0.5).astype(int)
        mlp_metrics = classification_report(y_val, y_val_pred_nn, output_dict=True)
        logging.info(f"MLP 模型评分:\n"
                    f"Precision: {mlp_metrics['weighted avg']['precision']:.4f}\n"
                    f"Recall: {mlp_metrics['weighted avg']['recall']:.4f}\n"
                    f"F1-score: {mlp_metrics['weighted avg']['f1-score']:.4f}\n"
                    f"Accuracy: {mlp_metrics['accuracy']:.4f}")
except Exception as e:
    logging.error(f"MLP 模型评分计算失败: {str(e)}")


