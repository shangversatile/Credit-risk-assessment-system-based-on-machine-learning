import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder, KBinsDiscretizer
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (classification_report, roc_auc_score,
                           confusion_matrix, f1_score, precision_score,
                           recall_score, ConfusionMatrixDisplay, RocCurveDisplay,
                           average_precision_score, precision_recall_curve)
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from collections import Counter
import matplotlib.pyplot as plt
import shap
import warnings
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
warnings.filterwarnings('ignore')

# 创建保存图片的目录
if not os.path.exists('model_plots'):
    os.makedirs('model_plots')

# 设置中文字体显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams['figure.dpi'] = 600  # 设置全局DPI
plt.rcParams['savefig.dpi'] = 600  # 设置保存图片的DPI

# 1. 增强数据预处理和特征工程
def load_and_preprocess(filepath):
    """安全加载数据并执行鲁棒预处理"""
    df = pd.read_csv(filepath)
    
    # 处理缺失值
    df.replace(['?', 'NA', 'N/A', '', ' ', 'NaN', 'nan'], np.nan, inplace=True)
    initial_count = len(df)
    df.dropna(inplace=True)
    print(f"原始数据量: {initial_count} | 清洗后: {len(df)} (删除{initial_count-len(df)}行)")
    
    # 标准化二进制特征
    binary_cols = ['HasMortgage', 'HasDependents', 'HasCoSigner']
    binary_map = {'Yes':1, 'No':0, 'Y':1, 'N':0, 'yes':1, 'no':0, '1':1, '0':0}
    for col in binary_cols:
        if col in df.columns:
            df[col] = (df[col].astype(str).str.strip().str.title()
                      .map(binary_map).fillna(0).astype(int))
    
    # 关键特征工程
    # 金融比率特征
    df['DebtToIncome'] = np.log1p(df['LoanAmount'] / (df['Income'] + 1))
    df['PaymentToIncome'] = np.log1p(
        (df['LoanAmount'] * df['InterestRate']/1200) / 
        (1 - (1 + df['InterestRate']/1200)**(-df['LoanTerm'])) / 
        (df['Income']/12 + 1))
    df['LoanToValue'] = df['LoanAmount'] / (df['Income'] * 3)
    df['CreditUtilization'] = df['NumCreditLines'] / (df['CreditScore'] + 1)
    
    # 时间相关特征
    df['CreditAge'] = df['Age'] - df['MonthsEmployed']/12
    df['EmploymentStability'] = df['MonthsEmployed'] / df['Age']
    
    # 交互特征
    df['ScoreIncomeInteraction'] = df['CreditScore'] * df['Income']
    df['RateTermInteraction'] = df['InterestRate'] * df['LoanTerm']
    
    # 非线性变换
    df['LogIncome'] = np.log1p(df['Income'])
    df['SqrtLoanAmount'] = np.sqrt(df['LoanAmount'])
    
    # 分箱特征
    binner = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
    df['AgeBin'] = binner.fit_transform(df[['Age']]).astype(int)
    df['IncomeBin'] = binner.fit_transform(df[['Income']]).astype(int)
    
    # 确保目标变量为整数
    df['Default'] = df['Default'].astype(int)
    
    return df

# 2. 改进的采样策略
def balanced_sampling(X, y, sampling_strategy='hybrid', random_seed=42):
    """
    综合采样策略
    hybrid: 先下采样多数类，再SMOTE过采样
    """
    np.random.seed(random_seed)
    
    if sampling_strategy == 'hybrid':
        # 先下采样到4:1比例
        rus = RandomUnderSampler(sampling_strategy=0.2, random_state=random_seed)
        X_res, y_res = rus.fit_resample(X, y)
        # 再SMOTE过采样到1:1
        smote = SMOTE(random_state=random_seed)
        X_res, y_res = smote.fit_resample(X_res, y_res)
        return X_res, y_res
    else:
        # 默认SMOTE
        smote = SMOTE(random_state=random_seed)
        return smote.fit_resample(X, y)

# 3. 自动特征处理管道
def build_preprocessor():
    """构建自动处理数值和分类特征的管道"""
    # 数值特征处理
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    # 分类特征处理
    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # 分箱特征处理
    bin_pipe = Pipeline([
        ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    return ColumnTransformer([
        ('num', num_pipe, make_column_selector(dtype_include=np.number)),
        ('cat', cat_pipe, make_column_selector(dtype_include=object)),
        ('bin', bin_pipe, ['AgeBin', 'IncomeBin'])  # 明确指定分箱列
    ], remainder='drop')

# 4. 模型解释性分析
def explain_model(model, X_test, y_test, feature_names, model_name):
    """执行模型解释性分析"""
    try:
        # 特征重要性分析
        if model_name in ['XGBoost', 'LightGBM', 'RandomForest']:
            # 树模型的特征重要性
            plt.figure(figsize=(12, 8))
            if hasattr(model.named_steps['classifier'], 'feature_importances_'):
                importances = model.named_steps['classifier'].feature_importances_
                indices = np.argsort(importances)[::-1][:20]  # 只显示前20个重要特征
                plt.title(f'{model_name} 特征重要性 (Top 20)')
                plt.barh(range(len(indices)), importances[indices], color='b', align='center')
                plt.yticks(range(len(indices)), [feature_names[i] for i in indices])
                plt.xlabel('相对重要性')
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.savefig(f'model_plots/{model_name}_feature_importance.png', bbox_inches='tight')
                plt.show()
        
        # SHAP值分析
        if model_name in ['XGBoost', 'LightGBM', 'RandomForest']:
            print("\n计算SHAP值...")
            explainer = shap.Explainer(model.named_steps['classifier'], X_test)
            shap_values = explainer(X_test)
            
            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_test, 
                              feature_names=feature_names,
                              show=False)
            plt.title(f'{model_name} SHAP特征重要性')
            plt.tight_layout()
            plt.savefig(f'model_plots/{model_name}_shap_summary.png', bbox_inches='tight')
            plt.show()
            
            # 单个样本解释
            sample_idx = np.random.randint(0, len(X_test))
            print(f"\n对样本 {sample_idx} 的局部解释:")
            shap.force_plot(explainer.expected_value, 
                            shap_values[sample_idx].values, 
                            X_test.iloc[sample_idx],
                            feature_names=feature_names,
                            matplotlib=True)
            plt.title(f'{model_name} 单个样本预测解释')
            plt.tight_layout()
            plt.savefig(f'model_plots/{model_name}_shap_force_plot.png', bbox_inches='tight')
            plt.show()
        
        elif model_name == 'MLP':
            # 对神经网络使用LIME解释
            try:
                from lime import lime_tabular
                from lime.lime_tabular import LimeTabularExplainer
                
                explainer = LimeTabularExplainer(
                    training_data=X_test,
                    feature_names=feature_names,
                    class_names=['已偿还', '违约'],
                    mode='classification',
                    verbose=True,
                    random_state=42
                )
                
                sample_idx = np.random.randint(0, len(X_test))
                exp = explainer.explain_instance(
                    X_test[sample_idx], 
                    model.predict_proba,
                    num_features=10
                )
                
                plt.figure(figsize=(10, 6))
                exp.as_pyplot_figure()
                plt.title(f'{model_name} LIME解释 (样本 {sample_idx})')
                plt.tight_layout()
                plt.savefig(f'model_plots/{model_name}_lime_explanation.png', bbox_inches='tight')
                plt.show()
                
            except ImportError:
                print("未安装LIME包，跳过MLP的LIME解释")
            except Exception as e:
                print(f"LIME解释失败: {str(e)}")
        
        # 决策路径分析 (适用于树模型)
        if model_name in ['XGBoost', 'LightGBM']:
            try:
                sample_idx = np.random.randint(0, len(X_test))
                print(f"\n样本 {sample_idx} 的决策路径分析:")
                
                if model_name == 'XGBoost':
                    xgb_model = model.named_steps['classifier']
                    xgb_model.get_booster().feature_names = feature_names
                    print(xgb_model.get_booster().get_dump()[0])  # 打印第一棵树的决策路径
                else:
                    lgb_model = model.named_steps['classifier']
                    print(lgb_model.booster_.trees_to_dataframe().head(20))  # 打印前20个节点
                
            except Exception as e:
                print(f"决策路径分析失败: {str(e)}")
                
    except Exception as e:
        print(f"\n模型解释性分析错误: {str(e)}")

# 5. 模型训练与评估（优化后）
def train_and_evaluate():
    try:
        # 加载数据
        print("\n" + "="*50)
        print("加载并预处理数据...")
        df = load_and_preprocess(r"C:\Users\lenovo\Desktop\Loan_default.csv")
        
        # 准备特征和目标
        X = df.drop(columns=['LoanID', 'Default'])
        y = df['Default']
        print("\n原始目标变量分布:")
        print(y.value_counts(normalize=True))
        
        # 构建预处理管道
        preprocessor = build_preprocessor()
        
        # 预处理数据
        X_preprocessed = preprocessor.fit_transform(X)
        
        # 获取预处理后的特征名称
        feature_names = get_feature_names(preprocessor)
        
        # 确保列名与预处理后的特征数量一致
        X_preprocessed_df = pd.DataFrame(X_preprocessed, columns=feature_names)
        
        # 综合采样
        X_res, y_res = balanced_sampling(X_preprocessed_df, y, sampling_strategy='hybrid')
        print("\n采样后分布:", Counter(y_res))
        
        # 分割数据集
        X_train, X_test, y_train, y_test = train_test_split(
            X_res, y_res, test_size=0.2, random_state=42, stratify=y_res)
        
        # 定义模型和参数网格（优化随机森林配置）
        models = {
            "XGBoost": {
                'pipeline': Pipeline([
                    ('classifier', XGBClassifier(random_state=42))
                ]),
                'params': {
                    'classifier__n_estimators': [100, 150],
                    'classifier__max_depth': [3, 5],
                    'classifier__learning_rate': [0.05, 0.1],
                    'classifier__subsample': [0.8],
                    'classifier__colsample_bytree': [0.8],
                    'classifier__gamma': [0, 0.1]
                }
            },
            "LightGBM": {
                'pipeline': Pipeline([
                    ('classifier', LGBMClassifier(random_state=42, verbose=-1))
                ]),
                'params': {
                    'classifier__n_estimators': [100, 150],
                    'classifier__max_depth': [3, 5],
                    'classifier__learning_rate': [0.05, 0.1],
                    'classifier__num_leaves': [31, 63],
                    'classifier__min_child_samples': [20],
                    'classifier__reg_alpha': [0],
                    'classifier__reg_lambda': [0]
                }
            },
            "MLP": {
                'pipeline': Pipeline([
                    ('classifier', MLPClassifier(random_state=42, early_stopping=True))
                ]),
                'params': {
                    'classifier__hidden_layer_sizes': [(100,), (100,50)],
                    'classifier__alpha': [0.001, 0.01],
                    'classifier__learning_rate_init': [0.001, 0.01],
                    'classifier__batch_size': [128],
                    'classifier__activation': ['relu']
                }
            },
            "RandomForest": {
                'pipeline': Pipeline([
                    ('classifier', RandomForestClassifier(
                        random_state=42, 
                        n_jobs=-1,  # 启用多线程
                        class_weight='balanced'  # 处理类别不平衡
                    ))
                ]),
                'params': {
                    'classifier__n_estimators': [100],  # 减少参数组合
                    'classifier__max_depth': [None],     # 移除冗余参数
                    'classifier__min_samples_split': [2],
                    'classifier__min_samples_leaf': [1],
                    'classifier__bootstrap': [True]      # 仅保留默认采样方式
                }
            },
            "LogisticRegression": {
                'pipeline': Pipeline([
                    ('classifier', LogisticRegression(random_state=42, max_iter=1000))
                ]),
                'params': {
                    'classifier__C': [0.1, 1, 10],
                    'classifier__penalty': ['l2'],
                    'classifier__solver': ['lbfgs', 'liblinear']
                }
            }
        }
        
        # 使用分层2折交叉验证加速
        cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=42)
        
        # 训练与评估
        results = {}
        for name, config in models.items():
            print("\n" + "="*50)
            print(f"训练和调优 {name}...")
            
            # 针对随机森林优化并行设置
            if name == "RandomForest":
                grid = GridSearchCV(
                    config['pipeline'],
                    config['params'],
                    cv=cv,
                    scoring='f1',
                    n_jobs=1,  # 避免嵌套并行
                    verbose=1,
                    error_score='raise'
                )
            else:
                grid = GridSearchCV(
                    config['pipeline'],
                    config['params'],
                    cv=cv,
                    scoring='f1',
                    n_jobs=-1,
                    verbose=1,
                    error_score='raise'
                )
            
            grid.fit(X_train, y_train)
        
            
            # 最佳模型评估
            best_model = grid.best_estimator_
            y_pred = best_model.predict(X_test)
            y_prob = best_model.predict_proba(X_test)[:,1] if hasattr(best_model, "predict_proba") else best_model.decision_function(X_test)
            
            # 确保概率值在[0,1]范围内
            if not hasattr(best_model, "predict_proba"):
                y_prob = (y_prob - y_prob.min()) / (y_prob.max() - y_prob.min())
            
            # 计算综合指标
            metrics = {
                'accuracy': float(np.mean(y_pred == y_test)),
                'f1': float(f1_score(y_test, y_pred)),
                'roc_auc': float(roc_auc_score(y_test, y_prob)),
                'precision': float(precision_score(y_test, y_pred)),
                'recall': float(recall_score(y_test, y_pred)),
                'avg_precision': float(average_precision_score(y_test, y_prob)),
                'best_params': str(grid.best_params_)
            }
            
            print("\n最佳参数:", grid.best_params_)
            print("\n详细分类报告:")
            print(classification_report(y_test, y_pred, digits=4))
            
            # 可视化评估
            fig, ax = plt.subplots(1, 3, figsize=(18, 5))
            
            # ROC曲线
            RocCurveDisplay.from_estimator(best_model, X_test, y_test, ax=ax[0])
            ax[0].set_title(f'ROC曲线 (AUC={metrics["roc_auc"]:.4f})')
            
            # 精确率-召回率曲线
            precision, recall, _ = precision_recall_curve(y_test, y_prob)
            ax[1].plot(recall, precision, marker='.')
            ax[1].set_title(f'PR曲线 (AP={metrics["avg_precision"]:.4f})')
            ax[1].set_xlabel('召回率')
            ax[1].set_ylabel('精确率')
            
            # 混淆矩阵
            ConfusionMatrixDisplay.from_estimator(
                best_model, X_test, y_test, 
                display_labels=['已偿还', '违约'],
                cmap='Blues', ax=ax[2], normalize='true')
            ax[2].set_title('标准化混淆矩阵')
            
            plt.suptitle(f'{name} 模型性能评估\nF1={metrics["f1"]:.4f}, 准确率={metrics["accuracy"]:.4f}')
            plt.tight_layout()
            plt.savefig(f'model_plots/{name}_performance.png', bbox_inches='tight')
            plt.show()
            
            # 执行模型解释性分析
            explain_model(best_model, X_test, y_test, feature_names, name)
            
            results[name] = metrics
        
        # 综合结果分析
        print("\n" + "="*50)
        print("模型性能比较:")
        results_df = pd.DataFrame.from_dict(results, orient='index')
        results_df = results_df[['accuracy', 'f1', 'roc_auc', 'precision', 'recall', 'avg_precision']]
        results_df = results_df.sort_values('f1', ascending=False)
        print(results_df)
        
        # 最佳模型选择
        best_model_name = results_df.index[0]
        print(f"\n最佳模型: {best_model_name}")
        print(f"F1-score: {results_df.loc[best_model_name, 'f1']:.4f}")
        print(f"准确率: {results_df.loc[best_model_name, 'accuracy']:.4f}")
        print(f"AUC: {results_df.loc[best_model_name, 'roc_auc']:.4f}")
        
    except Exception as e:
        print(f"\n主流程错误: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        print("\n程序执行完成")

def get_feature_names(column_transformer):
    """获取特征名称"""
    feature_names = []
    for name, transformer, features in column_transformer.transformers_:
        if name == 'remainder':
            continue
        if hasattr(transformer, 'get_feature_names_out'):
            feature_names.extend(transformer.get_feature_names_out(features))
        else:
            feature_names.extend(features)
    return feature_names

if __name__ == "__main__":
    train_and_evaluate()