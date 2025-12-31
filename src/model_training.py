from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.metrics import make_scorer, accuracy_score, precision_score, recall_score, f1_score, r2_score, mean_squared_error
import joblib
import os

def get_model(model_name, model_type='classification', **kwargs):
    """
    获取指定的机器学习模型
    
    Parameters:
    model_name: str, 模型名称
    model_type: str, 模型类型 ('classification', 'regression')
    **kwargs: 模型参数
    
    Returns:
    机器学习模型实例
    """
    if model_type == 'classification':
        if model_name == 'logistic_regression':
            return LogisticRegression(**kwargs)
        elif model_name == 'decision_tree':
            return DecisionTreeClassifier(**kwargs)
        elif model_name == 'random_forest':
            return RandomForestClassifier(**kwargs)
        elif model_name == 'gradient_boosting':
            return GradientBoostingClassifier(**kwargs)
        elif model_name == 'svm':
            return SVC(**kwargs)
        else:
            raise ValueError(f"不支持的分类模型: {model_name}")
    
    elif model_type == 'regression':
        if model_name == 'linear_regression':
            return LinearRegression(**kwargs)
        elif model_name == 'decision_tree':
            return DecisionTreeRegressor(**kwargs)
        elif model_name == 'random_forest':
            return RandomForestRegressor(**kwargs)
        elif model_name == 'gradient_boosting':
            return GradientBoostingRegressor(**kwargs)
        elif model_name == 'svm':
            return SVR(**kwargs)
        else:
            raise ValueError(f"不支持的回归模型: {model_name}")
    
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")

def train_model(model, X_train, y_train):
    """
    训练模型
    
    Parameters:
    model: 机器学习模型实例
    X_train: numpy.ndarray or pandas.DataFrame, 训练特征
    y_train: numpy.ndarray or pandas.Series, 训练标签
    
    Returns:
    训练好的模型
    """
    model.fit(X_train, y_train)
    return model

def hyperparameter_tuning(model, param_grid, X_train, y_train, scoring=None, cv=5, method='grid', n_iter=100, random_state=42):
    """
    超参数调优
    
    Parameters:
    model: 机器学习模型实例
    param_grid: dict, 超参数网格
    X_train: numpy.ndarray or pandas.DataFrame, 训练特征
    y_train: numpy.ndarray or pandas.Series, 训练标签
    scoring: str or callable, 评分指标
    cv: int, 交叉验证折数
    method: str, 调优方法 ('grid', 'random')
    n_iter: int, 随机搜索的迭代次数
    random_state: int, 随机种子
    
    Returns:
    tuple: (最佳模型, 最佳参数, 最佳分数)
    """
    if method == 'grid':
        search = GridSearchCV(
            estimator=model,
            param_grid=param_grid,
            scoring=scoring,
            cv=cv,
            n_jobs=-1,
            verbose=1
        )
    elif method == 'random':
        search = RandomizedSearchCV(
            estimator=model,
            param_distributions=param_grid,
            scoring=scoring,
            cv=cv,
            n_iter=n_iter,
            random_state=random_state,
            n_jobs=-1,
            verbose=1
        )
    else:
        raise ValueError(f"不支持的调优方法: {method}")
    
    search.fit(X_train, y_train)
    
    return search.best_estimator_, search.best_params_, search.best_score_

def save_model(model, file_path):
    """
    保存模型到文件
    
    Parameters:
    model: 训练好的模型
    file_path: str, 保存路径
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)
    print(f"模型已保存到: {file_path}")

def load_model(file_path):
    """
    从文件加载模型
    
    Parameters:
    file_path: str, 模型文件路径
    
    Returns:
    加载的模型
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"模型文件不存在: {file_path}")
    return joblib.load(file_path)

def predict(model, X):
    """
    使用模型进行预测
    
    Parameters:
    model: 训练好的模型
    X: numpy.ndarray or pandas.DataFrame, 预测特征
    
    Returns:
    numpy.ndarray: 预测结果
    """
    return model.predict(X)

def predict_proba(model, X):
    """
    使用分类模型预测概率
    
    Parameters:
    model: 训练好的分类模型
    X: numpy.ndarray or pandas.DataFrame, 预测特征
    
    Returns:
    numpy.ndarray: 预测概率
    """
    if hasattr(model, 'predict_proba'):
        return model.predict_proba(X)
    else:
        raise AttributeError(f"模型 {type(model).__name__} 不支持 predict_proba 方法")
