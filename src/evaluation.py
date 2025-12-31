import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, r2_score,
    mean_squared_error, mean_absolute_error
)
from sklearn.model_selection import learning_curve

def evaluate_classification(y_true, y_pred, y_pred_proba=None, labels=None):
    """
    评估分类模型
    
    Parameters:
    y_true: numpy.ndarray or pandas.Series, 真实标签
    y_pred: numpy.ndarray or pandas.Series, 预测标签
    y_pred_proba: numpy.ndarray, 预测概率（可选）
    labels: list, 类别标签（可选）
    
    Returns:
    dict: 评估指标结果
    """
    results = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='weighted'),
        'recall': recall_score(y_true, y_pred, average='weighted'),
        'f1_score': f1_score(y_true, y_pred, average='weighted'),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'classification_report': classification_report(y_true, y_pred, labels=labels)
    }
    
    return results

def evaluate_regression(y_true, y_pred):
    """
    评估回归模型
    
    Parameters:
    y_true: numpy.ndarray or pandas.Series, 真实值
    y_pred: numpy.ndarray or pandas.Series, 预测值
    
    Returns:
    dict: 评估指标结果
    """
    mse = mean_squared_error(y_true, y_pred)
    results = {
        'r2_score': r2_score(y_true, y_pred),
        'mean_squared_error': mse,
        'root_mean_squared_error': np.sqrt(mse),
        'mean_absolute_error': mean_absolute_error(y_true, y_pred)
    }
    
    return results

def plot_confusion_matrix(cm, classes, normalize=False, title='Confusion Matrix', cmap=plt.cm.Blues):
    """
    绘制混淆矩阵
    
    Parameters:
    cm: numpy.ndarray, 混淆矩阵
    classes: list, 类别标签
    normalize: bool, 是否归一化
    title: str, 图表标题
    cmap: matplotlib.colors.Colormap, 颜色映射
    
    Returns:
    matplotlib.figure.Figure: 绘制的图表
    """
    plt.figure(figsize=(10, 8))
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    sns.heatmap(cm, annot=True, fmt=fmt, cmap=cmap, 
                xticklabels=classes, yticklabels=classes)
    
    plt.title(title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    
    return plt.gcf()

def plot_feature_importance(model, feature_names, top_n=10):
    """
    绘制特征重要性
    
    Parameters:
    model: 训练好的模型（支持feature_importances_属性）
    feature_names: list, 特征名称
    top_n: int, 显示前n个重要特征
    
    Returns:
    matplotlib.figure.Figure: 绘制的图表
    """
    if not hasattr(model, 'feature_importances_'):
        raise AttributeError(f"模型 {type(model).__name__} 不支持 feature_importances_ 属性")
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(12, 8))
    plt.title('Feature Importances')
    plt.bar(range(top_n), importances[indices], align='center')
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=45, ha='right')
    plt.xlim([-1, top_n])
    plt.tight_layout()
    
    return plt.gcf()

def plot_learning_curve(model, X, y, cv=5, scoring='accuracy', train_sizes=np.linspace(0.1, 1.0, 5)):
    """
    绘制学习曲线
    
    Parameters:
    model: 机器学习模型实例
    X: numpy.ndarray or pandas.DataFrame, 特征数据
    y: numpy.ndarray or pandas.Series, 标签
    cv: int, 交叉验证折数
    scoring: str, 评分指标
    train_sizes: numpy.ndarray, 训练集大小比例
    
    Returns:
    matplotlib.figure.Figure: 绘制的图表
    """
    plt.figure(figsize=(12, 8))
    
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=cv, scoring=scoring, train_sizes=train_sizes, n_jobs=-1
    )
    
    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    test_mean = np.mean(test_scores, axis=1)
    test_std = np.std(test_scores, axis=1)
    
    plt.plot(train_sizes, train_mean, 'o-', color='r', label='Training Score')
    plt.plot(train_sizes, test_mean, 'o-', color='g', label='Cross-Validation Score')
    
    plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='r')
    plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='g')
    
    plt.title('Learning Curve')
    plt.xlabel('Training Examples')
    plt.ylabel(scoring.title())
    plt.legend(loc='best')
    plt.grid(True)
    plt.tight_layout()
    
    return plt.gcf()

def plot_regression_results(y_true, y_pred):
    """
    绘制回归结果对比图
    
    Parameters:
    y_true: numpy.ndarray or pandas.Series, 真实值
    y_pred: numpy.ndarray or pandas.Series, 预测值
    
    Returns:
    matplotlib.figure.Figure: 绘制的图表
    """
    plt.figure(figsize=(10, 8))
    
    # 散点图：真实值 vs 预测值
    plt.scatter(y_true, y_pred, alpha=0.7)
    
    # 绘制对角线，表示理想情况
    min_val = min(min(y_true), min(y_pred))
    max_val = max(max(y_true), max(y_pred))
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2)
    
    plt.title('True Values vs Predicted Values')
    plt.xlabel('True Values')
    plt.ylabel('Predicted Values')
    plt.grid(True)
    plt.tight_layout()
    
    return plt.gcf()

def print_evaluation_results(results, model_type='classification'):
    """
    打印评估结果
    
    Parameters:
    results: dict, 评估指标结果
    model_type: str, 模型类型 ('classification', 'regression')
    """
    print("===== 模型评估结果 =====")
    
    if model_type == 'classification':
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"精确率: {results['precision']:.4f}")
        print(f"召回率: {results['recall']:.4f}")
        print(f"F1分数: {results['f1_score']:.4f}")
        print("\n分类报告:")
        print(results['classification_report'])
        print("混淆矩阵:")
        print(results['confusion_matrix'])
    
    elif model_type == 'regression':
        print(f"R2分数: {results['r2_score']:.4f}")
        print(f"均方误差 (MSE): {results['mean_squared_error']:.4f}")
        print(f"均方根误差 (RMSE): {results['root_mean_squared_error']:.4f}")
        print(f"平均绝对误差 (MAE): {results['mean_absolute_error']:.4f}")
    
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")
