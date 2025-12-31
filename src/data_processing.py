import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
import os

def load_data(file_path, file_format='csv', **kwargs):
    """
    加载数据
    
    Parameters:
    file_path: str, 文件路径
    file_format: str, 文件格式 ('csv', 'json', 'excel')
    **kwargs: 其他参数传递给相应的pandas读取函数
    
    Returns:
    pandas.DataFrame: 加载的数据
    """
    if file_format == 'csv':
        return pd.read_csv(file_path, **kwargs)
    elif file_format == 'json':
        return pd.read_json(file_path, **kwargs)
    elif file_format == 'excel':
        return pd.read_excel(file_path, **kwargs)
    else:
        raise ValueError(f"不支持的文件格式: {file_format}")

def handle_missing_values(df, strategy='mean', columns=None):
    """
    处理缺失值
    
    Parameters:
    df: pandas.DataFrame, 输入数据
    strategy: str, 填充策略 ('mean', 'median', 'most_frequent', 'constant')
    columns: list, 需要处理的列，默认为所有列
    
    Returns:
    pandas.DataFrame: 处理后的数据
    """
    df_copy = df.copy()
    if columns is None:
        columns = df_copy.columns
    
    imputer = SimpleImputer(strategy=strategy)
    df_copy[columns] = imputer.fit_transform(df_copy[columns])
    return df_copy

def remove_outliers(df, columns, method='iqr', threshold=1.5):
    """
    移除异常值
    
    Parameters:
    df: pandas.DataFrame, 输入数据
    columns: list, 需要处理异常值的列
    method: str, 异常值检测方法 ('iqr', 'zscore')
    threshold: float, 异常值阈值
    
    Returns:
    pandas.DataFrame: 移除异常值后的数据
    """
    df_copy = df.copy()
    
    for col in columns:
        if method == 'iqr':
            Q1 = df_copy[col].quantile(0.25)
            Q3 = df_copy[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - threshold * IQR
            upper_bound = Q3 + threshold * IQR
        elif method == 'zscore':
            mean = df_copy[col].mean()
            std = df_copy[col].std()
            lower_bound = mean - threshold * std
            upper_bound = mean + threshold * std
        else:
            raise ValueError(f"不支持的异常值检测方法: {method}")
        
        df_copy = df_copy[(df_copy[col] >= lower_bound) & (df_copy[col] <= upper_bound)]
    
    return df_copy

def encode_categorical(df, columns, method='onehot'):
    """
    对分类特征进行编码
    
    Parameters:
    df: pandas.DataFrame, 输入数据
    columns: list, 需要编码的分类列
    method: str, 编码方法 ('onehot')
    
    Returns:
    pandas.DataFrame: 编码后的数据
    """
    df_copy = df.copy()
    
    if method == 'onehot':
        encoder = OneHotEncoder(drop='first', sparse=False)
        encoded = encoder.fit_transform(df_copy[columns])
        encoded_df = pd.DataFrame(encoded, columns=encoder.get_feature_names_out(columns))
        df_copy = pd.concat([df_copy.drop(columns, axis=1), encoded_df], axis=1)
    else:
        raise ValueError(f"不支持的编码方法: {method}")
    
    return df_copy

def scale_features(df, columns, method='standard'):
    """
    对数值特征进行缩放
    
    Parameters:
    df: pandas.DataFrame, 输入数据
    columns: list, 需要缩放的列
    method: str, 缩放方法 ('standard', 'minmax')
    
    Returns:
    pandas.DataFrame: 缩放后的数据
    """
    df_copy = df.copy()
    
    if method == 'standard':
        scaler = StandardScaler()
    elif method == 'minmax':
        scaler = MinMaxScaler()
    else:
        raise ValueError(f"不支持的缩放方法: {method}")
    
    df_copy[columns] = scaler.fit_transform(df_copy[columns])
    return df_copy

def split_data(df, target_column, test_size=0.2, random_state=42):
    """
    将数据分割为训练集和测试集
    
    Parameters:
    df: pandas.DataFrame, 输入数据
    target_column: str, 目标列名
    test_size: float, 测试集比例
    random_state: int, 随机种子
    
    Returns:
    tuple: (X_train, X_test, y_train, y_test)
    """
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def save_processed_data(data, file_path):
    """
    保存处理后的数据
    
    Parameters:
    data: pandas.DataFrame, 要保存的数据
    file_path: str, 保存路径
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    data.to_csv(file_path, index=False)
    print(f"数据已保存到: {file_path}")
