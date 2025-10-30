import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import train_test_split
import joblib
import os

def get_features_target(df):
    """
    Tách DataFrame thành X (đặc trưng) và y (mục tiêu).
    (Trích từ Cell 10 trong notebook của bạn)
    """
    # Loại bỏ các cột không phải đặc trưng
    # PromoInterval bị loại vì đã được xử lý (hoặc không dùng)
    features = [col for col in df.columns if col not in ['Sales', 'Customers', 'Date', 'PromoInterval']]
    X = df[features]
    y = df['Sales']

    # Đảm bảo tất cả các cột đặc trưng đều là số
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            print(f"Cảnh báo: Cột '{col}' không phải là kiểu số.")
            # Cố gắng ép kiểu, điền 0 nếu lỗi
            X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0)

    return X, y, features

def split_data(X, y):
    """
    Chia dữ liệu thành tập train và validation.
    (Trích từ Cell 11 trong notebook của bạn)
    """
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    return X_train, X_val, y_train, y_val

def train_model(X_train, y_train, X_val, y_val):
    """
    Huấn luyện mô hình LightGBM.
    (Trích từ Cell 12 trong notebook của bạn)
    """
    print("Bắt đầu huấn luyện mô hình...")

    # Chuyển đổi tên cột đặc trưng để tương thích với LightGBM (loại bỏ ký tự đặc biệt nếu có)
    X_train.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X_train.columns]
    X_val.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X_val.columns]

    model = lgb.LGBMRegressor(
        objective='regression_l1', # MAE
        n_estimators=1000,
        learning_rate=0.1,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='mae', # Gần với RMSPE
        callbacks=[lgb.early_stopping(100, verbose=True)]
    )

    print("Huấn luyện hoàn tất.")
    return model

def save_model(model, features, filepath='../models/lgbm_model.pkl'):
    """
    Lưu mô hình đã huấn luyện và danh sách đặc trưng.
    """
    # Tạo thư mục nếu chưa có
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    # Lưu model và features
    model_data = {
        'model': model,
        'features': features  # Lưu danh sách tên đặc trưng gốc
    }
    joblib.dump(model_data, filepath)
    print(f"Mô hình đã được lưu tại {filepath}")

def load_model(filepath='../models/lgbm_model.pkl'):
    """
    Tải mô hình và danh sách đặc trưng đã lưu.
    """
    try:
        model_data = joblib.load(filepath)
        print(f"Tải mô hình từ {filepath} thành công.")
        return model_data['model'], model_data['features']
    except FileNotFoundError:
        print(f"LỖI: Không tìm thấy file model tại {filepath}")
        print("Vui lòng chạy file main.py để huấn luyện và lưu model trước.")
        return None, None