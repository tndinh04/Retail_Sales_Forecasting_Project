import numpy as np
from sklearn.metrics import mean_squared_error

def rmspe(y_true, y_pred):
    """
    Tính Root Mean Squared Percentage Error (RMSPE).
    (Trích từ Cell 14 trong notebook của bạn)
    """
    # Đảm bảo y_true và y_pred là numpy arrays
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Đảm bảo không chia cho 0
    mask = y_true != 0
    y_true_masked = y_true[mask]
    y_pred_masked = y_pred[mask]

    if len(y_true_masked) == 0:
        return 0.0 # Hoặc np.nan

    percentage_error = ((y_true_masked - y_pred_masked) / y_true_masked) ** 2
    return np.sqrt(np.mean(percentage_error))

def evaluate_model(model, X_val, y_val):
    """
    Đánh giá mô hình trên tập validation và in kết quả.
    """
    print("Bắt đầu đánh giá mô hình...")

    # Đảm bảo tên cột của X_val khớp với tên cột model đã học
    # (LightGBM có thể nhạy cảm với tên cột)
    X_val.columns = ["".join (c if c.isalnum() else "_" for c in str(x)) for x in X_val.columns]

    y_pred = model.predict(X_val)

    # Đảm bảo dự đoán không âm
    y_pred[y_pred < 0] = 0

    # Tính toán lỗi
    error = rmspe(y_val, y_pred)
    print(f"========================================")
    print(f"  Kết quả Đánh giá (Validation RMSPE): {error:.4f}")
    print(f"========================================")
    return error