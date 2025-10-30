import pandas as pd

# Import các hàm từ các file .py khác
try:
    from preprocessing import load_data, run_preprocessing
    from feature_engineering import create_date_features
    from model_training import get_features_target, split_data, train_model, save_model
    from evaluation import evaluate_model
except ImportError as e:
    print(f"Lỗi import: {e}")
    print("Hãy đảm bảo bạn đang chạy file này từ bên trong thư mục 'src' và tất cả các file .py (preprocessing, eda, ...) đều tồn tại.")
    exit()

def main_pipeline():
    """
    Chạy toàn bộ quy trình: Tải dữ liệu, Xử lý, Huấn luyện, Đánh giá, và Lưu model.
    """
    print("--- [BƯỚC 1]: Tải dữ liệu ---")
    train_df, test_df, store_df = load_data(data_path='../data/')
    if train_df is None:
        return # Dừng lại nếu không tải được file

    print("\n--- [BƯỚC 2]: Tiền xử lý dữ liệu ---")
    train_processed, test_processed = run_preprocessing(train_df, test_df, store_df)

    print("\n--- [BƯỚC 3]: Tạo đặc trưng (Feature Engineering) ---")
    train_final = create_date_features(train_processed)
    # (Chúng ta không cần xử lý test_final ở đây, chỉ khi nào dự đoán)

    print("\n--- [BƯỚC 4]: Chuẩn bị dữ liệu cho Model ---")
    X, y, features = get_features_target(train_final)
    X_train, X_val, y_train, y_val = split_data(X, y)

    print(f"Kích thước tập huấn luyện: {X_train.shape}")
    print(f"Kích thước tập kiểm định: {X_val.shape}")

    print("\n--- [BƯỚC 5]: Huấn luyện mô hình LightGBM ---")
    model = train_model(X_train, y_train, X_val, y_val)

    print("\n--- [BƯỚC 6]: Đánh giá mô hình ---")
    evaluate_model(model, X_val, y_val)

    print("\n--- [BƯỚC 7]: Lưu mô hình ---")
    # Lưu cả model và danh sách các 'features' mà nó đã dùng
    save_model(model, features, filepath='../models/lgbm_model.pkl')

    print("\n--- QUY TRÌNH HOÀN TẤT ---")

if __name__ == "__main__":
    main_pipeline()