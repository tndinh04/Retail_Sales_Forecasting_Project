# src/feature_engineering.py
import pandas as pd
import numpy as np

def create_date_features(df):
    """Tạo đặc trưng Year, Month, Day từ cột Date."""
    if df is None or 'Date' not in df.columns:
        return df
    try:
        df['Year'] = df['Date'].dt.year
        df['Month'] = df['Date'].dt.month
        df['Day'] = df['Date'].dt.day
        # DayOfWeek đã có sẵn, hoặc có thể tạo lại nếu muốn chuẩn hóa
        # df['DayOfWeek'] = df['Date'].dt.dayofweek
        df['WeekOfYear'] = df['Date'].dt.isocalendar().week.astype(int) # Thêm tuần trong năm
        print("Tạo đặc trưng ngày tháng thành công.")
        return df
    except Exception as e:
        print(f"Lỗi khi tạo đặc trưng ngày tháng: {e}")
        return df

def create_competition_features(df):
    """Tạo đặc trưng CompetitionOpen (thời gian mở cửa của đối thủ tính bằng tháng)."""
    if df is None or 'Year' not in df.columns or 'Month' not in df.columns or \
       'CompetitionOpenSinceYear' not in df.columns or 'CompetitionOpenSinceMonth' not in df.columns:
        print("Thiếu cột để tạo đặc trưng CompetitionOpen.")
        return df

    try:
        # Đảm bảo các cột năm/tháng là số và xử lý thiếu (nên làm ở preprocessing)
        df['CompetitionOpenSinceYear'] = df['CompetitionOpenSinceYear'].fillna(0).astype(int)
        df['CompetitionOpenSinceMonth'] = df['CompetitionOpenSinceMonth'].fillna(0).astype(int)

        df['CompetitionOpen'] = 12 * (df['Year'] - df['CompetitionOpenSinceYear']) + \
                                   (df['Month'] - df['CompetitionOpenSinceMonth'])
        df['CompetitionOpen'] = df['CompetitionOpen'].apply(lambda x: x if x > 0 else 0)
        print("Tạo đặc trưng CompetitionOpen thành công.")
        return df
    except Exception as e:
        print(f"Lỗi khi tạo đặc trưng CompetitionOpen: {e}")
        return df

def create_promo2_features(df):
    """Tạo đặc trưng Promo2Open (thời gian tham gia Promo2 tính bằng tháng)."""
    if df is None or 'Year' not in df.columns or 'Month' not in df.columns or \
       'Promo2SinceYear' not in df.columns or 'Promo2SinceWeek' not in df.columns:
        print("Thiếu cột để tạo đặc trưng Promo2Open.")
        return df

    try:
         # Đảm bảo các cột năm/tuần là số và xử lý thiếu (nên làm ở preprocessing)
        df['Promo2SinceYear'] = df['Promo2SinceYear'].fillna(0).astype(int)
        df['Promo2SinceWeek'] = df['Promo2SinceWeek'].fillna(0).astype(int)

        # Ước lượng tháng từ tuần (ví dụ: tuần 1-4 là tháng 1, 5-8 là tháng 2,...)
        # Hoặc đơn giản chia cho 4 như code gốc
        df['Promo2Open'] = 12 * (df['Year'] - df['Promo2SinceYear']) + \
                           (df['Month'] - (df['Promo2SinceWeek'] / 4.0)) # Giữ float để chính xác hơn
        df['Promo2Open'] = df['Promo2Open'].apply(lambda x: x if x > 0 else 0)
        print("Tạo đặc trưng Promo2Open thành công.")
        return df
    except Exception as e:
        print(f"Lỗi khi tạo đặc trưng Promo2Open: {e}")
        return df

def create_lag_features(train_df, lags=[1, 7]):
    """Tạo đặc trưng trễ cho cột Sales (chỉ cho tập train)."""
    if train_df is None or 'Store' not in train_df.columns or 'Date' not in train_df.columns or 'Sales' not in train_df.columns:
        print("Thiếu cột để tạo đặc trưng trễ.")
        return train_df
    try:
        train_df = train_df.sort_values(['Store','Date']) # Đảm bảo đúng thứ tự
        for lag in lags:
            train_df[f'Sales_lag{lag}'] = train_df.groupby('Store')['Sales'].shift(lag)
        train_df = train_df.fillna(0) # Điền NA sau khi tạo lag
        print(f"Tạo đặc trưng trễ {lags} thành công.")
        return train_df
    except Exception as e:
        print(f"Lỗi khi tạo đặc trưng trễ: {e}")
        return train_df

def create_rolling_features(train_df, windows=[7, 30]):
    """Tạo đặc trưng lăn cho cột Sales (chỉ cho tập train)."""
    if train_df is None or 'Store' not in train_df.columns or 'Date' not in train_df.columns or 'Sales' not in train_df.columns:
         print("Thiếu cột để tạo đặc trưng lăn.")
         return train_df
    try:
        train_df = train_df.sort_values(['Store','Date'])
        for window in windows:
            # Shift(1) để không dùng thông tin ngày hiện tại khi tính trung bình
            train_df[f'Sales_roll{window}'] = train_df.groupby('Store')['Sales'].shift(1).rolling(window).mean()
        train_df = train_df.fillna(0) # Điền NA sau khi tạo roll
        print(f"Tạo đặc trưng lăn {windows} thành công.")
        return train_df
    except Exception as e:
        print(f"Lỗi khi tạo đặc trưng lăn: {e}")
        return train_df


def encode_categorical_features(df):
    """Mã hóa các đặc trưng phân loại (ví dụ: StoreType, Assortment, StateHoliday)."""
    if df is None: return None
    try:
        # One-Hot Encoding hoặc Label Encoding tùy chiến lược
        # Ví dụ One-Hot:
        categorical_cols = ['StoreType', 'Assortment', 'StateHoliday', 'DayOfWeek'] # DayOfWeek cũng có thể coi là phân loại
        df = pd.get_dummies(df, columns=categorical_cols, dummy_na=False) # dummy_na=False để không tạo cột cho giá trị NA
        print("Mã hóa đặc trưng phân loại thành công.")
        return df
    except Exception as e:
        print(f"Lỗi khi mã hóa đặc trưng phân loại: {e}")
        return df


def run_feature_engineering(train_df, test_df):
    """Chạy toàn bộ quy trình tạo đặc trưng."""
    if train_df is None or test_df is None:
        return None, None

    # Tạo đặc trưng chung cho cả train và test
    for df in [train_df, test_df]:
        df = create_date_features(df)
        df = create_competition_features(df)
        df = create_promo2_features(df)
        # Bổ sung các đặc trưng khác nếu có

    # Tạo đặc trưng lag/roll CHỈ cho train (cho việc huấn luyện/đánh giá)
    # train_df = create_lag_features(train_df, lags=[1, 7])
    # train_df = create_rolling_features(train_df, windows=[7, 30])
    # LƯU Ý: Nếu muốn dùng lag/roll cho dự báo test, cần cách tiếp cận khác
    # (ví dụ: dự báo từng ngày và cập nhật lag/roll, hoặc dùng mô hình không cần lag/roll cho test)
    # Tạm thời bỏ qua lag/roll cho file submission để đơn giản hóa theo code gốc của bạn.

    # Mã hóa đặc trưng phân loại (QUAN TRỌNG: làm sau khi merge và tạo hết đặc trưng cơ bản)
    # Cần đảm bảo cột giống nhau giữa train và test sau khi get_dummies
    train_cols_before = set(train_df.columns)
    test_cols_before = set(test_df.columns)
    common_cols = list(train_cols_before.intersection(test_cols_before))

    combined_df = pd.concat([train_df[common_cols], test_df[common_cols]], ignore_index=True)
    combined_df_encoded = encode_categorical_features(combined_df)

    # Tách lại train và test sau khi mã hóa
    train_encoded = combined_df_encoded.iloc[:len(train_df)].copy()
    test_encoded = combined_df_encoded.iloc[len(train_df):].copy()

    # Ghép lại các cột chỉ có ở train (Sales, Customers, Sales_log, lag/roll nếu có)
    train_only_cols = list(train_cols_before - set(common_cols))
    for col in train_only_cols:
         train_encoded[col] = train_df[col].values

    # Ghép lại cột Id cho test
    if 'Id' in test_df.columns:
        test_encoded['Id'] = test_df['Id'].values


    print("Tạo đặc trưng hoàn tất.")
    return train_encoded, test_encoded


# Ví dụ cách chạy:
# if __name__ == '__main__':
#     from preprocessing import run_preprocessing
#     train_processed, test_processed = run_preprocessing()
#     train_featured, test_featured = run_feature_engineering(train_processed, test_processed)
#     if train_featured is not None:
#         print("\nTrain data head after feature engineering:")
#         print(train_featured.head())
#         print(train_featured.info()) # Kiểm tra các cột mới và kiểu dữ liệu
#         print("\nTest data head after feature engineering:")
#         print(test_featured.head())
#         print(test_featured.info())