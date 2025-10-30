import pandas as pd
import numpy as np

def load_data(data_path='../data/'):
    """
    Tải dữ liệu train, test, và store từ thư mục data.
    CHỈNH SỬA: Thêm parse_dates=['Date'] để sửa lỗi .dt
    """
    try:
        # Thêm parse_dates=['Date'] để tự động chuyển cột 'Date' sang datetime
        train = pd.read_csv(f"{data_path}train.csv", low_memory=False, parse_dates=['Date'])
        test = pd.read_csv(f"{data_path}test.csv", low_memory=False, parse_dates=['Date'])
        store = pd.read_csv(f"{data_path}store.csv", low_memory=False)
        
        print("Tải dữ liệu thành công (đã chuyển đổi 'Date').")
        return train, test, store
    except FileNotFoundError as e:
        print(f"Lỗi: Không tìm thấy file trong thư mục {data_path}. {e}")
        return None, None, None
    except Exception as e:
        print(f"Lỗi khi tải dữ liệu: {e}")
        return None, None, None


def merge_data(train_df, test_df, store_df):
    """
    Kết hợp dữ liệu train/test với dữ liệu store.
    """
    train_copy = train_df.copy()
    store_copy = store_df.copy()
    
    if train_df is not None and not train_df.empty:
        train_copy = train_copy.merge(store_copy, on='Store', how='left')
    
    test_copy = None
    if test_df is not None and not test_df.empty:
        test_copy = test_df.copy()
        if 'Store' in test_copy.columns:
            test_copy = test_copy.merge(store_copy, on='Store', how='left')
        else:
            print("Cảnh báo: test_df không có cột 'Store' để merge.")
            
    print("Kết hợp dữ liệu thành công.")
    return train_copy, test_copy


def handle_missing_values(df):
    """
    Xử lý các giá trị thiếu (NaN) trong DataFrame.
    CHỈNH SỬA: Viết lại để loại bỏ FutureWarning.
    """
    # Tạo bản sao để đảm bảo chúng ta không sửa đổi một lát cắt (slice)
    df_copy = df.copy()

    # CompetitionDistance: thay thế NaN bằng giá trị trung vị
    median_distance = df_copy['CompetitionDistance'].median()
    df_copy['CompetitionDistance'] = df_copy['CompetitionDistance'].fillna(median_distance)

    # Các cột khác: thay thế NaN bằng 0
    cols_to_fill_zero = [
        'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear',
        'Promo2SinceWeek', 'Promo2SinceYear', 'PromoInterval'
    ]
    
    for col in cols_to_fill_zero:
        if col in df_copy.columns:
            df_copy[col] = df_copy[col].fillna(0)
    
    # Riêng file test có thể có 'Open' bị NaN
    if 'Open' in df_copy.columns:
        df_copy['Open'] = df_copy['Open'].fillna(1) # Giả định là mở cửa nếu thiếu
        
    return df_copy


def encode_categorical_features(df):
    """
    Chuyển đổi các cột categorical sang dạng số.
    """
    df_copy = df.copy()
    
    # StateHoliday: 0='0', a=1, b=2, c=3
    # Đảm bảo cột StateHoliday là string trước khi map, để xử lý cả '0' và 0
    df_copy['StateHoliday'] = df_copy['StateHoliday'].astype(str).map({'0': 0, 'a': 1, 'b': 2, 'c': 3}).fillna(0)
    df_copy['StateHoliday'] = df_copy['StateHoliday'].astype(int)

    # StoreType
    df_copy['StoreType'] = df_copy['StoreType'].map({'a': 1, 'b': 2, 'c': 3, 'd': 4}).fillna(0)

    # Assortment
    df_copy['Assortment'] = df_copy['Assortment'].map({'a': 1, 'b': 2, 'c': 3}).fillna(0)
    
    return df_copy


def basic_filtering(df, is_train=True):
    """
    Lọc bỏ các hàng không cần thiết (cửa hàng đóng cửa, không có doanh thu).
    """
    if df is None:
        return None
        
    if is_train:
        # Chỉ lọc trên tập train
        df_filtered = df[(df['Open'] == 1) & (df['Sales'] > 0)]
    else:
        # Đối với tập test, chỉ lọc các cửa hàng đang mở
        df_filtered = df[df['Open'] == 1]
        
    return df_filtered.copy() # Trả về bản sao để tránh lỗi


def run_preprocessing(train_df, test_df, store_df):
    """
    Hàm tổng hợp chạy tất cả các bước tiền xử lý.
    """
    train, test = merge_data(train_df, test_df, store_df)

    # Xử lý tập train
    train = handle_missing_values(train)
    train = encode_categorical_features(train)
    train = basic_filtering(train, is_train=True)

    # Xử lý tập test
    test = handle_missing_values(test)
    test = encode_categorical_features(test)
    test = basic_filtering(test, is_train=False)
    
    print("Tiền xử lý hoàn tất.")
    return train, test