# src/eda.py
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_total_sales(train_df):
    """Vẽ biểu đồ tổng doanh số theo thời gian."""
    if train_df is None or 'Date' not in train_df.columns or 'Sales' not in train_df.columns:
        print("Thiếu dữ liệu hoặc cột cần thiết để vẽ biểu đồ tổng doanh số.")
        return

    plt.figure(figsize=(15, 6)) # Tăng kích thước
    try:
        # Nhóm theo ngày và tính tổng Sales, sau đó vẽ
        sales_over_time = train_df.groupby('Date')['Sales'].sum()
        sales_over_time.plot()
        plt.title('Total Sales Over Time')
        plt.xlabel('Date')
        plt.ylabel('Total Sales')
        plt.grid(True) # Thêm lưới
        plt.show()
    except Exception as e:
        print(f"Lỗi khi vẽ biểu đồ tổng doanh số: {e}")

def plot_sales_distribution(train_df):
    """Vẽ biểu đồ phân phối của doanh số."""
    if train_df is None or 'Sales' not in train_df.columns:
        print("Thiếu dữ liệu Sales để vẽ biểu đồ phân phối.")
        return
    plt.figure(figsize=(10, 5))
    sns.histplot(train_df['Sales'], bins=50, kde=True)
    plt.title('Distribution of Sales')
    plt.xlabel('Sales')
    plt.ylabel('Frequency')
    plt.show()

def plot_sales_by_dayofweek(train_df):
    """Vẽ biểu đồ doanh số trung bình theo ngày trong tuần."""
    if train_df is None or 'DayOfWeek' not in train_df.columns or 'Sales' not in train_df.columns:
        print("Thiếu dữ liệu DayOfWeek/Sales để vẽ biểu đồ.")
        return
    plt.figure(figsize=(10, 5))
    sns.barplot(x='DayOfWeek', y='Sales', data=train_df) # Sử dụng mean thay vì tổng
    plt.title('Average Sales by Day of Week')
    plt.xlabel('Day of Week (0=Mon, 6=Sun)')
    plt.ylabel('Average Sales')
    plt.show()

# Thêm các hàm vẽ biểu đồ khác nếu bạn muốn (ví dụ: theo StoreType, Assortment, Promo,...)

# Ví dụ cách chạy:
# if __name__ == '__main__':
#     # Giả sử bạn đã chạy preprocessing và có train_processed
#     from preprocessing import run_preprocessing
#     train_processed, _ = run_preprocessing()
#     if train_processed is not None:
#         plot_total_sales(train_processed)
#         plot_sales_distribution(train_processed)
#         plot_sales_by_dayofweek(train_processed)