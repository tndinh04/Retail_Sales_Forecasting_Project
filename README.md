# Project: Dự báo Doanh thu Bán lẻ (Rossmann) 📈

Dự án này xây dựng một mô hình Machine Learning (sử dụng LightGBM) để dự báo doanh thu bán hàng hàng ngày cho chuỗi cửa hàng bán lẻ Rossmann. Dự án được tái cấu trúc code từ file Jupyter Notebook gốc thành một cấu trúc project khoa học, dễ đọc và có thể chạy được.

Project này bao gồm một dashboard tương tác (xây dựng bằng Streamlit) để trực quan hóa dữ liệu và thực hiện dự đoán.

## Cấu trúc thư mục

```
Retail_Sales_Forecasting/
├── README.md                 <-- Bạn đang đọc file này
├── report.pdf                <-- Báo cáo chi tiết project
├── requirements.txt          <-- Các thư viện cần thiết
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── store.csv
├── models/
│   └── lgbm_model.pkl        <-- Model đã huấn luyện (được tạo bởi main.py)
└── src/
    ├── __init__.py
    ├── app.py                <-- Code dashboard Streamlit
    ├── main.py               <-- File để chạy toàn bộ quy trình huấn luyện
    ├── preprocessing.py
    ├── feature_engineering.py
    ├── eda.py
    ├── model_training.py
    └── evaluation.py
```

## Hướng dẫn Cài đặt và Chạy

### Yêu cầu

- Python (đã thử nghiệm với Python 3.10+)
- `pip` và `venv` (để quản lý môi trường)

### Bước 1: Cài đặt Môi trường

1.  **Clone Repository**
    (Hoặc tải về và giải nén project của bạn).

2.  **Tạo và Kích hoạt Môi trường ảo (VENV)**
    Mở terminal tại thư mục gốc `Retail_Sales_Forecasting/` và chạy:

    ```powershell
    # 1. Tạo môi trường ảo (chỉ làm 1 lần)
    python -m venv venv

    # 2. Kích hoạt môi trường (làm mỗi khi mở terminal mới)
    .\venv\Scripts\Activate.ps1
    ```

3.  **Cài đặt các thư viện**
    Đảm bảo bạn đang ở trong môi trường `(venv)` và chạy:
    ```powershell
    # Cài đặt tất cả thư viện từ file requirements.txt
    pip install -r requirements.txt
    ```

### Bước 2: Huấn luyện Mô hình

Để chạy dashboard, bạn **bắt buộc** phải có file model đã được huấn luyện.

1.  Di chuyển vào thư mục `src`:

    ```powershell
    cd src
    ```

2.  Chạy file `main.py` để bắt đầu quá trình huấn luyện:
    ```powershell
    python main.py
    ```
3.  Quá trình này sẽ mất vài phút. Nó sẽ tự động tải, xử lý dữ liệu và lưu file model đã huấn luyện vào thư mục `models/lgbm_model.pkl`.

### Bước 3: Chạy Dashboard Streamlit

Sau khi đã có file model, bạn có thể khởi động dashboard.

1.  Đảm bảo bạn vẫn đang ở trong thư mục `src` và `(venv)` đã được kích hoạt.
2.  Chạy lệnh sau:

    ```powershell
    streamlit run app.py
    ```

    (Hoặc `python -m streamlit run app.py` nếu lệnh trên báo lỗi)

3.  Streamlit sẽ tự động mở một tab mới trong trình duyệt của bạn (thường là `http://localhost:8501`). Giờ đây bạn có thể tương tác với dashboard!
