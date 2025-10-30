import streamlit as st
import pandas as pd
import numpy as np
from preprocessing import handle_missing_values, encode_categorical_features, load_data, merge_data
from feature_engineering import create_date_features
from model_training import load_model
from eda import plot_sales_distribution, plot_sales_by_dayofweek

# --- Cấu hình trang ---
st.set_page_config(page_title="Dự báo Doanh thu", layout="wide")

# --- Tải Model (chỉ tải 1 lần) ---
@st.cache_resource
def get_model_and_data():
    """
    Tải mô hình đã huấn luyện và dữ liệu gốc.
    """
    model, features = load_model(filepath='../models/lgbm_model.pkl')
    # Tải dữ liệu thô để hiển thị biểu đồ
    train_df, _, store_df = load_data(data_path='../data/')
    train_df, _ = merge_data(train_df, pd.DataFrame(), store_df)
    return model, features, train_df

model, features, train_data = get_model_and_data()

# --- Giao diện ---
st.title("📊 Dashboard Dự báo Doanh thu Bán lẻ")
st.write("Ứng dụng này dự báo doanh thu bán hàng của cửa hàng dựa trên mô hình LightGBM.")

# --- Tab ---
tab1, tab2, tab3 = st.tabs(["Dự báo Tùy chỉnh", "Dự báo hàng loạt (Upload file)", "Phân tích Dữ liệu (EDA)"])

with tab1:
    st.header("Dự báo cho một ngày cụ thể")
    st.write("Nhập thông tin đầu vào để nhận dự đoán:")

    col1, col2, col3 = st.columns(3)
    
    with col1:
        store_id = st.number_input("Store ID", min_value=1, max_value=1115, value=1)
        date = st.date_input("Ngày dự đoán")
    
    with col2:
        promo = st.selectbox("Có khuyến mãi (Promo)?", (0, 1))
        state_holiday = st.selectbox("Ngày lễ (StateHoliday)?", (0, 1, 2, 3), help="0: Không, 1: Lễ chung, 2: Lễ Phục sinh, 3: Giáng sinh")
        school_holiday = st.selectbox("Kỳ nghỉ học (SchoolHoliday)?", (0, 1))
        
    with col3:
        # Tự động lấy thông tin từ Store.csv (để đơn giản, ta hardcode một vài giá trị)
        # Trong một ứng dụng phức tạp, bạn sẽ tra cứu store_id trong store_df
        st.write(f"Thông tin giả định cho Cửa hàng {store_id}:")
        store_type = st.selectbox("Loại cửa hàng (StoreType)", (1, 2, 3, 4), index=2) # Giả định 'c'
        assortment = st.selectbox("Loại hàng hóa (Assortment)", (1, 2, 3), index=0) # Giả định 'a'
        competition_distance = st.number_input("Khoảng cách đối thủ (m)", value=1270.0)

    if st.button("Dự đoán"):
        if model is not None and features is not None:
            # 1. Tạo DataFrame từ input
            input_data = {
                'Store': [store_id],
                'DayOfWeek': [date.weekday() + 1], # Streamlit: 0=Thứ 2. Model: 1=Thứ 2
                'Date': [pd.to_datetime(date)],
                'Open': [1], # Giả định cửa hàng mở
                'Promo': [promo],
                'StateHoliday': [state_holiday],
                'SchoolHoliday': [school_holiday],
                'StoreType': [store_type],
                'Assortment': [assortment],
                'CompetitionDistance': [competition_distance],
                
                # Thêm các cột giả định mà model cần
                'CompetitionOpenSinceMonth': [0],
                'CompetitionOpenSinceYear': [0],
                'Promo2': [0],
                'Promo2SinceWeek': [0],
                'Promo2SinceYear': [0],
            }
            input_df = pd.DataFrame(input_data)
            
            # 2. Áp dụng Feature Engineering
            input_df = create_date_features(input_df)
            
            # 3. Sắp xếp lại các cột để khớp với model
            input_df = input_df[features] 
            
            # 4. Dự đoán
            prediction = model.predict(input_df)
            prediction_value = prediction[0]
            if prediction_value < 0:
                prediction_value = 0
            
            st.success(f"Dự đoán doanh thu: **{prediction_value:,.0f}**")
        else:
            st.error("Lỗi: Không thể tải mô hình. Hãy huấn luyện mô hình trước.")

with tab2:
    st.header("Dự báo hàng loạt từ file Test")
    st.write("Tải file `test.csv` của bạn (đã bao gồm thông tin cửa hàng) để nhận dự đoán.")

    uploaded_file = st.file_uploader("Chọn file CSV", type=["csv"])
    
    if uploaded_file is not None:
        test_file_df = pd.read_csv(uploaded_file, low_memory=False)
        st.write("**Dữ liệu 5 dòng đầu:**")
        st.dataframe(test_file_df.head())
        
        if st.button("Chạy dự đoán hàng loạt"):
            with st.spinner("Đang xử lý file và dự đoán..."):
                # Giả định file upload đã được merge với store.csv và xử lý NaN/Categorical
                # Để đơn giản, ta chỉ chạy feature engineering
                
                # Lưu Id để ghép lại sau
                ids = test_file_df['Id']
                
                # 1. Áp dụng tiền xử lý
                # (Trong thực tế, bạn cần gọi lại handle_missing_values, encode_categorical_features)
                test_processed = test_file_df.copy()
                test_processed = handle_missing_values(test_processed)
                test_processed = encode_categorical_features(test_processed)

                # 2. Áp dụng Feature Engineering
                test_processed = create_date_features(test_processed)
                
                # 3. Chỉ giữ lại các cột đặc trưng mà model cần
                # Lọc ra các hàng 'Open' = 0 vì model không dự đoán cho ngày đóng cửa
                open_mask = test_processed['Open'] == 1
                test_to_predict = test_processed[open_mask]
                
                # Sắp xếp cột
                test_to_predict = test_to_predict[features]
                
                # 4. Dự đoán
                predictions = model.predict(test_to_predict)
                predictions[predictions < 0] = 0 # Đảm bảo không âm
                
                # 5. Tạo file submission
                submission_df = pd.DataFrame({'Id': ids, 'Sales': 0}) # Bắt đầu với Sales = 0
                
                # Map kết quả dự đoán vào đúng Id
                submission_df.loc[open_mask, 'Sales'] = predictions
                
                st.success("Dự đoán hoàn tất!")
                st.dataframe(submission_df)
                
                # Cung cấp nút tải về
                st.download_button(
                    label="Tải file submission.csv",
                    data=submission_df.to_csv(index=False),
                    file_name='submission.csv',
                    mime='text/csv',
                )

with tab3:
    st.header("Phân tích Dữ liệu Khám phá (EDA)")
    st.write("Một số biểu đồ phân tích từ dữ liệu huấn luyện.")

    if train_data is not None:
        fig1 = plot_sales_distribution(train_data)
        st.pyplot(fig1)
        
        fig2 = plot_sales_by_dayofweek(train_data)
        st.pyplot(fig2)
    else:
        st.error("Không thể tải dữ liệu huấn luyện để vẽ biểu đồ.")