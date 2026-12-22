"""Ứng dụng demo dự đoán phân khúc khách hàng bán buôn."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_DIR / "models"
SCALER_PATH = MODEL_DIR / "scaler.pkl"
KMEANS_PATHS = (
    MODEL_DIR / "kmeans.pkl",
    MODEL_DIR / "kmeans_model.pkl",
)
KMEANS_PATH = next(
    (path for path in KMEANS_PATHS if path.is_file()),
    KMEANS_PATHS[0],
)

FEATURES = (
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
)

FEATURE_LABELS = {
    "Fresh": "Thực phẩm tươi",
    "Milk": "Sữa",
    "Grocery": "Hàng tạp hóa",
    "Frozen": "Thực phẩm đông lạnh",
    "Detergents_Paper": "Chất tẩy rửa và giấy",
    "Delicassen": "Thực phẩm đặc sản",
}

# Có thể thay các tên mặc định này bằng tên phân khúc của bài báo cáo.
CLUSTER_NAMES = {
    0: "Nhóm thiên về tạp hóa và chất tẩy rửa",
    1: "Nhóm chi tiêu cao đa danh mục",
    2: "Nhóm thiên về Fresh và Frozen",
}


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[StandardScaler, KMeans]:
    """Tải scaler và K-means đã huấn luyện, không fit lại mô hình."""
    scaler = joblib.load(SCALER_PATH)
    kmeans = joblib.load(KMEANS_PATH)

    if not isinstance(scaler, StandardScaler):
        raise TypeError(f"{SCALER_PATH.name} không phải StandardScaler.")
    if not isinstance(kmeans, KMeans):
        raise TypeError(f"{KMEANS_PATH.name} không phải mô hình KMeans.")
    if scaler.n_features_in_ != len(FEATURES):
        raise ValueError("Scaler không được huấn luyện với đúng sáu thuộc tính.")
    if kmeans.n_features_in_ != len(FEATURES):
        raise ValueError("K-means không được huấn luyện với đúng sáu thuộc tính.")

    return scaler, kmeans


@st.cache_data(show_spinner=False)
def load_training_data(path: str) -> pd.DataFrame:
    """Đọc dữ liệu gốc để xây dựng mô tả và gợi ý theo hồ sơ từng cụm."""
    return pd.read_csv(path)


def describe_cluster(
    cluster: int,
    median_profiles: pd.DataFrame,
) -> tuple[str, str]:
    """Tạo mô tả và gợi ý dựa trên trung vị chi tiêu thực tế của các cụm."""
    current_profile: pd.Series = median_profiles.loc[[cluster]].iloc[0]
    other_profiles = median_profiles.drop(index=cluster)
    comparison_profile: pd.Series = other_profiles.median(axis=0).replace(
        0,
        np.nan,
    )
    relative_spending: pd.Series = current_profile.divide(comparison_profile)
    prominent_features = (
        relative_spending[relative_spending >= 1.25]
        .sort_values(ascending=False)
        .head(3)
        .index.tolist()
    )

    if not prominent_features:
        return (
            "Chưa có nhóm sản phẩm nào nổi bật rõ so với các cụm còn lại.",
            "Thử chương trình chăm sóc chung, theo dõi phản hồi rồi mới cá nhân hóa thêm.",
        )

    prominent_labels = [FEATURE_LABELS[feature] for feature in prominent_features]
    description = "Chi tiêu nổi bật tương đối ở " + ", ".join(prominent_labels)

    if {"Fresh", "Frozen"}.intersection(prominent_features):
        strategy = (
            "Thử ưu tiên độ sẵn có và chương trình theo mùa cho các nhóm hàng này; "
            "đo tỷ lệ mua lại trước khi mở rộng."
        )
    elif {"Milk", "Grocery", "Detergents_Paper"}.intersection(prominent_features):
        strategy = (
            "Thử gói sản phẩm bổ trợ hoặc ưu đãi mua lại cho các nhóm hàng này; "
            "đo tỷ lệ phản hồi và giá trị đơn hàng."
        )
    else:
        strategy = (
            "Thử bán chéo sản phẩm liên quan đến các nhóm hàng nổi bật; "
            "đánh giá hiệu quả bằng dữ liệu bán hàng thực tế."
        )

    return description, strategy


st.set_page_config(
    page_title="Dự đoán phân khúc khách hàng",
    page_icon="🛍️",
    layout="wide",
)
st.markdown(
    """
    <style>
    .stApp { background: #f4f7fb; color: #102a43; }
    h1, h2, h3 { color: #102a43; }
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #d9e2ec;
        border-radius: 0.75rem;
        padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Dự đoán phân khúc khách hàng bán buôn")
st.write(
    "Nhập chi tiêu hằng năm của khách hàng cho sáu nhóm sản phẩm, "
    "sau đó bấm nút để nhận phân khúc và gợi ý kinh doanh."
)
st.caption(
    "Nhập theo cùng thang đo gốc với dữ liệu huấn luyện (m.u.); "
    "tài liệu bộ dữ liệu không nêu rõ loại tiền."
)

missing_models = [
    path for path in (SCALER_PATH, KMEANS_PATH) if not path.is_file()
]
if missing_models:
    st.error(
        "Chưa tìm thấy đủ mô hình. Hãy đặt scaler.pkl và kmeans.pkl "
        "(hoặc tên cũ kmeans_model.pkl) "
        f"trong thư mục `{MODEL_DIR}`."
    )
    st.write("Thiếu: " + ", ".join(path.name for path in missing_models))
    st.stop()

data_candidates = (
    PROJECT_DIR / "data" / "wholesale_customers.csv",
    PROJECT_DIR / "Wholesale customers data.csv",
)
training_data_path = next(
    (path for path in data_candidates if path.is_file()),
    None,
)
if training_data_path is None:
    st.error(
        "Không tìm thấy CSV huấn luyện để lập hồ sơ chi tiêu các cụm. "
        "Đặt file tại data/wholesale_customers.csv."
    )
    st.stop()

scaler, kmeans = load_models()
training_data = load_training_data(str(training_data_path))
missing_features = [feature for feature in FEATURES if feature not in training_data]
if missing_features:
    st.error(f"CSV huấn luyện thiếu thuộc tính: {missing_features}")
    st.stop()

training_spending = training_data.loc[:, list(FEATURES)]
if training_spending.isna().any().any():
    st.error("CSV huấn luyện có giá trị thiếu trong các cột chi tiêu.")
    st.stop()
if (training_spending < 0).any().any():
    st.error("CSV huấn luyện có chi tiêu âm, không thể áp dụng log1p.")
    st.stop()

training_scaled = scaler.transform(np.log1p(training_spending))
training_labels = kmeans.predict(training_scaled)
median_profiles = (
    training_spending.assign(cluster=training_labels)
    .groupby("cluster")[list(FEATURES)]
    .median()
)

with st.form("customer_prediction_form"):
    input_columns = st.columns(3)
    customer_values: dict[str, float | None] = {}

    for index, feature in enumerate(FEATURES):
        with input_columns[index % len(input_columns)]:
            customer_values[feature] = st.number_input(
                FEATURE_LABELS[feature],
                min_value=0.0,
                value=None,
                step=100.0,
                placeholder="Nhập mức chi tiêu",
                key=f"spending_{feature}",
            )

    submitted = st.form_submit_button(
        "Dự đoán phân khúc",
        type="primary",
        use_container_width=True,
    )

if submitted:
    missing_values = [
        FEATURE_LABELS[feature]
        for feature, value in customer_values.items()
        if value is None
    ]
    if missing_values:
        st.error("Vui lòng nhập đủ sáu khoản chi tiêu trước khi dự đoán.")
        st.write("Còn thiếu: " + ", ".join(missing_values))
    else:
        customer_data = pd.DataFrame(
            [[customer_values[feature] for feature in FEATURES]],
            columns=FEATURES,
        )
        customer_scaled = scaler.transform(np.log1p(customer_data))
        predicted_cluster = int(kmeans.predict(customer_scaled)[0])
        cluster_name = CLUSTER_NAMES.get(
            predicted_cluster,
            f"Cụm {predicted_cluster}",
        )
        description, strategy = describe_cluster(
            predicted_cluster,
            median_profiles,
        )

        st.subheader("Kết quả dự đoán")
        st.success(f"Phân khúc khách hàng: **{cluster_name}**")
        st.markdown(f"**Đặc trưng:** {description}")
        st.info(f"**Gợi ý kinh doanh/chăm sóc:** {strategy}")

        chart_data = pd.Series(
            customer_values,
            name="Chi tiêu hằng năm",
            dtype=float,
        ).rename(index=FEATURE_LABELS)

        figure, axis = plt.subplots(figsize=(10, 4.5))
        bars = axis.barh(
            chart_data.index.astype(str).tolist(),
            chart_data.to_numpy(dtype=np.float64),
            color="#2563eb",
        )
        axis.invert_yaxis()
        axis.set_title("Chi tiêu của khách hàng vừa nhập")
        axis.set_xlabel("Mức chi tiêu hằng năm (m.u.)")
        axis.set_ylabel("Nhóm sản phẩm")
        axis.bar_label(bars, fmt="%.0f", padding=4)
        figure.tight_layout()
        st.pyplot(figure, clear_figure=True)
        plt.close(figure)
