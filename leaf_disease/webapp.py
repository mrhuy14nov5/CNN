import json
from pathlib import Path

import streamlit as st
from PIL import Image, UnidentifiedImageError


CLASS_LABELS_VI = {
    "Pepper,_bell___Bacterial_spot": "Ớt chuông — Đốm vi khuẩn",
    "Pepper,_bell___healthy": "Ớt chuông — Khỏe mạnh",
    "Potato___Early_blight": "Khoai tây — Cháy lá sớm",
    "Potato___Late_blight": "Khoai tây — Mốc sương",
    "Potato___healthy": "Khoai tây — Khỏe mạnh",
    "Tomato___Bacterial_spot": "Cà chua — Đốm vi khuẩn",
    "Tomato___Early_blight": "Cà chua — Cháy lá sớm",
    "Tomato___Late_blight": "Cà chua — Mốc sương",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Cà chua — Virus xoăn vàng lá",
    "Tomato___healthy": "Cà chua — Khỏe mạnh",
}


@st.cache_resource
def load_model(model_path, model_mtime_ns):
    from tensorflow import keras

    return keras.models.load_model(model_path)


def main():
    st.set_page_config(page_title="Chẩn đoán bệnh lá cây", layout="wide")
    st.title("Chẩn đoán bệnh lá cây")
    st.write(
        "Tải ảnh lá cây lên để mô hình phân loại bệnh. Kết quả chỉ mang tính tham khảo, "
        "không thay thế đánh giá của chuyên gia nông nghiệp."
    )

    with st.sidebar:
        st.header("Cấu hình mô hình")
        model_path = st.text_input("Đường dẫn mô hình", "artifacts/demo/best.keras")
        metadata_path = st.text_input("Đường dẫn metadata", "artifacts/demo/metadata.json")
        st.caption("Huấn luyện mô hình trước nếu các tệp này chưa tồn tại.")

    model_file = Path(model_path).expanduser()
    metadata_file = Path(metadata_path).expanduser()
    model = None
    metadata = None
    if not model_file.is_file() or not metadata_file.is_file():
        st.info(
            "Chưa tìm thấy mô hình. Bạn vẫn có thể thử tải ảnh và xem trước; "
            "để chẩn đoán cần huấn luyện trước, ví dụ:\n\n"
            "`python -m leaf_disease train --data data/PlantVillage "
            "--model mobilenetv2 --output artifacts/demo --epochs 3 --fine-tune-epochs 0`"
        )
    else:
        from leaf_disease.inference import load_metadata
        from leaf_disease.models import MODEL_NAMES

        try:
            metadata = load_metadata(metadata_file)
        except (OSError, json.JSONDecodeError) as error:
            st.error(f"Không đọc được metadata: {error}")
            st.stop()

        if not isinstance(metadata, dict):
            st.error("Metadata phải là một đối tượng JSON.")
            st.stop()
        class_names = metadata.get("class_names")
        model_name = metadata.get("model_name")
        if (
            not isinstance(class_names, list)
            or not class_names
            or not all(isinstance(name, str) for name in class_names)
            or model_name not in MODEL_NAMES
        ):
            st.error("Metadata thiếu class_names hoặc model_name hợp lệ.")
            st.stop()

        try:
            model = load_model(str(model_file.resolve()), model_file.stat().st_mtime_ns)
        except (OSError, ValueError) as error:
            st.error(f"Không tải được mô hình: {error}")
            st.stop()

    uploaded_file = st.file_uploader(
        "Chọn ảnh lá cây",
        type=("jpg", "jpeg", "png", "bmp"),
        help="Ảnh sẽ được đổi kích thước về 224×224 trước khi đưa vào mô hình.",
    )
    if uploaded_file is None:
        st.caption("Các định dạng được hỗ trợ: JPG, JPEG, PNG và BMP.")
        return

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"Tệp tải lên không phải ảnh hợp lệ: {error}")
        return

    image_column, result_column = st.columns((1, 1))
    with image_column:
        st.image(image, caption="Ảnh đã chọn", use_container_width=True)

    if model is None or metadata is None:
        st.warning("Ảnh đã tải lên, nhưng chưa thể dự đoán vì chưa có mô hình đã huấn luyện.")
        return

    import numpy as np

    from leaf_disease.inference import prepare_image

    with st.spinner("Đang phân tích ảnh..."):
        image_batch, _ = prepare_image(image, model_name)
        probabilities = np.asarray(model.predict(image_batch, verbose=0)[0])

    if len(probabilities) != len(class_names):
        st.error(
            f"Mô hình trả về {len(probabilities)} lớp nhưng metadata có {len(class_names)} lớp. "
            "Hãy dùng đúng metadata đi cùng checkpoint."
        )
        return

    top_indices = np.argsort(probabilities)[::-1][: min(3, len(class_names))]
    predicted_index = int(top_indices[0])
    with result_column:
        st.subheader("Kết quả chẩn đoán")
        predicted_name = class_names[predicted_index]
        st.success(f"Dự đoán: **{CLASS_LABELS_VI.get(predicted_name, predicted_name)}**")
        st.caption(f"Nhãn dữ liệu: `{predicted_name}`")
        st.metric("Độ tin cậy", f"{probabilities[predicted_index] * 100:.2f}%")
        st.markdown("**Các khả năng cao nhất**")
        st.dataframe(
            [
                {
                    "Bệnh / lớp": CLASS_LABELS_VI.get(class_names[index], class_names[index]),
                    "Xác suất": f"{probabilities[index] * 100:.2f}%",
                }
                for index in top_indices
            ],
            hide_index=True,
            use_container_width=True,
        )
        st.caption("Độ tin cậy là điểm số của mô hình, không phải xác suất chẩn đoán lâm sàng.")


if __name__ == "__main__":
    main()
