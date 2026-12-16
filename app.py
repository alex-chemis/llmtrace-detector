import json
from pathlib import Path
import streamlit as st
from predict import analyze, load_model

st.set_page_config(page_title="LLMTrace детектор текста", layout="centered")
ROOT = Path(__file__).resolve().parent


@st.cache_resource
def get_model():
    return load_model()


@st.cache_data
def get_metrics():
    return json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))


st.title("LLMTrace")
metrics = get_metrics()
with st.expander("О модели и результатах тестирования"):
    a, b, c = st.columns(3)
    a.metric("Accuracy", f"{metrics['test']['accuracy']:.1%}")
    b.metric("Macro-F1", f"{metrics['test']['f1_macro']:.1%}")
    c.metric("ROC-AUC", f"{metrics['test']['roc_auc']:.3f}")
    st.markdown(
        "[Датасет](https://huggingface.co/datasets/iitolstykh/LLMTrace_classification)"
    )

with st.form("analysis"):
    text = st.text_area(
        "Текст для проверки",
        height=250,
        placeholder="Введите текст на русском или английском языке",
        max_chars=50000,
    )
    button = st.form_submit_button(
        "Проверить текст", type="primary", use_container_width=True
    )
if button:
    try:
        result = analyze(text, get_model())
    except ValueError as exc:
        st.error(str(exc))
    else:
        st.subheader("Вероятнее ИИ" if result["label"] == "ai" else "Вероятнее человек")
        a, b = st.columns(2)
        a.metric("ИИ", f"{result['p_ai']:.1%}")
        b.metric("Человек", f"{result['p_human']:.1%}")
        if result["truncated"]:
            st.info("Проверены первые 6000 символов")
        if abs(result["p_ai"] - 0.5) < 0.1:
            st.info("Результат неопределённый")
st.divider()
