from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parent
MAX_CHARS = 6000


def load_model():
    return joblib.load(ROOT / "model.joblib")


def analyze(text, model):
    if not isinstance(text, str):
        raise ValueError("Введите текст")
    normalized = " ".join(text.split())
    if len(normalized) < 20:
        raise ValueError("Введите не менее 20 символов")
    sample = normalized[:MAX_CHARS]
    p = float(model.predict_proba([sample])[0, list(model.classes_).index(1)])
    return {
        "label": "ai" if p >= 0.5 else "human",
        "p_ai": p,
        "p_human": 1 - p,
        "truncated": len(normalized) > MAX_CHARS,
        "length": len(sample),
    }


if __name__ == "__main__":
    text = input("Текст: ")
    result = analyze(text, load_model())
    print(f"Класс: {result['label']}; AI score: {result['p_ai']:.1%}")
