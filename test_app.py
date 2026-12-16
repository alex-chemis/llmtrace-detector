import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest
from predict import analyze, load_model

root = Path(__file__).resolve().parent
model = load_model()
assert analyze("Пример достаточно длинного текста для проверки классификатором", model)[
    "label"
] in ("human", "ai")
assert analyze("test " * 2000, model)["truncated"]
try:
    analyze("hi", model)
except ValueError:
    pass
else:
    raise AssertionError("short input accepted")
at = AppTest.from_file(str(root / "app.py"), default_timeout=30).run()
assert not at.exception, at.exception
at.button[0].click().run()
assert len(at.error) == 1
at.text_area[0].set_value(
    "Образование помогает человеку развивать способности, находить новые интересы и лучше понимать окружающий мир"
)
at.button[0].click().run()
assert not at.exception, at.exception
assert len(at.metric) == 5, len(at.metric)
print(
    "PASS: model loading, prediction, short/long input validation, Streamlit interaction"
)
