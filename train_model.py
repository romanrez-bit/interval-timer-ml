import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# Загружаем данные, которые сгенерировали на шаге 2
df = pd.read_csv("synthetic_workouts.csv")

# Признаки (на основе чего предсказываем) — из ТЗ, пункт 4.2
features = ["work_duration", "rest_duration", "rpe", "circuit_number"]
X = df[features]

# Целевая переменная — сколько отдыха реально понадобилось (ТЗ, пункт 4.3)
y = df["actual_rest_needed"]

# Делим на обучающую (80%) и проверочную (20%) части
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Обучаем модель
model = LinearRegression()
model.fit(X_train, y_train)

# Проверяем качество на данных, которые модель не видела
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print(f"Средняя ошибка предсказания: {error:.1f} секунд")
print()
print("Коэффициенты модели (насколько каждый признак влияет на отдых):")
for feature_name, coefficient in zip(features, model.coef_):
    print(f"  {feature_name}: {coefficient:.3f}")
print(f"  константа (intercept): {model.intercept_:.3f}")
import json

# Экспортируем коэффициенты модели в JSON для Flutter-приложения
model_export = {
    "model_type": "linear_regression",
    "features_order": features,  # порядок важен — так приложение будет знать, что на что умножать
    "coefficients": {
        feature_name: round(float(coef), 4)
        for feature_name, coef in zip(features, model.coef_)
    },
    "intercept": round(float(model.intercept_), 4),
    "target": "actual_rest_needed_seconds",
    "cold_start_rule": {
        "description": "Используется, пока в базе меньше min_workouts_for_ml тренировок",
        "min_workouts_for_ml": 10,
        "if_previous_rpe_gte": 8,
        "rest_multiplier": 1.3,
        "if_previous_rpe_lte": 5,
        "rest_multiplier_low": 1.0,
        "rpe_10_note": "RPE=10 — сигнал безопасности, не просто увеличение отдыха. Показывать предупреждение отдельно."
    }
}

with open("model_coefficients.json", "w", encoding="utf-8") as f:
    json.dump(model_export, f, indent=2, ensure_ascii=False)

print()
print("Коэффициенты сохранены в model_coefficients.json")

# Добавь этот код отдельным файлом test_prediction.py или в конец train_model.py

def predict_rest(work, rest, rpe, circuit_number, coefs, intercept):
    return (
        coefs["work_duration"] * work +
        coefs["rest_duration"] * rest +
        coefs["rpe"] * rpe +
        coefs["circuit_number"] * circuit_number +
        intercept
    )

coefs = model_export["coefficients"]
intercept = model_export["intercept"]

# Пример 1: обычная тренировка, тяжёлый
result1 = predict_rest(work=40, rest=20, rpe=8, circuit_number=3,
                        coefs=coefs, intercept=intercept)
print(f"Пример 1 (40/20, RPE=8): предсказанный отдых = {result1:.1f} сек")

# Пример 2: та же тренировка, но лёгкий круг
result2 = predict_rest(work=40, rest=20, rpe=4, circuit_number=3,
                        coefs=coefs, intercept=intercept)
print(f"Пример 2 (40/20, RPE=4): предсказанный отдых = {result2:.1f} сек")

# Пример 3: короткая тренировка 20/10, тяжёлый круг
result3 = predict_rest(work=20, rest=10, rpe=9, circuit_number=6,
                        coefs=coefs, intercept=intercept)
print(f"Пример 3 (20/10, RPE=9): предсказанный отдых = {result3:.1f} сек")