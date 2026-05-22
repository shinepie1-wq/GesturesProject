import numpy as np
import os
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

def load_dataset(dataset_root="dataset"):
    """
    Загружает датасет из директории dataset_root.

    Args:
        dataset_root (str): Корневая директория датасета.

    Returns:
        X (np.array): Матрица признаков формы (N, 63), где N — число образцов.
        y (np.array): Вектор меток формы (N,) с названиями жестов.
    """
    X, y = [], []
    dataset_path = Path(dataset_root)

    # Перебираем папки с жестами
    for gesture_dir in dataset_path.iterdir():
        if gesture_dir.is_dir():
            gesture_name = gesture_dir.name
            print(f"Загружаем данные для жеста '{gesture_name}'...")

            # Перебираем все .npy файлы в папке жеста
            for file_path in gesture_dir.glob("*.npy"):
                # Загружаем landmarks (21 точка, каждая с x, y, z)
                landmarks = np.load(file_path)
                # Преобразуем в вектор из 63 элементов (21 * 3)
                X.append(landmarks.flatten())
                y.append(gesture_name)

    return np.array(X), np.array(y)

def train_and_save_model(X_train, X_test, y_train, y_test, model_path="gesture_classifier.pkl"):
    """
    Обучает модель и сохраняет её на диск.

    Args:
        X_train (np.array): Признаки для обучения.
        X_test (np.array): Признаки для тестирования.
        y_train (np.array): Метки для обучения.
        y_test (np.array): Метки для тестирования.
        model_path (str): Путь для сохранения модели.
    """
    print("Начинаем обучение модели...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Предсказание и оценка
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nТочность модели: {accuracy:.4f}")
    print("\nОтчёт по классификации:")
    print(classification_report(y_test, y_pred))

    # Сохраняем модель
    joblib.dump(model, model_path)
    print(f"Модель сохранена как '{model_path}'")

def main():
    # Загружаем датасет
    X, y = load_dataset()

    if len(X) == 0:
        print("Ошибка: Не найдено данных для обучения. Убедитесь, что папка 'dataset' содержит данные.")
        return

    print(f"Всего образцов: {len(X)}, уникальных жестов: {len(np.unique(y))}")

    # Разделяем на обучающую и тестовую выборки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Обучаем модель
    train_and_save_model(X_train, X_test, y_train, y_test)

if __name__ == "__main__":
    main()


