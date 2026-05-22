import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
import joblib

# Инициализация MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
mp_draw = mp.solutions.drawing_utils

# Загрузка обученной модели
MODEL_PATH = "gesture_classifier.pkl"
try:
    model = joblib.load(MODEL_PATH)
    print(f"Модель загружена из '{MODEL_PATH}'")
except FileNotFoundError:
    print(f"Ошибка: Файл модели '{MODEL_PATH}' не найден.")
    print("Убедитесь, что сначала обучили модель с помощью train_gesture_model.py")
    exit()

def extract_features(landmarks):
    """
    Извлекает признаки из landmarks для подачи в модель.

    Args:
        landmarks: landmarks одной руки из MediaPipe.

    Returns:
        np.array формы (63,) — flattened вектор координат x,y,z для 21 точки.
    """
    features = []
    for lm in landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return np.array(features).reshape(1, -1)  # Форма (1, 63) для предсказания

def get_prediction_with_confidence(model, features):
    """
    Получает предсказание и уверенность (вероятность) для жеста.

    Args:
        model: обученная модель классификации.
        features: признаки для предсказания.

    Returns:
        tuple: (предсказанная метка, уверенность в процентах)
    """
    # Получаем вероятности для всех классов
    probabilities = model.predict_proba(features)[0]
    # Находим индекс класса с максимальной вероятностью
    predicted_class_idx = np.argmax(probabilities)
    # Получаем название класса
    predicted_label = model.classes_[predicted_class_idx]
    # Уверенность в процентах
    confidence = probabilities[predicted_class_idx] * 100
    return predicted_label, confidence

def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Ошибка: Не удалось открыть камеру")
        return

    print("Распознавание жестов запущено. Нажмите:")
    print("  'p' — распознать текущий жест")
    print("  'q' — завершить программу")

    while True:
        success, frame = cap.read()
        if not success:
            print("Ошибка захвата кадра")
            break

        # Конвертируем в RGB для MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb_frame)

        predicted_gesture = "Не распознано"
        confidence = 0.0
        show_prediction = False  # Флаг: показывать ли предсказание на экране

        if results.multi_hand_landmarks:
            # Рисуем landmarks на кадре (всегда, для удобства)
            hand_landmarks = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
            )

        # Ждём нажатия клавиши
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            print("Выход по 'q'")
            break
        elif key == ord('p'):
            # Распознаём жест только при нажатии 'p'
            if results.multi_hand_landmarks:
                hand_landmarks = results.multi_hand_landmarks[0]
                features = extract_features(hand_landmarks)
                # Получаем предсказание и уверенность
                predicted_gesture, confidence = get_prediction_with_confidence(model, features)
                show_prediction = True
                # Вывод в консоль с точностью
                print(f"Распознанный жест: {predicted_gesture} (точность: {confidence:.1f}%)")
            else:
                print("Рука не обнаружена. Покажите жест перед камерой и нажмите 'p'.")

        # Отображаем предсказание на кадре, если оно есть
        if show_prediction:
            # Текст с жестом и точностью
            text = f"Жест: {predicted_gesture} ({confidence:.1f}%)"
            cv2.putText(
                frame,
                text,
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),  # Зелёный цвет для успешного распознавания
                2
            )
        else:
            # Подсказка на экране: что делать
            cv2.putText(
                frame,
                "Type 'p' to recognise gesture",
            )

        cv2.imshow("Распознавание жестов", frame)

    # Освобождаем ресурсы
    cap.release()
    cv2.destroyAllWindows()
    print("Программа завершена.")

if __name__ == "__main__":
    main()


