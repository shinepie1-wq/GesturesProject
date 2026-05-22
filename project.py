import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path

# Инициализация MediaPipe Hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands()
mp_draw = mp.solutions.drawing_utils

def ensure_directory_exists(directory_path):
    """Создаёт директорию, если она не существует."""
    Path(directory_path).mkdir(parents=True, exist_ok=True)

def save_gesture_sample(gesture_name, landmarks, dataset_root="dataset"):
    """
    Сохраняет образец жеста в соответствующую папку датасета.
    
    Args:
        gesture_name (str): Название жеста (станет именем папки).
        landmarks (np.array): Массив координат landmarks формы (N, 3), где N=21.
        dataset_root (str): Корневая директория датасета.
    """
    # Формируем путь к папке для данного жеста
    gesture_dir = Path(dataset_root) / gesture_name
    ensure_directory_exists(gesture_dir)
    
    # Находим следующий доступный индекс для файла
    existing_files = list(gesture_dir.glob("*.npy"))
    next_index = len(existing_files)
    
    # Сохраняем файл с именем по шаблону {i:04d}.npy (например, 0001.npy)
    file_path = gesture_dir / f"{next_index:04d}.npy"
    np.save(file_path, landmarks)
    print(f"Сохранён жест '{gesture_name}' как {file_path}")

# Основной код сбора данных
print("Введите название жеста")
gesture_name = input().strip()

# Проверяем, что введено название
if not gesture_name:
    print("Ошибка: Не введено название жеста. Выход.")
    exit()

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Ошибка: Не удалось открыть камеру")
    exit()

print("Сбор данных запущен. Нажмите:")
print("  'h' — сохранить текущий жест")
print("  'q' — завершить программу")

while True:
    success, frame = cap.read()
    if not success:
        print("Ошибка захвата кадра")
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb_frame)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    cv2.putText(frame, "Нажмите 'h' для сохранения жеста", (10, 30),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imshow("Hand Tracking", frame)

    key = cv2.waitKey(25) & 0xFF

    if key == ord('q'):
        print("Выход по 'q'")
        break
    elif key == ord('h'):
        if result.multi_hand_landmarks:
            # Извлекаем координаты landmarks для первой обнаруженной руки
            landmarks = []
            for lm in result.multi_hand_landmarks[0].landmark:
                landmarks.extend([lm.x, lm.y, lm.z])
            
            # Преобразуем в массив формы (21, 3) — 21 точка, каждая с x, y, z
            landmarks_array = np.array(landmarks).reshape(21, 3)
            
            # Сохраняем образец в правильную папку
            save_gesture_sample(gesture_name, landmarks_array)
        else:
            print("Рука не обнаружена. Покажите жест перед камерой.")

cap.release()
cv2.destroyAllWindows()
print("Программа завершена. Данные сохранены.")

