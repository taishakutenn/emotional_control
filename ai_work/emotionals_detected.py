print("Инициилизация библиотек")
from deepface import DeepFace
import cv2
from settings.config import ROOT_PATH


class EmotionAnalysis:
    def __init__(self):
        self.running = True

    def detected_emotional(self, frame, result_type="dominant_emotion"):
        """
        Анализ эмоций в изображении
        :param frame: Numpy массив изображения
        :param result_type: Тип возвращаемых значений: "dominant_emotion", "emotion"
        :return: Доминирующую эмоцию или словарь всех эмоций с их значениями вероятностей
        """
        possible_result_types = ["dominant_emotion",
                                 "emotion"]  # [0] - вероятности всех эмоций, [1] - самая вероятная эмоция
        if result_type not in possible_result_types:
            raise ValueError(f"result_type может быть только {possible_result_types}")

        try:
            # Получаем эмоцию
            result = DeepFace.analyze(frame, actions=['emotion'])

            # Возвращаем результат в зависимости от result_type
            if result_type == "dominant_emotion":
                return result[0]['dominant_emotion']
            elif result_type == "emotion":
                return result[0]['emotion']

            # Если на фото не обнаружено лицо - вернёт None

        except Exception as e:
            print(f"Произошла непредвиденная ошибка: {e}")
            return None

    def photo_preprocessing(self, frame):
        """
        Предобработка фото, перед её анализом
        :param frame: Numpy массив изображения
        :return: Обработанное фото
        """
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return frame

    def detect_faces_haar(self, gray_frame):
        """
        Поиск координат лица на фото
        :param gray_frame: Numpy массив изображения
        :return: Координаты лица/лиц на изображениях
        """
        # Загружаем каскад для обнаружения лица
        face_cascade = cv2.CascadeClassifier(f"{ROOT_PATH}/models/haarcascade_frontalface_default.xml")

        faces = face_cascade.detectMultiScale(
            gray_frame,
            scaleFactor=1.21,
            minNeighbors=5,
            minSize=(15, 15)
        )

        return faces

    def analyze_video(self):
        """
        Анализ эмоций с веб-камеры в реальном времени
        """
        # Открываем видеопоток с веб-камеры
        cap = cv2.VideoCapture(0)

        # Проверяем, успешно ли открыта камера
        if not cap.isOpened():
            print("Ошибка: Не удалось открыть веб-камеру")

            # Пробуем открыть тестовый видеоролик вместо веб-камеры
            cap = cv2.VideoCapture(fr"{ROOT_PATH}/tests/videos/base-video.mp4")

            # Если и это не сработало - выдаём ошибку
            if not cap.isOpened():
                print("Ошибка: Так же не удалось получить тестовое видео")
                return

        # Счетчик кадров для оптимизации
        frame_count = 0
        skip_frames = 4  # пропускаем 3 кадра, анализируем каждый 4-й

        while self.running:
            # Захватываем кадр из видеопотока
            ret, frame = cap.read()

            # Проверяем, успешно ли захвачен кадр
            if not ret:
                print("Ошибка: Не удалось захватить кадр")
                break

            frame_count += 1

            # Обнаружение лиц на кадре
            gray_frame = self.photo_preprocessing(frame) # Предобрабатываем фото
            faces = self.detect_faces_haar(gray_frame) # Получаем координаты лиц людей на фото

            # Если нужно анализировать этот кадр - не пропускаем его
            if frame_count % skip_frames == 0:
                # Проходим по всем обнаруженным лицам
                for (x, y, w, h) in faces:
                    # Вырезаем лицо из кадра
                    face_roi = frame[y:y + h, x:x + w]

                    try:
                        # Анализируем эмоцию на вырезанном лице
                        emotion = self.detected_emotional(face_roi, result_type="dominant_emotion")

                        if emotion:  # если эмоция успешно определена
                            # Рисуем прямоугольник вокруг лица
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

                            # Показываем определенную эмоцию на кадре
                            cv2.putText(frame, f"Emotion: {emotion}",
                                        (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.7,
                                        (0, 255, 0),
                                        2)
                        else:
                            # Если лицо обнаружено, но эмоция не определена
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                            cv2.putText(frame, "No emotion detected",
                                        (x, y - 10),
                                        cv2.FONT_HERSHEY_SIMPLEX,
                                        0.7,
                                        (0, 0, 255),
                                        2)

                    except Exception as e:
                        print(f"Ошибка при анализе лица: {e}")
                        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)

            else:
                # Рисуем только прямоугольники лиц, без анализа эмоций
                for (x, y, w, h) in faces:
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 255, 0), 1)

            # Отображаем кадр в окне
            cv2.imshow("Emotion Analysis - Live", frame)

            # Проверяем нажатие клавиши 'q' для выхода
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("Остановка анализа по запросу пользователя")
                break

        # Освобождаем ресурсы
        cap.release()  # закрываем видеопоток
        cv2.destroyAllWindows()  # закрываем все окна OpenCV
        print("Анализ завершен")


# Использование класса
if __name__ == "__main__":
    print("Запуск класса")
    analyzer = EmotionAnalysis()
    analyzer.analyze_video()