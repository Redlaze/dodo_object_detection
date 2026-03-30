import argparse
from enum import Enum

import cv2
import pandas as pd
from ultralytics import YOLO


class TableStates(Enum):
    """Состояния столика."""

    EMPTY = 'empty'
    OCCUPIED = 'occupied'

    visualize_values = {
        EMPTY: 'Empty',
        OCCUPIED: 'Occupied',
    }


class EventStates(Enum):
    """Состояния событий связанных со столом."""

    APPROACH = 'подход'
    LEAVE = 'уход'


def parse_args():
    """Парсит аргументы при запуске скрипта."""

    parser = argparse.ArgumentParser(description='Обнаружение событий очистки стола')
    parser.add_argument('--video', type=str, required=True, help='Путь к входному видеофайлу')
    parser.add_argument('--model', type=str, default='yolo11n.pt', help='YOLO-модель')
    parser.add_argument('--conf', type=float, default=0.5, help='Чувствительность')
    parser.add_argument('--output', type=str, default='output.mp4', help='Путь до файла видео с детекцией')
    return parser.parse_args()


class ProcessDetection:
    """Детекция объектов.

    Args:
        args: аргументы, переданные при запуске скрипта main.py;
        model: модель YOLO.
    """

    HUMAN_YOLO_CLASS = 0
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)

    def __init__(self, args, model):
        self.state = TableStates.EMPTY.value
        # время последнего изменения состояния (в секундах)
        self.last_change_time = None
        # список словарей с событиями
        self.events = []

        # Для поиска пар "уход - следующий подход"
        # времена, когда столик стал пустым
        self.empty_times = []
        # времена, когда столик стал занятым (подход)
        self.approach_times = []

        self.args = args
        self.model = model
        self.define_video_objects()
        self.select_object_for_detection()


    def define_video_objects(self):
        """Определяет и инициализирует объекты, связанные с видео-потоком."""

        self.cap = cv2.VideoCapture(self.args.video)

        if not self.cap.isOpened():
            raise IOError(f"Не удалось открыть видео: {self.args.video}")

        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.out = cv2.VideoWriter(
            self.args.output,
            cv2.VideoWriter_fourcc(*'mp4v'),
            self.fps,
            (self.width, self.height),
        )

    def select_object_for_detection(self):
        """позволяет выбрать область для детекции объектов."""

        print("Нажмите и перетащите прямоугольник вокруг столика, затем нажмите ENTER или SPACE.")
        self.ret, self.frame = self.cap.read()

        if not self.ret:
            raise Exception("Не удалось прочитать первый кадр")

        roi = cv2.selectROI("Select Table", self.frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select Table")
        self.x, self.y, self.w, self.h = roi
        print(f"Выбран столик: x={self.x}, y={self.y}, w={self.w}, h={self.h}")

    def person_in_roi(self, frame):
        """Проверяет наличие человека в ROI.

        Args:
            frame: кадр.

        Returns:
            True/False наличие человека в ROI.
        """

        results = self.model(frame, conf=self.args.conf, classes=[self.HUMAN_YOLO_CLASS])
        boxes = results[0].boxes

        if boxes is None:
            return False

        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            roi_box = [self.x, self.y, self.x + self.w, self.y + self.h]

            # Проверяем пересечение bounding box с ROI
            if (
                x1 < roi_box[2] and x2 > roi_box[0] and
                y1 < roi_box[3] and y2 > roi_box[1]
            ):
                return True

        return False

    def visualize(self, frame):
        """Рисует прямоугольник ROI с цветом в зависимости от состояния.

        Args:
            frame: кадр.
        """

        color = self.GREEN if self.state == TableStates.EMPTY.value else self.RED
        cv2.rectangle(frame, (self.x, self.y), (self.x + self.w, self.y + self.h), color, 2)
        # Добавляем текст состояния
        cv2.putText(
            frame,
            TableStates.visualize_values.value[self.state],
            (self.x, self.y - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
        )
        self.out.write(frame)
        cv2.imshow("Detection", frame)

    def calc_delays(self):
        """Рассчитывает среднюю задержку и собирает набор всех задержек при смене состояния.

        Returns:
            средняя задержка и список задержек.
        """

        delays = []

        for empty_time in self.empty_times:
            # Находим первый подход, который произошёл после этого ухода
            next_approach = None

            for approach_time in self.approach_times:
                if approach_time > empty_time:
                    next_approach = approach_time
                    break

            if next_approach is not None:
                delay = next_approach - empty_time
                delays.append(delay)
                print(f"Уход в {empty_time:.2f}s -> подход в {next_approach:.2f}s, задержка = {delay:.2f}s")

        # Вычисление средней задержки
        if delays:
            avg_delay = sum(delays) / len(delays)
            print(f"\nСреднее время между уходом и следующим подходом: {avg_delay:.2f} секунд")
        else:
            avg_delay = None
            print("Не найдено пар уход-подход для вычисления средней задержки.")

        return avg_delay, delays

    def create_csv_report(self):
        """Сохраняет отчёт в CSV."""

        df = pd.DataFrame(self.events)
        if not df.empty:
            df.to_csv("events.csv", index=False)
            print("События сохранены в events.csv")
        else:
            print("Событий не зафиксировано.")

    def create_txt_report(self, avg_delay, delays):
        """Сохраняет отчёт в TXT.

        Args:
            avg_delay: средняя задержка;
            delays: список задержек.
        """

        with open("report.txt", "w", encoding="utf-8") as f:
            f.write(f"Среднее время между уходом и следующим подходом: {avg_delay:.2f} секунд\n")
            f.write(f"Всего событий уходов: {len(self.empty_times)}\n")
            f.write(f"Всего событий подходов: {len(self.approach_times)}\n")

            if delays:
                f.write("Задержки (сек): " + ", ".join(f"{d:.2f}" for d in delays) + "\n")

        print("Отчёт сохранён в report.txt")


    def run(self):
        """Основной цикл обработки кадров."""

        frame_idx = 0

        while True:
            ret, frame = self.cap.read()

            if not ret:
                break

            current_time = frame_idx / self.fps

            person_present = self.person_in_roi(frame)
            print(f"Кадр {frame_idx}: person_present = {person_present}, state = {self.state}")

            # Логика смены состояний
            if self.state == TableStates.EMPTY.value and person_present:
                self.state = TableStates.OCCUPIED.value
                self.events.append({
                    "time": current_time,
                    "event": EventStates.APPROACH.value,
                    "state_before": TableStates.EMPTY.value,
                    "state_after": self.state,
                })
                self.approach_times.append(current_time)
                self.last_change_time = current_time
                print(f"{current_time:.2f}s: {self.state} к столу")
            elif self.state == TableStates.OCCUPIED.value and not person_present:
                self.state = TableStates.EMPTY.value
                self.events.append({
                    "time": current_time,
                    "event": EventStates.LEAVE.value,
                    "state_before": TableStates.OCCUPIED.value,
                    "state_after": self.state,
                })
                self.empty_times.append(current_time)
                self.last_change_time = current_time
                print(f"{current_time:.2f}s: {self.state} от стола")

            self.visualize(frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            frame_idx += 1

        self.cap.release()
        self.out.release()
        cv2.destroyAllWindows()

        avg_delay, delays = self.calc_delays()

        self.create_csv_report()

        if delays:
            self.create_txt_report(avg_delay, delays)


def main():
    args = parse_args()
    model = YOLO(args.model)

    detection = ProcessDetection(
        args=args,
        model=model,
    )
    detection.run()

if __name__ == "__main__":
    main()