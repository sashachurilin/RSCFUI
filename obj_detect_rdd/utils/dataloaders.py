import xml.etree.ElementTree as ET          # Импорт модуля для парсинга XML-файлов (аннотации Pascal VOC хранятся в XML)
import numpy as np                          # Импорт NumPy для работы с массивами и математическими операциями
import torch                                # Импорт основной библиотеки PyTorch
from torch.utils.data import Dataset, DataLoader, random_split  # Импорт классов для работы с данными: Dataset (базовый класс датасета), DataLoader (загрузчик батчей), random_split (разбиение данных)
from pathlib import Path                    # Импорт Path для удобной работы с путями файловой системы
from PIL import Image                       # Импорт Pillow для работы с изображениями (открытие, конвертация)
from torchvision import tv_tensors          # Импорт специальных тензоров из torchvision (например, BoundingBoxes)
from .convert_box import xyxy2xywh          # Импорт функции для конвертации bounding box из формата (x1,y1,x2,y2) в (x_center,y_center,width,height)
from .augmentation import DataAugment       # Импорт класса для аугментации данных


class PascalVOC:                             # Определение класса для работы с датасетом Pascal VOC
    def __init__(self, dirs):                # Конструктор класса, принимает путь(и) к папке с датасетом
        if isinstance(dirs, str):            # Проверка, является ли параметр строкой
            dirs = [dirs]                     # Если строка - преобразуем в список с одним элементом
        if not isinstance(dirs, list):        # Проверка, что после обработки параметр стал списком
            raise TypeError('Параметр dirs должен быть или строкой, или список содержащий путь\пути до папки с изображениями.')  # Исключение при неверном типе

        self.dirs = dirs                      # Сохраняем список директорий как атрибут экземпляра класса
        self.img_formats = ".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm"  # Кортеж поддерживаемых форматов изображений

        classes = [                           # Список классов в датасете Pascal VOC (20 классов)
            'person', 'bird', 'cat', 'cow', 'dog', 'horse', 'sheep',
            'aeroplane', 'bicycle', 'boat', 'bus', 'car', 'motorbike', 'train',
            'bottle', 'chair', 'diningtable', 'pottedplant', 'sofa', 'tvmonitor'
        ]

        self.classes = sorted(classes)        # Сохраняем отсортированный список классов
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}  # Словарь для преобразования имени класса в индекс
        self.idx_to_class = {i: cls for i, cls in enumerate(self.classes)}  # Словарь для преобразования индекса в имя класса

    def create_data(self):                    # Метод для создания структурированных данных из файлов датасета
        """
        Данный метод каждое изображения, у которого есть разметка, кеширует на
        диск и сохраняет разметку в формате:
        img_data = {
            'path_img': str, путь до изображения,
            'img_name': str, имя файла с изображением,
            'size_img': [int, int], размер изображения,
            'depth': int, кол-во каналов,
            'objs_ann': [
                {
                    'label': int, класс объекта,
                    'bbox': [int, int, int, int], параметры ограничивающей рамки (x1y1x2y2)
                },
                { label и bbox второго объекта },
                ...
                { label и bbox N-го объекта }
            ]
        }

        Метод возвращает список с разметкой изображений:
        target_data = [
            { img_data_1 },
            { img_data_2 },
            ...
            { img_data_M }
        ]
        """
        # Список с разметкой всех изображений.
        target_data = []                       # Инициализация пустого списка для всех данных
        for path in self.dirs:                 # Цикл по всем переданным директориям
            # Список с разметкой изображений в одной папке.
            target_data_on_path = []            # Список для данных из текущей папки
            self.path = Path(path)              # Преобразование пути в объект Path
            self.path_anns = self.path.joinpath('Annotations')  # Формирование пути к папке с аннотациями
            self.path_imgs = self.path.joinpath('JPEGImages')   # Формирование пути к папке с изображениями
            for im_f in self.path_imgs.iterdir():  # Цикл по всем файлам в папке с изображениями
                # Проверяю формат файла.
                true_format = im_f.suffix in self.img_formats  # Проверка, что расширение файла поддерживается

                # Получаю путь до файла с разметкой.
                ann_f = Path(self.path_anns, f'{im_f.name.split(".")[0]}.xml')  # Формирование пути к XML-файлу аннотации (имя без расширения + .xml)

                # Проверяю наличие файла с разметкой.
                exists = ann_f.exists()          # Проверка существования файла аннотации

                if not true_format or not exists:  # Если формат не поддерживается ИЛИ нет аннотации
                    continue                       # Пропускаем текущее изображение

                img_data = {}                      # Создание словаря для данных изображения
                # Парсинг файла с аннотацией.
                ann_ps = ET.parse(ann_f)           # Парсинг XML-файла аннотации

                # Сохраняю путь до файла с изображения.
                img_data['path_img'] = im_f        # Сохранение пути к изображению

                # Кэширование изображений на диск
                np_f = Path(im_f).with_suffix(".npy")  # Создание пути для .npy файла (замена расширения на .npy)
                if not np_f.exists():                   # Проверка, существует ли уже .npy файл
                    np.save(np_f, np.array(Image.open(im_f).convert('RGB')))  # Если нет: открываем изображение, конвертируем в RGB, преобразуем в массив NumPy и сохраняем в .npy

                # Сохраняю имя файла с изображением.
                img_data['img_name'] = ann_ps.find('filename').text  # Извлечение имени файла из XML и сохранение

                # Сохраняю размер изображения и кол-во каналов.
                w = int(ann_ps.find('size').find('width').text)   # Извлечение ширины из XML и преобразование в int
                h = int(ann_ps.find('size').find('height').text)  # Извлечение высоты из XML и преобразование в int
                c = int(ann_ps.find('size').find('depth').text)   # Извлечение глубины (каналы) из XML и преобразование в int
                img_data['size_img'] = [w, h]                      # Сохранение размеров как списка [ширина, высота]
                img_data['depth'] = c                              # Сохранение количества каналов

                # Список для хранения аннотации каждого объекта на изображении.
                objs_ann = []                      # Инициализация списка для аннотаций объектов

                for obj in ann_ps.findall('object'):  # Цикл по всем объектам в XML (тег 'object')
                    # Словарь для хранения аннотации одного объекта.
                    obj_ann = {}                       # Создание словаря для одного объекта
                    # Сохраняю класс объекта.
                    obj_ann['label'] = self.class_to_idx[obj.find('name').text]  # Извлечение имени класса, преобразование в индекс через словарь class_to_idx

                    bbox_ann = obj.find('bndbox')      # Поиск тега 'bndbox' (содержит координаты bounding box)
                    bbox = [                            # Формирование списка координат
                        int(float(bbox_ann.find('xmin').text))-1,   # x1: извлечение xmin, преобразование в float, затем в int, вычитание 1 (для перехода к 0-индексации)
                        int(float(bbox_ann.find('ymin').text))-1,   # y1: аналогично для ymin
                        int(float(bbox_ann.find('xmax').text))-1,   # x2: аналогично для xmax
                        int(float(bbox_ann.find('ymax').text))-1    # y2: аналогично для ymax
                    ]
                    # Сохраняю параметры ограничивающей рамки (x1y1x2y2).
                    obj_ann['bbox'] = bbox             # Сохранение bounding box в словарь объекта

                    objs_ann.append(obj_ann)           # Добавление аннотации объекта в общий список

                # Сохраняю аннотации всех объектов на изображении.
                img_data['objs_ann'] = objs_ann        # Сохранение списка объектов в данные изображения

                target_data_on_path.append(img_data)   # Добавление данных изображения в список для текущей папки

            if len(target_data_on_path) == 0:          # Если в папке не найдено ни одного размеченного изображения
                print(f"\033[33m\033[1mWarning\033[0m: В папке \033[34m'{self.path}'\033[0m изображений имеющих разметку не найдено.")  # Вывод предупреждения (с ANSI-кодами для цвета)
                continue                                # Переход к следующей папке

            target_data += target_data_on_path          # Добавление данных из текущей папки в общий список

        assert target_data, f"\033[31mИзображений имеющих разметку не найдено.\033[0m"  # Проверка, что данные найдены (иначе исключение)

        print(f"В наборе данных \033[34m\033[1m{len(target_data)}\033[0m размеченных изображений.")  # Вывод количества найденных изображений

        return target_data                              # Возврат собранных данных


class DatasetPascalVOCYOLOv1(Dataset):      # Определение класса датасета, наследующего от torch.utils.data.Dataset
    def __init__(self, data, mode=None, transform=None):  # Конструктор: принимает данные, режим (train/test) и функцию аугментации
        self.data = data                      # Сохранение переданных данных
        self.transform = transform if transform else DataAugment(mode)  # Если transform не передан, используем DataAugment с указанным режимом
        self.S = 7                             # Количество ячеек сетки YOLOv1 (S=7)
        self.B = 2                             # Количество bounding box'ов на ячейку в YOLOv1 (B=2)
        self.C = 20                             # Количество классов в датасете Pascal VOC (C=20)

        classes = [                            # Список классов (дублирование из класса PascalVOC)
                'person', 'bird', 'cat', 'cow', 'dog', 'horse', 'sheep',
                'aeroplane', 'bicycle', 'boat', 'bus', 'car', 'motorbike', 'train',
                'bottle', 'chair', 'diningtable', 'pottedplant', 'sofa', 'tvmonitor'
            ]

        self.classes = sorted(classes)         # Сохранение отсортированного списка классов
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}  # Словарь имя класса -> индекс
        self.idx_to_class = {i: cls for i, cls in enumerate(self.classes)}  # Словарь индекс -> имя класса

    def __len__(self):                         # Магический метод для получения длины датасета
        return len(self.data)                   # Возвращает количество элементов в данных

    def __getitem__(self, index):               # Магический метод для получения элемента по индексу
        # Получаю данные об изображении.
        data = self.data[index]                  # Получение словаря с данными для указанного индекса
        # Загружаю изображение.
        path_img = data['path_img']              # Извлечение пути к изображению из данных
        np_f = Path(path_img).with_suffix(".npy")  # Формирование пути к кэшированному .npy файлу
        if np_f.exists():                          # Если .npy файл существует
            img = np.load(np_f).transpose((2, 0, 1))  # Загрузка массива из .npy и транспонирование из (H,W,C) в (C,H,W) для PyTorch
            img = torch.as_tensor(img)               # Преобразование NumPy массива в тензор PyTorch
        else:                                       # Если .npy файла нет
            img = Image.open(path_img).convert('RGB')  # Открытие изображения через PIL и конвертация в RGB

        # Получаю ширину и высоту изображения.
        W, H = data['size_img']                    # Извлечение размеров изображения (ширина, высота) из данных
        # Получаю список с рамками.
        bboxes = [obj_ann['bbox'] for obj_ann in data['objs_ann']]  # Извлечение списка bounding box'ов из аннотаций объектов
        bboxes = tv_tensors.BoundingBoxes(          # Преобразование списка bounding box'ов в специальный тензор torchvision
            bboxes,                                  # Список bounding box'ов
            format="XYXY",                           # Указание формата координат (x1,y1,x2,y2)
            canvas_size=[H, W]                        # Указание исходного размера изображения (высота, ширина)
        )

        # Получаю список с классами объктов.
        labels = [obj_ann['label'] for obj_ann in data['objs_ann']]  # Извлечение списка меток классов

        target_bl = {                               # Создание словаря-мишени для аугментации
            'boxes': bboxes,                         # Bounding box'ы
            'labels': torch.tensor(labels)           # Метки классов (как тензор)
        }

        img, target_bl = self.transform(img, target_bl)  # Применение аугментации к изображению и мишени

        bboxes = target_bl['boxes']                  # Извлечение аугментированных bounding box'ов
        labels = target_bl['labels']                  # Извлечение аугментированных меток

        # Получаю рамки в относительных значениях.
        whwh = torch.tensor([448, 448, 448, 448])    # Создание тензора с размером входного изображения YOLO (448x448) для нормализации
        bboxes_xyxy = bboxes / whwh                   # Нормализация координат bounding box'ов (деление на 448)
        # Тензор (x1, y1, x2, y2, labels)
        boxes_classes = torch.cat([bboxes_xyxy, labels.unsqueeze(dim=1)], dim=1)  # Объединение нормализованных координат и меток в один тензор (добавляем размерность для меток)

        # Получаю рамки в формате xywh.
        bboxes = xyxy2xywh(bboxes_xyxy)              # Конвертация формата из (x1,y1,x2,y2) в (x_center,y_center,width,height)

        target = torch.zeros(self.S, self.S, 5 * self.B + self.C)  # Создание тензора-мишени YOLOv1 размером [7,7,30] (5*2+20=30)

        n_l = len(labels)                            # Количество объектов на изображении
        cls_labels = torch.zeros(n_l, self.C)         # Создание тензора для one-hot encoding классов [количество объектов, 20]
        cls_labels[[*range(n_l)], labels] = 1         # Заполнение one-hot encoding: для каждого объекта устанавливаем 1 в соответствующем классе

        conf = torch.ones(n_l, 1)                     # Создание тензора уверенности (все единицы, т.к. объекты есть)

        # Ширина и высота одной ячейки в относительных значениях.
        w_cell = 1 / self.S                            # Ширина ячейки сетки (1/7 ≈ 0.1429)
        h_cell = 1 / self.S                            # Высота ячейки сетки (1/7 ≈ 0.1429)

        wh_cell = torch.tensor([w_cell, h_cell])      # Тензор [ширина ячейки, высота ячейки]
        # Получение индексов "столбцов" и "строк" тех ячеек, где расположены
        # центры объектов.
        idx = torch.floor(bboxes[:, :2] / wh_cell)     # Определение индекса ячейки по сетке: делим координаты центра на размер ячейки и округляем вниз
        ij = torch.tensor_split(idx.long(), 2, dim=1)  # Разделение тензора индексов на две части: [индексы по x, индексы по y] (long для целочисленных индексов)

        # Преобразование координат X и Y в X_CELL и Y_CELL.
        bboxes[:, :2] = (bboxes[:, :2] % wh_cell) / wh_cell  # Преобразование глобальных координат центра в координаты внутри ячейки (от 0 до 1)
        bboxes_conf_labels = torch.cat([bboxes, conf, bboxes, conf, cls_labels], dim=1)  # Объединение: [bbox1, conf1, bbox2, conf2, cls_labels] -> тензор [объекты, 30]
        target[ij[1], ij[0]] = bboxes_conf_labels[:, None, :]  # Размещение тензоров объектов в соответствующие ячейки сетки (ij[1] - строки/y, ij[0] - столбцы/x)

        return img, target, boxes_classes              # Возврат: изображение, тензор-мишень YOLO, тензор (x1,y1,x2,y2,label)

    @staticmethod                                      # Декоратор, указывающий, что метод статический
    def collate_fn(batch):                              # Статический метод для формирования батча данных
        """
        Статический метод для формирования батча данных.
        """
        data = list(zip(*batch))                        # Транспонирование батча: из списка кортежей (img, target, box_class) в кортеж списков
        imgs = torch.stack(data[0])                      # Стек изображений в один тензор [batch_size, channels, height, width]
        targets = torch.stack(data[1])                    # Стек мишеней в один тензор [batch_size, 7, 7, 30]
        box_class = data[2]                               # Список тензоров (x1,y1,x2,y2,label) для каждого изображения (разной длины)
        return imgs, targets, box_class                   # Возврат сформированного батча


def create_loader(                                       # Функция для создания загрузчиков данных
    path,                                                 # Путь к датасету
    split=[0.8, 0.2],                                     # Пропорции разбиения на train/val
    batch_size=16,                                        # Размер батча
    workers=1,                                            # Количество рабочих процессов для загрузки
    pin_memory=True,                                      # Использовать ли pin_memory (для ускорения передачи на GPU)
    shuffle_train=True                                    # Перемешивать ли тренировочные данные
):
    data = PascalVOC(path).create_data()                  # Создание экземпляра PascalVOC и вызов метода create_data для получения размеченных данных
    train_data, val_data = random_split(data, split)      # Случайное разбиение данных на train и val согласно пропорциям

    train_set = DatasetPascalVOCYOLOv1(train_data, mode='train')  # Создание тренировочного датасета с режимом 'train' (включает аугментацию)
    val_set = DatasetPascalVOCYOLOv1(val_data, mode='test')       # Создание валидационного датасета с режимом 'test' (без аугментации)

    train_loader = DataLoader(                            # Создание загрузчика для тренировочных данных
        train_set,                                         # Тренировочный датасет
        batch_size,                                        # Размер батча
        shuffle=shuffle_train,                             # Перемешивание (согласно параметру)
        num_workers=workers,                               # Количество рабочих процессов
        pin_memory=pin_memory,                             # Использование pin_memory
        collate_fn=DatasetPascalVOCYOLOv1.collate_fn       # Функция для формирования батча
    )
    val_loader = DataLoader(                               # Создание загрузчика для валидационных данных
        val_set,                                            # Валидационный датасет
        batch_size,                                         # Размер батча
        shuffle=False,                                      # Без перемешивания (для валидации)
        num_workers=workers,                                # Количество рабочих процессов
        pin_memory=pin_memory,                              # Использование pin_memory
        collate_fn=DatasetPascalVOCYOLOv1.collate_fn        # Функция для формирования батча
    )
    return train_loader, val_loader                         # Возврат загрузчиков