import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
from torchvision import tv_tensors
from .convert_box import xyxy2xywh
from .augmentation import DataAugment


class RDDDatasetParser:
    """
    Парсит датасет в формате RDD_split.
    Ожидается структура:
        root/
            train/
                images/   (изображения)
                labels/   (аннотации .txt)
            val/
                images/
                labels/
    В аннотациях каждая строка: class_id x_center y_center width height
    (значения нормализованы от 0 до 1).
    """
    def __init__(self, root, subset='train', img_folder='images', ann_folder='labels', classes=None):
        """
        root: корневая папка датасета (содержит train/, val/, ...)
        subset: имя подпапки с данными (например, 'train', 'val')
        img_folder: имя папки с изображениями внутри subset
        ann_folder: имя папки с аннотациями внутри subset
        classes: опциональный список имён классов
        """
        self.root = Path(root)
        self.subset = subset
        self.img_folder = img_folder
        self.ann_folder = ann_folder
        self.img_formats = (".bmp", ".dng", ".jpeg", ".jpg", ".mpo", ".png", ".tif", ".tiff", ".webp", ".pfm")

        # Если передан список классов, строим отображения
        if classes is not None:
            self.classes = sorted(classes)
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
            self.idx_to_class = {i: cls for i, cls in enumerate(self.classes)}
        else:
            self.classes = None
            self.class_to_idx = {}
            self.idx_to_class = {}

    def create_data(self):
        """
        Сканирует папку subset и собирает информацию об изображениях и аннотациях.
        Возвращает список словарей в формате:
            {
                'path_img': Path,
                'img_name': str,
                'size_img': [W, H],
                'depth': int,
                'objs_ann': [{'label': int, 'bbox': [x1,y1,x2,y2]}, ...]
            }
        """
        target_data = []
        subset_path = self.root / self.subset
        img_dir = subset_path / self.img_folder
        ann_dir = subset_path / self.ann_folder

        if not img_dir.exists() or not ann_dir.exists():
            print(f"\033[33mПредупреждение: в {subset_path} отсутствуют папки {self.img_folder} или {self.ann_folder}\033[0m")
            return target_data

        for img_file in img_dir.iterdir():
            if img_file.suffix.lower() not in self.img_formats:
                continue

            # Аннотация: имя_изображения.txt (без расширения)
            ann_file = ann_dir / f"{img_file.stem}.txt"
            if not ann_file.exists():
                continue

            # Получаем размеры изображения (нужны для преобразования координат)
            try:
                with Image.open(img_file) as pil_img:
                    img_pil = pil_img.convert('RGB')
                    W, H = img_pil.size
                    depth = len(img_pil.getbands())  # обычно 3
            except Exception as e:
                print(f"Ошибка при открытии {img_file}: {e}")
                continue

            # Парсим аннотацию
            objs_ann = []
            with open(ann_file, 'r') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        print(f"Предупреждение: в {ann_file} строка '{line}' имеет неверный формат, пропускаем")
                        continue
                    try:
                        class_id = int(parts[0])
                        x_center = float(parts[1]) * W   # переводим в абсолютные пиксели
                        y_center = float(parts[2]) * H
                        width    = float(parts[3]) * W
                        height   = float(parts[4]) * H
                    except ValueError:
                        print(f"Предупреждение: в {ann_file} строка '{line}' содержит нечисловые значения, пропускаем")
                        continue

                    # Конвертируем (x_center, y_center, width, height) → (x1, y1, x2, y2)
                    x1 = x_center - width / 2
                    y1 = y_center - height / 2
                    x2 = x_center + width / 2
                    y2 = y_center + height / 2

                    # Обрезаем по границам изображения
                    x1 = max(0, min(x1, W))
                    y1 = max(0, min(y1, H))
                    x2 = max(0, min(x2, W))
                    y2 = max(0, min(y2, H))

                    # Если бокс стал пустым (ширина или высота ≤ 0), пропускаем
                    if x2 <= x1 or y2 <= y1:
                        continue

                    objs_ann.append({
                        'label': class_id,
                        'bbox': [x1, y1, x2, y2]
                    })

            if not objs_ann:
                print(f"Предупреждение: для {img_file} не найдено корректных объектов, пропускаем")
                continue

            img_data = {
                'path_img': img_file,
                'img_name': img_file.name,
                'size_img': [W, H],
                'depth': depth,
                'objs_ann': objs_ann
            }
            target_data.append(img_data)

        if not target_data:
            print(f"\033[33mПредупреждение: в подпапке '{self.subset}' не найдено размеченных изображений\033[0m")

        return target_data


class DatasetYOLOv1(Dataset):
    """
    Датасет для YOLOv1, работающий с данными от RDDDatasetParser.
    """
    def __init__(self, data, num_classes=20, classes=None, mode=None, transform=None):
        self.data = data
        self.num_classes = num_classes
        self.S = 7
        self.B = 2
        self.C = num_classes

        if classes is not None:
            self.classes = sorted(classes)
            self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
            self.idx_to_class = {i: cls for i, cls in enumerate(self.classes)}
        else:
            # Если классы не заданы, генерируем псевдонимы
            self.classes = [str(i) for i in range(num_classes)]
            self.class_to_idx = {str(i): i for i in range(num_classes)}
            self.idx_to_class = {i: str(i) for i in range(num_classes)}

        self.transform = transform if transform else DataAugment(mode)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        data = self.data[index]
        path_img = data['path_img']

        # Загрузка изображения через PIL (без кэширования)
        img = Image.open(path_img).convert('RGB')

        W, H = data['size_img']
        bboxes = [obj['bbox'] for obj in data['objs_ann']]
        # Создаём tv_tensors.BoundingBoxes (абсолютные координаты, формат XYXY)
        bboxes = tv_tensors.BoundingBoxes(
            bboxes,
            format="XYXY",
            canvas_size=[H, W]
        )
        labels = [obj['label'] for obj in data['objs_ann']]

        target_bl = {
            'boxes': bboxes,
            'labels': torch.tensor(labels)
        }

        # Применяем аугментации (они изменят размер до 448x448 и соответствующие bbox)
        img, target_bl = self.transform(img, target_bl)

        bboxes = target_bl['boxes']
        labels = target_bl['labels']

        # Нормализуем bbox под размер 448x448 (теперь они абсолютные в масштабе 448)
        whwh = torch.tensor([448, 448, 448, 448])
        bboxes_xyxy = bboxes / whwh   # относительные координаты

        # Для возврата исходных (x1,y1,x2,y2,label) в относительных координатах
        boxes_classes = torch.cat([bboxes_xyxy, labels.unsqueeze(dim=1)], dim=1)

        # Переводим в xywh для формирования мишени YOLO
        bboxes_xywh = xyxy2xywh(bboxes_xyxy)  # (x_center, y_center, width, height)

        # Создаём тензор-мишень [S, S, 5*B + C]
        target = torch.zeros(self.S, self.S, 5 * self.B + self.C)
        n_l = len(labels)
        cls_labels = torch.zeros(n_l, self.C)
        cls_labels[range(n_l), labels] = 1
        conf = torch.ones(n_l, 1)

        w_cell = 1 / self.S
        h_cell = 1 / self.S
        wh_cell = torch.tensor([w_cell, h_cell])

        # Индексы ячейки, в которой находится центр объекта
        idx = torch.floor(bboxes_xywh[:, :2] / wh_cell).long()
        # Преобразуем координаты центра в локальные внутри ячейки
        bboxes_xywh[:, :2] = (bboxes_xywh[:, :2] % wh_cell) / wh_cell

        # Формируем вектор для каждого объекта: [bbox1, conf1, bbox2, conf2, cls_labels]
        obj_vec = torch.cat([bboxes_xywh, conf, bboxes_xywh, conf, cls_labels], dim=1)  # (n_l, 30)
        # Раскладываем по ячейкам сетки (idx[:,1] - строка, idx[:,0] - столбец)
        target[idx[:, 1], idx[:, 0], :] = obj_vec

        return img, target, boxes_classes

    @staticmethod
    def collate_fn(batch):
        data = list(zip(*batch))
        imgs = torch.stack(data[0])
        targets = torch.stack(data[1])
        box_class = data[2]
        return imgs, targets, box_class


def create_loaders(
    root,
    train_folder='train',
    val_folder='val',
    batch_size=16,
    workers=1,
    pin_memory=True,
    shuffle_train=True,
    num_classes=20,
    classes=None,
    img_folder='images',
    ann_folder='labels'
):
    """
    Создаёт загрузчики для train и val на основе структуры RDD_split.
    root: корневая папка, содержащая train_folder и val_folder.
    """
    # Загрузка train данных
    train_parser = RDDDatasetParser(root, subset=train_folder,
                                    img_folder=img_folder, ann_folder=ann_folder,
                                    classes=classes)
    train_data = train_parser.create_data()
    assert train_data, f"Не найдено размеченных изображений в {root}/{train_folder}"

    # Загрузка val данных
    val_parser = RDDDatasetParser(root, subset=val_folder,
                                  img_folder=img_folder, ann_folder=ann_folder,
                                  classes=classes)
    val_data = val_parser.create_data()
    assert val_data, f"Не найдено размеченных изображений в {root}/{val_folder}"

    train_set = DatasetYOLOv1(train_data, num_classes=num_classes, classes=classes, mode='train')
    val_set = DatasetYOLOv1(val_data, num_classes=num_classes, classes=classes, mode='test')

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=DatasetYOLOv1.collate_fn
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=pin_memory,
        collate_fn=DatasetYOLOv1.collate_fn
    )
    return train_loader, val_loader