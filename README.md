如何构建深度学习基于YOLOV8模型的无人机输电线路巡检检测系统 通过训练的输电线路巡检数据集的权重识别玻璃绝缘子','玻璃绝缘子大卸扣','玻璃绝缘子小卸扣','玻璃绝缘子塔卸扣','避雷针卸扣','避雷针悬挂','聚合物绝缘子','聚合物绝缘子下卸扣','聚合物绝缘子塔卸扣','聚合物绝缘子上卸扣','间隔棒','螺旋阻尼器','斯托克桥阻尼器','塔标识牌','可变握把','轭','轭悬架'共17类

深度学习基于YOLOv8+pyqt5的输电线检测系统

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0b58cde0f41a4388802fb9d2df5168a5.png)


2600张输电线目标检查数据集
包含'玻璃绝缘子','玻璃绝缘子大卸扣','玻璃绝缘子小卸扣','玻璃绝缘子塔卸扣','避雷针卸扣','避雷针悬挂','聚合物绝缘子','聚合物绝缘子下卸扣','聚合物绝缘子塔卸扣','聚合物绝缘子上卸扣','间隔棒','螺旋阻尼器','斯托克桥阻尼器','塔标识牌','可变握把','轭','轭悬架'共17类![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a03ca385e46f46f5b327a60cdbfe1a12.png)
构建一个基于YOLOv8和PyQt5的输电线检测系统是一个综合性的项目，涉及模型训练、界面设计和实时推理等多个方面。以下是一个详细的步骤指南和代码示例，帮助你完成这个系统。

### 1. 环境准备

确保安装了必要的库：

```bash
pip install PyQt5 ultralytics opencv-python numpy
```

### 2. 数据集准备

数据集包含2600张图像和17个类别。确保数据集按照YOLO格式进行标注，并且有相应的`data.yaml`文件。

#### `data.yaml` 示例

```yaml
train: ./datasets/images/train
val: ./datasets/images/val

nc: 17

names:
  - glass_insulator
  - glass_insulator_large_hook
  - glass_insulator_small_hook
  - glass_insulator_tower_hook
  - lightning_arrester_hook
  - lightning_arrester_suspension
  - polymer_insulator
  - polymer_insulator_lower_hook
  - polymer_insulator_tower_hook
  - polymer_insulator_upper_hook
  - spacer_bar
  - spiral_damper
  - stockbridge_damper
  - tower_signboard
  - variable_grip
  - yoke
  - yoke_suspension
```

### 3. 模型训练

使用YOLOv8进行模型训练。

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolov8m.pt')  # 使用预训练模型

results = model.train(
    data='path/to/data.yaml',
    imgsz=640,
    epochs=100,
    batch=16,
    name='power_line_detection'
)
```

### 4. PyQt5界面设计

使用PyQt5创建一个简单的GUI界面。

#### `ui_mainwindow.py` (自动生成)

你可以使用Qt Designer生成UI文件并转换为Python代码。

#### `mainwindow.py`

```python
import sys
from PyQt5.QtWidgets import QApplication, QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QTextEdit
from PyQt5.QtGui import QPixmap
import cv2
from ultralytics import YOLO
import numpy as np

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("输电线检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.model = YOLO('runs/detect/power_line_detection/weights/best.pt')

        self.image_label = QLabel(self)
        self.image_label.setGeometry(10, 10, 600, 400)

        self.result_text = QTextEdit(self)
        self.result_text.setGeometry(620, 10, 160, 400)
        self.result_text.setReadOnly(True)

        self.load_button = QPushButton("加载图片", self)
        self.load_button.setGeometry(10, 420, 100, 30)
        self.load_button.clicked.connect(self.load_image)

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_name:
            self.detect_and_show(file_name)

    def detect_and_show(self, image_path):
        img = cv2.imread(image_path)
        results = self.model(img)

        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, score, class_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{result.names[class_id]}: {score:.2f}"
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                self.result_text.append(f"检测到: {label}")

        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.image_label.setPixmap(pixmap)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 5. 运行系统

运行`mainwindow.py`即可启动系统。

```bash
python mainwindow.py
```

### 6. 扩展功能

- **视频流检测**：可以添加对视频流的支持。
- **实时摄像头检测**：集成摄像头实时检测功能。
- **参数设置**：增加参数设置界面，允许用户调整置信度等参数。
- **结果保存**：将检测结果保存为图片或文本文件。

构建一个基于YOLOv8和PyQt5的输电线检测系统，我们需要编写多个模块来实现不同的功能。以下是详细的代码示例和说明，包括主程序入口、模型训练、界面设计、图像/视频检测等。仅供参考学习使用。

### 1. 主程序入口 (`MainProgram.py`)

这是整个系统的入口文件，负责初始化和运行主窗口。

```python
# MainProgram.py
import sys
from PyQt5.QtWidgets import QApplication
from UIProgram.MainWindow import MainWindow

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

### 2. 主窗口 (`UIProgram/MainWindow.py`)

这个文件定义了主窗口的布局和功能。

```python
# UIProgram/MainWindow.py
from PyQt5.QtWidgets import QMainWindow, QPushButton, QVBoxLayout, QWidget, QLabel, QFileDialog, QTextEdit, QApplication
from PyQt5.QtGui import QPixmap
import cv2
from ultralytics import YOLO
import numpy as np

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("输电线检测系统")
        self.setGeometry(100, 100, 800, 600)

        self.model = YOLO('runs/detect/power_line_detection/weights/best.pt')

        self.image_label = QLabel(self)
        self.image_label.setGeometry(10, 10, 600, 400)

        self.result_text = QTextEdit(self)
        self.result_text.setGeometry(620, 10, 160, 400)
        self.result_text.setReadOnly(True)

        self.load_button = QPushButton("加载图片", self)
        self.load_button.setGeometry(10, 420, 100, 30)
        self.load_button.clicked.connect(self.load_image)

        self.video_button = QPushButton("打开视频", self)
        self.video_button.setGeometry(120, 420, 100, 30)
        self.video_button.clicked.connect(self.open_video)

    def load_image(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.bmp *.gif)")
        if file_name:
            self.detect_and_show(file_name)

    def open_video(self):
        file_name, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi)")
        if file_name:
            self.detect_video(file_name)

    def detect_and_show(self, image_path):
        img = cv2.imread(image_path)
        results = self.model(img)

        for result in results:
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            class_ids = result.boxes.cls.cpu().numpy().astype(int)

            for box, score, class_id in zip(boxes, scores, class_ids):
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{result.names[class_id]}: {score:.2f}"
                cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

                self.result_text.append(f"检测到: {label}")

        height, width, channel = img.shape
        bytes_per_line = 3 * width
        q_img = QImage(img.data, width, height, bytes_per_line, QImage.Format_RGB888).rgbSwapped()
        pixmap = QPixmap.fromImage(q_img)
        self.image_label.setPixmap(pixmap)

    def detect_video(self, video_path):
        cap = cv2.VideoCapture(video_path)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = self.model(frame)

            for result in results:
                boxes = result.boxes.xyxy.cpu().numpy()
                scores = result.boxes.conf.cpu().numpy()
                class_ids = result.boxes.cls.cpu().numpy().astype(int)

                for box, score, class_id in zip(boxes, scores, class_ids):
                    x1, y1, x2, y2 = map(int, box)
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    label = f"{result.names[class_id]}: {score:.2f}"
                    cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            cv2.imshow("Video Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a63725e38db24e8c84ff1d2f8e6f9e44.png)

### 3. 模型训练 (`train.py`)

用于训练YOLOv8模型。

```python
# train.py
from ultralytics import YOLO

model = YOLO('yolov8m.pt')  # 使用预训练模型

results = model.train(
    data='path/to/data.yaml',
    imgsz=640,
    epochs=100,
    batch=16,
    name='power_line_detection'
)
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/20761f58e2554daab041efa13ed6ea0b.jpeg)

### 4. 数据集配置 (`data.yaml`)

同学确保数据集按照YOLO格式进行标注，并且有相应的`data.yaml`文件。

```yaml
train: ./datasets/images/train
val: ./datasets/images/val

nc: 17

names:
  - glass_insulator
  - glass_insulator_large_hook
  - glass_insulator_small_hook
  - glass_insulator_tower_hook
  - lightning_arrester_hook
  - lightning_arrester_suspension
  - polymer_insulator
  - polymer_insulator_lower_hook
  - polymer_insulator_tower_hook
  - polymer_insulator_upper_hook
  - spacer_bar
  - spiral_damper
  - stockbridge_damper
  - tower_signboard
  - variable_grip
  - yoke
  - yoke_suspension
```

### 5. 配置文件 (`Config.py`)

用于存储一些全局配置参数。

```python
# Config.py
class Config:
    MODEL_PATH = 'runs/detect/power_line_detection/weights/best.pt'
    DATA_YAML_PATH = 'path/to/data.yaml'
    IMG_SIZE = 640
    CONF_THRESHOLD = 0.5
    IOU_THRESHOLD = 0.5
```
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/bb66d6facc9045b09cacaf90e30b1340.jpeg)

### 6. 运行系统

确保所有文件路径正确，并运行`MainProgram.py`启动系统。

```bash
python MainProgram.py
```

### 7. 扩展功能

- **实时摄像头检测**：可以添加对摄像头的支持。
- **参数设置**：增加参数设置界面，允许用户调整置信度等参数。
- **结果保存**：将检测结果保存为图片或文本文件。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cbeb38629e1f454fbe2696e7df965785.jpeg)
1
