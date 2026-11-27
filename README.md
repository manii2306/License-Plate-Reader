---
license: mit
tags:
- object-detection
- yolov8
- license-plate
library_name: ultralytics
language:
- en
pipeline_tag: object-detection
---

# License Plate Reader
**Live demo:** [Try it here] (https://license-plate-reader-4s5i7djwdykuq42yxieqmz.streamlit.app)

YOLOv8 model that detects license plates and outputs the license number in any provided image.

## Training
- Base model: YOLOv8n
- Dataset: german-license-plates, 600 images
- Epochs: 39

## Results
| mAP50 | mAP50-95 | Precision | Recall |
|-------|----------|-----------|--------|
|0.99246| 0.68575  | 0.97529   | 0.97071|

## Usage
```python
from ultralytics import YOLO
model = YOLO("best.pt")
model("car.jpg", save=True)
```

## Limitations
Works best in good lighting and medium to high resolution images; may fail on unusual plate formats, extreme rotations and poor quality images.
