# YOLO Object Detection

Real-time object detection using YOLO (You Only Look Once) - one of the most popular and fastest object detection algorithms.

## Overview

This project implements object detection using YOLOv8, the latest version of the YOLO family. YOLO is known for its speed and accuracy, making it perfect for real-time applications.

## Features

- 🚀 **Real-time Detection**: Process images and videos in real-time
- 🎯 **High Accuracy**: State-of-the-art detection performance
- 📦 **Multiple Models**: YOLOv8n, YOLOv8s, YOLOv8m, YOLOv8l, YOLOv8x
- 📹 **Video Processing**: Detect objects in video streams
- 📸 **Webcam Support**: Live detection from webcam
- 🎨 **Custom Training**: Train on your own datasets
- 📊 **80+ Classes**: Pre-trained on COCO dataset
- 🔧 **Easy API**: Simple and intuitive interface

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Detect Objects in an Image

```python
from yolo_detector import YOLODetector

# Initialize detector
detector = YOLODetector(model='yolov8n')

# Detect objects
results = detector.detect_image('path/to/image.jpg')

# Display results
detector.display_results(results)
```

### Detect in Video

```python
# Process video file
detector.detect_video(
    'input_video.mp4',
    output_path='output_video.mp4',
    conf_threshold=0.5
)
```

### Live Webcam Detection

```python
# Real-time webcam detection
detector.detect_webcam(conf_threshold=0.5)
```

## Model Comparison

| Model | Size | Speed (ms) | mAP | Use Case |
|-------|------|------------|-----|----------|
| YOLOv8n | 3.2M | 6.2 | 37.3 | Edge devices, mobile |
| YOLOv8s | 11.2M | 9.5 | 44.9 | Balanced performance |
| YOLOv8m | 25.9M | 15.9 | 50.2 | General purpose |
| YOLOv8l | 43.7M | 23.5 | 52.9 | High accuracy |
| YOLOv8x | 68.2M | 34.6 | 53.9 | Maximum accuracy |

## Supported Classes

The model can detect 80 different classes including:
- People, vehicles, animals
- Common objects, furniture
- Sports equipment, food items
- And many more!

## Project Structure

```
yolo-object-detection/
├── README.md
├── requirements.txt
├── yolo_detector.py       # Main detector class
├── train.py               # Training script
├── video_processor.py     # Video processing utilities
├── web_app.py             # Gradio interface
└── demo.py                # Demo script
```

## Custom Training

Train on your own dataset:

```python
from train import train_yolo

# Train model
train_yolo(
    data_yaml='data.yaml',
    model='yolov8n',
    epochs=100,
    imgsz=640,
    batch=16
)
```

## Advanced Features

### Confidence Threshold

```python
# Only show detections above 70% confidence
results = detector.detect_image('image.jpg', conf_threshold=0.7)
```

### IoU Threshold

```python
# Adjust Non-Maximum Suppression
results = detector.detect_image('image.jpg', iou_threshold=0.5)
```

### Class Filtering

```python
# Only detect specific classes
results = detector.detect_image('image.jpg', classes=[0, 2, 5])
# 0=person, 2=car, 5=bus
```

### Track Objects in Video

```python
# Object tracking across frames
detector.track_video('video.mp4', output='tracked.mp4')
```

## Web Interface

Launch an interactive demo:

```bash
python web_app.py
```

## Use Cases

- 🚗 **Autonomous Vehicles**: Pedestrian and vehicle detection
- 🏪 **Retail Analytics**: Customer counting and behavior
- 🏭 **Manufacturing**: Quality control and defect detection
- 🚨 **Security**: Surveillance and anomaly detection
- 🏥 **Healthcare**: Medical image analysis
- 🎮 **Gaming**: Gesture recognition
- 📱 **Mobile Apps**: AR applications

## Performance Tips

1. **GPU Acceleration**: Use CUDA for 10-50x speedup
2. **Model Selection**: Choose smaller models for speed
3. **Image Size**: Reduce input size for faster inference
4. **Batch Processing**: Process multiple images together
5. **TensorRT**: Use TensorRT for production deployment

## Example Results

```
Input: Street scene image
Detections:
  • person (95.3% confidence) at [120, 45, 280, 510]
  • car (92.1% confidence) at [300, 200, 650, 450]
  • bicycle (87.6% confidence) at [50, 180, 150, 380]
```

## References

- [YOLOv8 Documentation](https://docs.ultralytics.com/)
- [YOLO Paper](https://arxiv.org/abs/1506.02640)
- [Ultralytics GitHub](https://github.com/ultralytics/ultralytics)

## License

MIT License

## Author

Created as part of a Computer Vision portfolio project.

