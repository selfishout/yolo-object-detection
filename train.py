"""
Training script for YOLO models
"""

from ultralytics import YOLO
import yaml
from pathlib import Path


def create_dataset_yaml(
    train_path: str,
    val_path: str,
    class_names: list,
    save_path='data.yaml'
):
    """
    Create dataset configuration file.
    
    Args:
        train_path: Path to training images
        val_path: Path to validation images
        class_names: List of class names
        save_path: Where to save the YAML file
    """
    data = {
        'path': str(Path('.').absolute()),
        'train': train_path,
        'val': val_path,
        'nc': len(class_names),
        'names': class_names
    }
    
    with open(save_path, 'w') as f:
        yaml.dump(data, f, default_flow_style=False)
    
    print(f"Created dataset config at {save_path}")
    return save_path


def train_yolo(
    data_yaml: str,
    model='yolov8n',
    epochs=100,
    imgsz=640,
    batch=16,
    name='yolo_custom',
    patience=50,
    save_dir='runs/train',
    device=None
):
    """
    Train a YOLO model.
    
    Args:
        data_yaml: Path to dataset YAML file
        model: Model variant or path to pretrained model
        epochs: Number of training epochs
        imgsz: Input image size
        batch: Batch size
        name: Experiment name
        patience: Early stopping patience
        save_dir: Directory to save results
        device: Device to train on (None = auto)
    """
    # Load model
    if model.endswith('.pt'):
        yolo_model = YOLO(model)
    else:
        yolo_model = YOLO(f'{model}.pt')
    
    # Train
    results = yolo_model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        name=name,
        patience=patience,
        save=True,
        device=device,
        project=save_dir,
        # Training hyperparameters
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        # Augmentation
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.0,
    )
    
    print(f"\nTraining completed!")
    print(f"Results saved to: {save_dir}/{name}")
    
    return results


def validate_model(model_path: str, data_yaml: str):
    """
    Validate a trained model.
    
    Args:
        model_path: Path to trained model
        data_yaml: Path to dataset YAML
    """
    model = YOLO(model_path)
    results = model.val(data=data_yaml)
    
    print("\nValidation Results:")
    print(f"mAP50: {results.box.map50:.3f}")
    print(f"mAP50-95: {results.box.map:.3f}")
    
    return results


def export_model(
    model_path: str,
    format='onnx',
    imgsz=640
):
    """
    Export model to different formats.
    
    Args:
        model_path: Path to trained model
        format: Export format (onnx, torchscript, coreml, etc.)
        imgsz: Input image size
    """
    model = YOLO(model_path)
    model.export(format=format, imgsz=imgsz)
    print(f"Model exported to {format}")


if __name__ == "__main__":
    print("YOLO Training Script")
    print("=" * 60)
    
    print("""
    Dataset Structure Required:
    
    dataset/
    ├── images/
    │   ├── train/
    │   │   ├── img1.jpg
    │   │   ├── img2.jpg
    │   │   └── ...
    │   └── val/
    │       ├── img1.jpg
    │       └── ...
    └── labels/
        ├── train/
        │   ├── img1.txt
        │   ├── img2.txt
        │   └── ...
        └── val/
            ├── img1.txt
            └── ...
    
    Label Format (YOLO format):
    <class_id> <x_center> <y_center> <width> <height>
    (normalized 0-1)
    
    Example Usage:
    
    # Create dataset config
    create_dataset_yaml(
        train_path='dataset/images/train',
        val_path='dataset/images/val',
        class_names=['cat', 'dog', 'bird']
    )
    
    # Train model
    train_yolo(
        data_yaml='data.yaml',
        model='yolov8n',
        epochs=100,
        imgsz=640,
        batch=16
    )
    
    # Validate
    validate_model('runs/train/yolo_custom/weights/best.pt', 'data.yaml')
    
    # Export
    export_model('runs/train/yolo_custom/weights/best.pt', format='onnx')
    """)

