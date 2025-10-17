"""
Demo script for YOLO Object Detection
"""

from yolo_detector import YOLODetector


def main():
    """Run YOLO detection demo."""
    print("=" * 70)
    print("YOLO Object Detection Demo")
    print("=" * 70)
    
    # Initialize detector
    print("\n1. Loading YOLOv8 model...")
    detector = YOLODetector(model='yolov8n')
    
    print("\n2. Model Information:")
    info = detector.get_model_info()
    print(f"   Device: {info['device']}")
    print(f"   Number of classes: {info['num_classes']}")
    print(f"   Classes: {', '.join(info['classes'][:10])}...")
    
    print("\n3. Usage Examples:")
    
    print("\n   📸 Image Detection:")
    print("      detector = YOLODetector('yolov8n')")
    print("      results = detector.detect_image('image.jpg')")
    print("      detector.display_results(results)")
    
    print("\n   📹 Video Detection:")
    print("      detector.detect_video('input.mp4', 'output.mp4')")
    
    print("\n   🎥 Webcam Detection:")
    print("      detector.detect_webcam()")
    
    print("\n   🎯 Object Tracking:")
    print("      detector.track_video('video.mp4', 'tracked.mp4')")
    
    print("\n   📦 Batch Processing:")
    print("      images = ['img1.jpg', 'img2.jpg', 'img3.jpg']")
    print("      results = detector.batch_detect(images)")
    
    print("\n4. Advanced Options:")
    
    print("\n   Confidence Threshold:")
    print("      results = detector.detect_image('image.jpg', conf_threshold=0.7)")
    
    print("\n   Class Filtering:")
    print("      # Only detect persons and cars")
    print("      results = detector.detect_image('image.jpg', classes=[0, 2])")
    
    print("\n   IoU Threshold:")
    print("      results = detector.detect_image('image.jpg', iou_threshold=0.5)")
    
    print("\n5. Training Custom Model:")
    print("      from train import train_yolo")
    print("      train_yolo(")
    print("          data_yaml='data.yaml',")
    print("          model='yolov8n',")
    print("          epochs=100")
    print("      )")
    
    print("\n6. Use Cases:")
    use_cases = [
        ("🚗 Autonomous Vehicles", "Detect pedestrians and vehicles"),
        ("🏪 Retail Analytics", "Count customers and track behavior"),
        ("🚨 Security", "Surveillance and anomaly detection"),
        ("🏭 Manufacturing", "Quality control and defect detection"),
        ("📱 Mobile Apps", "AR and image recognition"),
        ("🎮 Gaming", "Gesture and object recognition"),
    ]
    
    for title, desc in use_cases:
        print(f"\n   {title}")
        print(f"      {desc}")
    
    print("\n\n" + "=" * 70)
    print("Demo Complete!")
    print("=" * 70)
    
    print("\n🌐 Want a web interface?")
    print("   Run: python web_app.py")
    print("   Then open: http://localhost:7860")
    
    print("\n📖 See README.md for detailed documentation!")


if __name__ == "__main__":
    main()

