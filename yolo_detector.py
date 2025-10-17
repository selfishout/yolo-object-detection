"""
YOLO Object Detection
"""

from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
from typing import List, Dict, Union, Tuple
from pathlib import Path


class YOLODetector:
    """Object detection using YOLO."""
    
    # COCO class names
    COCO_CLASSES = [
        'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
        'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
        'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
        'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
        'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
        'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
        'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
        'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
        'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
        'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
    ]
    
    def __init__(self, model='yolov8n', device=None):
        """
        Initialize YOLO detector.
        
        Args:
            model: Model variant (yolov8n, yolov8s, yolov8m, yolov8l, yolov8x)
            device: Device to run on (cuda/cpu)
        """
        self.device = device or ('cuda:0' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu')
        
        print(f"Loading {model} model...")
        self.model = YOLO(f'{model}.pt')
        
        print(f"Model loaded on {self.device}")
    
    def detect_image(
        self,
        image_source: Union[str, np.ndarray, Image.Image],
        conf_threshold=0.5,
        iou_threshold=0.45,
        classes=None,
        return_annotated=True
    ) -> Dict:
        """
        Detect objects in an image.
        
        Args:
            image_source: Path to image, numpy array, or PIL Image
            conf_threshold: Confidence threshold (0-1)
            iou_threshold: IoU threshold for NMS
            classes: List of class IDs to detect (None = all classes)
            return_annotated: Whether to return annotated image
            
        Returns:
            Dictionary with detection results
        """
        # Run detection
        results = self.model(
            image_source,
            conf=conf_threshold,
            iou=iou_threshold,
            classes=classes,
            device=self.device
        )[0]
        
        # Parse results
        detections = []
        boxes = results.boxes
        
        for i in range(len(boxes)):
            box = boxes[i]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = self.COCO_CLASSES[class_id]
            
            detections.append({
                'class_id': class_id,
                'class_name': class_name,
                'confidence': confidence,
                'bbox': [float(x1), float(y1), float(x2), float(y2)]
            })
        
        result = {
            'detections': detections,
            'num_detections': len(detections)
        }
        
        if return_annotated:
            result['annotated_image'] = results.plot()
        
        return result
    
    def detect_video(
        self,
        video_path: str,
        output_path: str = None,
        conf_threshold=0.5,
        show_progress=True
    ):
        """
        Detect objects in a video.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video (None = don't save)
            conf_threshold: Confidence threshold
            show_progress: Whether to show progress bar
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # Create video writer if output path provided
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Process frames
        from tqdm import tqdm
        pbar = tqdm(total=total_frames, disable=not show_progress)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            results = self.model(frame, conf=conf_threshold, device=self.device)[0]
            annotated_frame = results.plot()
            
            # Save frame
            if writer:
                writer.write(annotated_frame)
            
            pbar.update(1)
        
        # Cleanup
        cap.release()
        if writer:
            writer.release()
        pbar.close()
        
        if output_path:
            print(f"Saved output video to {output_path}")
    
    def detect_webcam(self, conf_threshold=0.5, window_name='YOLO Detection'):
        """
        Real-time detection from webcam.
        
        Args:
            conf_threshold: Confidence threshold
            window_name: Name of display window
        """
        cap = cv2.VideoCapture(0)
        
        print("Starting webcam detection. Press 'q' to quit.")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Detect objects
            results = self.model(frame, conf=conf_threshold, device=self.device)[0]
            annotated_frame = results.plot()
            
            # Display
            cv2.imshow(window_name, annotated_frame)
            
            # Break on 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    
    def track_video(
        self,
        video_path: str,
        output_path: str = None,
        conf_threshold=0.5
    ):
        """
        Track objects across video frames.
        
        Args:
            video_path: Path to input video
            output_path: Path to save output video
            conf_threshold: Confidence threshold
        """
        cap = cv2.VideoCapture(video_path)
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Create video writer
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Track objects
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Track (instead of detect)
            results = self.model.track(frame, conf=conf_threshold, device=self.device, persist=True)[0]
            annotated_frame = results.plot()
            
            if writer:
                writer.write(annotated_frame)
        
        cap.release()
        if writer:
            writer.release()
        
        if output_path:
            print(f"Saved tracked video to {output_path}")
    
    def display_results(self, results: Dict, figsize=(12, 8)):
        """
        Display detection results.
        
        Args:
            results: Results dictionary from detect_image()
            figsize: Figure size
        """
        if 'annotated_image' not in results:
            print("No annotated image available. Set return_annotated=True")
            return
        
        # Display image
        plt.figure(figsize=figsize)
        plt.imshow(cv2.cvtColor(results['annotated_image'], cv2.COLOR_BGR2RGB))
        plt.axis('off')
        plt.title(f"Detected {results['num_detections']} objects")
        plt.tight_layout()
        plt.show()
        
        # Print detections
        print(f"\nDetections ({results['num_detections']}):")
        for i, det in enumerate(results['detections'], 1):
            print(f"  {i}. {det['class_name']}: {det['confidence']:.1%}")
    
    def batch_detect(
        self,
        image_paths: List[str],
        conf_threshold=0.5,
        save_dir=None
    ) -> List[Dict]:
        """
        Detect objects in multiple images.
        
        Args:
            image_paths: List of image paths
            conf_threshold: Confidence threshold
            save_dir: Directory to save annotated images
            
        Returns:
            List of detection results
        """
        results_list = []
        
        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
        
        for img_path in image_paths:
            result = self.detect_image(img_path, conf_threshold=conf_threshold)
            results_list.append(result)
            
            # Save annotated image
            if save_dir and 'annotated_image' in result:
                save_path = Path(save_dir) / Path(img_path).name
                cv2.imwrite(str(save_path), result['annotated_image'])
        
        return results_list
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        return {
            'model_name': str(self.model.model),
            'device': self.device,
            'num_classes': len(self.COCO_CLASSES),
            'classes': self.COCO_CLASSES
        }


if __name__ == "__main__":
    # Example usage
    print("YOLO Object Detection")
    print("=" * 60)
    
    # Initialize detector
    detector = YOLODetector(model='yolov8n')
    
    # Example: Detect in an image
    # results = detector.detect_image('path/to/image.jpg')
    # detector.display_results(results)
    
    # Example: Process video
    # detector.detect_video('input.mp4', 'output.mp4')
    
    # Example: Webcam detection
    # detector.detect_webcam()
    
    print("\nYOLO Detector ready!")
    print("Available models: yolov8n, yolov8s, yolov8m, yolov8l, yolov8x")

