"""
Interactive Web Interface for YOLO Object Detection
"""

import gradio as gr
from yolo_detector import YOLODetector
import cv2
import numpy as np
from PIL import Image


class YOLOApp:
    """Gradio web interface for YOLO detection."""
    
    def __init__(self):
        self.detector = None
        self.current_model = 'yolov8n'
    
    def load_model(self, model_name):
        """Load YOLO model."""
        try:
            self.detector = YOLODetector(model=model_name)
            self.current_model = model_name
            return f"✓ Loaded {model_name} successfully"
        except Exception as e:
            return f"✗ Error: {str(e)}"
    
    def detect_image(self, image, conf_threshold, iou_threshold):
        """Detect objects in image."""
        if self.detector is None:
            return None, "Please load a model first"
        
        if image is None:
            return None, "Please upload an image"
        
        try:
            results = self.detector.detect_image(
                image,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold
            )
            
            # Format detection info
            info = f"Found {results['num_detections']} objects:\n\n"
            for det in results['detections']:
                info += f"• {det['class_name']}: {det['confidence']:.1%}\n"
            
            # Convert BGR to RGB for display
            annotated = cv2.cvtColor(results['annotated_image'], cv2.COLOR_BGR2RGB)
            
            return annotated, info
        
        except Exception as e:
            return None, f"Error: {str(e)}"
    
    def create_interface(self):
        """Create Gradio interface."""
        
        with gr.Blocks(title="YOLO Object Detection") as app:
            gr.Markdown("# 🎯 YOLO Object Detection")
            gr.Markdown("Real-time object detection using YOLOv8")
            
            # Model selection
            with gr.Row():
                model_dropdown = gr.Dropdown(
                    choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x'],
                    value='yolov8n',
                    label="Select Model",
                    info="n=fastest, x=most accurate"
                )
                load_button = gr.Button("Load Model", variant="primary")
                model_status = gr.Textbox(label="Status", interactive=False)
            
            load_button.click(
                fn=self.load_model,
                inputs=[model_dropdown],
                outputs=[model_status]
            )
            
            # Detection interface
            gr.Markdown("## Detect Objects")
            
            with gr.Row():
                with gr.Column():
                    input_image = gr.Image(label="Upload Image", type="numpy")
                    
                    conf_slider = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.5, step=0.05,
                        label="Confidence Threshold",
                        info="Minimum confidence for detections"
                    )
                    
                    iou_slider = gr.Slider(
                        minimum=0.1, maximum=1.0, value=0.45, step=0.05,
                        label="IoU Threshold",
                        info="Non-Maximum Suppression threshold"
                    )
                    
                    detect_button = gr.Button("Detect Objects", variant="primary")
                
                with gr.Column():
                    output_image = gr.Image(label="Detection Results")
                    output_info = gr.Textbox(
                        label="Detected Objects",
                        lines=10,
                        max_lines=20
                    )
            
            detect_button.click(
                fn=self.detect_image,
                inputs=[input_image, conf_slider, iou_slider],
                outputs=[output_image, output_info]
            )
            
            # Info tab
            with gr.Accordion("ℹ️ Information", open=False):
                gr.Markdown("""
                ## About YOLO Object Detection
                
                YOLO (You Only Look Once) is a state-of-the-art real-time object detection system.
                
                ### Features
                - ⚡ Real-time detection
                - 🎯 High accuracy
                - 📦 80+ object classes
                - 🚀 Multiple model sizes
                
                ### Models
                - **YOLOv8n**: Fastest, smallest (3.2M parameters)
                - **YOLOv8s**: Small (11.2M parameters)
                - **YOLOv8m**: Medium (25.9M parameters)
                - **YOLOv8l**: Large (43.7M parameters)
                - **YOLOv8x**: Extra large, most accurate (68.2M parameters)
                
                ### Detectable Classes
                Person, bicycle, car, motorcycle, airplane, bus, train, truck, boat, 
                traffic light, fire hydrant, stop sign, parking meter, bench, bird, 
                cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe, backpack, 
                umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball, 
                kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket, 
                bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, 
                sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake, chair, 
                couch, potted plant, bed, dining table, toilet, tv, laptop, mouse, remote, 
                keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, 
                clock, vase, scissors, teddy bear, hair drier, toothbrush
                
                ### Parameters
                - **Confidence Threshold**: Minimum confidence score (0-1)
                - **IoU Threshold**: Overlap threshold for NMS
                
                ### Tips
                - Lower confidence threshold = more detections (may include false positives)
                - Higher confidence threshold = fewer, more certain detections
                - Adjust IoU threshold to control overlapping boxes
                """)
        
        return app
    
    def launch(self, **kwargs):
        """Launch the Gradio app."""
        # Load default model
        self.load_model('yolov8n')
        
        app = self.create_interface()
        app.launch(**kwargs)


def main():
    """Launch the web application."""
    app = YOLOApp()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )


if __name__ == "__main__":
    main()

