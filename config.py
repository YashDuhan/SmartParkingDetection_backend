"""
Configuration file for the Car Parking Detection System
"""

import os

# Model configuration
MODEL_CONFIG = {
    "yolov5n": {
        "path": "models/yolov5n_fold_0.pt",  # Best size (4.8MB), good performance
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "description": "YOLOv5 Nano - Fastest, smallest model (4.8MB)"
    },
    "yolov5s": {
        "path": "models/yolov5s_fold_0.pt",  # Good balance of speed/accuracy
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "description": "YOLOv5 Small - Balanced performance (15.3MB)"
    },
    "yolov8n": {
        "path": "models/yolov8n_fold_0.pt",  # Highest accuracy (mAP: 0.755)
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "description": "YOLOv8 Nano - Best accuracy (6.5MB)"
    },
    "yolov8s": {
        "path": "models/yolov8s_fold_0.pt",  # Largest but good accuracy
        "confidence_threshold": 0.25,
        "iou_threshold": 0.45,
        "description": "YOLOv8 Small - High accuracy (22.7MB)"
    }
}

# Default model to use
DEFAULT_MODEL = "yolov5n"

# API configuration
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000
}
