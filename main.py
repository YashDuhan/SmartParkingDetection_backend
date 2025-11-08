"""
Smart Car Parking Detection System using YOLO
"""

import os
import cv2
import numpy as np
import warnings
import base64
from io import BytesIO
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from ultralytics import YOLO
import uvicorn
from typing import List, Dict, Any, Optional
import tempfile
import shutil
import json
import time
from datetime import datetime
import asyncio
from contextlib import asynccontextmanager
from config import MODEL_CONFIG, DEFAULT_MODEL, API_CONFIG
from groq import Groq
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Suppress the torch.cuda.amp.autocast deprecation warning
warnings.filterwarnings("ignore", message=".*torch.cuda.amp.autocast.*deprecated.*", category=FutureWarning)

# Global variables
models = {}  # Dictionary to store all loaded models

# Initialize Groq client
groq_client = None
try:
    groq_api_key = os.getenv("GROQ_API_KEY")
    if groq_api_key:
        groq_client = Groq(api_key=groq_api_key)
        print("Groq client initialized successfully")
    else:
        print("GROQ_API_KEY environment variable not set. Parking analysis features will not work.")
except Exception as e:
    print(f"Failed to initialize Groq client: {e}")

# Define response models
class DetectionResult(BaseModel):
    timestamp: str
    location: str
    total_cars: int
    car_locations: List[Dict[str, Any]]
    confidence_scores: List[float]
    processing_time: float
    image_dimensions: Dict[str, int]
    annotated_image_base64: str  # Base64 encoded image with bounding boxes


class ParkingAnalysisRequest(BaseModel):
    annotated_image_base64: str
    total_cars: int
    car_locations: List[Dict[str, Any]]
    location: str = "default"

class ParkingAnalysis(BaseModel):
    parking_advice: str
    detected_violations: List[str]
    recommendations: List[str]
    status: str

def load_models():
    """Load all available YOLO models"""
    global models
    loaded_count = 0

    print("Loading all YOLO models...")

    for model_name, model_config in MODEL_CONFIG.items():
        try:
            model_path = os.path.join(os.path.dirname(__file__), model_config["path"])

            if not os.path.exists(model_path):
                print(f"Model file not found: {model_path}")
                continue

            print(f"Loading {model_name} model...")

            # Determine if it's YOLOv5 or YOLOv8 based on model name
            if model_name.startswith("yolov5"):
                # Load with torch.hub YOLOv5
                import torch
                model = torch.hub.load('ultralytics/yolov5', 'custom', path=model_path,
                                     force_reload=False, trust_repo=True)
            else:
                # Load YOLOv8 with ultralytics
                from ultralytics import YOLO
                model = YOLO(model_path)

            # Set model parameters
            if hasattr(model, 'conf'):
                model.conf = model_config["confidence_threshold"]
            if hasattr(model, 'iou'):
                model.iou = model_config["iou_threshold"]

            models[model_name] = model
            print(f"{model_name} model loaded successfully ({model_config['description']})")
            loaded_count += 1

        except Exception as e:
            print(f"Error loading {model_name}: {str(e)}")
            continue

    print(f"Loaded {loaded_count}/{len(MODEL_CONFIG)} models")
    return loaded_count > 0

def create_annotated_image(image_path: str, car_detections: List[Dict[str, Any]]) -> str:
    """Create an annotated image with bounding boxes around detected cars and return base64"""
    # Read the image
    image = cv2.imread(image_path)
    if image is None:
        return ""

    # Draw bounding boxes for each detected car
    for car in car_detections:
        bbox = car['bbox']
        confidence = car.get('confidence', 0)

        # Draw rectangle
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), (0, 255, 0), 2)

        # Add label with confidence
        label = f"Car {confidence:.2f}"
        cv2.putText(image, label, (bbox[0], bbox[1] - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    # Convert to base64 for direct embedding (no file storage)
    success, encoded_image = cv2.imencode('.jpg', image)
    if success:
        base64_image = base64.b64encode(encoded_image.tobytes()).decode('utf-8')
        return f"data:image/jpeg;base64,{base64_image}"
    else:
        return ""

def detect_cars(image_path: str, model_name: str = DEFAULT_MODEL, location: str = "default") -> Dict[str, Any]:
    """Detect cars in the image using selected YOLO model"""
    start_time = time.time()

    try:
        # Check if model is loaded
        if model_name not in models:
            raise ValueError(f"Model '{model_name}' not loaded. Available models: {list(models.keys())}")

        selected_model = models[model_name]

        # Read image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError("Could not read image")

        height, width = image.shape[:2]

        # Run inference based on model type
        if model_name.startswith("yolov5"):
            # YOLOv5 inference
            results = selected_model(image)
            detections = results.xyxy[0] if results.xyxy else []
        else:
            # YOLOv8 inference
            results = selected_model(image)
            detections = results[0].boxes.data if results and len(results) > 0 else []

        # Extract car detections (class 0 = car)
        cars = []
        confidence_scores = []

        # Process each detection in the tensor
        for detection in detections:
            # detection is a tensor with [x1, y1, x2, y2, conf, cls]
            x1, y1, x2, y2, conf, cls = detection.tolist()
            cls = int(cls)

            if cls == 0:  # Car class
                cars.append({
                    'bbox': [int(x1), int(y1), int(x2), int(y2)],
                    'confidence': conf,
                    'class': cls,
                    'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                })
                confidence_scores.append(conf)

        processing_time = time.time() - start_time

        timestamp = datetime.now()

        # Create annotated image
        annotated_image_base64 = create_annotated_image(image_path, cars)

        return {
            "timestamp": timestamp.isoformat(),
            "location": location,
            "total_cars": len(cars),
            "car_locations": cars,
            "confidence_scores": confidence_scores,
            "processing_time": processing_time,
            "image_dimensions": {"width": width, "height": height},
            "annotated_image_base64": annotated_image_base64
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Detection failed: {str(e)}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Handle application startup and shutdown"""
    global models

    # Startup
    print("Starting Smart Car Parking Detection System...")
    if not load_models():
        print("Warning: No models loaded successfully. Endpoints will not work properly.")
        models = {}
    else:
        print(f"{len(models)} models loaded successfully")

    yield

    # Shutdown
    print("Shutting down Smart Car Parking Detection System...")

# Update FastAPI app with lifespan
app = FastAPI(
    title="Smart Car Parking Detection System",
    description="AI-powered parking monitoring with vehicle detection",
    version="2.0.0",
    lifespan=lifespan
)

# Add CORS middleware to allow all origins (for development/testing)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)



@app.get("/")
async def root():
    """Root endpoint"""
    return {"message": "Car Parking Detection System API", "status": "running"}


@app.post("/detect", response_model=DetectionResult)
async def detect_cars_endpoint(
    file: UploadFile = File(...),
    location: str = "default",
    model: str = DEFAULT_MODEL,
    background_tasks: BackgroundTasks = None
):
    """
    Upload an image and get car detection results with smart analytics

    - **model**: YOLO model to use (yolov5n, yolov5s, yolov8n, yolov8s). Default: yolov8n
    """
    if not models:
        raise HTTPException(status_code=503, detail="No models loaded")

    if model not in models:
        available_models = list(models.keys())
        raise HTTPException(
            status_code=400,
            detail=f"Model '{model}' not available. Available models: {available_models}"
        )

    # Validate file type
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="File must be an image")

    # Validate file size
    file_size = 0
    file_content = await file.read()
    file_size = len(file_content)

    if file_size > 10 * 1024 * 1024:  # 10MB limit
        raise HTTPException(status_code=413, detail="File too large (max 10MB)")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp_file:
        temp_file.write(file_content)
        temp_path = temp_file.name

    try:
        # Detect cars in the image
        result = detect_cars(temp_path, model, location)

        # Add background task for additional processing if needed
        if background_tasks:
            background_tasks.add_task(cleanup_temp_file, temp_path)

        return DetectionResult(**result)

    except Exception as e:
        # Clean up on error
        if os.path.exists(temp_path):
            os.unlink(temp_path)
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

def cleanup_temp_file(file_path: str):
    """Background task to clean up temporary files"""
    try:
        if os.path.exists(file_path):
            os.unlink(file_path)
    except Exception:
        pass  # Ignore cleanup errors







@app.post("/analyze-parking", response_model=ParkingAnalysis)
async def analyze_parking(request: ParkingAnalysisRequest):
    """
    Analyze parking situation using AI to provide advice and detect violations
    """
    if groq_client is None:
        raise HTTPException(status_code=503, detail="Groq AI service not available. Please set GROQ_API_KEY environment variable.")

    try:
        # Prepare the prompt for parking analysis
        system_prompt = """You're a helpful smart parking assistant. Analyze the parking image and provide detailed advice about parking rules, violations, and safety recommendations.

Key areas to focus on:
1. **Parking Violations**: Illegal parking, blocking driveways, parking on sidewalks, double parking
2. **Safety Concerns**: Cars parked too close to intersections, blocking visibility, emergency access
3. **Traffic Flow**: Cars causing traffic congestion or blocking lanes
4. **General Rules**: No parking on roads, proper spacing, no bumping into other vehicles

Provide specific, actionable advice and clearly identify any violations you can detect from the image."""

        user_prompt = f"""Please analyze this parking image from location '{request.location}'.

Detected cars: {request.total_cars}
Car locations: {json.dumps(request.car_locations, indent=2)}

Based on the image and detection data, please provide:
1. Assessment of current parking situation
2. Any detected parking violations or safety concerns
3. Specific recommendations for proper parking
4. Rules that should be followed in this area

Be specific and practical in your advice."""

        # Call Groq API for parking analysis with retry logic
        max_retries = 3
        for attempt in range(max_retries):
            try:
                completion = groq_client.chat.completions.create(
                    model="meta-llama/llama-4-maverick-17b-128e-instruct",
                    messages=[
                        {
                            "role": "system",
                            "content": system_prompt
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": user_prompt
                                },
                                {
                                    "type": "image_url",
                                    "image_url": {
                                        "url": request.annotated_image_base64
                                    }
                                }
                            ]
                        }
                    ],
                    temperature=0.7,
                    max_completion_tokens=1024,
                    top_p=1,
                    stream=False,
                    stop=None
                )
                break  # Success, exit retry loop
            except Exception as e:
                if attempt == max_retries - 1:
                    raise HTTPException(status_code=503, detail=f"AI analysis service unavailable after {max_retries} attempts: {str(e)}")
                print(f"Groq API attempt {attempt + 1} failed: {e}")
                await asyncio.sleep(1)  # Brief delay before retry

        # Extract response
        analysis_response = completion.choices[0].message.content if completion.choices else ""

        if not analysis_response:
            raise HTTPException(status_code=500, detail="Failed to get analysis from AI service")


        # Extract potential violations and recommendations from the response
        detected_violations = []
        recommendations = []

        # Simple parsing - look for common patterns
        response_lower = analysis_response.lower()
        if "violation" in response_lower or "illegal" in response_lower:
            detected_violations.append("Potential parking violations detected")
        if "recommend" in response_lower or "should" in response_lower:
            recommendations.append("Follow local parking regulations")

        return ParkingAnalysis(
            parking_advice=analysis_response,
            detected_violations=detected_violations,
            recommendations=recommendations,
            status="success"
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Parking analysis failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "main:app",
        host=API_CONFIG["host"],
        port=API_CONFIG["port"],
        reload=False  # Disable reload to avoid import string warning
    )
