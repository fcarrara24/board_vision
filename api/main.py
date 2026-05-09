import cv2
import numpy as np
import io
import base64
from typing import Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from vision.aruco.detector import ArucoDetector
from vision.homography.transformer import HomographyTransformer
from vision.grid.extractor import GridExtractor
from vision.classifier.color_classifier import ColorClassifier
from vision.debug.visualizer import DebugVisualizer

app = FastAPI(
    title="Board Vision API",
    description="Computer Vision API for detecting colored cubes on 3x8 board",
    version="1.0.0"
)

class BoardResponse(BaseModel):
    """Response model for board analysis"""
    success: bool
    grid: Optional[list] = None
    message: str
    processing_time: Optional[float] = None
    debug_images: Optional[Dict[str, str]] = None

class BoardProcessor:
    """Main board processing class"""
    
    def __init__(self, enable_debug: bool = False):
        self.aruco_detector = ArucoDetector()
        self.homography_transformer = HomographyTransformer()
        self.grid_extractor = GridExtractor()
        self.color_classifier = ColorClassifier()
        self.debug_visualizer = DebugVisualizer() if enable_debug else None
        self.enable_debug = enable_debug
    
    def process_image(self, image: np.ndarray) -> Dict[str, Any]:
        """
        Process a single image and return board state
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            Dictionary with processing results
        """
        import time
        start_time = time.time()
        
        try:
            # Step 1: Detect ArUco markers
            markers, annotated_image = self.aruco_detector.detect_markers(image)
            
            if len(markers) < 4:
                return {
                    "success": False,
                    "message": f"Insufficient markers detected: {len(markers)}/4",
                    "processing_time": time.time() - start_time
                }
            
            # Step 2: Get ordered corners and estimate homography
            source_corners = self.aruco_detector.get_ordered_corners(markers)
            if source_corners is None:
                return {
                    "success": False,
                    "message": "Failed to get ordered corners from markers",
                    "processing_time": time.time() - start_time
                }
            
            homography_matrix = self.homography_transformer.estimate_homography(source_corners)
            if homography_matrix is None:
                return {
                    "success": False,
                    "message": "Failed to estimate homography",
                    "processing_time": time.time() - start_time
                }
            
            # Step 3: Apply bird-eye transformation
            warped_image = self.homography_transformer.transform_image(image, homography_matrix)
            
            # Step 4: Extract grid cells
            cells = self.grid_extractor.extract_cells(warped_image)
            
            # Step 5: Classify cell colors
            cell_crops = [cell.center_crop for cell in cells]
            classifications = self.color_classifier.classify_cells(cell_crops)
            
            # Step 6: Convert to matrix format
            grid_matrix = self.grid_extractor.cells_to_matrix(cells, classifications)
            
            # Step 7: Generate debug images if enabled
            debug_images = {}
            if self.enable_debug and self.debug_visualizer:
                debug_images["detected_markers"] = self.debug_visualizer.save_detected_markers(
                    image, markers
                )
                debug_images["warped_board"] = self.debug_visualizer.save_warped_board(
                    warped_image
                )
                debug_images["grid_overlay"] = self.debug_visualizer.save_grid_overlay(
                    warped_image, cells, classifications
                )
                debug_images["classified_board"] = self.debug_visualizer.save_classified_board(
                    warped_image, cells, classifications
                )
                self.debug_visualizer.save_cell_crops(cells, classifications)
            
            processing_time = time.time() - start_time
            
            return {
                "success": True,
                "grid": grid_matrix,
                "message": "Successfully processed board",
                "processing_time": processing_time,
                "debug_images": debug_images if self.enable_debug else None
            }
            
        except Exception as e:
            return {
                "success": False,
                "message": f"Processing error: {str(e)}",
                "processing_time": time.time() - start_time
            }

# Global processor instance
processor = BoardProcessor(enable_debug=False)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Board Vision API",
        "version": "1.0.0",
        "endpoints": {
            "process_image": "/process",
            "process_image_debug": "/process-debug",
            "health": "/health"
        }
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "board-vision-api"}

def decode_image_from_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode image from bytes to numpy array"""
    nparr = np.frombuffer(image_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="Invalid image format")
    return image

def encode_image_to_base64(image: np.ndarray) -> str:
    """Encode image to base64 string"""
    _, buffer = cv2.imencode('.jpg', image)
    img_base64 = base64.b64encode(buffer).decode('utf-8')
    return img_base64

@app.post("/process", response_model=BoardResponse)
async def process_board_image(file: UploadFile = File(...)):
    """
    Process a board image and return the grid state
    
    Args:
        file: Image file to process
        
    Returns:
        BoardResponse with grid state
    """
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Read image bytes
        image_bytes = await file.read()
        
        # Decode image
        image = decode_image_from_bytes(image_bytes)
        
        # Process image
        result = processor.process_image(image)
        
        return BoardResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/process-debug", response_model=BoardResponse)
async def process_board_image_debug(file: UploadFile = File(...)):
    """
    Process a board image with debug output enabled
    
    Args:
        file: Image file to process
        
    Returns:
        BoardResponse with grid state and debug images
    """
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    try:
        # Create debug-enabled processor
        debug_processor = BoardProcessor(enable_debug=True)
        
        # Read image bytes
        image_bytes = await file.read()
        
        # Decode image
        image = decode_image_from_bytes(image_bytes)
        
        # Process image
        result = debug_processor.process_image(image)
        
        # Convert debug image paths to base64 if present
        if result.get("debug_images"):
            debug_base64 = {}
            for name, path in result["debug_images"].items():
                debug_image = cv2.imread(path)
                if debug_image is not None:
                    debug_base64[name] = encode_image_to_base64(debug_image)
            result["debug_images"] = debug_base64
        
        return BoardResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.post("/process-base64")
async def process_board_image_base64(image_data: dict):
    """
    Process a board image from base64 data
    
    Args:
        image_data: Dictionary with 'image' key containing base64 image data
        
    Returns:
        BoardResponse with grid state
    """
    try:
        # Extract base64 image data
        if "image" not in image_data:
            raise HTTPException(status_code=400, detail="Missing 'image' field in request")
        
        image_b64 = image_data["image"]
        
        # Remove data URL prefix if present
        if image_b64.startswith('data:image'):
            image_b64 = image_b64.split(',')[1]
        
        # Decode base64 to bytes
        image_bytes = base64.b64decode(image_b64)
        
        # Decode image
        image = decode_image_from_bytes(image_bytes)
        
        # Process image
        result = processor.process_image(image)
        
        return BoardResponse(**result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

@app.get("/config")
async def get_config():
    """Get current configuration"""
    return {
        "board_dimensions": {
            "width": 800,
            "height": 300
        },
        "grid_dimensions": {
            "rows": 3,
            "cols": 8
        },
        "supported_colors": [
            "empty", "red", "blue", "green", "yellow", "purple", "dark_gray"
        ],
        "aruco_markers": {
            "dictionary": "DICT_4X4_50",
            "expected_ids": [0, 1, 2, 3]
        }
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
