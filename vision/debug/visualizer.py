import cv2
import numpy as np
import os
from typing import List, Optional, Dict, Any
from ..aruco.detector import MarkerInfo
from ..grid.extractor import CellInfo

class DebugVisualizer:
    """Handles creation of debug visualizations and saving debug images"""
    
    def __init__(self, debug_dir: str = "debug"):
        """
        Initialize debug visualizer
        
        Args:
            debug_dir: Directory to save debug images
        """
        self.debug_dir = debug_dir
        self._ensure_debug_dir()
        
    def _ensure_debug_dir(self):
        """Ensure debug directory exists"""
        os.makedirs(self.debug_dir, exist_ok=True)
        os.makedirs(os.path.join(self.debug_dir, "cells"), exist_ok=True)
    
    def save_detected_markers(self, image: np.ndarray, 
                            markers: List[MarkerInfo],
                            filename: str = "detected_markers.jpg") -> str:
        """
        Save image with detected markers overlay
        
        Args:
            image: Original image
            markers: List of detected markers
            filename: Output filename
            
        Returns:
            Path to saved image
        """
        annotated_image = image.copy()
        
        # Draw markers
        for marker in markers:
            # Draw marker corners
            corners = marker.corners.astype(int)
            cv2.polylines(annotated_image, [corners], True, (0, 255, 0), 2)
            
            # Draw marker center
            center = (int(marker.center[0]), int(marker.center[1]))
            cv2.circle(annotated_image, center, 5, (0, 0, 255), -1)
            
            # Add marker ID text
            cv2.putText(annotated_image, f"ID:{marker.id}", 
                       (center[0] + 10, center[1]), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        
        # Add summary text
        cv2.putText(annotated_image, f"Detected {len(markers)} markers", 
                   (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        output_path = os.path.join(self.debug_dir, filename)
        cv2.imwrite(output_path, annotated_image)
        return output_path
    
    def save_warped_board(self, warped_image: np.ndarray,
                         filename: str = "warped_board.jpg") -> str:
        """
        Save the warped board image
        
        Args:
            warped_image: Bird-eye view of the board
            filename: Output filename
            
        Returns:
            Path to saved image
        """
        output_path = os.path.join(self.debug_dir, filename)
        cv2.imwrite(output_path, warped_image)
        return output_path
    
    def save_grid_overlay(self, warped_image: np.ndarray,
                         cells: List[CellInfo],
                         classifications: List[str],
                         filename: str = "grid_overlay.jpg") -> str:
        """
        Save image with grid overlay and classifications
        
        Args:
            warped_image: Warped board image
            cells: List of cell information
            classifications: Classification results
            filename: Output filename
            
        Returns:
            Path to saved image
        """
        overlay_image = warped_image.copy()
        
        # Define colors for each classification
        color_map = {
            "empty": (200, 200, 200),      # Light gray
            "red": (0, 0, 255),            # Red
            "blue": (255, 0, 0),           # Blue (BGR format)
            "green": (0, 255, 0),          # Green
            "yellow": (0, 255, 255),       # Yellow
            "purple": (255, 0, 255),       # Purple
            "dark_gray": (50, 50, 50)      # Dark gray
        }
        
        for i, cell in enumerate(cells):
            if i < len(classifications):
                classification = classifications[i]
                color = color_map.get(classification, (255, 255, 255))
                
                # Draw cell rectangle
                cv2.rectangle(
                    overlay_image,
                    (cell.x, cell.y),
                    (cell.x + cell.width, cell.y + cell.height),
                    color,
                    2
                )
                
                # Draw central crop rectangle
                crop_size = min(cell.width, cell.height) * 0.4
                crop_x = cell.x + (cell.width - crop_size) // 2
                crop_y = cell.y + (cell.height - crop_size) // 2
                
                cv2.rectangle(
                    overlay_image,
                    (int(crop_x), int(crop_y)),
                    (int(crop_x + crop_size), int(crop_y + crop_size)),
                    (255, 255, 255),
                    1
                )
                
                # Add classification label
                label = f"{cell.row},{cell.col}: {classification}"
                cv2.putText(
                    overlay_image,
                    label,
                    (cell.x + 2, cell.y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )
        
        output_path = os.path.join(self.debug_dir, filename)
        cv2.imwrite(output_path, overlay_image)
        return output_path
    
    def save_classified_board(self, warped_image: np.ndarray,
                            cells: List[CellInfo],
                            classifications: List[str],
                            filename: str = "classified_board.jpg") -> str:
        """
        Save image with colored cells based on classifications
        
        Args:
            warped_image: Warped board image
            cells: List of cell information
            classifications: Classification results
            filename: Output filename
            
        Returns:
            Path to saved image
        """
        classified_image = warped_image.copy()
        
        # Define colors for each classification
        color_map = {
            "empty": (255, 255, 255),      # White
            "red": (0, 0, 255),            # Red
            "blue": (255, 0, 0),           # Blue (BGR format)
            "green": (0, 255, 0),          # Green
            "yellow": (0, 255, 255),       # Yellow
            "purple": (255, 0, 255),       # Purple
            "dark_gray": (50, 50, 50)      # Dark gray
        }
        
        for i, cell in enumerate(cells):
            if i < len(classifications):
                classification = classifications[i]
                color = color_map.get(classification, (255, 255, 255))
                
                # Fill cell with classification color (semi-transparent)
                overlay = classified_image.copy()
                cv2.rectangle(
                    overlay,
                    (cell.x, cell.y),
                    (cell.x + cell.width, cell.y + cell.height),
                    color,
                    -1
                )
                
                # Blend with original image
                alpha = 0.3  # Transparency
                classified_image = cv2.addWeighted(classified_image, 1 - alpha, overlay, alpha, 0)
                
                # Draw cell border
                cv2.rectangle(
                    classified_image,
                    (cell.x, cell.y),
                    (cell.x + cell.width, cell.y + cell.height),
                    (0, 0, 0),
                    1
                )
        
        output_path = os.path.join(self.debug_dir, filename)
        cv2.imwrite(output_path, classified_image)
        return output_path
    
    def save_cell_crops(self, cells: List[CellInfo],
                       classifications: List[str]) -> Dict[str, List[str]]:
        """
        Save individual cell crops organized by classification
        
        Args:
            cells: List of cell information
            classifications: Classification results
            
        Returns:
            Dictionary mapping classification to list of saved file paths
        """
        saved_files = {}
        
        for i, cell in enumerate(cells):
            if i < len(classifications):
                classification = classifications[i]
                
                # Create directory for this classification if it doesn't exist
                class_dir = os.path.join(self.debug_dir, "cells", classification)
                os.makedirs(class_dir, exist_ok=True)
                
                # Save cell crop
                filename = f"cell_{cell.row}_{cell.col}.jpg"
                filepath = os.path.join(class_dir, filename)
                cv2.imwrite(filepath, cell.center_crop)
                
                # Track saved files
                if classification not in saved_files:
                    saved_files[classification] = []
                saved_files[classification].append(filepath)
        
        return saved_files
    
    def create_summary_image(self, images: List[np.ndarray],
                           titles: List[str],
                           filename: str = "summary.jpg") -> str:
        """
        Create a summary image with multiple sub-images
        
        Args:
            images: List of images to include
            titles: List of titles for each image
            filename: Output filename
            
        Returns:
            Path to saved image
        """
        if len(images) != len(titles):
            raise ValueError("Number of images must match number of titles")
        
        # Resize all images to same height
        target_height = 300
        resized_images = []
        
        for image in images:
            h, w = image.shape[:2]
            if h != target_height:
                scale = target_height / h
                new_w = int(w * scale)
                resized = cv2.resize(image, (new_w, target_height))
                resized_images.append(resized)
            else:
                resized_images.append(image)
        
        # Create horizontal concatenation
        summary_image = np.hstack(resized_images)
        
        # Add titles
        for i, (image, title) in enumerate(zip(resized_images, titles)):
            x_offset = sum(img.shape[1] for img in resized_images[:i])
            cv2.putText(
                summary_image,
                title,
                (x_offset + 10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )
        
        output_path = os.path.join(self.debug_dir, filename)
        cv2.imwrite(output_path, summary_image)
        return output_path
    
    def save_processing_stats(self, stats: Dict[str, Any],
                            filename: str = "processing_stats.txt") -> str:
        """
        Save processing statistics to a text file
        
        Args:
            stats: Dictionary of processing statistics
            filename: Output filename
            
        Returns:
            Path to saved file
        """
        output_path = os.path.join(self.debug_dir, filename)
        
        with open(output_path, 'w') as f:
            f.write("Board Vision Processing Statistics\n")
            f.write("=" * 40 + "\n\n")
            
            for key, value in stats.items():
                f.write(f"{key}: {value}\n")
        
        return output_path
