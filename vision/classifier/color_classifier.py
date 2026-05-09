import cv2
import numpy as np
from typing import List, Dict, Tuple
from dataclasses import dataclass

@dataclass
class ColorRange:
    """HSV color range for classification"""
    name: str
    lower_hsv: np.ndarray
    upper_hsv: np.ndarray
    min_saturation: int = 50
    min_value: int = 50

class ColorClassifier:
    """HSV-based color classifier for cube detection"""
    
    def __init__(self):
        """Initialize color classifier with predefined color ranges"""
        self.color_ranges = self._define_color_ranges()
        self.color_classes = ["empty", "red", "blue", "green", "yellow", "purple", "dark_gray"]
        
    def _define_color_ranges(self) -> Dict[str, ColorRange]:
        """Define HSV color ranges for each cube color"""
        return {
            "red": ColorRange(
                name="red",
                lower_hsv=np.array([0, 70, 50]),
                upper_hsv=np.array([10, 255, 255])
            ),
            "red_alt": ColorRange(  # Alternative red range (wraps around 180)
                name="red_alt",
                lower_hsv=np.array([170, 70, 50]),
                upper_hsv=np.array([180, 255, 255])
            ),
            "blue": ColorRange(
                name="blue",
                lower_hsv=np.array([100, 70, 50]),
                upper_hsv=np.array([130, 255, 255])
            ),
            "green": ColorRange(
                name="green",
                lower_hsv=np.array([40, 70, 50]),
                upper_hsv=np.array([80, 255, 255])
            ),
            "yellow": ColorRange(
                name="yellow",
                lower_hsv=np.array([20, 70, 50]),
                upper_hsv=np.array([35, 255, 255])
            ),
            "purple": ColorRange(
                name="purple",
                lower_hsv=np.array([130, 70, 50]),
                upper_hsv=np.array([170, 255, 255])
            ),
            "dark_gray": ColorRange(
                name="dark_gray",
                lower_hsv=np.array([0, 0, 20]),
                upper_hsv=np.array([180, 50, 80])
            )
        }
    
    def classify_cell(self, cell_image: np.ndarray) -> str:
        """
        Classify the color of a single cell
        
        Args:
            cell_image: Central crop of a cell
            
        Returns:
            Color classification string
        """
        # Convert to HSV
        hsv_image = cv2.cvtColor(cell_image, cv2.COLOR_BGR2HSV)
        
        # Check if cell is empty (mostly white/very light)
        if self._is_empty_cell(hsv_image):
            return "empty"
        
        # Classify color
        color_scores = {}
        
        for color_name, color_range in self.color_ranges.items():
            if color_name == "red_alt":
                continue  # Handle red separately
                
            score = self._calculate_color_score(hsv_image, color_range)
            color_scores[color_name] = score
        
        # Handle red (combine both red ranges)
        red_score = max(
            self._calculate_color_score(hsv_image, self.color_ranges["red"]),
            self._calculate_color_score(hsv_image, self.color_ranges["red_alt"])
        )
        color_scores["red"] = red_score
        
        # Find best color
        best_color = max(color_scores, key=color_scores.get)
        
        # Apply confidence threshold
        if color_scores[best_color] < 0.15:  # Minimum confidence threshold
            return "empty"
        
        return best_color
    
    def _is_empty_cell(self, hsv_image: np.ndarray) -> bool:
        """
        Check if a cell is empty (mostly white/light)
        
        Args:
            hsv_image: HSV image of the cell
            
        Returns:
            True if cell is considered empty
        """
        # Calculate average value (brightness)
        mean_value = np.mean(hsv_image[:, :, 2])
        
        # Calculate average saturation
        mean_saturation = np.mean(hsv_image[:, :, 1])
        
        # Cell is empty if it's bright and has low saturation
        return mean_value > 200 and mean_saturation < 30
    
    def _calculate_color_score(self, hsv_image: np.ndarray, 
                            color_range: ColorRange) -> float:
        """
        Calculate how well the cell matches a color range
        
        Args:
            hsv_image: HSV image of the cell
            color_range: Color range to check against
            
        Returns:
            Score between 0 and 1 (higher = better match)
        """
        # Create mask for color range
        mask = cv2.inRange(hsv_image, color_range.lower_hsv, color_range.upper_hsv)
        
        # Apply saturation and value thresholds
        saturation_mask = hsv_image[:, :, 1] >= color_range.min_saturation
        value_mask = hsv_image[:, :, 2] >= color_range.min_value
        
        # Combine masks
        final_mask = mask & saturation_mask & value_mask
        
        # Calculate score as ratio of matching pixels
        total_pixels = hsv_image.shape[0] * hsv_image.shape[1]
        matching_pixels = np.count_nonzero(final_mask)
        
        score = matching_pixels / total_pixels
        
        return score
    
    def classify_cells(self, cell_images: List[np.ndarray]) -> List[str]:
        """
        Classify multiple cells
        
        Args:
            cell_images: List of cell images
            
        Returns:
            List of color classifications
        """
        classifications = []
        
        for cell_image in cell_images:
            classification = self.classify_cell(cell_image)
            classifications.append(classification)
        
        return classifications
    
    def get_color_statistics(self, cell_image: np.ndarray) -> Dict[str, float]:
        """
        Get detailed color statistics for a cell (useful for debugging)
        
        Args:
            cell_image: Cell image to analyze
            
        Returns:
            Dictionary with color statistics
        """
        hsv_image = cv2.cvtColor(cell_image, cv2.COLOR_BGR2HSV)
        
        stats = {}
        
        # Calculate mean HSV values
        stats['mean_hue'] = float(np.mean(hsv_image[:, :, 0]))
        stats['mean_saturation'] = float(np.mean(hsv_image[:, :, 1]))
        stats['mean_value'] = float(np.mean(hsv_image[:, :, 2]))
        
        # Calculate color scores
        for color_name, color_range in self.color_ranges.items():
            if color_name == "red_alt":
                continue
            score = self._calculate_color_score(hsv_image, color_range)
            stats[f'{color_name}_score'] = score
        
        # Handle red separately
        red_score = max(
            self._calculate_color_score(hsv_image, self.color_ranges["red"]),
            self._calculate_color_score(hsv_image, self.color_ranges["red_alt"])
        )
        stats['red_score'] = red_score
        
        return stats
    
    def create_color_mask(self, cell_image: np.ndarray, color_name: str) -> np.ndarray:
        """
        Create a binary mask for a specific color
        
        Args:
            cell_image: Cell image
            color_name: Name of the color
            
        Returns:
            Binary mask where white pixels indicate the color
        """
        hsv_image = cv2.cvtColor(cell_image, cv2.COLOR_BGR2HSV)
        
        if color_name == "red":
            # Combine both red ranges
            mask1 = cv2.inRange(hsv_image, self.color_ranges["red"].lower_hsv, 
                               self.color_ranges["red"].upper_hsv)
            mask2 = cv2.inRange(hsv_image, self.color_ranges["red_alt"].lower_hsv, 
                               self.color_ranges["red_alt"].upper_hsv)
            mask = cv2.bitwise_or(mask1, mask2)
        elif color_name in self.color_ranges:
            color_range = self.color_ranges[color_name]
            mask = cv2.inRange(hsv_image, color_range.lower_hsv, color_range.upper_hsv)
        else:
            raise ValueError(f"Unknown color: {color_name}")
        
        return mask
