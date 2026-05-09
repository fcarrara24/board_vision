import cv2
import numpy as np
from typing import Optional, Tuple
from ..aruco.detector import MarkerInfo

class HomographyTransformer:
    """Handles homography estimation and bird-eye transformation"""
    
    def __init__(self, output_width: int = 800, output_height: int = 300):
        self.output_width = output_width
        self.output_height = output_height
        self._destination_corners = self._get_destination_corners()
        self._homography_matrix = None
        
    def _get_destination_corners(self) -> np.ndarray:
        """Get destination corners for the normalized board"""
        return np.array([
            [0, 0],                                    # top-left
            [self.output_width, 0],                    # top-right
            [0, self.output_height],                   # bottom-left
            [self.output_width, self.output_height]    # bottom-right
        ], dtype=np.float32)
    
    def estimate_homography(self, source_corners: np.ndarray) -> Optional[np.ndarray]:
        if source_corners.shape != (4, 2):
            return None
            
        try:
            homography_matrix, mask = cv2.findHomography(
                source_corners, 
                self._destination_corners,
                cv2.RANSAC,
                ransacReprojThreshold=5.0
            )
            
            if homography_matrix is not None:
                self._homography_matrix = homography_matrix
                return homography_matrix
                
        except Exception as e:
            print(f"Homography estimation failed: {e}")
            
        return None
    
    def transform_image(self, image: np.ndarray, 
                       homography_matrix: Optional[np.ndarray] = None) -> np.ndarray:
        homography_matrix = homography_matrix or self._homography_matrix
        
        if homography_matrix is None:
            raise ValueError("No homography matrix available. Call estimate_homography first.")
            
        return cv2.warpPerspective(
            image, 
            homography_matrix, 
            (self.output_width, self.output_height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255)
        )
    
    def validate_transformation(self, source_corners: np.ndarray, 
                              homography_matrix: np.ndarray) -> float:
        transformed_corners = cv2.perspectiveTransform(
            source_corners.reshape(1, -1, 2), 
            homography_matrix
        ).reshape(-1, 2)
        
        distances = np.linalg.norm(
            transformed_corners - self._destination_corners, 
            axis=1
        )
        
        return float(np.mean(distances))
    
    def get_board_region(self, image: np.ndarray, 
                        source_corners: np.ndarray,
                        padding_ratio: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
        min_x, min_y = np.min(source_corners, axis=0)
        max_x, max_y = np.max(source_corners, axis=0)
        
        width = max_x - min_x
        height = max_y - min_y
        
        padding_x = width * padding_ratio
        padding_y = height * padding_ratio
        
        crop_x1 = max(0, int(min_x - padding_x))
        crop_y1 = max(0, int(min_y - padding_y))
        crop_x2 = min(image.shape[1], int(max_x + padding_x))
        crop_y2 = min(image.shape[0], int(max_y + padding_y))
        
        cropped_image = image[crop_y1:crop_y2, crop_x1:crop_x2]
        
        adjusted_corners = source_corners.copy()
        adjusted_corners[:, 0] -= crop_x1
        adjusted_corners[:, 1] -= crop_y1
        
        return cropped_image, adjusted_corners
    
    def get_stored_homography(self) -> Optional[np.ndarray]:
        """Get the currently stored homography matrix"""
        return self._homography_matrix

    def reset(self):
        """Reset the stored homography matrix"""
        self._homography_matrix = None
