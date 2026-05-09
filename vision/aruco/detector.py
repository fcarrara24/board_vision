import cv2
import numpy as np
from typing import List, Tuple, Optional
from dataclasses import dataclass

@dataclass
class MarkerInfo:
    """Information about a detected ArUco marker"""
    id: int
    corners: np.ndarray  # 4x2 array of corner coordinates
    center: Tuple[float, float]

class ArucoDetector:
    """ArUco marker detector for board localization"""
    
    def __init__(self, marker_ids: List[int] = [0, 1, 2, 3], 
                 dictionary_name: str = cv2.aruco.DICT_4X4_50):
        self.marker_ids = set(marker_ids)
        self.dictionary = cv2.aruco.getPredefinedDictionary(dictionary_name)
        self.parameters = self._setup_detection_parameters()
        
    def detect_markers(self, image: np.ndarray) -> Tuple[List[MarkerInfo], np.ndarray]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, self.dictionary, parameters=self.parameters
        )
        
        detected_markers = self._process_detected_markers(corners, ids)
        annotated_image = self._create_annotated_image(image, corners, ids, detected_markers)
        
        return detected_markers, annotated_image
    
    def _setup_detection_parameters(self) -> cv2.aruco.DetectorParameters:
        """Setup optimized detection parameters"""
        params = cv2.aruco.DetectorParameters()
        params.adaptiveThreshWinSizeMin = 3
        params.adaptiveThreshWinSizeMax = 23
        params.adaptiveThreshWinSizeStep = 10
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        params.cornerRefinementWinSize = 5
        params.cornerRefinementMaxIterations = 30
        params.cornerRefinementMinAccuracy = 0.01
        return params
    
    def _process_detected_markers(self, corners, ids) -> List[MarkerInfo]:
        """Process detected markers and filter for expected IDs"""
        detected_markers = []
        
        if ids is not None:
            for i, marker_id in enumerate(ids.flatten()):
                if marker_id in self.marker_ids:
                    marker_corners = corners[i][0]
                    center = self._calculate_center(marker_corners)
                    
                    marker_info = MarkerInfo(
                        id=marker_id,
                        corners=marker_corners,
                        center=center
                    )
                    detected_markers.append(marker_info)
        
        return detected_markers
    
    def _create_annotated_image(self, image: np.ndarray, corners, ids, 
                               detected_markers: List[MarkerInfo]) -> np.ndarray:
        """Create annotated image with detected markers"""
        annotated_image = image.copy()
        
        if ids is not None:
            cv2.aruco.drawDetectedMarkers(annotated_image, corners, ids)
            
            for marker in detected_markers:
                center = (int(marker.center[0]), int(marker.center[1]))
                cv2.circle(annotated_image, center, 5, (0, 255, 0), -1)
                cv2.putText(annotated_image, f"ID:{marker.id}", 
                           (center[0] + 10, center[1]), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return annotated_image
    
    def _calculate_center(self, corners: np.ndarray) -> Tuple[float, float]:
        """Calculate the center point of marker corners"""
        return tuple(np.mean(corners, axis=0))
    
    def get_ordered_corners(self, markers: List[MarkerInfo]) -> Optional[np.ndarray]:
        """
        Get corners in consistent order: top-left, top-right, bottom-left, bottom-right
        
        Args:
            markers: List of detected markers
            
        Returns:
            4x2 array of ordered corners or None if not enough markers
        """
        if len(markers) < 4:
            return None
            
        # Create mapping from ID to marker
        marker_dict = {marker.id: marker for marker in markers}
        
        # Expected corner order (can be adjusted based on actual board layout)
        # Assuming: 0=top-left, 1=top-right, 2=bottom-left, 3=bottom-right
        corner_order = [0, 1, 2, 3]
        
        ordered_corners = []
        for marker_id in corner_order:
            if marker_id not in marker_dict:
                return None
            
            # Use the top-left corner of each marker as the board corner
            # This assumes markers are placed at the corners of the board
            marker_corners = marker_dict[marker_id].corners
            
            # For top-left markers, use top-left corner
            # For top-right markers, use top-right corner
            # For bottom-left markers, use bottom-left corner  
            # For bottom-right markers, use bottom-right corner
            
            if marker_id == 0:  # top-left
                corner = marker_corners[0]  # top-left
            elif marker_id == 1:  # top-right
                corner = marker_corners[1]  # top-right
            elif marker_id == 2:  # bottom-left
                corner = marker_corners[3]  # bottom-left
            elif marker_id == 3:  # bottom-right
                corner = marker_corners[2]  # bottom-right
            else:
                corner = marker_corners[0]  # fallback
                
            ordered_corners.append(corner)
        
        return np.array(ordered_corners, dtype=np.float32)
