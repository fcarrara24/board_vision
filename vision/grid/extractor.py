import cv2
import numpy as np
from typing import List, Tuple
from dataclasses import dataclass

@dataclass
class CellInfo:
    """Information about a grid cell"""
    row: int
    col: int
    x: int
    y: int
    width: int
    height: int
    center_crop: np.ndarray

class GridExtractor:
    """Extracts grid cells from the warped board image"""
    
    def __init__(self, grid_rows: int = 3, grid_cols: int = 8, 
                 central_crop_ratio: float = 0.4):
        """
        Initialize grid extractor
        
        Args:
            grid_rows: Number of rows in the grid
            grid_cols: Number of columns in the grid
            central_crop_ratio: Ratio for central crop (0.4 = 40% of cell size)
        """
        self.grid_rows = grid_rows
        self.grid_cols = grid_cols
        self.central_crop_ratio = central_crop_ratio
        
    def extract_cells(self, warped_image: np.ndarray) -> List[CellInfo]:
        """
        Extract all cells from the warped board image
        
        Args:
            warped_image: Bird-eye view of the board
            
        Returns:
            List of CellInfo objects containing cell data
        """
        height, width = warped_image.shape[:2]
        
        cell_width = width // self.grid_cols
        cell_height = height // self.grid_rows
        
        cells = []
        
        for row in range(self.grid_rows):
            for col in range(self.grid_cols):
                # Calculate cell boundaries
                x = col * cell_width
                y = row * cell_height
                
                # Extract full cell
                cell_image = warped_image[y:y+cell_height, x:x+cell_width]
                
                # Extract central crop for color classification
                central_crop = self._extract_central_crop(cell_image)
                
                cell_info = CellInfo(
                    row=row,
                    col=col,
                    x=x,
                    y=y,
                    width=cell_width,
                    height=cell_height,
                    center_crop=central_crop
                )
                
                cells.append(cell_info)
        
        return cells
    
    def _extract_central_crop(self, cell_image: np.ndarray) -> np.ndarray:
        """
        Extract central portion of a cell for color classification
        
        Args:
            cell_image: Full cell image
            
        Returns:
            Central cropped image
        """
        height, width = cell_image.shape[:2]
        
        # Calculate central crop dimensions
        crop_width = int(width * self.central_crop_ratio)
        crop_height = int(height * self.central_crop_ratio)
        
        # Ensure minimum size
        crop_width = max(crop_width, 10)
        crop_height = max(crop_height, 10)
        
        # Calculate crop coordinates (centered)
        start_x = (width - crop_width) // 2
        start_y = (height - crop_height) // 2
        
        # Extract central crop
        central_crop = cell_image[
            start_y:start_y + crop_height,
            start_x:start_x + crop_width
        ]
        
        return central_crop
    
    def draw_grid_overlay(self, image: np.ndarray, 
                         cells: List[CellInfo],
                         labels: List[str] = None) -> np.ndarray:
        """
        Draw grid overlay on the image
        
        Args:
            image: Input image
            cells: List of cell information
            labels: Optional labels for each cell
            
        Returns:
            Image with grid overlay
        """
        overlay_image = image.copy()
        
        for i, cell in enumerate(cells):
            # Draw cell rectangle
            cv2.rectangle(
                overlay_image,
                (cell.x, cell.y),
                (cell.x + cell.width, cell.y + cell.height),
                (0, 255, 0),  # Green color
                2
            )
            
            # Draw central crop rectangle
            crop_size = min(cell.width, cell.height) * self.central_crop_ratio
            crop_x = cell.x + (cell.width - crop_size) // 2
            crop_y = cell.y + (cell.height - crop_size) // 2
            
            cv2.rectangle(
                overlay_image,
                (int(crop_x), int(crop_y)),
                (int(crop_x + crop_size), int(crop_y + crop_size)),
                (255, 0, 0),  # Blue color
                1
            )
            
            # Add cell label if provided
            if labels and i < len(labels):
                label = labels[i]
                cv2.putText(
                    overlay_image,
                    label,
                    (cell.x + 5, cell.y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),  # Red color
                    1
                )
        
        return overlay_image
    
    def get_cell_coordinates(self, row: int, col: int, 
                           image_width: int, image_height: int) -> Tuple[int, int, int, int]:
        """
        Get pixel coordinates for a specific cell
        
        Args:
            row: Row index (0-based)
            col: Column index (0-based)
            image_width: Width of the warped image
            image_height: Height of the warped image
            
        Returns:
            Tuple of (x, y, width, height)
        """
        if row < 0 or row >= self.grid_rows or col < 0 or col >= self.grid_cols:
            raise ValueError(f"Invalid cell coordinates: ({row}, {col})")
        
        cell_width = image_width // self.grid_cols
        cell_height = image_height // self.grid_rows
        
        x = col * cell_width
        y = row * cell_height
        
        return x, y, cell_width, cell_height
    
    def cells_to_matrix(self, cells: List[CellInfo], 
                       classifications: List[str]) -> List[List[str]]:
        """
        Convert cell classifications to a 2D matrix
        
        Args:
            cells: List of cell information
            classifications: Classification result for each cell
            
        Returns:
            2D matrix (rows x cols) of classifications
        """
        if len(cells) != len(classifications):
            raise ValueError("Number of cells must match number of classifications")
        
        # Initialize empty matrix
        matrix = [["" for _ in range(self.grid_cols)] for _ in range(self.grid_rows)]
        
        # Fill matrix with classifications
        for i, cell in enumerate(cells):
            matrix[cell.row][cell.col] = classifications[i]
        
        return matrix
