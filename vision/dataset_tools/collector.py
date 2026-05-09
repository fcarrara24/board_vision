import cv2
import numpy as np
import os
from typing import List, Dict, Tuple, Optional
from ..aruco.detector import ArucoDetector
from ..homography.transformer import HomographyTransformer
from ..grid.extractor import GridExtractor

class DatasetCollector:
    """Tool for collecting and organizing dataset images"""
    
    def __init__(self, raw_images_dir: str = "raw_images", 
                 processed_dir: str = "processed_images"):
        """
        Initialize dataset collector
        
        Args:
            raw_images_dir: Directory for raw input images
            processed_dir: Directory for processed (warped) images
        """
        self.raw_images_dir = raw_images_dir
        self.processed_dir = processed_dir
        self.aruco_detector = ArucoDetector()
        self.homography_transformer = HomographyTransformer()
        self.grid_extractor = GridExtractor()
        
        # Create directories
        os.makedirs(self.raw_images_dir, exist_ok=True)
        os.makedirs(self.processed_dir, exist_ok=True)
    
    def process_raw_image(self, image_path: str, 
                         save_warped: bool = True) -> Tuple[Optional[np.ndarray], bool]:
        """
        Process a raw image to extract warped board
        
        Args:
            image_path: Path to raw image
            save_warped: Whether to save the warped image
            
        Returns:
            Tuple of (warped_image, success)
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            print(f"Failed to load image: {image_path}")
            return None, False
        
        # Detect ArUco markers
        markers, _ = self.aruco_detector.detect_markers(image)
        
        if len(markers) < 4:
            print(f"Insufficient markers detected ({len(markers)}), need 4")
            return None, False
        
        # Get ordered corners
        source_corners = self.aruco_detector.get_ordered_corners(markers)
        if source_corners is None:
            print("Failed to get ordered corners from markers")
            return None, False
        
        # Estimate homography
        homography_matrix = self.homography_transformer.estimate_homography(source_corners)
        if homography_matrix is None:
            print("Failed to estimate homography")
            return None, False
        
        # Apply transformation
        warped_image = self.homography_transformer.transform_image(image, homography_matrix)
        
        # Save warped image if requested
        if save_warped:
            filename = os.path.basename(image_path)
            name, ext = os.path.splitext(filename)
            warped_path = os.path.join(self.processed_dir, f"{name}_warped{ext}")
            cv2.imwrite(warped_path, warped_image)
            print(f"Saved warped image: {warped_path}")
        
        return warped_image, True
    
    def batch_process_directory(self, directory: str = None) -> Dict[str, bool]:
        """
        Process all images in a directory
        
        Args:
            directory: Directory to process (uses raw_images_dir if None)
            
        Returns:
            Dictionary mapping filenames to success status
        """
        if directory is None:
            directory = self.raw_images_dir
        
        if not os.path.exists(directory):
            print(f"Directory does not exist: {directory}")
            return {}
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for filename in os.listdir(directory):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_files.append(filename)
        
        print(f"Found {len(image_files)} images to process")
        
        results = {}
        
        for filename in image_files:
            image_path = os.path.join(directory, filename)
            print(f"Processing: {filename}")
            
            warped_image, success = self.process_raw_image(image_path)
            results[filename] = success
            
            if success:
                print(f"✓ Successfully processed {filename}")
            else:
                print(f"✗ Failed to process {filename}")
        
        return results
    
    def collect_from_directory(self, source_dir: str, 
                              copy_to_raw: bool = True) -> int:
        """
        Collect images from a source directory
        
        Args:
            source_dir: Source directory containing images
            copy_to_raw: Whether to copy images to raw_images_dir
            
        Returns:
            Number of images collected
        """
        if not os.path.exists(source_dir):
            print(f"Source directory does not exist: {source_dir}")
            return 0
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        image_files = []
        
        for filename in os.listdir(source_dir):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                image_files.append(filename)
        
        if not image_files:
            print("No image files found in source directory")
            return 0
        
        # Copy images if requested
        if copy_to_raw:
            import shutil
            
            for filename in image_files:
                source_path = os.path.join(source_dir, filename)
                dest_path = os.path.join(self.raw_images_dir, filename)
                
                # Avoid overwriting existing files
                counter = 1
                original_dest = dest_path
                while os.path.exists(dest_path):
                    name, ext = os.path.splitext(original_dest)
                    dest_path = f"{name}_{counter}{ext}"
                    counter += 1
                
                shutil.copy2(source_path, dest_path)
                print(f"Copied: {filename} -> {os.path.basename(dest_path)}")
        
        print(f"Collected {len(image_files)} images")
        return len(image_files)
    
    def validate_processed_images(self) -> Dict[str, List[str]]:
        """
        Validate processed images for quality
        
        Returns:
            Dictionary with validation results
        """
        if not os.path.exists(self.processed_dir):
            return {"error": ["Processed directory does not exist"]}
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        processed_files = []
        
        for filename in os.listdir(self.processed_dir):
            if any(filename.lower().endswith(ext) for ext in image_extensions):
                processed_files.append(filename)
        
        results = {
            "valid": [],
            "invalid": [],
            "warnings": []
        }
        
        for filename in processed_files:
            image_path = os.path.join(self.processed_dir, filename)
            image = cv2.imread(image_path)
            
            if image is None:
                results["invalid"].append(f"{filename}: Failed to load")
                continue
            
            # Check image dimensions
            height, width = image.shape[:2]
            expected_width, expected_height = 800, 300
            
            if width != expected_width or height != expected_height:
                results["warnings"].append(
                    f"{filename}: Unexpected dimensions {width}x{height}, expected {expected_width}x{expected_height}"
                )
            
            # Check for reasonable brightness
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            mean_brightness = np.mean(gray)
            
            if mean_brightness < 50:
                results["warnings"].append(f"{filename}: Very dark image (brightness: {mean_brightness:.1f})")
            elif mean_brightness > 200:
                results["warnings"].append(f"{filename}: Very bright image (brightness: {mean_brightness:.1f})")
            
            # If no major issues, consider valid
            results["valid"].append(filename)
        
        return results
    
    def create_collection_summary(self) -> Dict[str, int]:
        """
        Create a summary of the collected dataset
        
        Returns:
            Dictionary with collection statistics
        """
        summary = {}
        
        # Count raw images
        if os.path.exists(self.raw_images_dir):
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            raw_files = [f for f in os.listdir(self.raw_images_dir) 
                        if any(f.lower().endswith(ext) for ext in image_extensions)]
            summary["raw_images"] = len(raw_files)
        else:
            summary["raw_images"] = 0
        
        # Count processed images
        if os.path.exists(self.processed_dir):
            image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
            processed_files = [f for f in os.listdir(self.processed_dir) 
                              if any(f.lower().endswith(ext) for ext in image_extensions)]
            summary["processed_images"] = len(processed_files)
        else:
            summary["processed_images"] = 0
        
        # Calculate processing success rate
        if summary["raw_images"] > 0:
            summary["success_rate"] = (summary["processed_images"] / summary["raw_images"]) * 100
        else:
            summary["success_rate"] = 0
        
        return summary
    
    def preview_processed_images(self, max_images: int = 10):
        """
        Preview processed images in a grid layout
        
        Args:
            max_images: Maximum number of images to preview
        """
        if not os.path.exists(self.processed_dir):
            print("Processed directory does not exist")
            return
        
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        processed_files = [f for f in os.listdir(self.processed_dir) 
                           if any(f.lower().endswith(ext) for ext in image_extensions)]
        
        if not processed_files:
            print("No processed images found")
            return
        
        # Limit number of images
        processed_files = processed_files[:max_images]
        
        # Create grid layout
        cols = min(3, len(processed_files))
        rows = (len(processed_files) + cols - 1) // cols
        
        # Create display image
        cell_width, cell_height = 800, 300
        grid_width = cols * cell_width
        grid_height = rows * cell_height
        
        grid_image = np.ones((grid_height, grid_width, 3), dtype=np.uint8) * 255
        
        for i, filename in enumerate(processed_files):
            row = i // cols
            col = i % cols
            
            image_path = os.path.join(self.processed_dir, filename)
            image = cv2.imread(image_path)
            
            if image is not None:
                # Resize to fit cell
                image_resized = cv2.resize(image, (cell_width, cell_height))
                
                # Place in grid
                y_start = row * cell_height
                y_end = y_start + cell_height
                x_start = col * cell_width
                x_end = x_start + cell_width
                
                grid_image[y_start:y_end, x_start:x_end] = image_resized
                
                # Add filename
                cv2.putText(grid_image, filename[:20], 
                           (x_start + 5, y_start + 25),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        
        # Display
        cv2.imshow("Processed Images Preview", grid_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
