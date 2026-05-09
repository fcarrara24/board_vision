import cv2
import numpy as np
import os
from typing import List, Dict, Tuple, Optional
from ..grid.extractor import GridExtractor
from ..classifier.color_classifier import ColorClassifier

class DatasetLabeler:
    """Interactive tool for semi-automatic dataset labeling"""
    
    def __init__(self, dataset_dir: str = "dataset"):
        """
        Initialize dataset labeler
        
        Args:
            dataset_dir: Directory to store the dataset
        """
        self.dataset_dir = dataset_dir
        self.grid_extractor = GridExtractor()
        self.color_classifier = ColorClassifier()
        self.color_classes = ["empty", "red", "blue", "green", "yellow", "purple", "dark_gray"]
        
        # Create dataset directories
        self._create_dataset_dirs()
        
        # Mouse callback variables
        self.current_cell = None
        self.cell_labels = {}
        self.display_image = None
        
    def _create_dataset_dirs(self):
        """Create directories for each color class"""
        os.makedirs(self.dataset_dir, exist_ok=True)
        for color_class in self.color_classes:
            os.makedirs(os.path.join(self.dataset_dir, color_class), exist_ok=True)
    
    def label_board_image(self, warped_image: np.ndarray) -> Dict[str, List[str]]:
        """
        Interactive labeling of a warped board image
        
        Args:
            warped_image: Bird-eye view of the board
            
        Returns:
            Dictionary mapping color classes to list of saved file paths
        """
        # Extract cells
        cells = self.grid_extractor.extract_cells(warped_image)
        
        # Initialize labels with automatic classification
        for i, cell in enumerate(cells):
            auto_label = self.color_classifier.classify_cell(cell.center_crop)
            self.cell_labels[i] = auto_label
        
        # Create interactive display
        self._create_interactive_display(warped_image, cells)
        
        # Save labeled cells
        saved_files = self._save_labeled_cells(cells)
        
        return saved_files
    
    def _create_interactive_display(self, warped_image: np.ndarray, cells):
        """Create interactive display for labeling"""
        # Create display image with grid
        self.display_image = warped_image.copy()
        self._update_display(cells)
        
        # Set up mouse callback
        cv2.namedWindow("Dataset Labeler", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Dataset Labeler", self._mouse_callback, cells)
        
        # Instructions
        print("\n=== Dataset Labeler Instructions ===")
        print("Left Click: Select cell")
        print("Number Keys (1-7): Assign color")
        print("  1=empty, 2=red, 3=blue, 4=green, 5=yellow, 6=purple, 7=dark_gray")
        print("S: Save and continue")
        print("Q: Quit without saving")
        print("================================\n")
        
        # Main loop
        while True:
            cv2.imshow("Dataset Labeler", self.display_image)
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                print("Quitting without saving...")
                break
            elif key == ord('s'):
                print("Saving labels...")
                break
            elif key >= ord('1') and key <= ord('7'):
                # Assign color to selected cell
                color_index = key - ord('1')
                if self.current_cell is not None and color_index < len(self.color_classes):
                    self.cell_labels[self.current_cell] = self.color_classes[color_index]
                    self._update_display(cells)
                    print(f"Cell {self.current_cell} labeled as {self.color_classes[color_index]}")
        
        cv2.destroyAllWindows()
    
    def _mouse_callback(self, event, x, y, flags, param):
        """Mouse callback for cell selection"""
        cells = param
        
        if event == cv2.EVENT_LBUTTONDOWN:
            # Find which cell was clicked
            for i, cell in enumerate(cells):
                if (cell.x <= x <= cell.x + cell.width and 
                    cell.y <= y <= cell.y + cell.height):
                    self.current_cell = i
                    self._update_display(cells)
                    print(f"Selected cell {i} (row {cell.row}, col {cell.col})")
                    break
    
    def _update_display(self, cells):
        """Update the display image with current labels"""
        # Reset display image
        self.display_image = self.display_image.copy()
        
        # Color map for visualization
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
            if i in self.cell_labels:
                label = self.cell_labels[i]
                color = color_map.get(label, (255, 255, 255))
                
                # Highlight selected cell
                thickness = 3 if i == self.current_cell else 2
                cv2.rectangle(
                    self.display_image,
                    (cell.x, cell.y),
                    (cell.x + cell.width, cell.y + cell.height),
                    color,
                    thickness
                )
                
                # Add label text
                cv2.putText(
                    self.display_image,
                    f"{i}:{label}",
                    (cell.x + 2, cell.y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1
                )
    
    def _save_labeled_cells(self, cells) -> Dict[str, List[str]]:
        """Save labeled cells to dataset directories"""
        saved_files = {}
        
        for i, cell in enumerate(cells):
            if i in self.cell_labels:
                label = self.cell_labels[i]
                
                # Generate filename
                filename = f"cell_{cell.row}_{cell.col}_{i}.jpg"
                filepath = os.path.join(self.dataset_dir, label, filename)
                
                # Save cell crop
                cv2.imwrite(filepath, cell.center_crop)
                
                # Track saved files
                if label not in saved_files:
                    saved_files[label] = []
                saved_files[label].append(filepath)
        
        return saved_files
    
    def batch_label_images(self, warped_images: List[np.ndarray], 
                          image_names: List[str] = None) -> Dict[str, List[str]]:
        """
        Batch label multiple warped board images
        
        Args:
            warped_images: List of warped board images
            image_names: Optional names for each image
            
        Returns:
            Dictionary mapping color classes to list of saved file paths
        """
        all_saved_files = {}
        
        for i, warped_image in enumerate(warped_images):
            print(f"\nLabeling image {i+1}/{len(warped_images)}")
            if image_names and i < len(image_names):
                print(f"Image: {image_names[i]}")
            
            saved_files = self.label_board_image(warped_image)
            
            # Merge with existing files
            for color_class, files in saved_files.items():
                if color_class not in all_saved_files:
                    all_saved_files[color_class] = []
                all_saved_files[color_class].extend(files)
        
        return all_saved_files
    
    def get_dataset_statistics(self) -> Dict[str, int]:
        """
        Get statistics about the current dataset
        
        Returns:
            Dictionary with count of samples per class
        """
        stats = {}
        
        for color_class in self.color_classes:
            class_dir = os.path.join(self.dataset_dir, color_class)
            if os.path.exists(class_dir):
                files = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                stats[color_class] = len(files)
            else:
                stats[color_class] = 0
        
        return stats
    
    def visualize_dataset(self, samples_per_class: int = 5):
        """
        Visualize samples from the dataset
        
        Args:
            samples_per_class: Number of samples to show per class
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(len(self.color_classes), samples_per_class, 
                                figsize=(15, 10))
        if len(self.color_classes) == 1:
            axes = axes.reshape(1, -1)
        if samples_per_class == 1:
            axes = axes.reshape(-1, 1)
        
        for row, color_class in enumerate(self.color_classes):
            class_dir = os.path.join(self.dataset_dir, color_class)
            
            if os.path.exists(class_dir):
                files = [f for f in os.listdir(class_dir) if f.endswith(('.jpg', '.png', '.jpeg'))]
                files = files[:samples_per_class]
                
                for col, filename in enumerate(files):
                    if col < samples_per_class:
                        filepath = os.path.join(class_dir, filename)
                        image = cv2.imread(filepath)
                        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                        
                        axes[row, col].imshow(image_rgb)
                        axes[row, col].set_title(f"{color_class}\n{filename}")
                        axes[row, col].axis('off')
            
            # Set row label
            axes[row, 0].set_ylabel(color_class, fontsize=12, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
