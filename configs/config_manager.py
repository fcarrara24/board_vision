import yaml
import os
from typing import Dict, Any, Optional
import logging

class ConfigManager:
    """Configuration manager for the board vision system"""
    
    def __init__(self, config_path: str = "configs/config.yaml"):
        """
        Initialize configuration manager
        
        Args:
            config_path: Path to the configuration file
        """
        self.config_path = config_path
        self.config = self._load_config()
        
    def _load_config(self) -> Dict[str, Any]:
        """Load configuration from YAML file"""
        try:
            with open(self.config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except FileNotFoundError:
            logging.warning(f"Config file not found: {self.config_path}, using defaults")
            return self._get_default_config()
        except yaml.YAMLError as e:
            logging.error(f"Error parsing config file: {e}, using defaults")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "board": {
                "width": 800,
                "height": 300,
                "output_format": "BGR"
            },
            "grid": {
                "rows": 3,
                "cols": 8,
                "central_crop_ratio": 0.4
            },
            "aruco": {
                "dictionary": "DICT_4X4_50",
                "marker_ids": [0, 1, 2, 3],
                "adaptive_thresh_win_size_min": 3,
                "adaptive_thresh_win_size_max": 23,
                "adaptive_thresh_win_size_step": 10,
                "corner_refinement_method": "CORNER_REFINE_SUBPIX",
                "corner_refinement_win_size": 5,
                "corner_refinement_max_iterations": 30,
                "corner_refinement_min_accuracy": 0.01
            },
            "homography": {
                "method": "RANSAC",
                "ransac_reproj_threshold": 5.0,
                "border_mode": "BORDER_CONSTANT",
                "border_value": [255, 255, 255],
                "padding_ratio": 0.05
            },
            "color_classifier": {
                "supported_colors": ["empty", "red", "blue", "green", "yellow", "purple", "dark_gray"],
                "min_confidence_threshold": 0.15
            },
            "debug": {
                "enabled": False,
                "output_dir": "debug",
                "save_cell_crops": True,
                "save_intermediate_images": True,
                "image_format": "jpg",
                "image_quality": 95
            },
            "api": {
                "host": "0.0.0.0",
                "port": 8000,
                "debug_mode": False,
                "max_file_size": 10485760,
                "allowed_extensions": [".jpg", ".jpeg", ".png", ".bmp"]
            },
            "dataset": {
                "base_dir": "dataset",
                "raw_images_dir": "raw_images",
                "processed_images_dir": "processed_images",
                "auto_process_on_collect": True,
                "validate_processed_images": True,
                "auto_classify_for_labeling": True,
                "preview_samples_per_class": 5
            },
            "logging": {
                "level": "INFO",
                "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                "file": "board_vision.log",
                "max_file_size": 10485760,
                "backup_count": 5
            },
            "performance": {
                "resize_large_images": True,
                "max_image_dimension": 2048,
                "enable_parallel_processing": False,
                "max_workers": 4,
                "clear_cache_after_processing": True
            },
            "validation": {
                "min_markers_required": 4,
                "max_reprojection_error": 10.0,
                "min_image_width": 100,
                "min_image_height": 100,
                "max_aspect_ratio": 5.0,
                "min_color_confidence": 0.1,
                "validate_color_ranges": True
            }
        }
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value using dot notation
        
        Args:
            key: Configuration key (e.g., 'board.width')
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value using dot notation
        
        Args:
            key: Configuration key (e.g., 'board.width')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        # Navigate to the parent of the target key
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        # Set the value
        config[keys[-1]] = value
    
    def save(self, path: Optional[str] = None) -> None:
        """
        Save configuration to YAML file
        
        Args:
            path: Path to save configuration (uses config_path if None)
        """
        save_path = path or self.config_path
        
        try:
            with open(save_path, 'w') as file:
                yaml.dump(self.config, file, default_flow_style=False, indent=2)
            logging.info(f"Configuration saved to: {save_path}")
        except Exception as e:
            logging.error(f"Error saving configuration: {e}")
    
    def reload(self) -> None:
        """Reload configuration from file"""
        self.config = self._load_config()
        logging.info("Configuration reloaded")
    
    def get_board_config(self) -> Dict[str, Any]:
        """Get board configuration"""
        return self.get('board', {})
    
    def get_grid_config(self) -> Dict[str, Any]:
        """Get grid configuration"""
        return self.get('grid', {})
    
    def get_aruco_config(self) -> Dict[str, Any]:
        """Get ArUco configuration"""
        return self.get('aruco', {})
    
    def get_homography_config(self) -> Dict[str, Any]:
        """Get homography configuration"""
        return self.get('homography', {})
    
    def get_color_classifier_config(self) -> Dict[str, Any]:
        """Get color classifier configuration"""
        return self.get('color_classifier', {})
    
    def get_debug_config(self) -> Dict[str, Any]:
        """Get debug configuration"""
        return self.get('debug', {})
    
    def get_api_config(self) -> Dict[str, Any]:
        """Get API configuration"""
        return self.get('api', {})
    
    def get_dataset_config(self) -> Dict[str, Any]:
        """Get dataset configuration"""
        return self.get('dataset', {})
    
    def get_logging_config(self) -> Dict[str, Any]:
        """Get logging configuration"""
        return self.get('logging', {})
    
    def get_performance_config(self) -> Dict[str, Any]:
        """Get performance configuration"""
        return self.get('performance', {})
    
    def get_validation_config(self) -> Dict[str, Any]:
        """Get validation configuration"""
        return self.get('validation', {})
    
    def is_debug_enabled(self) -> bool:
        """Check if debug mode is enabled"""
        return self.get('debug.enabled', False)
    
    def get_supported_colors(self) -> list:
        """Get list of supported colors"""
        return self.get('color_classifier.supported_colors', [])
    
    def get_aruco_marker_ids(self) -> list:
        """Get list of expected ArUco marker IDs"""
        return self.get('aruco.marker_ids', [0, 1, 2, 3])
    
    def get_board_dimensions(self) -> tuple:
        """Get board dimensions (width, height)"""
        width = self.get('board.width', 800)
        height = self.get('board.height', 300)
        return width, height
    
    def get_grid_dimensions(self) -> tuple:
        """Get grid dimensions (rows, cols)"""
        rows = self.get('grid.rows', 3)
        cols = self.get('grid.cols', 8)
        return rows, cols
    
    def setup_logging(self) -> None:
        """Setup logging based on configuration"""
        log_config = self.get_logging_config()
        
        level = getattr(logging, log_config.get('level', 'INFO').upper())
        format_str = log_config.get('format', '%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        log_file = log_config.get('file', 'board_vision.log')
        
        # Configure logging
        logging.basicConfig(
            level=level,
            format=format_str,
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        # Set up rotating file handler if specified
        max_size = log_config.get('max_file_size', 10485760)
        backup_count = log_config.get('backup_count', 5)
        
        if max_size and backup_count:
            from logging.handlers import RotatingFileHandler
            
            file_handler = RotatingFileHandler(
                log_file,
                maxBytes=max_size,
                backupCount=backup_count
            )
            file_handler.setFormatter(logging.Formatter(format_str))
            
            # Replace file handler in root logger
            root_logger = logging.getLogger()
            for handler in root_logger.handlers[:]:
                if isinstance(handler, logging.FileHandler) and not isinstance(handler, RotatingFileHandler):
                    root_logger.removeHandler(handler)
            root_logger.addHandler(file_handler)
    
    def validate_config(self) -> bool:
        """
        Validate configuration values
        
        Returns:
            True if configuration is valid, False otherwise
        """
        try:
            # Validate board dimensions
            board_width = self.get('board.width')
            board_height = self.get('board.height')
            if not isinstance(board_width, int) or not isinstance(board_height, int):
                logging.error("Board dimensions must be integers")
                return False
            if board_width <= 0 or board_height <= 0:
                logging.error("Board dimensions must be positive")
                return False
            
            # Validate grid dimensions
            grid_rows = self.get('grid.rows')
            grid_cols = self.get('grid.cols')
            if not isinstance(grid_rows, int) or not isinstance(grid_cols, int):
                logging.error("Grid dimensions must be integers")
                return False
            if grid_rows <= 0 or grid_cols <= 0:
                logging.error("Grid dimensions must be positive")
                return False
            
            # Validate ArUco marker IDs
            marker_ids = self.get('aruco.marker_ids')
            if not isinstance(marker_ids, list) or len(marker_ids) != 4:
                logging.error("ArUco marker IDs must be a list of 4 integers")
                return False
            
            # Validate supported colors
            supported_colors = self.get('color_classifier.supported_colors')
            if not isinstance(supported_colors, list) or len(supported_colors) == 0:
                logging.error("Supported colors must be a non-empty list")
                return False
            
            logging.info("Configuration validation passed")
            return True
            
        except Exception as e:
            logging.error(f"Configuration validation failed: {e}")
            return False
