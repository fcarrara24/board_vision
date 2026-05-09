#!/usr/bin/env python3
"""
Board Vision System - Main Entry Point

Computer Vision system for detecting colored cubes on a 3x8 board using ArUco markers.
"""

import argparse
import sys
import os
import cv2
import json
import logging
from pathlib import Path

# Add project root to Python path
BASE_DIR = Path(__file__).parent
sys.path.insert(0, str(BASE_DIR))

from configs.config_manager import ConfigManager
from vision.aruco.detector import ArucoDetector
from vision.homography.transformer import HomographyTransformer
from vision.grid.extractor import GridExtractor
from vision.classifier.color_classifier import ColorClassifier
from vision.debug.visualizer import DebugVisualizer
from vision.dataset_tools.collector import DatasetCollector
from vision.dataset_tools.labeler import DatasetLabeler
from api.main import app, BoardProcessor

def setup_logging(config_manager: ConfigManager):
    """Setup logging configuration"""
    config_manager.setup_logging()
    logger = logging.getLogger(__name__)
    logger.info("Logging initialized")
    return logger

def process_single_image(image_path: str, config_manager: ConfigManager, 
                       enable_debug: bool = False) -> dict:
    """
    Process a single image and return results
    
    Args:
        image_path: Path to input image
        config_manager: Configuration manager
        enable_debug: Enable debug output
        
    Returns:
        Processing results dictionary
    """
    logger = logging.getLogger(__name__)
    
    # Initialize components
    aruco_detector = ArucoDetector(
        marker_ids=config_manager.get_aruco_marker_ids()
    )
    
    board_width, board_height = config_manager.get_board_dimensions()
    homography_transformer = HomographyTransformer(
        output_width=board_width,
        output_height=board_height
    )
    
    grid_rows, grid_cols = config_manager.get_grid_dimensions()
    central_crop_ratio = config_manager.get('grid.central_crop_ratio', 0.4)
    grid_extractor = GridExtractor(
        grid_rows=grid_rows,
        grid_cols=grid_cols,
        central_crop_ratio=central_crop_ratio
    )
    
    color_classifier = ColorClassifier()
    
    debug_visualizer = DebugVisualizer(
        debug_dir=config_manager.get('debug.output_dir', 'debug')
    ) if enable_debug else None
    
    # Load image
    if not os.path.exists(image_path):
        return {
            "success": False,
            "message": f"Image file not found: {image_path}"
        }
    
    image = cv2.imread(image_path)
    if image is None:
        return {
            "success": False,
            "message": f"Failed to load image: {image_path}"
        }
    
    logger.info(f"Processing image: {image_path}")
    
    try:
        # Step 1: Detect ArUco markers
        markers, annotated_image = aruco_detector.detect_markers(image)
        logger.info(f"Detected {len(markers)} ArUco markers")
        
        if len(markers) < 4:
            error_msg = f"Insufficient markers detected: {len(markers)}/4"
            logger.error(error_msg)
            return {
                "success": False,
                "message": error_msg
            }
        
        if debug_visualizer:
            debug_visualizer.save_detected_markers(image, markers)
        
        # Step 2: Estimate homography
        source_corners = aruco_detector.get_ordered_corners(markers)
        if source_corners is None:
            return {
                "success": False,
                "message": "Failed to get ordered corners from markers"
            }
        
        homography_matrix = homography_transformer.estimate_homography(source_corners)
        if homography_matrix is None:
            return {
                "success": False,
                "message": "Failed to estimate homography"
            }
        
        # Step 3: Apply bird-eye transformation
        warped_image = homography_transformer.transform_image(image, homography_matrix)
        logger.info("Applied bird-eye transformation")
        
        if debug_visualizer:
            debug_visualizer.save_warped_board(warped_image)
        
        # Step 4: Extract grid cells
        cells = grid_extractor.extract_cells(warped_image)
        logger.info(f"Extracted {len(cells)} grid cells")
        
        # Step 5: Classify cell colors
        cell_crops = [cell.center_crop for cell in cells]
        classifications = color_classifier.classify_cells(cell_crops)
        logger.info(f"Classified {len(classifications)} cells")
        
        # Step 6: Convert to matrix format
        grid_matrix = grid_extractor.cells_to_matrix(cells, classifications)
        
        # Step 7: Generate debug output
        if debug_visualizer:
            debug_visualizer.save_grid_overlay(warped_image, cells, classifications)
            debug_visualizer.save_classified_board(warped_image, cells, classifications)
            debug_visualizer.save_cell_crops(cells, classifications)
        
        logger.info("Image processing completed successfully")
        
        return {
            "success": True,
            "grid": grid_matrix,
            "message": "Successfully processed board",
            "num_cells": len(cells),
            "num_markers": len(markers)
        }
        
    except Exception as e:
        error_msg = f"Processing error: {str(e)}"
        logger.error(error_msg)
        return {
            "success": False,
            "message": error_msg
        }

def process_batch_images(input_dir: str, output_file: str, 
                        config_manager: ConfigManager, enable_debug: bool = False):
    """
    Process multiple images in a directory
    
    Args:
        input_dir: Directory containing input images
        output_file: JSON file to save results
        config_manager: Configuration manager
        enable_debug: Enable debug output
    """
    logger = logging.getLogger(__name__)
    
    if not os.path.exists(input_dir):
        logger.error(f"Input directory does not exist: {input_dir}")
        return
    
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_files = []
    
    for filename in os.listdir(input_dir):
        if any(filename.lower().endswith(ext) for ext in image_extensions):
            image_files.append(filename)
    
    if not image_files:
        logger.warning(f"No image files found in: {input_dir}")
        return
    
    logger.info(f"Found {len(image_files)} images to process")
    
    results = {}
    
    for i, filename in enumerate(image_files):
        image_path = os.path.join(input_dir, filename)
        logger.info(f"Processing {i+1}/{len(image_files)}: {filename}")
        
        result = process_single_image(image_path, config_manager, enable_debug)
        results[filename] = result
        
        if result["success"]:
            logger.info(f"✓ {filename}: SUCCESS")
        else:
            logger.error(f"✗ {filename}: {result['message']}")
    
    # Save results to JSON file
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to: {output_file}")

def run_api_server(config_manager: ConfigManager):
    """Run the FastAPI server"""
    import uvicorn
    
    api_config = config_manager.get_api_config()
    host = api_config.get('host', '0.0.0.0')
    port = api_config.get('port', 8000)
    debug_mode = api_config.get('debug_mode', False)
    
    logging.info(f"Starting API server on {host}:{port}")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        debug=debug_mode,
        log_level="info"
    )

def run_dataset_collection(source_dir: str, config_manager: ConfigManager):
    """Run dataset collection"""
    logger = logging.getLogger(__name__)
    
    dataset_config = config_manager.get_dataset_config()
    raw_images_dir = dataset_config.get('raw_images_dir', 'raw_images')
    processed_images_dir = dataset_config.get('processed_images_dir', 'processed_images')
    
    collector = DatasetCollector(raw_images_dir, processed_images_dir)
    
    # Collect images from source directory
    num_collected = collector.collect_from_directory(source_dir, copy_to_raw=True)
    logger.info(f"Collected {num_collected} images")
    
    # Process images
    results = collector.batch_process_directory()
    
    successful = sum(1 for success in results.values() if success)
    total = len(results)
    
    logger.info(f"Processing complete: {successful}/{total} images processed successfully")
    
    # Validate processed images
    validation_results = collector.validate_processed_images()
    logger.info(f"Validation results: {len(validation_results.get('valid', []))} valid, "
                f"{len(validation_results.get('invalid', []))} invalid, "
                f"{len(validation_results.get('warnings', []))} warnings")

def run_dataset_labeling(config_manager: ConfigManager):
    """Run interactive dataset labeling"""
    logger = logging.getLogger(__name__)
    
    dataset_config = config_manager.get_dataset_config()
    dataset_dir = dataset_config.get('base_dir', 'dataset')
    processed_images_dir = dataset_config.get('processed_images_dir', 'processed_images')
    
    labeler = DatasetLabeler(dataset_dir)
    
    if not os.path.exists(processed_images_dir):
        logger.error(f"Processed images directory does not exist: {processed_images_dir}")
        return
    
    # Get all processed images
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    processed_files = []
    
    for filename in os.listdir(processed_images_dir):
        if any(filename.lower().endswith(ext) for ext in image_extensions):
            processed_files.append(filename)
    
    if not processed_files:
        logger.warning(f"No processed images found in: {processed_images_dir}")
        return
    
    logger.info(f"Found {len(processed_files)} processed images for labeling")
    
    # Process each image
    for filename in processed_files:
        image_path = os.path.join(processed_images_dir, filename)
        logger.info(f"Labeling: {filename}")
        
        image = cv2.imread(image_path)
        if image is not None:
            saved_files = labeler.label_board_image(image)
            logger.info(f"Saved {sum(len(files) for files in saved_files.values())} cell images")
    
    # Show dataset statistics
    stats = labeler.get_dataset_statistics()
    logger.info(f"Dataset statistics: {stats}")

def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="Board Vision System")
    parser.add_argument("--config", default="configs/config.yaml", 
                       help="Path to configuration file")
    parser.add_argument("--debug", action="store_true", 
                       help="Enable debug output")
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Single image processing
    single_parser = subparsers.add_parser("process", help="Process a single image")
    single_parser.add_argument("image", help="Path to input image")
    single_parser.add_argument("--output", help="Path to save JSON results")
    
    # Batch processing
    batch_parser = subparsers.add_parser("batch", help="Process multiple images")
    batch_parser.add_argument("input_dir", help="Directory containing input images")
    batch_parser.add_argument("--output", default="results.json", 
                             help="Path to save JSON results")
    
    # API server
    api_parser = subparsers.add_parser("api", help="Run API server")
    
    # Dataset collection
    collect_parser = subparsers.add_parser("collect", help="Collect dataset")
    collect_parser.add_argument("source_dir", help="Source directory containing images")
    
    # Dataset labeling
    label_parser = subparsers.add_parser("label", help="Label dataset")
    
    args = parser.parse_args()
    
    # Load configuration
    config_manager = ConfigManager(args.config)
    
    # Validate configuration
    if not config_manager.validate_config():
        print("Configuration validation failed. Exiting.")
        sys.exit(1)
    
    # Setup logging
    logger = setup_logging(config_manager)
    
    # Handle commands
    if args.command == "process":
        result = process_single_image(args.image, config_manager, args.debug)
        print(json.dumps(result, indent=2))
        
        if args.output:
            with open(args.output, 'w') as f:
                json.dump(result, f, indent=2)
            logger.info(f"Results saved to: {args.output}")
    
    elif args.command == "batch":
        process_batch_images(args.input_dir, args.output, config_manager, args.debug)
    
    elif args.command == "api":
        run_api_server(config_manager)
    
    elif args.command == "collect":
        run_dataset_collection(args.source_dir, config_manager)
    
    elif args.command == "label":
        run_dataset_labeling(config_manager)
    
    else:
        parser.print_help()
        print("\nExamples:")
        print("  python main.py process image.jpg --debug")
        print("  python main.py batch images/ --output results.json")
        print("  python main.py api")
        print("  python main.py collect /path/to/photos")
        print("  python main.py label")

if __name__ == "__main__":
    main()
