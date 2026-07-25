import os
import shutil
from pathlib import Path
from collections import defaultdict
import random

def split_dataset_mac(source_dir, output_dir, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2, seed=42):
    """
    Split image dataset on MacBook with specific folder structure
    Source: project/split/ (contains disease folders)
    Output: project/dataset/ (with train/valid/test subfolders)
    
    Args:
        source_dir: Path to source dataset folder
        output_dir: Path to output directory
        train_ratio: Training set ratio (default 0.7 = 70%)
        val_ratio: Validation set ratio (default 0.15 = 15%)
        test_ratio: Test set ratio (default 0.15 = 15%)
        seed: Random seed for reproducibility
    """
    
    # Set random seed
    random.seed(seed)
    
    # Validate ratios
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.001, "Ratios must sum to 1.0"
    
    # Create output directories
    splits = ['train', 'valid', 'test']
    for split in splits:
        os.makedirs(os.path.join(output_dir, split), exist_ok=True)
    
    print("="*70)
    print("WHEAT DISEASE DATASET SPLIT (MACBOOK OPTIMIZED)")
    print("="*70)
    print(f"Source: {source_dir}")
    print(f"Output: {output_dir}")
    print(f"Split Ratio - Train: {train_ratio*100:.0f}%, Val: {val_ratio*100:.0f}%, Test: {test_ratio*100:.0f}%")
    print(f"Random Seed: {seed}\n")
    
    # Collect all images with their full paths and class labels
    all_images = defaultdict(list)
    
    # Walk through all directories
    for root, dirs, files in os.walk(source_dir):
        # Get relative path from source_dir
        rel_path = os.path.relpath(root, source_dir)
        
        # Skip the root directory itself
        if rel_path == '.':
            continue
        
        # Get the main class (first level folder)
        main_class = rel_path.split(os.sep)[0]
        
        # Find all image files
        images = [f for f in files 
                 if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.webp'))]
        
        # Store images with their full relative path
        for img in images:
            full_rel_path = os.path.join(rel_path, img)
            all_images[main_class].append(full_rel_path)
    
    if not all_images:
        print("❌ No images found in source directory!")
        return
    
    print(f"Found {len(all_images)} disease classes:\n")
    
    # Statistics
    total_train, total_val, total_test = 0, 0, 0
    
    # Process each main class
    for idx, (class_name, image_paths) in enumerate(sorted(all_images.items()), 1):
        
        # Shuffle images
        random.shuffle(image_paths)
        
        # Calculate split indices
        total = len(image_paths)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        # Split images
        train_images = image_paths[:train_end]
        val_images = image_paths[train_end:val_end]
        test_images = image_paths[val_end:]
        
        # Update totals
        total_train += len(train_images)
        total_val += len(val_images)
        total_test += len(test_images)
        
        # Print class info
        print(f"[{idx}/{len(all_images)}] {class_name:25s} | Total: {total:4d} | "
              f"Train: {len(train_images):4d} | Val: {len(val_images):3d} | Test: {len(test_images):3d}")
        
        # Copy images to respective directories
        for split, image_list in [('train', train_images), 
                                   ('valid', val_images), 
                                   ('test', test_images)]:
            
            for img_rel_path in image_list:
                # Source file
                src = os.path.join(source_dir, img_rel_path)
                
                # Destination file (preserve subfolder structure)
                dst = os.path.join(output_dir, split, img_rel_path)
                
                # Create destination directory if needed
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                
                # Copy file
                shutil.copy2(src, dst)
    
    # Print summary
    total_images = total_train + total_val + total_test
    print("\n" + "="*70)
    print("SPLIT SUMMARY")
    print("="*70)
    print(f"Train:      {total_train:5d} images ({total_train/total_images*100:.1f}%)")
    print(f"Validation: {total_val:5d} images ({total_val/total_images*100:.1f}%)")
    print(f"Test:       {total_test:5d} images ({total_test/total_images*100:.1f}%)")
    print(f"Total:      {total_images:5d} images")
    print("="*70)
    print("\n✅ Dataset split completed successfully!")
    print(f"\nOutput structure preserved with subfolders:")
    print(f"  {output_dir}/")
    print(f"  ├── train/")
    print(f"  ├── valid/")
    print(f"  └── test/")


# ============================================================================
# USAGE - MACBOOK SPECIFIC PATHS
# ============================================================================

# Source folder: project/split/
SOURCE_DATASET = "/Users/inderjot1131/Desktop/wheat_Disease_Prediction/split"

# Output folder: project/dataset/
OUTPUT_DATASET = "/Users/inderjot1131/Desktop/wheat_Disease_Prediction/dataset"

# Run the split
split_dataset_mac(
    source_dir=SOURCE_DATASET,
    output_dir=OUTPUT_DATASET,
    train_ratio=0.7,   # 70% for training
    val_ratio=0.15,    # 15% for validation
    test_ratio=0.15,   # 15% for testing
    seed=42            # Random seed for reproducibility
)