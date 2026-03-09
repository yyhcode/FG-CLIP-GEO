"""
GeoText-1652 Dataset Loader for FG-CLIP Evaluation

This module provides dataset classes for loading and processing GeoText-1652 data
for evaluation with FG-CLIP models.

Author: Adapted for FG-CLIP framework
Date: 2025-01
"""

import json
import os
from PIL import Image
from torch.utils.data import Dataset
import torch


class GeoTextEvalDataset(Dataset):
    """
    GeoText-1652 evaluation dataset for FG-CLIP.
    
    Handles the GeoText-1652 data format with image-text-bbox triplets
    and building_id grouping for Recall@K calculation.
    """
    
    def __init__(self, ann_file, image_root, max_words=50):
        """
        Args:
            ann_file: Path to GeoText JSON annotation file
            image_root: Root directory containing images
            max_words: Maximum number of words for text (not used in FG-CLIP, kept for compatibility)
        """
        print(f"Loading GeoText dataset from: {ann_file}")
        self.ann = json.load(open(ann_file, 'r'))
        self.image_root = image_root
        self.max_words = max_words
        
        # Initialize data structures
        self.text = []  # All text descriptions
        self.image = []  # All image paths
        self.txt2img = {}  # Text index -> Image index mapping
        self.img2txt = {}  # Image index -> Text indices mapping
        self.img2building = {}  # Image index -> Building ID mapping
        
        self._build_mappings()
        
        print(f"Dataset loaded: {len(self.image)} images, {len(self.text)} texts")
        print(f"Building IDs: {len(set(self.img2building.values()))}")
    
    def _build_mappings(self):
        """Build index mappings for evaluation."""
        txt_id = 0
        building_id_counter = 0
        prev_building = None
        
        for img_id, ann in enumerate(self.ann):
            # Extract building_id from image_id (first 4 characters)
            current_building = ann["image_id"][:4]
            
            # Assign building_id counter
            if prev_building is None:
                prev_building = current_building
                
            if current_building != prev_building:
                building_id_counter += 1
                prev_building = current_building
            
            # Store image path
            self.image.append(ann['image'])
            self.img2txt[img_id] = []
            self.img2building[img_id] = building_id_counter
            
            # Process captions (global description)
            if isinstance(ann['caption'], list):
                captions = ann['caption']
            else:
                captions = [ann['caption']]
            
            for caption in captions:
                self.text.append(caption)
                self.img2txt[img_id].append(txt_id)
                self.txt2img[txt_id] = img_id
                txt_id += 1
            
            # Process sentences (region-level descriptions) if available
            if 'sentences' in ann and ann['sentences']:
                for sentence in ann['sentences']:
                    if sentence and sentence.strip():  # Skip empty sentences
                        self.text.append(sentence)
                        self.img2txt[img_id].append(txt_id)
                        self.txt2img[txt_id] = img_id
                        txt_id += 1
    
    def __len__(self):
        return len(self.image)
    
    def __getitem__(self, index):
        """
        Returns:
            image: PIL Image
            index: Image index
        """
        image_path = os.path.join(self.image_root, self.ann[index]['image'])
        
        # Handle potential path issues
        if not os.path.exists(image_path):
            # Try alternative path format
            alt_path = os.path.join(self.image_root, self.ann[index]['image'].replace('test/', ''))
            if os.path.exists(alt_path):
                image_path = alt_path
            else:
                raise FileNotFoundError(f"Image not found: {image_path}")
        
        image = Image.open(image_path).convert('RGB')
        
        return image, index


class GeoTextTextDataset(Dataset):
    """
    Text-only dataset for efficient text encoding in GeoText evaluation.
    """
    
    def __init__(self, texts):
        """
        Args:
            texts: List of text strings
        """
        self.texts = texts
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, index):
        return self.texts[index]


def create_geotext_dataset(test_file, image_root):
    """
    Factory function to create GeoText evaluation dataset.
    
    Args:
        test_file: Path to test JSON file
        image_root: Root directory for images
    
    Returns:
        GeoTextEvalDataset instance
    """
    return GeoTextEvalDataset(test_file, image_root)


if __name__ == "__main__":
    # Test dataset loading
    test_file = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json"
    image_root = "/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images"
    
    dataset = create_geotext_dataset(test_file, image_root)
    print(f"\nDataset Statistics:")
    print(f"  Total images: {len(dataset.image)}")
    print(f"  Total texts: {len(dataset.text)}")
    print(f"  Unique buildings: {len(set(dataset.img2building.values()))}")
    print(f"\nSample image-text mapping:")
    print(f"  Image 0 -> Texts: {dataset.img2txt[0]}")
    print(f"  Text 0 -> Image: {dataset.txt2img[0]}")
    print(f"  Image 0 -> Building: {dataset.img2building[0]}")


