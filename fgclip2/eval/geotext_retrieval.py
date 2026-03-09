"""
GeoText-1652 Retrieval Evaluation for FG-CLIP

This script evaluates FG-CLIP models on the GeoText-1652 benchmark,
computing Recall@K metrics for both text-to-image and image-to-text retrieval.

Author: Adapted for FG-CLIP framework
Date: 2025-01
"""

import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from transformers import AutoImageProcessor, AutoTokenizer, AutoModel
from fgclip2.model.strcs.modeling_fgclip2 import Fgclip2Model
from torch.utils.data import DataLoader
from tqdm import tqdm
import os
import sys

# Import dataset
from fgclip2.eval.geotext_dataset import GeoTextEvalDataset


def determine_max_patches(image):
    """
    Determine max_num_patches based on image size for FG-CLIP.
    This ensures efficient processing while maintaining quality.
    """
    w, h = image.size
    max_val = (w // 16) * (h // 16)
    
    if max_val > 784:
        return 1024
    elif max_val > 576:
        return 784
    elif max_val > 256:
        return 576
    elif max_val > 128:
        return 256
    else:
        return 128


@torch.no_grad()
def extract_image_features(model, image_processor, dataset, device, args):
    """
    Extract image features from all images in the dataset.
    
    Args:
        model: FG-CLIP model
        image_processor: Image processor
        dataset: Dataset containing images
        device: torch device
        args: Command line arguments
    
    Returns:
        image_features: Tensor of shape [num_images, feature_dim]
    """
    model.eval()
    image_features = []
    
    print("Extracting image features...")
    batch_size = args.image_batch_size
    
    for i in tqdm(range(0, len(dataset), batch_size)):
        batch_features = []
        
        # Process batch
        for j in range(i, min(i + batch_size, len(dataset))):
            image, img_id = dataset[j]
            
            # Process image with dynamic patch selection
            max_patches = determine_max_patches(image)
            image_input = image_processor(
                images=image, 
                max_num_patches=max_patches, 
                return_tensors="pt"
            ).to(device)
            
            # Extract features
            img_feat = model.get_image_features(**image_input)
            img_feat = F.normalize(img_feat, p=2, dim=-1)
            batch_features.append(img_feat)
        
        # Concatenate batch
        if batch_features:
            batch_features = torch.cat(batch_features, dim=0)
            image_features.append(batch_features.cpu())
    
    image_features = torch.cat(image_features, dim=0)
    print(f"Image features shape: {image_features.shape}")
    
    return image_features


@torch.no_grad()
def extract_text_features(model, tokenizer, texts, device, args):
    """
    Extract text features from all text descriptions.
    
    Args:
        model: FG-CLIP model
        tokenizer: Text tokenizer
        texts: List of text strings
        device: torch device
        args: Command line arguments
    
    Returns:
        text_features: Tensor of shape [num_texts, feature_dim]
    """
    model.eval()
    text_features = []
    
    batch_size = args.text_batch_size
    num_texts = len(texts)
    
    print("Extracting text features...")
    for i in tqdm(range(0, num_texts, batch_size)):
        batch_texts = texts[i:min(num_texts, i + batch_size)]
        
        # Tokenize (lowercase for consistency with FG-CLIP training)
        batch_texts = [text.lower() for text in batch_texts]
        text_input = tokenizer(
            batch_texts, 
            padding="max_length", 
            max_length=args.max_length, 
            truncation=True, 
            return_tensors="pt"
        ).to(device)
        
        # Extract features
        # Use default walk_type for short captions, or 'long' for detailed descriptions
        txt_feat = model.get_text_features(**text_input, walk_type=args.walk_type)
        txt_feat = F.normalize(txt_feat, p=2, dim=-1)
        
        text_features.append(txt_feat.cpu())
    
    text_features = torch.cat(text_features, dim=0)
    print(f"Text features shape: {text_features.shape}")
    
    return text_features


def compute_similarity_matrix(image_features, text_features, device):
    """
    Compute similarity matrix between images and texts.
    
    Args:
        image_features: Tensor [num_images, dim]
        text_features: Tensor [num_texts, dim]
        device: torch device
    
    Returns:
        similarity_matrix: Tensor [num_images, num_texts]
    """
    print("Computing similarity matrix...")
    
    # Move to device for computation
    image_features = image_features.to(device)
    text_features = text_features.to(device)
    
    # Compute cosine similarity
    similarity = image_features @ text_features.T
    
    print(f"Similarity matrix shape: {similarity.shape}")
    return similarity.cpu().numpy()


def evaluate_recall(similarity_matrix, img2txt, txt2img, img2building, k_values=[1, 5, 10]):
    """
    Evaluate Recall@K metrics following GeoText-1652 protocol.
    
    The key difference from standard retrieval:
    - Matches are correct if they belong to the same building (not just same image)
    
    Args:
        similarity_matrix: [num_images, num_texts] similarity scores
        img2txt: Dict mapping image index to text indices
        txt2img: Dict mapping text index to image index
        img2building: Dict mapping image index to building ID
        k_values: List of K values for Recall@K
    
    Returns:
        results: Dict containing recall metrics
    """
    print("\nEvaluating Recall@K metrics...")
    
    num_images = similarity_matrix.shape[0]
    num_texts = similarity_matrix.shape[1]
    
    # ===== Image-to-Text Retrieval =====
    print("Computing Image-to-Text Recall...")
    i2t_ranks = np.zeros(num_images)
    
    for img_idx in tqdm(range(num_images)):
        # Get similarity scores for this image
        scores = similarity_matrix[img_idx]
        
        # Sort text indices by similarity (descending)
        sorted_txt_indices = np.argsort(scores)[::-1]
        
        # Map text indices to building IDs
        sorted_buildings = np.array([img2building[txt2img[txt_idx]] for txt_idx in sorted_txt_indices])
        
        # Find rank of the correct building
        target_building = img2building[img_idx]
        rank = np.where(sorted_buildings == target_building)[0][0]
        i2t_ranks[img_idx] = rank
    
    # Compute Recall@K for Image-to-Text
    i2t_recall = {}
    for k in k_values:
        recall = 100.0 * len(np.where(i2t_ranks < k)[0]) / len(i2t_ranks)
        i2t_recall[f'R@{k}'] = recall
        print(f"  Image-to-Text R@{k}: {recall:.2f}%")
    
    # ===== Text-to-Image Retrieval =====
    print("Computing Text-to-Image Recall...")
    t2i_ranks = np.zeros(num_texts)
    
    for txt_idx in tqdm(range(num_texts)):
        # Get similarity scores for this text
        scores = similarity_matrix[:, txt_idx]
        
        # Sort image indices by similarity (descending)
        sorted_img_indices = np.argsort(scores)[::-1]
        
        # Map image indices to building IDs
        sorted_buildings = np.array([img2building[img_idx] for img_idx in sorted_img_indices])
        
        # Find rank of the correct building
        target_building = img2building[txt2img[txt_idx]]
        rank = np.where(sorted_buildings == target_building)[0][0]
        t2i_ranks[txt_idx] = rank
    
    # Compute Recall@K for Text-to-Image
    t2i_recall = {}
    for k in k_values:
        recall = 100.0 * len(np.where(t2i_ranks < k)[0]) / len(t2i_ranks)
        t2i_recall[f'R@{k}'] = recall
        print(f"  Text-to-Image R@{k}: {recall:.2f}%")
    
    # Compute mean recalls
    i2t_mean = np.mean([i2t_recall[f'R@{k}'] for k in k_values])
    t2i_mean = np.mean([t2i_recall[f'R@{k}'] for k in k_values])
    overall_mean = (i2t_mean + t2i_mean) / 2
    
    results = {
        'image_to_text': i2t_recall,
        'text_to_image': t2i_recall,
        'i2t_mean': i2t_mean,
        't2i_mean': t2i_mean,
        'overall_mean': overall_mean
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate FG-CLIP on GeoText-1652')
    
    # Model arguments
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to FG-CLIP model')
    parser.add_argument('--model-base', type=str, default=None,
                        help='Base model path (if different from model-path)')
    
    # Data arguments
    parser.add_argument('--test-file', type=str, 
                        default='/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/test_24G_version.json',
                        help='Path to GeoText test JSON file')
    parser.add_argument('--image-root', type=str,
                        default='/media/data5/zhangquan/yyh/data/GeoText1652_Dataset/images',
                        help='Root directory for images')
    
    # Processing arguments
    parser.add_argument('--max-length', type=int, default=64,
                        help='Maximum text length')
    parser.add_argument('--walk-type', type=str, default='short',
                        choices=['short', 'long', 'box'],
                        help='Text encoding walk type for FG-CLIP')
    parser.add_argument('--image-batch-size', type=int, default=4,
                        help='Batch size for image encoding')
    parser.add_argument('--text-batch-size', type=int, default=256,
                        help='Batch size for text encoding')
    
    # Evaluation arguments
    parser.add_argument('--k-values', type=int, nargs='+', default=[1, 5, 10],
                        help='K values for Recall@K evaluation')
    
    # Device arguments
    parser.add_argument('--device', type=str, default='cuda',
                        help='Device to use (cuda or cpu)')
    
    args = parser.parse_args()
    
    # Setup device
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print(f"Loading FG-CLIP model from: {args.model_path}")
    model = Fgclip2Model.from_pretrained(args.model_path, trust_remote_code=True).to(device)
    model.eval()
    
    # Load processors from base model
    # Use model_base if provided, otherwise try to load from model_path, 
    # or fallback to default path
    if args.model_base:
        base_model_path = args.model_base
    else:
        # Try to load from checkpoint directory first
        checkpoint_tokenizer_path = os.path.join(args.model_path, "tokenizer.json")
        if os.path.exists(checkpoint_tokenizer_path):
            base_model_path = args.model_path
        else:
            # Fallback to default base model path
            base_model_path = "/home/YYH/FGCLIP/data/fg-clip2-base"
    
    print(f"Loading tokenizer and image processor from: {base_model_path}")
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    image_processor = AutoImageProcessor.from_pretrained(base_model_path)
    
    print("Model loaded successfully!")
    
    # Load dataset
    print(f"\nLoading GeoText-1652 dataset...")
    dataset = GeoTextEvalDataset(args.test_file, args.image_root)
    
    # Extract features (no DataLoader needed for images due to PIL Image handling)
    print("\n" + "="*50)
    print("FEATURE EXTRACTION")
    print("="*50)
    
    image_features = extract_image_features(model, image_processor, dataset, device, args)
    text_features = extract_text_features(model, tokenizer, dataset.text, device, args)
    
    # Compute similarity
    print("\n" + "="*50)
    print("SIMILARITY COMPUTATION")
    print("="*50)
    
    similarity_matrix = compute_similarity_matrix(image_features, text_features, device)
    
    # Evaluate
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    results = evaluate_recall(
        similarity_matrix,
        dataset.img2txt,
        dataset.txt2img,
        dataset.img2building,
        k_values=args.k_values
    )
    
    # Print summary
    print("\n" + "="*50)
    print("SUMMARY")
    print("="*50)
    print(f"\nImage-to-Text Retrieval:")
    for k in args.k_values:
        print(f"  Recall@{k}: {results['image_to_text'][f'R@{k}']:.2f}%")
    print(f"  Mean: {results['i2t_mean']:.2f}%")
    
    print(f"\nText-to-Image Retrieval:")
    for k in args.k_values:
        print(f"  Recall@{k}: {results['text_to_image'][f'R@{k}']:.2f}%")
    print(f"  Mean: {results['t2i_mean']:.2f}%")
    
    print(f"\nOverall Mean: {results['overall_mean']:.2f}%")
    print("="*50)
    
    # Save results
    output_dir = os.path.dirname(args.model_path)
    output_file = os.path.join(output_dir, 'geotext_results.txt')
    
    with open(output_file, 'w') as f:
        f.write("GeoText-1652 Evaluation Results\n")
        f.write("="*50 + "\n\n")
        f.write(f"Model: {args.model_path}\n")
        f.write(f"Test File: {args.test_file}\n\n")
        
        f.write("Image-to-Text Retrieval:\n")
        for k in args.k_values:
            f.write(f"  Recall@{k}: {results['image_to_text'][f'R@{k}']:.2f}%\n")
        f.write(f"  Mean: {results['i2t_mean']:.2f}%\n\n")
        
        f.write("Text-to-Image Retrieval:\n")
        for k in args.k_values:
            f.write(f"  Recall@{k}: {results['text_to_image'][f'R@{k}']:.2f}%\n")
        f.write(f"  Mean: {results['t2i_mean']:.2f}%\n\n")
        
        f.write(f"Overall Mean: {results['overall_mean']:.2f}%\n")
    
    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()

