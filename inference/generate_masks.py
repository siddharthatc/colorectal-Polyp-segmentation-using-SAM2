import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
from tqdm import tqdm
import sys
import os
import cv2
import numpy as np
from PIL import Image
from segment_anything import sam_model_registry, SamPredictor

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.sam_hq import SAMHQModel
from utils.sam_mask_generator import get_foreground_points
from test import PolypDataset, calculate_iou, calculate_dice

def generate_and_save_masks(model, test_loader, device, save_dir):
    """Generate masks using SAM and save them"""
    os.makedirs(save_dir, exist_ok=True)
    
    # Initialize SAM
    sam = sam_model_registry["vit_h"](checkpoint="models/sam_hq.pth")
    sam.to(device)
    predictor = SamPredictor(sam)

    # Metrics storage
    total_iou = 0
    total_dice = 0
    count = 0

    model.eval()
    with torch.no_grad():
        for batch_idx, (images, gt_masks) in enumerate(tqdm(test_loader, desc="Generating masks")):
            for idx, (image, gt_mask) in enumerate(zip(images, gt_masks)):
                # Convert tensor to numpy for OpenCV
                image_np = (image.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                image_gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY)

                # Get input points for SAM
                input_point = get_foreground_points(image_gray)
                input_label = np.array([1])  # Positive label

                # Generate mask with SAM
                predictor.set_image(image_np)
                masks, scores, _ = predictor.predict(
                    point_coords=input_point,
                    point_labels=input_label,
                    multimask_output=True
                )

                # Select best mask
                best_mask = None
                best_score = -float('inf')
                for mask, score in zip(masks, scores):
                    mask_area = np.sum(mask)
                    image_area = image_np.shape[0] * image_np.shape[1]
                    if 0.01 * image_area < mask_area < 0.6 * image_area and score > best_score:
                        best_mask = mask
                        best_score = score

                if best_mask is not None:
                    # Calculate metrics
                    iou = calculate_iou(torch.tensor(best_mask), gt_mask)
                    dice = calculate_dice(torch.tensor(best_mask), gt_mask)

                    total_iou += iou
                    total_dice += dice
                    count += 1

                    # Save the generated mask
                    mask_filename = f"mask_{batch_idx}_{idx}.png"
                    mask_path = os.path.join(save_dir, mask_filename)
                    mask_image = (best_mask * 255).astype(np.uint8)
                    cv2.imwrite(mask_path, mask_image)

    # Calculate average metrics
    avg_iou = total_iou / count if count > 0 else 0
    avg_dice = total_dice / count if count > 0 else 0

    print(f"\n📊 Results on {count} images:")
    print(f"   Average IoU: {avg_iou:.4f}")
    print(f"   Average Dice: {avg_dice:.4f}")
    print(f"\n💾 Masks saved to: {save_dir}")

if __name__ == "__main__":
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Using device: {device}")

    # Define paths
    base_dir = "C:/Users/Siddhartha/Desktop/capstone impli 3"
    checkpoint_path = f"{base_dir}/training/best_model.pth"
    data_dir = f"{base_dir}/data/cvc-clinic"
    test_txt = f"{data_dir}/test.txt"
    save_dir = f"{base_dir}/generated_masks"

    # Initialize and load model
    model = SAMHQModel(sam_checkpoint=None).to(device)

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Model loaded from {checkpoint_path}")
    except Exception as e:
        print(f"❌ Error loading checkpoint: {str(e)}")
        sys.exit(1)

    # Setup test dataset
    test_dataset = PolypDataset(
        root_dir=data_dir,
        txt_file=test_txt,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ]),
        mask_transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
    )

    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    # Generate and save masks
    generate_and_save_masks(model, test_loader, device, save_dir)