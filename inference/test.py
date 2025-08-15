import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
from tqdm import tqdm
import sys
import os
from PIL import Image  # Use PIL instead of OpenCV
import cv2  # Add OpenCV import
import shutil

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from models.fusion_model import FusionModel  # Add this import

# ===========================
# ✅ Dataset Class (Fixed)
# ===========================
class PolypDataset(Dataset):
    def __init__(self, root_dir, txt_file, transform=None, mask_transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.mask_transform = mask_transform
        
        # Read image-mask pairs
        with open(txt_file, "r") as f:
            self.data_pairs = []
            for line in f:
                img_path, mask_path = line.strip().split()
                # Convert mask path from .png to .tif
                mask_path = mask_path.replace('.png', '.tif')
                self.data_pairs.append((img_path, mask_path))
                
        # Debug first few pairs
        print("📁 First few data pairs:")
        for i, (img, mask) in enumerate(self.data_pairs[:3]):
            print(f"   Pair {i+1}:")
            print(f"      Image: {img}")
            print(f"      Mask:  {mask}")

    def __len__(self):
        return len(self.data_pairs)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.data_pairs[idx][0])
        mask_path = os.path.join(self.root_dir, self.data_pairs[idx][1])
        
        # Load image
        image = cv2.imread(img_path)
        if image is None:
            raise RuntimeError(f"Error loading image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(image)

        # Load mask with TIFF support
        try:
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask is None:
                print(f"⚠️ Warning: Mask not found at {mask_path}. Using empty mask.")
                mask = Image.new("L", image.size)
            else:
                mask = Image.fromarray(mask)
        except Exception as e:
            print(f"⚠️ Error loading mask {mask_path}: {str(e)}. Using empty mask.")
            mask = Image.new("L", image.size)

        # Apply transforms
        if self.transform:
            image = self.transform(image)
        if self.mask_transform:
            mask = self.mask_transform(mask)

        return image, mask

# ===========================
# ✅ IoU and Dice Metrics
# ===========================
def calculate_iou(pred, target):
    """Calculate IoU between prediction and target mask"""
    # Convert to binary predictions
    pred = (pred > 0).float()  # Convert to 0/1
    target = (target > 0).float()  # Convert to 0/1
    
    # Calculate intersection and union
    intersection = (pred * target).sum()
    union = (pred + target).clamp(0, 1).sum()
    
    return intersection / (union + 1e-6)

def calculate_dice(pred, target):
    """Calculate Dice score between prediction and target mask"""
    # Convert to binary predictions
    pred = (pred > 0).float()  # Convert to 0/1
    target = (target > 0).float()  # Convert to 0/1
    
    # Calculate intersection
    intersection = (pred * target).sum()
    
    return 2 * intersection / (pred.sum() + target.sum() + 1e-6)

# ===========================
# ✅ Test Function
# ===========================
def test(model, test_loader, device):
    model.eval()
    total_iou = 0
    total_dice = 0
    num_batches = len(test_loader)
    
    with torch.no_grad():
        loop = tqdm(test_loader, desc="🔄 Testing")
        for images, masks in loop:
            images = images.to(device)
            masks = masks.to(device)

            # Forward pass
            outputs = model(images)
            predictions = torch.argmax(outputs, dim=1)

            # Compute metrics
            iou = calculate_iou(predictions, masks.squeeze(1))
            dice = calculate_dice(predictions, masks.squeeze(1))

            total_iou += iou.item()
            total_dice += dice.item()
            loop.set_postfix({
                'IoU': f"{iou.item():.4f}", 
                'Dice': f"{dice.item():.4f}"
            })
    
    # Calculate final metrics
    avg_iou = total_iou / num_batches
    avg_dice = total_dice / num_batches
    print(f"\n✅ Final Test Results:")
    print(f"   IoU Score: {avg_iou:.4f}")
    print(f"   Dice Score: {avg_dice:.4f}")

# ===========================
# ✅ Main Execution
# ===========================
if __name__ == "__main__":
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Define paths with correct structure
    base_dir = "C:/Users/Siddhartha/Desktop/capstone impli 3"
    # Change checkpoint path to fusion model
    checkpoint_path = r"C:\Users\Siddhartha\Desktop\capstone impli 3\training\best_fusion_model.pth"
  # Changed from best_model.pth
    data_dir = f"{base_dir}/data/cvc-clinic"
    test_txt = f"{data_dir}/test.txt"
    
    # Initialize fusion model instead of SAM-HQ
    sam_checkpoint = f"{base_dir}/models/sam_hq.pth"
    model = FusionModel(sam_checkpoint=sam_checkpoint).to(device)  # Changed model initialization

    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Model loaded from {checkpoint_path} (Epoch: {checkpoint['epoch']}, Best Loss: {checkpoint['loss']:.4f})")
    except FileNotFoundError:
        print(f"❌ Error: Checkpoint not found at {checkpoint_path}")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error loading checkpoint: {str(e)}")
        sys.exit(1)

    model.eval()

    # Setup test dataset
    test_dataset = PolypDataset(
        root_dir=data_dir,
        txt_file=test_txt,
        transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        mask_transform=transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: (x > 0.5).float())  # Binarize masks
        ])
    )

    test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False)

    # Run testing
    test(model, test_loader, device)
