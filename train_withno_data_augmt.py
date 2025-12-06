import os
import glob
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import albumentations as A
from albumentations.pytorch import ToTensorV2
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# --- CONFIGURATION ---
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 10
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Your specific path
DATASET_ROOT = "/Users/manojadhikari/Documents/project/deepfake-mm-test/deepfake-metamorphic-test/dataset/real_vs_fake/real-vs-fake"

print(f"Running on Device: {DEVICE}")

# --- PART 1: STANDARD MODEL ARCHITECTURE (Standard ViT) ---
class StandardDeepfakeDetector(nn.Module):
    def __init__(self):
        super().__init__()
        # Load Pre-trained ViT
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        
        # Replace the original 1000-class head with a 2-class head (Real vs Fake)
        self.vit.heads = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.vit.hidden_dim, 2)
        )

    def forward(self, image):
        # Standard forward pass
        return self.vit(image)

# --- PART 2: STANDARD DATASET (No Augmentation) ---
class DeepfakeDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels
        
        # Base preprocessing REQUIRED by ViT (Resize & Normalize)
        # No random flips/noise here anymore.
        self.preprocess = A.Compose([
            A.Resize(224, 224),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        path = self.image_paths[idx]
        label = self.labels[idx]
        
        try:
            image = np.array(Image.open(path).convert("RGB"))
        except:
            image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        # Only apply Resize and Normalize
        final_tensor = self.preprocess(image=image)["image"]
        
        return final_tensor, torch.tensor(label).long()

# --- PART 3: HELPER FUNCTIONS ---
def load_specific_paths(root_dir, split, max_samples_per_class=None):
    real_folder = os.path.join(root_dir, split, "real")
    fake_folder = os.path.join(root_dir, split, "fake")
    
    real_paths = glob.glob(os.path.join(real_folder, "*.jpg"))
    fake_paths = glob.glob(os.path.join(fake_folder, "*.jpg"))
    
    random.shuffle(real_paths)
    random.shuffle(fake_paths)
    
    if max_samples_per_class:
        print(f"[{split.upper()}] Limiting to {max_samples_per_class} per class...")
        real_paths = real_paths[:max_samples_per_class]
        fake_paths = fake_paths[:max_samples_per_class]
    
    print(f"[{split.upper()}] Real: {len(real_paths)} | Fake: {len(fake_paths)}")
    
    if not real_paths and not fake_paths:
        raise FileNotFoundError(f"No images found in {root_dir}/{split}")

    all_paths = real_paths + fake_paths
    all_labels = [0] * len(real_paths) + [1] * len(fake_paths)
    return all_paths, all_labels

def save_plots(history, all_preds, all_labels):
    # Training Curves
    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'], label='Val Loss', color='orange')
    plt.title('Loss')
    plt.legend()
    plt.grid(True)
    
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc', color='green')
    plt.plot(history['val_acc'], label='Val Acc', color='red')
    plt.title('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig('standard_training_curves.png')
    
    # Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.tight_layout()
    plt.savefig('standard_confusion_matrix.png')
    print("[INFO] Plots saved.")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    TRAIN_LIMIT = 3000
    VALID_LIMIT = 500
    TEST_LIMIT  = 600

    try:
        print("\n--- LOADING DATASETS ---")
        train_paths, train_labels = load_specific_paths(DATASET_ROOT, "train", TRAIN_LIMIT)
        valid_paths, valid_labels = load_specific_paths(DATASET_ROOT, "valid", VALID_LIMIT)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        exit()

    # Loaders (No augmentation flags needed anymore)
    train_loader = DataLoader(DeepfakeDataset(train_paths, train_labels), batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(DeepfakeDataset(valid_paths, valid_labels), batch_size=BATCH_SIZE, shuffle=False)

    # Init Standard Model
    model = StandardDeepfakeDetector().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    print("\n--- STARTING STANDARD TRAINING (NO AUGMENTATION) ---")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for imgs, lbls in loop:
            imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(imgs) 
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += lbls.size(0)
            correct += (predicted == lbls).sum().item()
            
            loop.set_postfix(loss=loss.item())
        
        avg_train_loss = total_loss / len(train_loader)
        avg_train_acc = 100 * correct / total
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        epoch_preds = []
        epoch_labels = []

        with torch.no_grad():
            for imgs, lbls in valid_loader:
                imgs, lbls = imgs.to(DEVICE), lbls.to(DEVICE)
                outputs = model(imgs)
                loss = criterion(outputs, lbls)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total += lbls.size(0)
                correct += (predicted == lbls).sum().item()
                
                epoch_preds.extend(predicted.cpu().numpy())
                epoch_labels.extend(lbls.cpu().numpy())
        
        avg_val_loss = val_loss / len(valid_loader)
        avg_val_acc = 100 * correct / total
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        print(f"Results -> Train Loss: {avg_train_loss:.4f} | Val Acc: {avg_val_acc:.2f}%")

    torch.save(model.state_dict(), "standard_deepfake_model.pth")
    print("\n[SUCCESS] Model saved.")
    
    save_plots(history, epoch_preds, epoch_labels)
    print("\n[METRICS] Final Report:")
    print(classification_report(epoch_labels, epoch_preds, target_names=['Real', 'Fake']))