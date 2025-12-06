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

# --- NEW VISUALIZATION IMPORTS ---
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

# --- CONFIGURATION ---
BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 5
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"

# Your specific path
DATASET_ROOT = "/Users/manojadhikari/Documents/project/deepfake-mm-test/deepfake-metamorphic-test/dataset/real_vs_fake/real-vs-fake"

print(f"Running on Device: {DEVICE}")

# --- PART 1: MODEL ARCHITECTURE (Meta-ViT) ---
class MetamorphicHyperNetwork(nn.Module):
    def __init__(self, meta_dim=3, embedding_dim=768):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(meta_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, embedding_dim),
            nn.Sigmoid() 
        )

    def forward(self, meta_vector):
        return self.net(meta_vector)

class MetaAwareDeepfakeDetector(nn.Module):
    def __init__(self, meta_dim=3):
        super().__init__()
        self.vit = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        self.hidden_dim = self.vit.hidden_dim
        self.hypernet = MetamorphicHyperNetwork(meta_dim, self.hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(self.hidden_dim, 2)
        )

    def forward(self, image, meta_vector):
        x = self.vit._process_input(image)
        n = x.shape[0]
        batch_class_token = self.vit.class_token.expand(n, -1, -1)
        x = torch.cat([batch_class_token, x], dim=1)
        x = self.vit.encoder(x)
        visual_embedding = x[:, 0]
        
        attention_weights = self.hypernet(meta_vector)
        adaptive_features = visual_embedding * attention_weights
        
        return self.classifier(adaptive_features)

# --- PART 2: METAMORPHIC DATASET ---
class MetamorphicDataset(Dataset):
    def __init__(self, image_paths, labels):
        self.image_paths = image_paths
        self.labels = labels
        self.pre_process = A.Compose([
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
        
        # Metamorphic Logic
        blur_val = random.uniform(0, 1)
        blur_k = int(blur_val * 10) * 2 + 1
        if blur_k < 3: blur_k = 3
        
        comp_val = random.uniform(0, 1)
        quality = int((1 - comp_val) * 100)
        quality = max(10, min(100, quality))
        
        noise_val = random.uniform(0, 1)
        noise_var = noise_val * 50.0 

        transforms = A.Compose([
            A.GaussianBlur(blur_limit=(blur_k, blur_k), p=1.0 if blur_val > 0.1 else 0.0),
            A.ImageCompression(quality_range=(quality, quality), p=1.0 if comp_val > 0.1 else 0.0),
            A.GaussNoise(var_limit=(noise_var, noise_var), p=1.0 if noise_val > 0.1 else 0.0),
        ])
        
        aug_img = transforms(image=image)["image"]
        final_tensor = self.pre_process(image=aug_img)["image"]
        meta_vector = torch.tensor([blur_val, comp_val, noise_val], dtype=torch.float32)
        
        return final_tensor, torch.tensor(label).long(), meta_vector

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
    """Generates Training Curves and Confusion Matrix"""
    # 1. Training Curves
    plt.figure(figsize=(12, 5))
    
    # Loss Plot
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'], label='Train Loss', color='blue')
    plt.plot(history['val_loss'], label='Val Loss', color='orange')
    plt.title('Loss Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    
    # Accuracy Plot
    plt.subplot(1, 2, 2)
    plt.plot(history['train_acc'], label='Train Acc', color='green')
    plt.plot(history['val_acc'], label='Val Acc', color='red')
    plt.title('Accuracy Over Epochs')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True)
    
    plt.tight_layout()
    plt.savefig('training_curves.png')
    print("[PLOT] Saved 'training_curves.png'")
    
    # 2. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(all_labels, all_preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
    plt.title('Confusion Matrix (Validation)')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    print("[PLOT] Saved 'confusion_matrix.png'")

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # --- DATA CONTROLS ---
    TRAIN_LIMIT = 2000
    VALID_LIMIT = 200
    TEST_LIMIT  = 500

    try:
        print("\n--- LOADING DATASETS ---")
        train_paths, train_labels = load_specific_paths(DATASET_ROOT, "train", TRAIN_LIMIT)
        valid_paths, valid_labels = load_specific_paths(DATASET_ROOT, "valid", VALID_LIMIT)
        test_paths, test_labels   = load_specific_paths(DATASET_ROOT, "test", TEST_LIMIT)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        exit()

    train_loader = DataLoader(MetamorphicDataset(train_paths, train_labels), batch_size=BATCH_SIZE, shuffle=True)
    valid_loader = DataLoader(MetamorphicDataset(valid_paths, valid_labels), batch_size=BATCH_SIZE, shuffle=False)

    # Init Model
    model = MetaAwareDeepfakeDetector().to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()

    # Metrics Storage
    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    print("\n--- STARTING TRAINING ---")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}")
        for imgs, lbls, metas in loop:
            imgs, lbls, metas = imgs.to(DEVICE), lbls.to(DEVICE), metas.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(imgs, metas)
            loss = criterion(outputs, lbls)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
            # Track Training Accuracy
            _, predicted = torch.max(outputs, 1)
            total += lbls.size(0)
            correct += (predicted == lbls).sum().item()
            
            loop.set_postfix(loss=loss.item())
        
        # Save Epoch Metrics
        avg_train_loss = total_loss / len(train_loader)
        avg_train_acc = 100 * correct / total
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        total = 0
        
        # Store predictions for Confusion Matrix (Accumulate all validation preds)
        epoch_preds = []
        epoch_labels = []

        with torch.no_grad():
            for imgs, lbls, metas in valid_loader:
                imgs, lbls, metas = imgs.to(DEVICE), lbls.to(DEVICE), metas.to(DEVICE)
                outputs = model(imgs, metas)
                loss = criterion(outputs, lbls)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs, 1)
                total += lbls.size(0)
                correct += (predicted == lbls).sum().item()
                
                # Collect for Matrix
                epoch_preds.extend(predicted.cpu().numpy())
                epoch_labels.extend(lbls.cpu().numpy())
        
        avg_val_loss = val_loss / len(valid_loader)
        avg_val_acc = 100 * correct / total
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        print(f"Results -> Train Loss: {avg_train_loss:.4f} | Val Acc: {avg_val_acc:.2f}%")

    # Save Model
    torch.save(model.state_dict(), "local_meta_deepfake_model.pth")
    print("\n[SUCCESS] Model saved to local_meta_deepfake_model.pth")

    # Generate Reports
    print("[INFO] Generating Evaluation Plots...")
    save_plots(history, epoch_preds, epoch_labels) # Uses data from the FINAL epoch
    
    
    print("\n[METRICS] Final Classification Report:")
    print(classification_report(epoch_labels, epoch_preds, target_names=['Real', 'Fake']))