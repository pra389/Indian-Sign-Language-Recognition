"""
Optimized CNN Training Script for Sign Language Recognition
Addresses overfitting, improves data loading, reduces model size, and enhances training stability
"""

import os
import shutil
import random
import torch
import torch.nn as nn
import json
from torch.utils.data import DataLoader
from torchvision import transforms, datasets
from torchvision.models import resnet18, resnet34, ResNet18_Weights, ResNet34_Weights
from sklearn.metrics import accuracy_score, classification_report, f1_score
from tqdm import tqdm


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")


torch.backends.cudnn.benchmark = True


def prepare_data(data_dir, output_dir="data_split", val_ratio=0.2):
    if os.path.exists(output_dir):
        print(f"Found existing dataset split at {output_dir}, skipping re-split.")
        return output_dir

    print("Creating train/val split...")
    os.makedirs(os.path.join(output_dir, "train"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "val"), exist_ok=True)

    for class_name in os.listdir(data_dir):
        class_path = os.path.join(data_dir, class_name)
        if not os.path.isdir(class_path):
            continue

        images = os.listdir(class_path)
        random.shuffle(images)

        split_idx = int(len(images) * (1 - val_ratio))
        train_imgs, val_imgs = images[:split_idx], images[split_idx:]

        # Train
        train_class_dir = os.path.join(output_dir, "train", class_name)
        os.makedirs(train_class_dir, exist_ok=True)
        for img in train_imgs:
            shutil.copy(os.path.join(class_path, img), os.path.join(train_class_dir, img))

        # Val
        val_class_dir = os.path.join(output_dir, "val", class_name)
        os.makedirs(val_class_dir, exist_ok=True)
        for img in val_imgs:
            shutil.copy(os.path.join(class_path, img), os.path.join(val_class_dir, img))

        print(f"Class '{class_name}' -> {len(train_imgs)} train / {len(val_imgs)} val")

    print("\nDataset split complete! Use:", output_dir)
    return output_dir


def train_model(
    data_dir, 
    num_classes, 
    save_path="Best_Model_Optimized.pth", 
    epochs=100, 
    batch_size=32, 
    lr=1e-4, 
    model_type="resnet18" 
):
   
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomResizedCrop((128, 128), scale=(0.7, 1.0)),  # Increased scale range
        transforms.RandomHorizontalFlip(p=0.5),  # Explicit probability
        transforms.RandomRotation(degrees=20),  # Increased from 15 to 20
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),  # Added hue
        transforms.RandomAffine(degrees=0, translate=(0.15, 0.15), scale=(0.85, 1.15)),  # More variation
        transforms.RandomPerspective(distortion_scale=0.2, p=0.3),  # NEW: Perspective transform
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    
    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Datasets
    train_dataset = datasets.ImageFolder(os.path.join(data_dir, "train"), transform=train_transform)
    val_dataset = datasets.ImageFolder(os.path.join(data_dir, "val"), transform=val_transform)

    # Save class names
    class_names = train_dataset.classes
    with open("class_names.json", "w") as f:
        json.dump(class_names, f)
    print(f"Saved {len(class_names)} class names -> class_names.json")

    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=batch_size, 
        shuffle=True,
        num_workers=4,  
        pin_memory=True,
        prefetch_factor=2, 
        persistent_workers=True  
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=batch_size, 
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2,
        persistent_workers=True
    )

   
    if model_type == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
        print("Using ResNet18 (~11M parameters) for smaller model size")
    else:
        model = resnet34(weights=ResNet34_Weights.DEFAULT)
        print("Using ResNet34 (~21M parameters)")
    
   
    model.fc = nn.Sequential(
        nn.Dropout(0.5),  # First dropout layer (0.5 = 50% dropout)
        nn.Linear(model.fc.in_features, 512),  # Intermediate layer for better representation
        nn.ReLU(),  # Activation function
        nn.Dropout(0.4),  # Second dropout layer (0.4 = 40% dropout)
        nn.Linear(512, num_classes)  # Final classification layer
    )
    model = model.to(device)
    
    # Print model size
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"Trainable parameters: {trainable_params:,}")

   
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
   
    optimizer = torch.optim.Adam(
        model.parameters(), 
        lr=lr,
        weight_decay=1e-5  # L2 regularization to prevent overfitting
    )
    
   
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 
        mode="max",  # Maximize validation accuracy
        factor=0.5,  # Reduce LR by half
        patience=5,  # Wait 5 epochs before reducing
        min_lr=1e-6  # Minimum learning rate
    )

   
    train_accs, val_accs, val_f1s = [], [], []
    best_acc, patience, patience_limit = 0, 0, 15  # Increased patience from 10 to 15
    
    print(f"\nStarting training for {epochs} epochs...")
    print(f"Initial learning rate: {lr}")
    print(f"Early stopping patience: {patience_limit} epochs\n")
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        running_loss, correct, total = 0.0, 0, 0
        loop = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]", leave=False)
        
        for imgs, labels in loop:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)  # non_blocking with pin_memory
            
            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            
            # Gradient clipping: Prevents exploding gradients, improves stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item() * imgs.size(0)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            loop.set_postfix(loss=loss.item(), acc=100. * correct / total)
        
        train_acc = 100. * correct / total
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        val_correct, val_total = 0, 0
        y_true, y_pred = [], []
        val_loss = 0.0
        
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                outputs = model(imgs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * imgs.size(0)
                
                _, preds = torch.max(outputs, 1)
                val_correct += (preds == labels).sum().item()
                val_total += labels.size(0)
                y_true.extend(labels.cpu().numpy())
                y_pred.extend(preds.cpu().numpy())
        
        val_acc = val_correct / val_total
        val_f1 = f1_score(y_true, y_pred, average="weighted")
        val_accs.append(val_acc * 100)
        val_f1s.append(val_f1 * 100)
        
        # Update learning rate based on validation accuracy
        scheduler.step(val_acc)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print epoch results
        gap = train_acc - (val_acc * 100)
        print(f"Epoch {epoch+1}/{epochs} | Train Acc: {train_acc:.2f}% | Val Acc: {val_acc*100:.2f}% | "
              f"Val F1: {val_f1*100:.2f}% | Gap: {gap:.2f}% | LR: {current_lr:.2e}")
        
        # Save best model
        if val_acc > best_acc:
            best_acc = val_acc
            patience = 0
            torch.save(model.state_dict(), save_path)
            print(f"  -> Saved new best model (Val Acc: {best_acc*100:.2f}%)")
        else:
            patience += 1
            if patience >= patience_limit:
                print(f"\nEarly stopping triggered after {epoch+1} epochs!")
                print(f"Best validation accuracy: {best_acc*100:.2f}%")
                break
    
    print(f"\nTraining complete! Best Val Acc: {best_acc*100:.2f}%")
    
    # Save training metrics
    with open("training_metrics.json", "w") as f:
        json.dump({
            "train_accs": train_accs, 
            "val_accs": val_accs, 
            "val_f1s": val_f1s,
            "best_val_acc": best_acc * 100,
            "final_gap": train_accs[-1] - val_accs[-1] if len(train_accs) > 0 else 0
        }, f)
    
    return model, {"train_accs": train_accs, "val_accs": val_accs, "val_f1s": val_f1s}


def load_model(model_path, num_classes, model_type="resnet18"):
    """Load model with same architecture as training"""
    if model_type == "resnet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT)
    else:
        model = resnet34(weights=ResNet34_Weights.DEFAULT)
    
    # Match the classifier architecture from training
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, 512),
        nn.ReLU(),
        nn.Dropout(0.4),
        nn.Linear(512, num_classes)
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()
    return model


def evaluate_images(test_dir, model_path, class_names, model_type="resnet18"):
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset = datasets.ImageFolder(test_dir, transform=transform)
    
    # Use optimized DataLoader for evaluation too
    loader = DataLoader(
        dataset, 
        batch_size=32, 
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        prefetch_factor=2
    )
    
    model = load_model(model_path, num_classes=len(class_names), model_type=model_type)
    y_true, y_pred = [], []
    
    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            outputs = model(imgs)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())
    
    acc = accuracy_score(y_true, y_pred) * 100
    print(f"\nAccuracy on {test_dir}: {acc:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))


if __name__ == "__main__":
    raw_data_dir = "framedata_flattened"
    split_dir = prepare_data(raw_data_dir)
    train_dataset = datasets.ImageFolder(os.path.join(split_dir, "train"))
    class_names = train_dataset.classes
    

    MODEL_TYPE = "resnet18"  # Change to "resnet34" if you prefer original size
    
    model_path = "Best_Model_Optimized.pth"
    model, metrics = train_model(
        split_dir, 
        num_classes=len(class_names), 
        save_path=model_path, 
        epochs=130,
        lr=1e-4,  # Reduced learning rate for stability
        model_type=MODEL_TYPE
    )
    
    evaluate_images(os.path.join(split_dir, "val"), model_path, class_names, model_type=MODEL_TYPE)

