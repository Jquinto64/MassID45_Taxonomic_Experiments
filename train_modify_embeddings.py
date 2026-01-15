# train_kfold.py

from __future__ import print_function
from __future__ import division
import torch
import torchvision
import torchvision.models as models
import os
from sklearn.model_selection import StratifiedGroupKFold
from matplotlib import pyplot as plt
from PIL import Image
from tqdm import tqdm
from imgaug import augmenters as iaa
import pandas as pd
import numpy as np
import cv2
import time
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch import Tensor
from torchvision import transforms
import copy
import sys
import argparse
import json
import torch_optimizer as torch_optimizer
from functools import partial
import math
import timm 

np.set_printoptions(threshold=np.inf)
torch.set_printoptions(threshold=np.inf)
np.random.seed(42)
torch.manual_seed(42)
num_folds = 10

class PhysicalPositionalEncoding(nn.Module):
    def __init__(self, embed_dim, temperature=10000):
        super().__init__()
        self.embed_dim = embed_dim
        self.temperature = temperature

    def forward(self, coordinates):
        """
        Args:
            coordinates: Tensor of shape (Batch_Size, Num_Patches, 2)
                         These are the (y, x) coordinates in the ORIGINAL image space.
        Returns:
            pos_embed: Tensor of shape (Batch_Size, Num_Patches, embed_dim)
        """
        # We process X and Y dimensions independently, each taking half the embedding dim
        half_dim = self.embed_dim // 2
        
        # Create frequency bands
        div_term = torch.exp(torch.arange(0, half_dim, 2).float() * (-math.log(self.temperature) / half_dim))
        div_term = div_term.to(coordinates.device)

        # Split coordinates into y and x
        y, x = coordinates[..., 0], coordinates[..., 1] # Shapes: (B, N)
        
        # Calculate sine/cosine embeddings for Y
        pe_y = torch.zeros(y.shape[0], y.shape[1], half_dim, device=y.device)
        pe_y[..., 0::2] = torch.sin(y.unsqueeze(-1) * div_term)
        pe_y[..., 1::2] = torch.cos(y.unsqueeze(-1) * div_term)

        # Calculate sine/cosine embeddings for X
        pe_x = torch.zeros(x.shape[0], x.shape[1], half_dim, device=x.device)
        pe_x[..., 0::2] = torch.sin(x.unsqueeze(-1) * div_term)
        pe_x[..., 1::2] = torch.cos(x.unsqueeze(-1) * div_term)

        # Concatenate X and Y embeddings -> (B, N, embed_dim)
        pos_embed = torch.cat([pe_y, pe_x], dim=-1)
        return pos_embed

class ScaleAwareViT(nn.Module):
    def __init__(self, model_name='vit_base_patch16_224', num_classes=10, pretrained=True):
        super().__init__()
        
        # Load the base model (e.g., ViT-Base)
        self.backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=num_classes)
        
        # Disable the standard learnable positional embedding
        self.backbone.pos_embed = None 
        
        # Parameters extracted from backbone
        self.embed_dim = self.backbone.embed_dim
        self.patch_size = self.backbone.patch_embed.patch_size[0]
        
        # Our custom physical encoder
        self.physical_pe = PhysicalPositionalEncoding(self.embed_dim)

    def forward(self, x, original_sizes):
        """
        x: Resized images (Batch, 3, 224, 224)
        original_sizes: The original (H, W) before resizing (Batch, 2)
        """
        B, C, H, W = x.shape
        
        # 1. Get Patch Embeddings
        # x becomes (Batch, Num_Patches, Embed_Dim)
        x = self.backbone.patch_embed(x)
        
        # 2. Generate Grid Coordinates
        # The grid size (e.g., 14x14 for 224 image and 16 patch)
        grid_h = H // self.patch_size
        grid_w = W // self.patch_size
        
        # Create normalized grid (0 to 1)
        # shape: (grid_h, grid_w)
        y_coords = torch.linspace(0, 1, grid_h, device=x.device)
        x_coords = torch.linspace(0, 1, grid_w, device=x.device)
        mesh_y, mesh_x = torch.meshgrid(y_coords, x_coords, indexing='ij')
        
        # Flatten grid to match patch sequence: (Num_Patches, 2)
        grid = torch.stack((mesh_y.flatten(), mesh_x.flatten()), dim=1)
        
        # 3. Scale Grid to Original Physical Dimensions
        # Expand grid to batch size: (B, N, 2)
        grid = grid.unsqueeze(0).expand(B, -1, -1).clone()
        
        # Scale factors: Original Size
        # original_sizes is (B, 2).
        # This maps the 0..1 grid to 0..Original_Height (mm or pixels)
        scale_h = original_sizes[:, 0].view(B, 1)
        scale_w = original_sizes[:, 1].view(B, 1)
        
        grid[..., 0] = grid[..., 0] * scale_h
        grid[..., 1] = grid[..., 1] * scale_w
        
        # 4. Generate & Add Embeddings
        # Calculate PE based on real physical coordinates
        dynamic_pe = self.physical_pe(grid)
        
        # Add to patch embeddings
        x = x + dynamic_pe
        
        # 5. Finish Standard ViT Pipeline
        # Add CLS token
        cls_token = self.backbone.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        
        # Pass through Transformer blocks
        x = self.backbone.pos_drop(x)
        x = self.backbone.blocks(x)
        x = self.backbone.norm(x)
        
        # Classification
        return self.backbone.head(x[:, 0])

def set_parameter_requires_grad(model, modify_pretrained_params=True):
    for param in model.parameters():
        param.requires_grad = modify_pretrained_params

class MulticlassFocalLoss(torch.nn.Module):
    def __init__(self, gamma=2.0, reduction='mean'):
        super(MulticlassFocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        CE_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-CE_loss)
        F_loss = (1-pt)**self.gamma * CE_loss
        if self.reduction == 'mean':
            return F_loss.mean()
        elif self.reduction == 'sum':
            return F_loss.sum()
        else:
            return F_loss

class GlobalAvgPool2d(nn.Module):
    def forward (self, x):
        return torch.mean(x.view(x.size(0), x.size(1), -1), dim=2)

class LayerNorm2d(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        x = x.permute(0, 3, 1, 2)
        return x

def load_model(model, filename, use_gpu):
    if not os.path.exists(filename):
        raise FileNotFoundError

    device = 'cuda:0' if use_gpu else 'cpu'
    d = torch.load(filename, map_location=device)
    model.load_state_dict(d['model'])
    return d['epoch']

def load_pretrained_weights_ignoring_head(model, checkpoint_path, use_gpu):
    print(f"Loading weights from {checkpoint_path}...")
    device = 'cuda:0' if use_gpu else 'cpu'
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Handle different checkpoint formats
    if 'state_dict' in checkpoint:
        state_dict = checkpoint['state_dict']
    elif 'model' in checkpoint:
        state_dict = checkpoint['model']
    else:
        state_dict = checkpoint 

    # 1. Clean up DataParallel 'module.' prefix if present in checkpoint
    # This ensures keys start with 'blocks...', 'patch_embed...', etc.
    clean_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith('module.'):
            clean_state_dict[k[7:]] = v
        else:
            clean_state_dict[k] = v
    state_dict = clean_state_dict

    # 2. Check if the Destination Model expects a 'backbone.' prefix
    # ScaleAwareViT stores the ViT inside 'self.backbone', so its keys look like 'backbone.blocks.0...'
    model_keys = list(model.state_dict().keys())
    dest_expects_backbone = any(k.startswith('backbone.') for k in model_keys)

    # 3. Prepare the final dictionary for loading
    final_state_dict = {}
    for k, v in state_dict.items():
        # Filter out head/classifier weights (shape mismatch)
        if k.startswith('head') or k.startswith('fc') or k.startswith('classifier'):
            continue
        
        # Handle ScaleAware prefix mapping
        target_key = k
        if dest_expects_backbone and not k.startswith('backbone.'):
            # Checkpoint: 'blocks.0...' -> Model: 'backbone.blocks.0...'
            target_key = f'backbone.{k}'
        elif not dest_expects_backbone and k.startswith('backbone.'):
            # Checkpoint: 'backbone.blocks.0...' -> Model: 'blocks.0...'
            target_key = k[9:]
            
        final_state_dict[target_key] = v

    # 4. Load weights
    missing_keys, unexpected_keys = model.load_state_dict(final_state_dict, strict=False)
    
    print("Weights loaded successfully.")
    
    # Validation: Check if actual backbone weights were missed (ignoring head/pos_embed)
    real_missing = [
        k for k in missing_keys 
        if not k.startswith('backbone.head')  # Ignore head
        and not k.startswith('head')          # Ignore head
        and 'pos_embed' not in k              # Ignore pos_embed (we replaced it)
    ]
    
    if len(real_missing) > 0:
        print(f"WARNING: Critical weights missed: {real_missing[:5]} ...")
    else:
        print("Backbone features loaded correctly (Head & PosEmbed initialized randomly/functionally).")

def initialize_model(arch, num_classes, use_scale_aware):
    model_ft = None
    if arch == "vit_b16":
        if use_scale_aware:
            print("Initializing ScaleAwareViT (Custom Embeddings)...")
            model_ft = ScaleAwareViT(model_name='vit_base_patch16_224', num_classes=num_classes, pretrained=True)
        else:
            print("Initializing Standard ViT-Base (Standard Pre-trained Embeddings)...")
            model_ft = timm.create_model('vit_base_patch16_224', pretrained=True, num_classes=num_classes)
        set_parameter_requires_grad(model_ft)
    elif arch == "vit_b16_bioscan":
        if use_scale_aware:
            print("Initializing ScaleAwareViT (Custom Embeddings; BIOSCAN-1M Weights)...")
            model_ft = ScaleAwareViT(model_name='vit_base_patch16_224', num_classes=num_classes, pretrained=False)
            load_pretrained_weights_ignoring_head(model_ft, "/home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/large_insect_order_vit_base_patch16_224_CE_s2_weights_best_acc.tar", True)
            model_ft.cuda()
        else:
            print("Initializing Standard ViT-Base (Standard Pre-trained Embeddings; BIOSCAN-1M Weights)...")
            model_ft = timm.create_model('vit_base_patch16_224', pretrained=False, num_classes=num_classes)
            load_pretrained_weights_ignoring_head(model_ft, "/home/jquinto/projects/aip-gwtaylor/jquinto/h/Taxonomic_Experiments/large_insect_order_vit_base_patch16_224_CE_s2_weights_best_acc.tar", True)
            model_ft.cuda()
        set_parameter_requires_grad(model_ft)
    elif arch == "resnet":
        model_ft = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        set_parameter_requires_grad(model_ft)
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Linear(num_ftrs, num_classes)
    elif arch == "mobilenet":
        model_ft = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
        set_parameter_requires_grad(model_ft)
        num_ftrs = model_ft.classifier[1].in_features
    elif arch == "densenet":
        model_ft = models.densenet201(weights=models.DenseNet201_Weights.DEFAULT)
        set_parameter_requires_grad(model_ft)
        num_ftrs = model_ft.classifier.in_features
    elif arch == "convnext":
        model_ft = models.convnext_base(weights=models.ConvNeXt_Base_Weights.DEFAULT)
        set_parameter_requires_grad(model_ft)
        num_ftrs = model_ft.classifier[-1].in_features
        model_ft.classifier[-1] = nn.Linear(num_ftrs, num_classes)
    else:
        print(f"Unknown model name {arch}. Choose from vit_b16, resnet, mobilenet, or densenet")
        quit()
        
    if arch not in ["convnext", "vit_b16", "vit_b16_bioscan"]:
        model_ft.classifier = nn.Sequential(
            GlobalAvgPool2d(),
            nn.Linear(num_ftrs, 1024), nn.ReLU(),
            nn.Linear(1024, 1024), nn.ReLU(),
            nn.Linear(1024, 512), nn.ReLU(),
            nn.Linear(512, num_classes))
    elif arch == "convnext":
        norm_layer = partial(LayerNorm2d, eps=1e-6)
        model_ft.classifier = nn.Sequential(
            norm_layer((1024,)),
            nn.Flatten(start_dim=1, end_dim=-1),
            nn.Linear(num_ftrs, num_classes, bias=True)
        )

    return model_ft

def f1_loss(y_pred, y_true, is_training=False):

    tp = (y_true * y_pred).sum().to(torch.float32)
    tn = ((1 - y_true) * (1 - y_pred)).sum().to(torch.float32)
    fp = ((1 - y_true) * y_pred).sum().to(torch.float32)
    fn = (y_true * (1 - y_pred)).sum().to(torch.float32)

    epsilon = 1e-7

    precision = tp / (tp + fp + epsilon)
    recall = tp / (tp + fn + epsilon)

    f1 = 2 * (precision * recall) / (precision + recall + epsilon)
    f1.requires_grad = is_training
    return f1

def plot(metric, train, val, epoch, fold, data_name, arch):
    if not train or not val: return
    max_y = max(train + val)
    plt.title(f"{metric} - {os.path.basename(data_name)} - {arch} - Fold {fold}")
    plt.plot(range(epoch + 1), train, label="train")
    plt.plot(range(epoch + 1), val, label="val")
    plt.axis([0, len(train)-1, 0, max_y + 0.1])
    plt.xlabel("Epoch"); plt.ylabel(f"{metric}")
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left", borderaxespad=0)
    plt.savefig(f"models/{os.path.basename(data_name)}/{arch}/plot_{metric}_{fold}.jpg", bbox_inches="tight")
    plt.clf()

def train_model(model, dataloaders_dict, device, criterion, optimizer, fold, scheduler, data_name, epochs, arch, use_scale_aware):
    since = time.time()
    train_acc_history, val_acc_history = [], []
    train_loss_history, val_loss_history = [], []
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(epochs):
        print('Epoch {}/{}'.format(epoch, epochs - 1)); print('-' * 10)
        for phase in ['train', 'val']:
            if phase == 'train': 
                model.train()
            else: 
                model.eval()
            running_loss, running_f1, running_corrects = 0.0, 0.0, 0
            
            # --- MODIFIED LOOP to unpack sizes ---
            for batch_data in tqdm(dataloaders_dict[phase], desc=f"{phase} Epoch {epoch}"):
                # Unpack tuple: inputs, labels, AND original_sizes
                inputs, labels, original_sizes = batch_data
                
                inputs = inputs.to(device)
                labels = labels.to(device).long()
                
                # Only move sizes to GPU if needed for ScaleAware
                if arch in ["vit_b16", "vit_b16_bioscan"] and use_scale_aware:
                    original_sizes = original_sizes.to(device)
                
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == 'train'):
                    # Pass sizes if using our custom ViT
                    if arch in ["vit_b16", "vit_b16_bioscan"] and use_scale_aware:
                        outputs = model(inputs, original_sizes)
                    else:
                        outputs = model(inputs)
                        
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()
                        if isinstance(scheduler, optim.lr_scheduler.OneCycleLR):
                            scheduler.step()
                            
                running_loss += loss.item() * inputs.size(0)
                running_f1 += f1_loss(preds, labels.data)
                running_corrects += torch.sum(preds == labels.data)
            
            epoch_loss = running_loss / len(dataloaders_dict[phase].dataset)
            epoch_acc = (running_corrects.double() / len(dataloaders_dict[phase].dataset)).cpu()
            epoch_f1 = running_f1 / len(dataloaders_dict[phase].dataset)
            
            print(f'\n{phase} Loss: {epoch_loss:.4f} F1: {epoch_f1:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'train':
                train_acc_history.append(epoch_acc); 
                train_loss_history.append(epoch_loss)
            if phase == 'val':
                val_acc_history.append(epoch_acc); 
                val_loss_history.append(epoch_loss)
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(epoch_loss)
                if epoch_acc > best_acc:
                    best_acc = epoch_acc
                    best_model_wts = copy.deepcopy(model.state_dict())

                    # Remove previous best model. Saves space to keep only the best model
                    if "prev_best_name" in locals():
                        os.remove(prev_best_name)

                    fname = f"models/{os.path.basename(data_name)}/{arch}/fold_{fold}_best_acc_{best_acc:.4f}_epoch_{epoch}.pt"
                    torch.save(best_model_wts, fname)
                    prev_best_name = fname
                    print(f'Best model saved to {fname}')
        
        plot("loss", train_loss_history, val_loss_history, epoch, fold, data_name, arch)
        plot("acc", train_acc_history, val_acc_history, epoch, fold, data_name, arch)

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')
    model.load_state_dict(best_model_wts)
    return model

# --- Custom Transforms & Augmentations ---

class Letterbox:
    """
    Custom transform to resize images while preserving aspect ratio by padding.
    """
    def __init__(self, new_size, fill_color=255):
        self.new_size = new_size
        self.fill_color = fill_color

    def __call__(self, img):
        img = np.array(img)
        h, w = img.shape[:2]
        scale = self.new_size / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized_img = cv2.resize(img, (new_w, new_h))
        canvas = np.full((self.new_size, self.new_size, 3), self.fill_color, dtype=np.uint8)
        pad_x = (self.new_size - new_w) // 2
        pad_y = (self.new_size - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized_img
        return Image.fromarray(canvas)

img_aug = iaa.Sequential([
    iaa.Fliplr(p=0.5),
    iaa.SomeOf((0, 1), [
        iaa.Affine(scale={"x": (0.8, 1.2), "y": (0.8, 1.2)},
                   translate_percent={"x": (-0.2, 0.2), "y": (-0.2, 0.2)},
                   rotate=(-90, 90), shear=(-4, 4)),
        iaa.PiecewiseAffine(scale=(0, 0.05)),
    ]),
    iaa.SomeOf((0, 2),[
        iaa.Add((-3, 3)),
        iaa.Multiply((0.95, 1.05), per_channel=0.2),
        iaa.Sharpen(alpha=(0.1, 0.75), lightness=(0.85, 1.15)),
        iaa.WithColorspace(to_colorspace='HSV', from_colorspace='RGB',
                           children=iaa.WithChannels(0, iaa.Add((-20, 20)))),
        iaa.WithColorspace(to_colorspace='HSV', from_colorspace='RGB',
                           children=iaa.WithChannels(1, iaa.Add((-20, 20)))),
        iaa.WithColorspace(to_colorspace='HSV', from_colorspace='RGB',
                           children=iaa.WithChannels(2, iaa.Add((-20, 20)))),
        iaa.AddElementwise((-5, 5)),
        iaa.CoarseDropout((0.0, 0.015), size_percent=(0.02, 0.25)),
        iaa.GaussianBlur(sigma=(0.1, 0.75)),
        iaa.Grayscale(alpha=(0.1, 1.0)),
        iaa.Dropout(p=(0, 0.08), per_channel=0.2),
        iaa.AdditiveGaussianNoise(scale=(0.0, 0.03 * 255), per_channel=0.5),
        iaa.ElasticTransformation(alpha=(0, 1.0), sigma=0.15),
        iaa.weather.Fog(),
    ])
])

# --- Custom Dataset Class ---
class CustomDataset(torch.utils.data.Dataset):
    def __init__(self, image_paths, targets, transform, use_imgaug=False, crop_size):
        self.image_paths = image_paths
        self.targets = targets
        self.transform = transform
        self.use_imgaug = use_imgaug
        self.crop_size = crop_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert('RGB')
            # Capture original size (H, W) BEFORE transforms
            # PIL Image.size returns (width, height)
            w, h = image.size 
            original_size = torch.tensor([h, w], dtype=torch.float32)
        except Exception as e:
            print(f"Warning: Could not read image {img_path}. Returning dummy data. Error: {e}")
            return torch.randn(3, self.crop_size, self.crop_size), torch.tensor(0), torch.tensor([self.crop_size, self.crop_size])

        if self.use_imgaug:
            image = Image.fromarray(img_aug.augment_image(np.array(image)))
        
        image = self.transform(image)
        
        # Return image, label, AND original size
        return image, self.targets[idx], original_size

# --- Main Execution Logic ---

def main(data_name, arch, batch_size, fold, epochs, crop_size, use_scale_aware):
    data_transforms = {
        'train': transforms.Compose([
            Letterbox(crop_size),
            transforms.ToTensor(),
            # ImageNet normalization is correct for ViT-B/16
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            Letterbox(crop_size), 
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]),
    }

    if use_scale_aware:
        print("USING SCALE AWARE POS EMBEDDINGS")
    model_output_dir = f"models/{os.path.basename(data_name)}/{arch}"
    os.makedirs(model_output_dir, exist_ok=True)

    metadata_path = os.path.join(data_name, 'metadata.csv')
    if not os.path.exists(metadata_path):
        print(f"ERROR: Metadata file not found at '{metadata_path}'")
        sys.exit(1)
    
    print(f"Loading metadata from {metadata_path}")
    data = pd.read_csv(metadata_path)

    class_names = sorted(data['class_name'].unique())
    class_to_num = {name: i for i, name in enumerate(class_names)}
    num_classes = len(class_names)
    print(f"Found {num_classes} classes.")

    data['filepath'] = data['filepath'].apply(lambda p: os.path.join(data_name, p))
    X_paths = np.array(data['filepath'])
    Y = np.array([class_to_num[name] for name in data['class_name']])
    groups = np.array(data['original_image_id'])

    permutation = np.random.permutation(len(Y))
    X_paths, Y, groups = X_paths[permutation], Y[permutation], groups[permutation]

    print(f"\nSplitting data for fold {fold}/{num_folds-1} using StratifiedGroupKFold...")
    cv_splitter = StratifiedGroupKFold(n_splits=num_folds, shuffle=True, random_state=42)
    
    all_splits = list(cv_splitter.split(X_paths, Y, groups=groups))
    train_idx, test_idx = all_splits[fold]

    val_split_point = int(len(train_idx) * 0.9)
    val_idx = train_idx[val_split_point:]
    train_idx = train_idx[:val_split_point]

    print(f"Train samples: {len(train_idx)}, Validation samples: {len(val_idx)}, Test samples: {len(test_idx)}")

    image_datasets = {
        'train': CustomDataset(X_paths[train_idx], Y[train_idx], transform=data_transforms['train'], use_imgaug=True, crop_size=crop_size),
        'val': CustomDataset(X_paths[val_idx], Y[val_idx], transform=data_transforms['val'], crop_size=crop_size),
        'test': CustomDataset(X_paths[test_idx], Y[test_idx], transform=data_transforms['val'], crop_size=crop_size) 
    }

    model = initialize_model(arch, num_classes, use_scale_aware)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if torch.cuda.device_count() > 1:
        model = nn.DataParallel(model)
    model.to(device)

    dataloaders_dict = {
        'train': torch.utils.data.DataLoader(image_datasets['train'], batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True),
        'val': torch.utils.data.DataLoader(image_datasets['val'], batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    }

    optimizer = optim.AdamW(
        model.parameters(), 
        lr=0.00001
    )

    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=optimizer.param_groups[0]["lr"],
        steps_per_epoch=len(dataloaders_dict['train']),
        epochs=epochs,
        verbose=False
    )

    criterion = MulticlassFocalLoss(gamma=2)

    train_model(model, dataloaders_dict, device, criterion, optimizer, fold, scheduler, data_name, epochs, arch, use_scale_aware)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="K-Fold Training Script for COCO Sub-images")
    parser.add_argument("--data_name", required=True, help="Path to the dataset directory")
    # Added vit_b16 to choices
    parser.add_argument("--arch", default="vit_b16", choices=["resnet", "mobilenet", "densenet", "convnext", "vit_b16", "vit_b16_bioscan"])
    parser.add_argument("--batch_size", default=16, type=int)
    parser.add_argument("--fold", default=0, type=int, help=f"Which fold to run (0 to {num_folds-1})")
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--crop_size", required=True, type=int)
    parser.add_argument("--use_scale_aware", action='store_true', help="Use scale-aware positional embeddings for ViT")
    args = parser.parse_args()

    if not (0 <= args.fold < num_folds):
        print(f"ERROR: --fold must be between 0 and {num_folds-1}")
        sys.exit(1)

    main(args.data_name, args.arch, args.batch_size, args.fold, args.epochs, args.crop_size, args.use_scale_aware)