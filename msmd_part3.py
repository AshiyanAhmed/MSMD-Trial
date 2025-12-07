"""
MSMDFusion: Multi-Scale Multi-Depth Fusion for KITTI 3D Object Detection
Part 3: Training, Loss Functions, and Optimization
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR
import numpy as np
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
from tqdm import tqdm


class FocalLoss(nn.Module):
    """Focal Loss for classification"""
    
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        """
        Args:
            pred: (B, C, H, W) predictions
            target: (B, H, W) targets
        """
        pred = pred.permute(0, 2, 3, 1).contiguous()  # (B, H, W, C)
        pred = pred.view(-1, pred.size(-1))  # (B*H*W, C)
        target = target.view(-1)  # (B*H*W,)
        
        # Remove ignore index
        valid_mask = target >= 0
        pred = pred[valid_mask]
        target = target[valid_mask]
        
        if len(target) == 0:
            return pred.sum() * 0
        
        ce_loss = F.cross_entropy(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = self.alpha * (1 - pt) ** self.gamma * ce_loss
        
        return focal_loss.mean()


class SmoothL1Loss(nn.Module):
    """Smooth L1 Loss for regression"""
    
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta
    
    def forward(self, pred, target, weights=None):
        """
        Args:
            pred: (N, D) predictions
            target: (N, D) targets
            weights: (N,) optional weights
        """
        diff = torch.abs(pred - target)
        loss = torch.where(
            diff < self.beta,
            0.5 * diff ** 2 / self.beta,
            diff - 0.5 * self.beta
        )
        
        if weights is not None:
            loss = loss * weights.unsqueeze(-1)
        
        return loss.mean()


class DetectionLoss(nn.Module):
    """Combined loss for 3D object detection"""
    
    def __init__(self, num_classes=3):
        super().__init__()
        self.num_classes = num_classes
        
        self.focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
        self.smooth_l1_loss = SmoothL1Loss(beta=1.0)
        
        # Loss weights
        self.cls_weight = 1.0
        self.box_weight = 2.0
        self.dir_weight = 0.2
    
    def generate_targets(self, predictions, gt_boxes_list, grid_size, point_cloud_range, voxel_size):
        """
        Generate training targets from ground truth boxes
        Args:
            predictions: (B, num_classes+7, H, W) model predictions
            gt_boxes_list: list of (N, 7) ground truth boxes for each batch
            grid_size: (H, W) size of the BEV grid
            point_cloud_range: [x_min, y_min, z_min, x_max, y_max, z_max]
            voxel_size: [vx, vy, vz]
        Returns:
            cls_targets: (B, H, W) classification targets
            box_targets: (B, H, W, 7) box regression targets
            reg_weights: (B, H, W) regression weights
        """
        B = predictions.shape[0]
        H, W = grid_size
        
        cls_targets = torch.zeros((B, H, W), dtype=torch.long, device=predictions.device)
        box_targets = torch.zeros((B, H, W, 7), dtype=torch.float32, device=predictions.device)
        reg_weights = torch.zeros((B, H, W), dtype=torch.float32, device=predictions.device)
        
        for b in range(B):
            gt_boxes = gt_boxes_list[b]
            if len(gt_boxes) == 0:
                continue
            
            # Convert boxes to BEV grid coordinates
            gt_boxes_tensor = torch.from_numpy(gt_boxes).float().to(predictions.device)
            
            # Compute center in grid coordinates
            x = gt_boxes_tensor[:, 0]
            y = gt_boxes_tensor[:, 1]
            
            grid_x = ((x - point_cloud_range[0]) / voxel_size[0]).long()
            grid_y = ((y - point_cloud_range[1]) / voxel_size[1]).long()
            
            # Filter boxes within grid
            valid_mask = (grid_x >= 0) & (grid_x < W) & (grid_y >= 0) & (grid_y < H)
            
            if valid_mask.sum() == 0:
                continue
            
            grid_x = grid_x[valid_mask]
            grid_y = grid_y[valid_mask]
            valid_boxes = gt_boxes_tensor[valid_mask]
            
            # Assign targets
            for i in range(len(valid_boxes)):
                gx, gy = grid_x[i], grid_y[i]
                
                # Classification (assume all are class 1 - Car for simplicity)
                cls_targets[b, gy, gx] = 1
                
                # Box regression
                box_targets[b, gy, gx] = valid_boxes[i]
                
                # Regression weight
                reg_weights[b, gy, gx] = 1.0
        
        return cls_targets, box_targets, reg_weights
    
    def forward(self, predictions, gt_boxes_list, grid_size, point_cloud_range, voxel_size):
        """
        Compute detection loss
        Args:
            predictions: dict with 'predictions' key containing (B, C+7, H, W) tensor
            gt_boxes_list: list of ground truth boxes
            grid_size: (H, W)
            point_cloud_range: [x_min, y_min, z_min, x_max, y_max, z_max]
            voxel_size: [vx, vy, vz]
        """
        pred_tensor = predictions['predictions']  # (B, num_classes+7, H, W)
        B, _, H, W = pred_tensor.shape
        
        # Split predictions
        cls_pred = pred_tensor[:, :self.num_classes, :, :]  # (B, num_classes, H, W)
        box_pred = pred_tensor[:, self.num_classes:, :, :]  # (B, 7, H, W)
        
        # Generate targets
        cls_targets, box_targets, reg_weights = self.generate_targets(
            pred_tensor, gt_boxes_list, (H, W), point_cloud_range, voxel_size
        )
        
        # Classification loss
        cls_loss = self.focal_loss(cls_pred, cls_targets)
        
        # Regression loss (only for positive samples)
        pos_mask = reg_weights > 0
        if pos_mask.sum() > 0:
            box_pred_pos = box_pred.permute(0, 2, 3, 1)[pos_mask]  # (N_pos, 7)
            box_targets_pos = box_targets[pos_mask]  # (N_pos, 7)
            
            # Separate losses for different components
            loc_loss = self.smooth_l1_loss(box_pred_pos[:, :3], box_targets_pos[:, :3])
            dim_loss = self.smooth_l1_loss(box_pred_pos[:, 3:6], box_targets_pos[:, 3:6])
            dir_loss = self.smooth_l1_loss(box_pred_pos[:, 6:7], box_targets_pos[:, 6:7])
            
            box_loss = loc_loss + dim_loss + dir_loss * self.dir_weight
        else:
            box_loss = box_pred.sum() * 0
        
        # Total loss
        total_loss = self.cls_weight * cls_loss + self.box_weight * box_loss
        
        return {
            'total_loss': total_loss,
            'cls_loss': cls_loss,
            'box_loss': box_loss,
            'num_positives': pos_mask.sum().item()
        }


class Trainer:
    """Training manager for MSMDFusion"""
    
    def __init__(
        self,
        model,
        train_loader,
        val_loader,
        config: Dict,
        device='cuda'
    ):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.device = device
        
        # Loss function
        self.criterion = DetectionLoss(num_classes=config['num_classes'])
        
        # Optimizer
        self.optimizer = AdamW(
            model.parameters(),
            lr=config['lr'],
            weight_decay=config['weight_decay']
        )
        
        # Scheduler
        self.scheduler = OneCycleLR(
            self.optimizer,
            max_lr=config['lr'],
            epochs=config['epochs'],
            steps_per_epoch=len(train_loader),
            pct_start=0.4,
            anneal_strategy='cos'
        )
        
        # Tracking
        self.epoch = 0
        self.global_step = 0
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
    
    def train_epoch(self):
        """Train for one epoch"""
        self.model.train()
        epoch_losses = []
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            batch = self.move_to_device(batch)
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(batch)
            
            # Compute loss
            loss_dict = self.criterion(
                predictions,
                batch['gt_boxes'],
                grid_size=(predictions['predictions'].shape[2], predictions['predictions'].shape[3]),
                point_cloud_range=self.config['point_cloud_range'],
                voxel_size=self.config['voxel_size']
            )
            
            loss = loss_dict['total_loss']
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=35.0)
            self.optimizer.step()
            self.scheduler.step()
            
            # Track
            epoch_losses.append(loss.item())
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'cls': f"{loss_dict['cls_loss'].item():.4f}",
                'box': f"{loss_dict['box_loss'].item():.4f}",
                'lr': f"{self.scheduler.get_last_lr()[0]:.6f}"
            })
            
            # Visualize periodically
            if batch_idx % 100 == 0:
                self.visualize_predictions(batch, predictions)
        
        avg_loss = np.mean(epoch_losses)
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate(self):
        """Validate the model"""
        self.model.eval()
        val_losses = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                batch = self.move_to_device(batch)
                
                predictions = self.model(batch)
                
                loss_dict = self.criterion(
                    predictions,
                    batch['gt_boxes'],
                    grid_size=(predictions['predictions'].shape[2], predictions['predictions'].shape[3]),
                    point_cloud_range=self.config['point_cloud_range'],
                    voxel_size=self.config['voxel_size']
                )
                
                val_losses.append(loss_dict['total_loss'].item())
        
        avg_val_loss = np.mean(val_losses)
        self.val_losses.append(avg_val_loss)
        
        return avg_val_loss
    
    def train(self):
        """Full training loop"""
        for epoch in range(self.config['epochs']):
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            print(f"\nEpoch {epoch}: Train Loss = {train_loss:.4f}")
            
            # Validate
            val_loss = self.validate()
            print(f"Epoch {epoch}: Val Loss = {val_loss:.4f}")
            
            # Save checkpoint
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pth')
                print(f"Saved best model with val loss: {val_loss:.4f}")
            
            # Save regular checkpoint
            if (epoch + 1) % 5 == 0:
                self.save_checkpoint(f'checkpoint_epoch_{epoch}.pth')
            
            # Plot training curves
            self.plot_training_curves()
    
    def move_to_device(self, batch):
        """Move batch to device"""
        for key in ['images', 'depth_maps', 'voxels', 'voxel_coords', 'voxel_num_points']:
            if key in batch:
                batch[key] = batch[key].to(self.device)
        return batch
    
    def save_checkpoint(self, filename):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'config': self.config
        }
        torch.save(checkpoint, filename)
    
    def load_checkpoint(self, filename):
        """Load model checkpoint"""
        checkpoint = torch.load(filename, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']
        
        print(f"Loaded checkpoint from epoch {self.epoch}")
    
    def plot_training_curves(self):
        """Plot training and validation loss curves"""
        plt.figure(figsize=(12, 5))
        
        plt.subplot(1, 2, 1)
        plt.plot(self.train_losses, label='Train Loss')
        plt.plot(self.val_losses, label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.title('Training and Validation Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(1, 2, 2)
        if len(self.train_losses) > 10:
            # Plot recent losses
            recent = 10
            plt.plot(range(len(self.train_losses)-recent, len(self.train_losses)), 
                    self.train_losses[-recent:], label='Train Loss')
            plt.plot(range(len(self.val_losses)-recent, len(self.val_losses)), 
                    self.val_losses[-recent:], label='Val Loss')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.title('Recent Loss')
            plt.legend()
            plt.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
    
    def visualize_predictions(self, batch, predictions, num_samples=2):
        """Visualize model predictions"""
        self.model.eval()
        
        pred_tensor = predictions['predictions'].detach().cpu()
        images = batch['images'].cpu()
        
        B = min(num_samples, pred_tensor.shape[0])
        
        fig, axes = plt.subplots(B, 3, figsize=(15, 5*B))
        if B == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(B):
            # Original image
            img = images[i].permute(1, 2, 0).numpy()
            img = (img - img.min()) / (img.max() - img.min())
            axes[i, 0].imshow(img)
            axes[i, 0].set_title(f'Sample {i}: Image')
            axes[i, 0].axis('off')
            
            # Classification heatmap
            cls_pred = pred_tensor[i, :self.config['num_classes']].max(dim=0)[0]
            axes[i, 1].imshow(cls_pred, cmap='hot')
            axes[i, 1].set_title('Classification Heatmap')
            axes[i, 1].axis('off')
            
            # BEV features
            bev_feat = predictions['bev_features'][i].detach().cpu()
            bev_vis = bev_feat.mean(dim=0)
            axes[i, 2].imshow(bev_vis, cmap='viridis')
            axes[i, 2].set_title('BEV Features')
            axes[i, 2].axis('off')
        
        plt.tight_layout()
        plt.savefig(f'predictions_step_{self.global_step}.png', dpi=150, bbox_inches='tight')
        plt.close()
        
        self.model.train()


def main():
    """Main training script"""
    from msmd_part1 import KITTIDataset, collate_batch
    from msmd_part2 import MSMDFusion
    from torch.utils.data import DataLoader
    
    # Configuration
    config = {
        'num_classes': 3,
        'point_cloud_range': [0, -40, -3, 70.4, 40, 1],
        'voxel_size': [0.05, 0.05, 0.1],
        'max_points_per_voxel': 5,
        'max_voxels': 40000,
        'lr': 0.001,
        'weight_decay': 0.01,
        'epochs': 80,
        'batch_size': 2,
        'num_workers': 4,
    }
    
    # Create datasets
    train_dataset = KITTIDataset(
        root_path='/path/to/kitti',  # Update this
        split='train',
        use_aug=True,
        point_cloud_range=config['point_cloud_range'],
        voxel_size=config['voxel_size']
    )
    
    val_dataset = KITTIDataset(
        root_path='/path/to/kitti',  # Update this
        split='val',
        use_aug=False,
        point_cloud_range=config['point_cloud_range'],
        voxel_size=config['voxel_size']
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    # Create model
    model = MSMDFusion(
        num_classes=config['num_classes'],
        voxel_size=config['voxel_size'],
        point_cloud_range=config['point_cloud_range']
    )
    
    # Create trainer
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config,
        device='cuda' if torch.cuda.is_available() else 'cpu'
    )
    
    # Train
    trainer.train()


if __name__ == '__main__':
    main()
