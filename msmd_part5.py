"""
MSMDFusion: Multi-Scale Multi-Depth Fusion for KITTI 3D Object Detection
Part 5: Complete Training and Inference Script
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from pathlib import Path
import logging
from datetime import datetime
import json


def setup_logger(log_dir):
    """Setup logging"""
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'train.log')),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description='MSMDFusion Training Script')
    
    parser.add_argument('--config', type=str, required=True,
                       help='Path to config file')
    parser.add_argument('--data_root', type=str, required=True,
                       help='Path to KITTI dataset root')
    parser.add_argument('--output_dir', type=str, default='./output',
                       help='Output directory for models and logs')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint to resume from')
    parser.add_argument('--eval_only', action='store_true',
                       help='Only run evaluation')
    parser.add_argument('--gpus', type=str, default='0',
                       help='GPU IDs to use')
    
    args = parser.parse_args()
    return args


def load_config(config_path):
    """Load configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def create_default_config():
    """Create default configuration"""
    config = {
        # Model
        'model': {
            'num_classes': 3,
            'voxel_size': [0.05, 0.05, 0.1],
            'point_cloud_range': [0, -40, -3, 70.4, 40, 1],
            'max_points_per_voxel': 5,
            'max_voxels': 40000,
            'k_nearest_depths': 6,
        },
        
        # Training
        'training': {
            'batch_size': 2,
            'num_workers': 4,
            'epochs': 80,
            'lr': 0.001,
            'weight_decay': 0.01,
            'lr_scheduler': 'onecycle',
            'warmup_epochs': 5,
            'grad_clip': 35.0,
        },
        
        # Data augmentation
        'augmentation': {
            'flip': True,
            'rotation': [-0.785, 0.785],  # -45 to 45 degrees
            'scaling': [0.95, 1.05],
        },
        
        # Loss weights
        'loss': {
            'cls_weight': 1.0,
            'box_weight': 2.0,
            'dir_weight': 0.2,
        },
        
        # Evaluation
        'evaluation': {
            'conf_thresh': 0.3,
            'nms_thresh': 0.1,
            'max_detections': 100,
        },
        
        # Logging
        'logging': {
            'log_interval': 50,
            'save_interval': 5,
            'vis_interval': 100,
        }
    }
    
    return config


def main():
    """Main training/evaluation script"""
    args = parse_args()
    
    # Setup output directory
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_dir = Path(args.output_dir) / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Setup logger
    logger = setup_logger(output_dir)
    logger.info(f"Output directory: {output_dir}")
    
    # Load config
    if os.path.exists(args.config):
        config = load_config(args.config)
        logger.info(f"Loaded config from {args.config}")
    else:
        config = create_default_config()
        logger.info("Using default configuration")
        
        # Save config
        config_path = output_dir / 'config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        logger.info(f"Saved config to {config_path}")
    
    # Set GPUs
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpus
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Import modules
    from msmd_part1 import KITTIDataset, collate_batch
    from msmd_part2 import MSMDFusion
    from msmd_part3 import Trainer
    from msmd_part4 import run_inference_and_evaluate
    
    # Create datasets
    logger.info("Creating datasets...")
    
    train_dataset = KITTIDataset(
        root_path=args.data_root,
        split='train',
        use_aug=True,
        point_cloud_range=config['model']['point_cloud_range'],
        voxel_size=config['model']['voxel_size'],
        max_points_per_voxel=config['model']['max_points_per_voxel'],
        max_voxels=config['model']['max_voxels']
    )
    
    val_dataset = KITTIDataset(
        root_path=args.data_root,
        split='val',
        use_aug=False,
        point_cloud_range=config['model']['point_cloud_range'],
        voxel_size=config['model']['voxel_size'],
        max_points_per_voxel=config['model']['max_points_per_voxel'],
        max_voxels=config['model']['max_voxels']
    )
    
    logger.info(f"Train dataset: {len(train_dataset)} samples")
    logger.info(f"Val dataset: {len(val_dataset)} samples")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=config['training']['num_workers'],
        pin_memory=True,
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=config['training']['num_workers'],
        pin_memory=True
    )
    
    # Create model
    logger.info("Creating model...")
    model = MSMDFusion(
        num_classes=config['model']['num_classes'],
        voxel_size=config['model']['voxel_size'],
        point_cloud_range=config['model']['point_cloud_range']
    )
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"Total parameters: {total_params:,}")
    logger.info(f"Trainable parameters: {trainable_params:,}")
    
    # Merge configs for trainer
    trainer_config = {
        **config['model'],
        **config['training'],
        **config['loss']
    }
    
    if args.eval_only:
        # Evaluation mode
        logger.info("Running evaluation only...")
        
        if args.resume is None:
            logger.error("Must provide checkpoint path for evaluation")
            return
        
        # Load checkpoint
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        logger.info(f"Loaded checkpoint from {args.resume}")
        
        # Run evaluation
        results = run_inference_and_evaluate(
            model, val_loader, device=device, visualize=True
        )
        
        # Save results
        results_path = output_dir / 'eval_results.json'
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Saved evaluation results to {results_path}")
        
    else:
        # Training mode
        logger.info("Starting training...")
        
        # Create trainer
        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=trainer_config,
            device=device
        )
        
        # Resume from checkpoint if provided
        if args.resume:
            trainer.load_checkpoint(args.resume)
            logger.info(f"Resumed from {args.resume}")
        
        # Train
        try:
            trainer.train()
            logger.info("Training completed successfully!")
            
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
            trainer.save_checkpoint(output_dir / 'interrupted.pth')
            logger.info("Saved interrupted checkpoint")
        
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            import traceback
            traceback.print_exc()
        
        finally:
            # Final evaluation
            logger.info("Running final evaluation...")
            
            # Load best model
            best_model_path = 'best_model.pth'
            if os.path.exists(best_model_path):
                checkpoint = torch.load(best_model_path, map_location=device)
                model.load_state_dict(checkpoint['model_state_dict'])
                logger.info("Loaded best model for final evaluation")
            
            results = run_inference_and_evaluate(
                model, val_loader, device=device, visualize=True
            )
            
            # Save final results
            results_path = output_dir / 'final_results.json'
            with open(results_path, 'w') as f:
                json.dump(results, f, indent=2)
            logger.info(f"Saved final results to {results_path}")


def create_demo_visualization():
    """Create demo visualization with synthetic data"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    # Generate synthetic point cloud
    np.random.seed(42)
    n_points = 10000
    points = np.random.randn(n_points, 4)
    points[:, 0] = points[:, 0] * 30 + 10  # X
    points[:, 1] = points[:, 1] * 20  # Y
    points[:, 2] = points[:, 2] * 1 - 1  # Z
    points[:, 3] = np.random.rand(n_points)  # Intensity
    
    # Generate synthetic boxes
    pred_boxes = np.array([
        [15, 5, -1, 4, 2, 1.5, 0.1],
        [20, -5, -1, 4, 2, 1.5, -0.2],
        [25, 0, -1, 4, 2, 1.5, 0],
    ])
    
    gt_boxes = np.array([
        [15, 5.2, -1, 4, 2, 1.5, 0.15],
        [20, -5.3, -1, 4, 2, 1.5, -0.25],
        [25, 0.1, -1, 4, 2, 1.5, 0.05],
    ])
    
    scores = np.array([0.95, 0.87, 0.92])
    
    # Create synthetic image
    image = np.random.rand(375, 1242, 3)
    
    # Synthetic calibration
    calib = {
        'P2': np.array([[721, 0, 621, 0], [0, 721, 187, 0], [0, 0, 1, 0]]),
        'R0_rect': np.eye(3),
        'Tr_velo_to_cam': np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]])
    }
    
    # Visualize
    from msmd_part4 import VisualizationTools
    vis = VisualizationTools()
    
    vis.visualize_detection_results(
        image, points, pred_boxes, gt_boxes, calib, scores,
        save_path='demo_visualization.png'
    )
    
    print("Created demo visualization: demo_visualization.png")


if __name__ == '__main__':
    # Check if running as demo
    if len(sys.argv) == 1 or (len(sys.argv) == 2 and sys.argv[1] == '--demo'):
        print("Running in demo mode with synthetic data...")
        create_demo_visualization()
    else:
        main()
