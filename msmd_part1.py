"""
MSMDFusion: Multi-Scale Multi-Depth Fusion for KITTI 3D Object Detection
Part 1: Data Loading and Preprocessing
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
import cv2
from typing import Dict, List, Tuple, Optional
import pickle
from pathlib import Path
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class KITTIDataset(Dataset):
    """KITTI 3D Object Detection Dataset Loader"""
    
    CLASSES = ['Car', 'Pedestrian', 'Cyclist']
    
    def __init__(
        self,
        root_path: str,
        split: str = 'train',
        use_aug: bool = True,
        point_cloud_range: List[float] = [0, -40, -3, 70.4, 40, 1],
        voxel_size: List[float] = [0.05, 0.05, 0.1],
        max_points_per_voxel: int = 5,
        max_voxels: int = 40000,
    ):
        """
        Args:
            root_path: Path to KITTI dataset root
            split: 'train', 'val', or 'test'
            use_aug: Whether to use data augmentation
            point_cloud_range: [x_min, y_min, z_min, x_max, y_max, z_max]
            voxel_size: [vx, vy, vz] in meters
            max_points_per_voxel: Maximum points in a voxel
            max_voxels: Maximum number of voxels
        """
        self.root_path = Path(root_path)
        self.split = split
        self.use_aug = use_aug
        self.point_cloud_range = np.array(point_cloud_range)
        self.voxel_size = np.array(voxel_size)
        self.max_points_per_voxel = max_points_per_voxel
        self.max_voxels = max_voxels
        
        # Setup paths
        self.lidar_path = self.root_path / 'training' / 'velodyne'
        self.image_path = self.root_path / 'training' / 'image_2'
        self.calib_path = self.root_path / 'training' / 'calib'
        self.label_path = self.root_path / 'training' / 'label_2'
        
        # Load split file
        split_file = self.root_path / 'ImageSets' / f'{split}.txt'
        with open(split_file, 'r') as f:
            self.sample_ids = [line.strip() for line in f.readlines()]
        
        print(f"Loaded {len(self.sample_ids)} samples for {split} split")
    
    def __len__(self) -> int:
        return len(self.sample_ids)
    
    def get_lidar(self, idx: str) -> np.ndarray:
        """Load LiDAR point cloud"""
        lidar_file = self.lidar_path / f'{idx}.bin'
        points = np.fromfile(str(lidar_file), dtype=np.float32).reshape(-1, 4)
        return points
    
    def get_image(self, idx: str) -> np.ndarray:
        """Load camera image"""
        img_file = self.image_path / f'{idx}.png'
        img = cv2.imread(str(img_file))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return img
    
    def get_calib(self, idx: str) -> Dict:
        """Load calibration matrices"""
        calib_file = self.calib_path / f'{idx}.txt'
        calib_dict = {}
        
        with open(calib_file, 'r') as f:
            for line in f.readlines():
                key, *values = line.strip().split()
                if key.endswith(':'):
                    key = key[:-1]
                calib_dict[key] = np.array([float(v) for v in values])
        
        # Reshape matrices
        calib_dict['P2'] = calib_dict['P2'].reshape(3, 4)
        calib_dict['R0_rect'] = calib_dict['R0_rect'].reshape(3, 3)
        calib_dict['Tr_velo_to_cam'] = calib_dict['Tr_velo_to_cam'].reshape(3, 4)
        
        return calib_dict
    
    def get_labels(self, idx: str) -> List[Dict]:
        """Load 3D object labels"""
        label_file = self.label_path / f'{idx}.txt'
        if not label_file.exists():
            return []
        
        objects = []
        with open(label_file, 'r') as f:
            for line in f.readlines():
                parts = line.strip().split()
                if len(parts) < 15:
                    continue
                
                obj = {
                    'type': parts[0],
                    'truncated': float(parts[1]),
                    'occluded': int(parts[2]),
                    'alpha': float(parts[3]),
                    'bbox': np.array([float(x) for x in parts[4:8]]),  # 2D bbox
                    'dimensions': np.array([float(x) for x in parts[8:11]]),  # h,w,l
                    'location': np.array([float(x) for x in parts[11:14]]),  # x,y,z in cam
                    'rotation_y': float(parts[14]),
                }
                
                if obj['type'] in self.CLASSES:
                    objects.append(obj)
        
        return objects
    
    def project_rect_to_velo(self, pts_rect: np.ndarray, calib: Dict) -> np.ndarray:
        """Project points from rectified camera coordinates to velodyne coordinates"""
        # pts_rect: (N, 3)
        R0_rect = calib['R0_rect']
        Tr_velo_to_cam = calib['Tr_velo_to_cam']
        
        # Inverse of rectification
        pts_cam = pts_rect @ np.linalg.inv(R0_rect).T
        
        # Add homogeneous coordinate
        pts_cam_hom = np.hstack([pts_cam, np.ones((pts_cam.shape[0], 1))])
        
        # Inverse of Tr_velo_to_cam
        Tr_cam_to_velo = np.linalg.inv(
            np.vstack([Tr_velo_to_cam, [0, 0, 0, 1]])
        )[:3, :]
        
        pts_velo = pts_cam_hom @ Tr_cam_to_velo.T
        return pts_velo
    
    def project_velo_to_image(self, pts_velo: np.ndarray, calib: Dict) -> Tuple[np.ndarray, np.ndarray]:
        """Project velodyne points to image plane"""
        # pts_velo: (N, 3) or (N, 4)
        if pts_velo.shape[1] == 4:
            pts_velo = pts_velo[:, :3]
        
        # Add homogeneous coordinate
        pts_velo_hom = np.hstack([pts_velo, np.ones((pts_velo.shape[0], 1))])
        
        # Transform to camera coordinates
        Tr_velo_to_cam = calib['Tr_velo_to_cam']
        pts_cam = pts_velo_hom @ Tr_velo_to_cam.T
        
        # Rectify
        R0_rect = calib['R0_rect']
        pts_cam_rect = pts_cam @ R0_rect.T
        
        # Project to image
        P2 = calib['P2']
        pts_cam_rect_hom = np.hstack([pts_cam_rect, np.ones((pts_cam_rect.shape[0], 1))])
        pts_img = pts_cam_rect_hom @ P2.T
        
        # Normalize by depth
        pts_img[:, 0] /= pts_img[:, 2]
        pts_img[:, 1] /= pts_img[:, 2]
        
        depths = pts_img[:, 2]
        pts_img = pts_img[:, :2]
        
        return pts_img, depths
    
    def create_depth_map(self, points: np.ndarray, calib: Dict, img_shape: Tuple) -> np.ndarray:
        """Create sparse depth map from LiDAR points"""
        H, W = img_shape[:2]
        depth_map = np.zeros((H, W), dtype=np.float32)
        
        pts_img, depths = self.project_velo_to_image(points, calib)
        
        # Filter points within image bounds
        mask = (pts_img[:, 0] >= 0) & (pts_img[:, 0] < W) & \
               (pts_img[:, 1] >= 0) & (pts_img[:, 1] < H) & \
               (depths > 0)
        
        pts_img = pts_img[mask].astype(np.int32)
        depths = depths[mask]
        
        # Fill depth map (keep closest depth for each pixel)
        for (u, v), d in zip(pts_img, depths):
            if depth_map[v, u] == 0 or d < depth_map[v, u]:
                depth_map[v, u] = d
        
        return depth_map
    
    def boxes_to_corners_3d(self, boxes: np.ndarray) -> np.ndarray:
        """
        Convert boxes to corners in LiDAR coordinates
        boxes: (N, 7) [x, y, z, l, w, h, ry]
        Returns: (N, 8, 3)
        """
        N = boxes.shape[0]
        corners = np.zeros((N, 8, 3), dtype=np.float32)
        
        for i, box in enumerate(boxes):
            x, y, z, l, w, h, ry = box
            
            # 3D box corners (template)
            x_corners = [l/2, l/2, -l/2, -l/2, l/2, l/2, -l/2, -l/2]
            y_corners = [0, 0, 0, 0, -h, -h, -h, -h]
            z_corners = [w/2, -w/2, -w/2, w/2, w/2, -w/2, -w/2, w/2]
            
            corners_3d = np.vstack([x_corners, y_corners, z_corners])
            
            # Rotate
            rot_mat = np.array([
                [np.cos(ry), 0, np.sin(ry)],
                [0, 1, 0],
                [-np.sin(ry), 0, np.cos(ry)]
            ])
            corners_3d = rot_mat @ corners_3d
            
            # Translate
            corners_3d[0, :] += x
            corners_3d[1, :] += y
            corners_3d[2, :] += z
            
            corners[i] = corners_3d.T
        
        return corners
    
    def augment_data(self, points: np.ndarray, boxes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Apply data augmentation"""
        # Random flip
        if np.random.rand() < 0.5:
            points[:, 1] = -points[:, 1]
            boxes[:, 1] = -boxes[:, 1]
            boxes[:, 6] = -boxes[:, 6]
        
        # Random rotation
        noise_rotation = np.random.uniform(-np.pi/4, np.pi/4)
        rot_mat = np.array([
            [np.cos(noise_rotation), -np.sin(noise_rotation), 0],
            [np.sin(noise_rotation), np.cos(noise_rotation), 0],
            [0, 0, 1]
        ])
        points[:, :3] = points[:, :3] @ rot_mat.T
        boxes[:, :3] = boxes[:, :3] @ rot_mat.T
        boxes[:, 6] += noise_rotation
        
        # Random scaling
        noise_scale = np.random.uniform(0.95, 1.05)
        points[:, :3] *= noise_scale
        boxes[:, :3] *= noise_scale
        boxes[:, 3:6] *= noise_scale
        
        return points, boxes
    
    def voxelize(self, points: np.ndarray) -> Dict:
        """Convert points to voxels"""
        # Filter points within range
        mask = (points[:, 0] >= self.point_cloud_range[0]) & \
               (points[:, 0] < self.point_cloud_range[3]) & \
               (points[:, 1] >= self.point_cloud_range[1]) & \
               (points[:, 1] < self.point_cloud_range[4]) & \
               (points[:, 2] >= self.point_cloud_range[2]) & \
               (points[:, 2] < self.point_cloud_range[5])
        points = points[mask]
        
        # Compute voxel coordinates
        voxel_coords = np.floor(
            (points[:, :3] - self.point_cloud_range[:3]) / self.voxel_size
        ).astype(np.int32)
        
        # Create voxel dictionary
        voxel_dict = {}
        for i, coord in enumerate(voxel_coords):
            key = tuple(coord)
            if key not in voxel_dict:
                voxel_dict[key] = []
            if len(voxel_dict[key]) < self.max_points_per_voxel:
                voxel_dict[key].append(points[i])
        
        # Convert to arrays
        num_voxels = min(len(voxel_dict), self.max_voxels)
        voxels = np.zeros((num_voxels, self.max_points_per_voxel, points.shape[1]), dtype=np.float32)
        coords = np.zeros((num_voxels, 3), dtype=np.int32)
        num_points = np.zeros(num_voxels, dtype=np.int32)
        
        for i, (coord, pts) in enumerate(list(voxel_dict.items())[:num_voxels]):
            pts_array = np.array(pts)
            voxels[i, :len(pts)] = pts_array
            coords[i] = coord
            num_points[i] = len(pts)
        
        return {
            'voxels': voxels,
            'coordinates': coords,
            'num_points': num_points
        }
    
    def __getitem__(self, index: int) -> Dict:
        """Get a sample"""
        idx = self.sample_ids[index]
        
        # Load data
        points = self.get_lidar(idx)
        image = self.get_image(idx)
        calib = self.get_calib(idx)
        labels = self.get_labels(idx)
        
        # Convert labels to boxes in velodyne coordinates
        gt_boxes = []
        gt_names = []
        for obj in labels:
            # Convert from camera to velodyne
            loc_cam = obj['location'].reshape(1, 3)
            loc_velo = self.project_rect_to_velo(loc_cam, calib)[0]
            
            h, w, l = obj['dimensions']
            ry = obj['rotation_y']
            
            # Box in velodyne: [x, y, z, l, w, h, ry]
            box = np.array([loc_velo[0], loc_velo[1], loc_velo[2], l, w, h, ry])
            gt_boxes.append(box)
            gt_names.append(obj['type'])
        
        gt_boxes = np.array(gt_boxes).reshape(-1, 7) if gt_boxes else np.zeros((0, 7))
        
        # Augmentation
        if self.use_aug and self.split == 'train':
            points, gt_boxes = self.augment_data(points, gt_boxes)
        
        # Create depth map
        depth_map = self.create_depth_map(points, calib, image.shape)
        
        # Voxelize
        voxel_dict = self.voxelize(points)
        
        return {
            'points': points,
            'image': image,
            'depth_map': depth_map,
            'gt_boxes': gt_boxes,
            'gt_names': gt_names,
            'voxels': voxel_dict['voxels'],
            'voxel_coords': voxel_dict['coordinates'],
            'voxel_num_points': voxel_dict['num_points'],
            'calib': calib,
            'sample_idx': idx
        }


def collate_batch(batch_list: List[Dict]) -> Dict:
    """Collate function for DataLoader"""
    batch_size = len(batch_list)
    
    # Stack images
    images = np.stack([b['image'] for b in batch_list], axis=0)
    depth_maps = np.stack([b['depth_map'] for b in batch_list], axis=0)
    
    # Concatenate voxels with batch index
    voxels_list = []
    coords_list = []
    num_points_list = []
    
    for i, b in enumerate(batch_list):
        voxels_list.append(b['voxels'])
        # Add batch index as first coordinate
        coords = np.pad(b['voxel_coords'], ((0, 0), (1, 0)), 
                       constant_values=i)
        coords_list.append(coords)
        num_points_list.append(b['voxel_num_points'])
    
    voxels = np.concatenate(voxels_list, axis=0)
    coords = np.concatenate(coords_list, axis=0)
    num_points = np.concatenate(num_points_list, axis=0)
    
    # Stack ground truth boxes
    gt_boxes = [b['gt_boxes'] for b in batch_list]
    gt_names = [b['gt_names'] for b in batch_list]
    
    return {
        'images': torch.from_numpy(images).permute(0, 3, 1, 2).float(),  # B, C, H, W
        'depth_maps': torch.from_numpy(depth_maps).unsqueeze(1).float(),  # B, 1, H, W
        'voxels': torch.from_numpy(voxels).float(),
        'voxel_coords': torch.from_numpy(coords).int(),
        'voxel_num_points': torch.from_numpy(num_points).int(),
        'gt_boxes': gt_boxes,
        'gt_names': gt_names,
        'batch_size': batch_size,
        'calib': [b['calib'] for b in batch_list],
        'sample_idx': [b['sample_idx'] for b in batch_list]
    }


# Visualization functions
def visualize_sample(dataset: KITTIDataset, index: int, save_path: Optional[str] = None):
    """Visualize a dataset sample"""
    sample = dataset[index]
    
    fig = plt.figure(figsize=(20, 10))
    
    # Plot image
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.imshow(sample['image'])
    ax1.set_title('Camera Image')
    ax1.axis('off')
    
    # Plot depth map
    ax2 = fig.add_subplot(2, 3, 2)
    im = ax2.imshow(sample['depth_map'], cmap='jet')
    ax2.set_title('Sparse Depth Map')
    ax2.axis('off')
    plt.colorbar(im, ax=ax2)
    
    # Plot BEV
    ax3 = fig.add_subplot(2, 3, 3)
    points = sample['points']
    mask = points[:, 2] > -1.5  # Filter ground
    ax3.scatter(points[mask, 0], points[mask, 1], c=points[mask, 2], 
               s=0.5, cmap='jet')
    ax3.set_xlabel('X')
    ax3.set_ylabel('Y')
    ax3.set_title('BEV Point Cloud')
    ax3.axis('equal')
    
    # Plot 3D point cloud
    ax4 = fig.add_subplot(2, 3, 4, projection='3d')
    sample_points = points[::10]  # Downsample for visualization
    ax4.scatter(sample_points[:, 0], sample_points[:, 1], sample_points[:, 2],
               c=sample_points[:, 2], s=0.5, cmap='jet')
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z')
    ax4.set_title('3D Point Cloud')
    
    # Plot GT boxes in BEV
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.scatter(points[mask, 0], points[mask, 1], c='gray', s=0.5, alpha=0.3)
    
    if len(sample['gt_boxes']) > 0:
        corners = dataset.boxes_to_corners_3d(sample['gt_boxes'])
        for corner, name in zip(corners, sample['gt_names']):
            # Draw bottom rectangle
            bottom_corners = corner[:4]
            bottom_corners = np.vstack([bottom_corners, bottom_corners[0]])
            ax5.plot(bottom_corners[:, 0], bottom_corners[:, 2], 'r-', linewidth=2)
            ax5.text(corner[0, 0], corner[0, 2], name, fontsize=8)
    
    ax5.set_xlabel('X')
    ax5.set_ylabel('Z')
    ax5.set_title('GT Boxes (BEV)')
    ax5.axis('equal')
    
    # Print statistics
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    stats_text = f"""
    Sample: {sample['sample_idx']}
    Points: {len(points)}
    Voxels: {len(sample['voxels'])}
    GT Boxes: {len(sample['gt_boxes'])}
    Classes: {', '.join(set(sample['gt_names']))}
    Image Shape: {sample['image'].shape}
    Depth Map Non-zero: {np.sum(sample['depth_map'] > 0)}
    """
    ax6.text(0.1, 0.5, stats_text, fontsize=12, family='monospace')
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    # Test data loading
    dataset = KITTIDataset(
        root_path='/path/to/kitti',  # Update this path
        split='train'
    )
    
    print(f"Dataset size: {len(dataset)}")
    
    # Visualize first sample
    visualize_sample(dataset, 0, 'sample_visualization.png')
    
    # Test dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=4
    )
    
    for batch in dataloader:
        print("\nBatch keys:", batch.keys())
        print("Images shape:", batch['images'].shape)
        print("Voxels shape:", batch['voxels'].shape)
        print("Coords shape:", batch['voxel_coords'].shape)
        break
