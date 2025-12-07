"""
MSMDFusion: Multi-Scale Multi-Depth Fusion for KITTI 3D Object Detection
Part 6: Advanced Model Components, Post-processing, and Utilities
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, List, Tuple, Optional
from scipy.spatial import cKDTree
import cv2


class VoxelSubsampling(nn.Module):
    """
    Efficient voxel subsampling for retrieving LiDAR references in GMA-Conv
    As mentioned in the paper's supplementary material
    """
    
    def __init__(self, subsample_stride=2):
        super().__init__()
        self.subsample_stride = subsample_stride
    
    def forward(self, voxel_features, voxel_coords):
        """
        Subsample voxels to reduce computation in nearest neighbor search
        Args:
            voxel_features: (N, C) tensor
            voxel_coords: (N, 4) [batch_idx, z, y, x]
        Returns:
            subsampled_features: (M, C) where M < N
            subsampled_coords: (M, 4)
            subsample_indices: (M,) indices in original voxels
        """
        stride = self.subsample_stride
        
        # Create hash for each voxel coordinate
        coords_hash = voxel_coords[:, 0] * 100000000 + \
                     (voxel_coords[:, 1] // stride) * 1000000 + \
                     (voxel_coords[:, 2] // stride) * 1000 + \
                     (voxel_coords[:, 3] // stride)
        
        # Find unique subsampled voxels
        unique_hash, inverse_indices = torch.unique(coords_hash, return_inverse=True)
        
        # Aggregate features in subsampled voxels (use max pooling)
        num_unique = len(unique_hash)
        subsampled_features = torch.zeros(
            (num_unique, voxel_features.shape[1]),
            device=voxel_features.device
        )
        
        for i in range(num_unique):
            mask = inverse_indices == i
            subsampled_features[i] = voxel_features[mask].max(dim=0)[0]
        
        # Get representative coordinates
        first_occurrence = torch.zeros(num_unique, dtype=torch.long, device=voxel_coords.device)
        for i in range(len(voxel_coords)):
            idx = inverse_indices[i]
            if first_occurrence[idx] == 0:
                first_occurrence[idx] = i
        
        subsampled_coords = voxel_coords[first_occurrence]
        
        return subsampled_features, subsampled_coords, first_occurrence


class ImprovedGMAConv(nn.Module):
    """
    Improved Gated Modality-Aware Convolution with efficient nearest neighbor search
    """
    
    def __init__(self, lidar_channels, camera_channels, output_channels, 
                 subsample_stride=2, search_radius=2.0):
        super().__init__()
        
        self.lidar_channels = lidar_channels
        self.camera_channels = camera_channels
        self.output_channels = output_channels
        self.search_radius = search_radius
        
        # Voxel subsampling for efficient reference retrieval
        self.voxel_subsample = VoxelSubsampling(subsample_stride)
        
        # Gate network
        self.gate_net = nn.Sequential(
            nn.Linear(lidar_channels, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, camera_channels),
            nn.ReLU()
        )
        
        # Modality-specific feature transformations
        self.lidar_transform = nn.Sequential(
            nn.Linear(lidar_channels, output_channels),
            nn.BatchNorm1d(output_channels),
            nn.ReLU()
        )
        
        self.camera_transform = nn.Sequential(
            nn.Linear(camera_channels, output_channels),
            nn.BatchNorm1d(output_channels),
            nn.ReLU()
        )
        
        self.fused_transform = nn.Sequential(
            nn.Linear(lidar_channels + camera_channels, output_channels),
            nn.BatchNorm1d(output_channels),
            nn.ReLU()
        )
        
        # Aggregation
        self.aggregate = nn.Sequential(
            nn.Linear(output_channels, output_channels),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(),
            nn.Linear(output_channels, output_channels)
        )
    
    def find_nearest_neighbors(self, camera_coords, lidar_coords, k=1):
        """
        Find k-nearest LiDAR voxels for each camera voxel
        Args:
            camera_coords: (N_c, 4) [batch_idx, z, y, x]
            lidar_coords: (N_l, 4) [batch_idx, z, y, x]
            k: number of nearest neighbors
        Returns:
            nn_indices: (N_c, k) indices in lidar_coords
            nn_distances: (N_c, k) distances
        """
        device = camera_coords.device
        batch_size = camera_coords[:, 0].max().item() + 1
        
        all_nn_indices = []
        all_nn_distances = []
        
        for b in range(batch_size):
            # Filter by batch
            cam_mask = camera_coords[:, 0] == b
            lidar_mask = lidar_coords[:, 0] == b
            
            if not cam_mask.any() or not lidar_mask.any():
                # No voxels in this batch
                continue
            
            cam_coords_b = camera_coords[cam_mask, 1:].cpu().numpy()
            lidar_coords_b = lidar_coords[lidar_mask, 1:].cpu().numpy()
            
            # Build KD-tree
            tree = cKDTree(lidar_coords_b)
            
            # Query k-nearest neighbors
            distances, indices = tree.query(cam_coords_b, k=k)
            
            # Convert back to global indices
            lidar_global_indices = torch.where(lidar_mask)[0].cpu().numpy()
            global_indices = lidar_global_indices[indices]
            
            all_nn_indices.append(torch.from_numpy(global_indices).to(device))
            all_nn_distances.append(torch.from_numpy(distances).to(device))
        
        if len(all_nn_indices) == 0:
            return None, None
        
        nn_indices = torch.cat(all_nn_indices, dim=0)
        nn_distances = torch.cat(all_nn_distances, dim=0)
        
        return nn_indices, nn_distances
    
    def forward(self, lidar_voxels, camera_voxels):
        """
        Forward pass with efficient gated fusion
        """
        # Extract features and coordinates
        lidar_features = lidar_voxels.features
        lidar_coords = lidar_voxels.indices
        camera_features = camera_voxels.features
        camera_coords = camera_voxels.indices
        
        # Subsample LiDAR voxels for efficient reference retrieval
        lidar_sub_features, lidar_sub_coords, _ = self.voxel_subsample(
            lidar_features, lidar_coords
        )
        
        # Find nearest LiDAR voxels for camera voxels
        nn_indices, nn_distances = self.find_nearest_neighbors(
            camera_coords, lidar_sub_coords, k=1
        )
        
        if nn_indices is not None:
            # Apply gating
            lidar_ref_features = lidar_sub_features[nn_indices.squeeze(-1)]
            gate_values = self.gate_net(lidar_ref_features)
            camera_gated = camera_features * gate_values
        else:
            camera_gated = camera_features
        
        # Transform features
        lidar_out = self.lidar_transform(lidar_features)
        camera_out = self.camera_transform(camera_gated)
        
        # Combine features (simplified - align by coordinates in practice)
        # Here we do simple feature-level fusion
        fused_features = lidar_out + camera_out
        
        # Aggregate
        final_features = self.aggregate(fused_features)
        
        # Return as sparse tensor
        output = lidar_voxels.replace_feature(final_features)
        
        return output


class CenterNetHead(nn.Module):
    """
    Detection head based on CenterNet for KITTI
    Predicts heatmap + box parameters
    """
    
    def __init__(self, in_channels=256, num_classes=3, head_channels=64):
        super().__init__()
        
        self.num_classes = num_classes
        
        # Shared feature extraction
        self.shared_conv = nn.Sequential(
            nn.Conv2d(in_channels, head_channels, 3, padding=1),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(),
            nn.Conv2d(head_channels, head_channels, 3, padding=1),
            nn.BatchNorm2d(head_channels),
            nn.ReLU(),
        )
        
        # Heatmap head (classification)
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(head_channels, num_classes, 1)
        )
        
        # Box regression heads
        self.offset_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(head_channels, 2, 1)  # x, y offset
        )
        
        self.size_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(head_channels, 3, 1)  # l, w, h
        )
        
        self.height_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(head_channels, 1, 1)  # z
        )
        
        self.rotation_head = nn.Sequential(
            nn.Conv2d(head_channels, head_channels, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(head_channels, 2, 1)  # sin, cos of rotation
        )
        
        # Initialize weights
        self.init_weights()
    
    def init_weights(self):
        """Initialize weights"""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
        
        # Special initialization for heatmap head (focal loss)
        prior_prob = 0.01
        bias_value = -np.log((1 - prior_prob) / prior_prob)
        nn.init.constant_(self.heatmap_head[-1].bias, bias_value)
    
    def forward(self, x):
        """
        Args:
            x: (B, C, H, W) BEV features
        Returns:
            dict with predictions
        """
        # Shared features
        features = self.shared_conv(x)
        
        # Predictions
        heatmap = self.heatmap_head(features)  # (B, num_classes, H, W)
        offset = self.offset_head(features)  # (B, 2, H, W)
        size = self.size_head(features)  # (B, 3, H, W)
        height = self.height_head(features)  # (B, 1, H, W)
        rotation = self.rotation_head(features)  # (B, 2, H, W)
        
        # Apply sigmoid to heatmap
        heatmap = torch.sigmoid(heatmap)
        
        return {
            'heatmap': heatmap,
            'offset': offset,
            'size': size,
            'height': height,
            'rotation': rotation
        }


class PostProcessor:
    """Post-processing for detection results"""
    
    def __init__(self, conf_thresh=0.3, nms_thresh=0.1, max_detections=100,
                 point_cloud_range=[0, -40, -3, 70.4, 40, 1],
                 voxel_size=[0.05, 0.05, 0.1]):
        self.conf_thresh = conf_thresh
        self.nms_thresh = nms_thresh
        self.max_detections = max_detections
        self.point_cloud_range = point_cloud_range
        self.voxel_size = voxel_size
    
    def decode_predictions(self, predictions, batch_size):
        """
        Decode network predictions to 3D boxes
        Args:
            predictions: dict with 'heatmap', 'offset', 'size', 'height', 'rotation'
            batch_size: int
        Returns:
            list of detected boxes for each batch item
        """
        heatmap = predictions['heatmap']  # (B, num_classes, H, W)
        offset = predictions['offset']  # (B, 2, H, W)
        size = predictions['size']  # (B, 3, H, W)
        height = predictions['height']  # (B, 1, H, W)
        rotation = predictions['rotation']  # (B, 2, H, W)
        
        B, C, H, W = heatmap.shape
        
        # Find local maxima (simple approach)
        heatmap_max = F.max_pool2d(heatmap, kernel_size=3, stride=1, padding=1)
        keep = (heatmap == heatmap_max).float()
        heatmap = heatmap * keep
        
        batch_boxes = []
        batch_scores = []
        batch_classes = []
        
        for b in range(B):
            boxes = []
            scores = []
            classes = []
            
            for c in range(C):
                # Get detection locations
                heat = heatmap[b, c]
                mask = heat > self.conf_thresh
                
                if not mask.any():
                    continue
                
                # Get coordinates
                ys, xs = mask.nonzero(as_tuple=True)
                
                for y, x in zip(ys, xs):
                    score = heat[y, x].item()
                    
                    # Decode box
                    off_x = offset[b, 0, y, x].item()
                    off_y = offset[b, 1, y, x].item()
                    
                    # Grid coordinates with offset
                    grid_x = x.item() + off_x
                    grid_y = y.item() + off_y
                    
                    # Convert to world coordinates
                    world_x = grid_x * self.voxel_size[0] + self.point_cloud_range[0]
                    world_y = grid_y * self.voxel_size[1] + self.point_cloud_range[1]
                    world_z = height[b, 0, y, x].item()
                    
                    # Size
                    l = size[b, 0, y, x].item()
                    w = size[b, 1, y, x].item()
                    h = size[b, 2, y, x].item()
                    
                    # Rotation
                    sin_r = rotation[b, 0, y, x].item()
                    cos_r = rotation[b, 1, y, x].item()
                    ry = np.arctan2(sin_r, cos_r)
                    
                    box = np.array([world_x, world_y, world_z, l, w, h, ry])
                    
                    boxes.append(box)
                    scores.append(score)
                    classes.append(c)
            
            if len(boxes) > 0:
                boxes = np.array(boxes)
                scores = np.array(scores)
                classes = np.array(classes)
                
                # NMS
                keep_indices = self.nms_bev(boxes, scores, self.nms_thresh)
                
                boxes = boxes[keep_indices]
                scores = scores[keep_indices]
                classes = classes[keep_indices]
                
                # Limit detections
                if len(boxes) > self.max_detections:
                    top_indices = np.argsort(scores)[::-1][:self.max_detections]
                    boxes = boxes[top_indices]
                    scores = scores[top_indices]
                    classes = classes[top_indices]
            else:
                boxes = np.zeros((0, 7))
                scores = np.zeros(0)
                classes = np.zeros(0, dtype=np.int32)
            
            batch_boxes.append(boxes)
            batch_scores.append(scores)
            batch_classes.append(classes)
        
        return batch_boxes, batch_scores, batch_classes
    
    def nms_bev(self, boxes, scores, thresh):
        """
        Non-maximum suppression in BEV
        Args:
            boxes: (N, 7) [x, y, z, l, w, h, ry]
            scores: (N,)
            thresh: IoU threshold
        Returns:
            keep: list of indices to keep
        """
        if len(boxes) == 0:
            return []
        
        # Sort by score
        order = scores.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            # Compute IoU with remaining boxes
            ious = np.array([self.iou_bev(boxes[i], boxes[j]) for j in order[1:]])
            
            # Keep boxes with IoU < threshold
            inds = np.where(ious <= thresh)[0]
            order = order[inds + 1]
        
        return keep
    
    def iou_bev(self, box1, box2):
        """Compute IoU in BEV"""
        from shapely.geometry import Polygon
        
        def get_corners(box):
            x, y, z, l, w, h, ry = box
            corners = np.array([
                [l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]
            ])
            rot_mat = np.array([[np.cos(ry), -np.sin(ry)], [np.sin(ry), np.cos(ry)]])
            corners = corners @ rot_mat.T
            corners[:, 0] += x
            corners[:, 1] += y
            return corners
        
        corners1 = get_corners(box1)
        corners2 = get_corners(box2)
        
        poly1 = Polygon(corners1)
        poly2 = Polygon(corners2)
        
        try:
            intersection = poly1.intersection(poly2).area
            union = poly1.union(poly2).area
            iou = intersection / (union + 1e-8)
        except:
            iou = 0.0
        
        return iou


class DataAugmentation:
    """Advanced data augmentation for training"""
    
    @staticmethod
    def random_flip(points, boxes, prob=0.5):
        """Random flip along Y axis"""
        if np.random.rand() < prob:
            points[:, 1] = -points[:, 1]
            boxes[:, 1] = -boxes[:, 1]
            boxes[:, 6] = -boxes[:, 6]
        return points, boxes
    
    @staticmethod
    def random_rotation(points, boxes, rotation_range=(-np.pi/4, np.pi/4)):
        """Random rotation around Z axis"""
        angle = np.random.uniform(*rotation_range)
        
        rot_mat = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
        
        points[:, :3] = points[:, :3] @ rot_mat.T
        boxes[:, :3] = boxes[:, :3] @ rot_mat.T
        boxes[:, 6] += angle
        
        return points, boxes
    
    @staticmethod
    def random_scaling(points, boxes, scale_range=(0.95, 1.05)):
        """Random scaling"""
        scale = np.random.uniform(*scale_range)
        
        points[:, :3] *= scale
        boxes[:, :3] *= scale
        boxes[:, 3:6] *= scale
        
        return points, boxes
    
    @staticmethod
    def random_translation(points, boxes, std=[0.2, 0.2, 0.2]):
        """Random translation"""
        translation = np.random.normal(0, std, size=3)
        
        points[:, :3] += translation
        boxes[:, :3] += translation
        
        return points, boxes


# Utility functions
def save_predictions_to_kitti_format(predictions, sample_ids, output_dir):
    """Save predictions in KITTI format for official evaluation"""
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    class_names = ['Car', 'Pedestrian', 'Cyclist']
    
    for sample_id, (boxes, scores, classes) in zip(sample_ids, zip(*predictions)):
        output_file = os.path.join(output_dir, f'{sample_id}.txt')
        
        with open(output_file, 'w') as f:
            for box, score, cls in zip(boxes, scores, classes):
                class_name = class_names[cls]
                
                # KITTI format: type truncated occluded alpha bbox dimensions location rotation_y score
                line = f"{class_name} -1 -1 -10 "
                line += f"0 0 0 0 "  # 2D bbox (not computed)
                line += f"{box[5]:.2f} {box[4]:.2f} {box[3]:.2f} "  # h, w, l
                line += f"{box[0]:.2f} {box[1]:.2f} {box[2]:.2f} "  # x, y, z
                line += f"{box[6]:.2f} "  # rotation_y
                line += f"{score:.4f}\n"
                
                f.write(line)


if __name__ == '__main__':
    print("MSMDFusion Advanced Components Module")
    print("This module contains:")
    print("- VoxelSubsampling: Efficient voxel subsampling for GMA-Conv")
    print("- ImprovedGMAConv: Enhanced gated modality-aware convolution")
    print("- CenterNetHead: CenterNet-based detection head")
    print("- PostProcessor: NMS and box decoding")
    print("- DataAugmentation: Advanced augmentation strategies")
    print("- Utility functions for KITTI format export")
