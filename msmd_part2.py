"""
MSMDFusion: Multi-Scale Multi-Depth Fusion for KITTI 3D Object Detection
Part 2: Core Model Architecture
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
import numpy as np
import torchvision.models as models
from collections import OrderedDict

try:
    import spconv.pytorch as spconv
except:
    import spconv


class SparseBasicBlock(spconv.SparseModule):
    """Sparse Residual Block"""
    
    def __init__(self, inplanes, planes, stride=1, downsample=None, indice_key=None):
        super().__init__()
        
        self.conv1 = spconv.SubMConv3d(
            inplanes, planes, kernel_size=3, stride=stride,
            padding=1, bias=False, indice_key=indice_key
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU()
        self.conv2 = spconv.SubMConv3d(
            planes, planes, kernel_size=3, stride=1,
            padding=1, bias=False, indice_key=indice_key
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample
        self.stride = stride
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = out.replace_feature(self.bn1(out.features))
        out = out.replace_feature(self.relu(out.features))
        
        out = self.conv2(out)
        out = out.replace_feature(self.bn2(out.features))
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out = out.replace_feature(out.features + identity.features)
        out = out.replace_feature(self.relu(out.features))
        
        return out


class VoxelBackbone(nn.Module):
    """3D Sparse Convolution Backbone for LiDAR"""
    
    def __init__(self, input_channels=4, output_channels=128):
        super().__init__()
        
        self.output_channels = output_channels
        
        # Stem
        self.conv_input = spconv.SparseSequential(
            spconv.SubMConv3d(input_channels, 16, 3, padding=1, bias=False, indice_key='subm1'),
            nn.BatchNorm1d(16),
            nn.ReLU(),
        )
        
        # Multi-scale blocks
        self.conv1 = spconv.SparseSequential(
            SparseBasicBlock(16, 16, indice_key='res1'),
            SparseBasicBlock(16, 16, indice_key='res1'),
        )
        
        self.conv2 = spconv.SparseSequential(
            spconv.SparseConv3d(16, 32, 3, 2, padding=1, bias=False),  # stride=2
            nn.BatchNorm1d(32),
            nn.ReLU(),
            SparseBasicBlock(32, 32, indice_key='res2'),
            SparseBasicBlock(32, 32, indice_key='res2'),
        )
        
        self.conv3 = spconv.SparseSequential(
            spconv.SparseConv3d(32, 64, 3, 2, padding=1, bias=False),  # stride=2
            nn.BatchNorm1d(64),
            nn.ReLU(),
            SparseBasicBlock(64, 64, indice_key='res3'),
            SparseBasicBlock(64, 64, indice_key='res3'),
        )
        
        self.conv4 = spconv.SparseSequential(
            spconv.SparseConv3d(64, 128, 3, 2, padding=1, bias=False),  # stride=2
            nn.BatchNorm1d(128),
            nn.ReLU(),
            SparseBasicBlock(128, 128, indice_key='res4'),
            SparseBasicBlock(128, 128, indice_key='res4'),
        )
        
        self.conv_out = spconv.SparseSequential(
            spconv.SparseConv3d(128, output_channels, 3, 1, padding=1, bias=False),
            nn.BatchNorm1d(output_channels),
            nn.ReLU(),
        )
    
    def forward(self, voxel_features, voxel_coords, batch_size, spatial_shape):
        """
        Args:
            voxel_features: (N, C)
            voxel_coords: (N, 4) [batch_idx, z, y, x]
            batch_size: int
            spatial_shape: [Z, Y, X]
        """
        sparse_input = spconv.SparseConvTensor(
            features=voxel_features,
            indices=voxel_coords.int(),
            spatial_shape=spatial_shape,
            batch_size=batch_size
        )
        
        x = self.conv_input(sparse_input)
        
        # Multi-scale features
        x1 = self.conv1(x)  # 1x
        x2 = self.conv2(x1)  # 2x
        x3 = self.conv3(x2)  # 4x
        x4 = self.conv4(x3)  # 8x
        
        out = self.conv_out(x4)
        
        return {
            'features': [x1, x2, x3, x4],
            'output': out
        }


class ImageBackboneFPN(nn.Module):
    """ResNet50 + FPN for camera images"""
    
    def __init__(self, pretrained=True):
        super().__init__()
        
        # Load ResNet50
        resnet = models.resnet50(pretrained=pretrained)
        
        # Remove avg pool and fc
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        
        self.layer1 = resnet.layer1  # 256 channels
        self.layer2 = resnet.layer2  # 512 channels
        self.layer3 = resnet.layer3  # 1024 channels
        self.layer4 = resnet.layer4  # 2048 channels
        
        # FPN lateral connections
        self.lateral4 = nn.Conv2d(2048, 256, 1)
        self.lateral3 = nn.Conv2d(1024, 256, 1)
        self.lateral2 = nn.Conv2d(512, 256, 1)
        self.lateral1 = nn.Conv2d(256, 256, 1)
        
        # FPN output layers
        self.out4 = nn.Conv2d(256, 256, 3, padding=1)
        self.out3 = nn.Conv2d(256, 256, 3, padding=1)
        self.out2 = nn.Conv2d(256, 256, 3, padding=1)
        self.out1 = nn.Conv2d(256, 256, 3, padding=1)
    
    def forward(self, x):
        # Bottom-up
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        c1 = self.layer1(x)  # 1/4
        c2 = self.layer2(c1)  # 1/8
        c3 = self.layer3(c2)  # 1/16
        c4 = self.layer4(c3)  # 1/32
        
        # Top-down + lateral
        p4 = self.lateral4(c4)
        p3 = self.lateral3(c3) + F.interpolate(p4, scale_factor=2, mode='nearest')
        p2 = self.lateral2(c2) + F.interpolate(p3, scale_factor=2, mode='nearest')
        p1 = self.lateral1(c1) + F.interpolate(p2, scale_factor=2, mode='nearest')
        
        # Output
        p4 = self.out4(p4)
        p3 = self.out3(p3)
        p2 = self.out2(p2)
        p1 = self.out1(p1)
        
        return [p1, p2, p3, p4]  # From high to low resolution


class MultiDepthUnprojection(nn.Module):
    """
    Multi-Depth Unprojection (MDU) strategy
    Lifts 2D image seeds to 3D with multiple depths
    """
    
    def __init__(self, k_nearest=6, feature_dim=256):
        super().__init__()
        self.k_nearest = k_nearest
        self.feature_dim = feature_dim
        
        # Depth-aware feature generation
        self.depth_conv = nn.Sequential(
            nn.Conv2d(feature_dim + 1, feature_dim, 3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(),
            nn.Conv2d(feature_dim, feature_dim, 3, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(),
        )
        
        # Dynamic weight for each depth
        self.weight_net = nn.Sequential(
            nn.Linear(feature_dim + 1, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
    
    def sample_seeds_from_masks(self, masks, num_seeds_per_mask=50):
        """
        Sample seeds uniformly from instance masks
        Args:
            masks: (B, H, W) binary masks
            num_seeds_per_mask: number of seeds per instance
        Returns:
            seeds: List of (N, 2) seed coordinates for each batch
        """
        batch_seeds = []
        B = masks.shape[0]
        
        for b in range(B):
            mask = masks[b]
            unique_ids = torch.unique(mask)
            unique_ids = unique_ids[unique_ids > 0]  # Remove background
            
            seeds_list = []
            for inst_id in unique_ids:
                inst_mask = (mask == inst_id).nonzero(as_tuple=False)
                if len(inst_mask) == 0:
                    continue
                
                # Uniform sampling
                if len(inst_mask) > num_seeds_per_mask:
                    indices = torch.randperm(len(inst_mask))[:num_seeds_per_mask]
                    sampled = inst_mask[indices]
                else:
                    sampled = inst_mask
                
                seeds_list.append(sampled)
            
            if seeds_list:
                batch_seeds.append(torch.cat(seeds_list, dim=0))
            else:
                batch_seeds.append(torch.zeros((0, 2), device=mask.device, dtype=torch.long))
        
        return batch_seeds
    
    def retrieve_k_nearest_depths(self, seeds, reference_points, k):
        """
        Retrieve k-nearest depths for each seed
        Args:
            seeds: (N, 2) [v, u] coordinates
            reference_points: (M, 3) [v, u, depth]
            k: number of nearest neighbors
        Returns:
            depths: (N, k)
        """
        if len(reference_points) == 0:
            return torch.zeros((len(seeds), k), device=seeds.device)
        
        # Compute distances
        seeds_float = seeds.float()  # (N, 2)
        ref_coords = reference_points[:, :2].float()  # (M, 2)
        
        # Pairwise distances
        dist = torch.cdist(seeds_float.unsqueeze(0), ref_coords.unsqueeze(0)).squeeze(0)  # (N, M)
        
        # Get k-nearest
        k_actual = min(k, len(reference_points))
        topk_dist, topk_idx = torch.topk(dist, k_actual, dim=1, largest=False)
        
        # Retrieve depths
        depths = reference_points[topk_idx, 2]  # (N, k_actual)
        
        # Pad if needed
        if k_actual < k:
            padding = torch.zeros((len(seeds), k - k_actual), device=depths.device)
            depths = torch.cat([depths, padding], dim=1)
        
        return depths
    
    def unproject_to_3d(self, seeds, depths, intrinsics):
        """
        Unproject 2D seeds to 3D using depths
        Args:
            seeds: (N, 2) [v, u]
            depths: (N, k) or (N,)
            intrinsics: (3, 3) camera intrinsic matrix
        Returns:
            points_3d: (N*k, 3) or (N, 3)
        """
        if depths.dim() == 1:
            depths = depths.unsqueeze(1)
        
        N, k = depths.shape
        
        # Expand seeds for k depths
        u = seeds[:, 1].unsqueeze(1).expand(-1, k).reshape(-1)  # (N*k,)
        v = seeds[:, 0].unsqueeze(1).expand(-1, k).reshape(-1)  # (N*k,)
        d = depths.reshape(-1)  # (N*k,)
        
        # Filter invalid depths
        valid_mask = d > 0
        u = u[valid_mask]
        v = v[valid_mask]
        d = d[valid_mask]
        
        if len(d) == 0:
            return torch.zeros((0, 3), device=seeds.device)
        
        # Unproject
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]
        
        x = (u.float() - cx) * d / fx
        y = (v.float() - cy) * d / fy
        z = d
        
        points_3d = torch.stack([x, y, z], dim=1)
        
        return points_3d
    
    def forward(self, image_features, depth_map, masks, calib):
        """
        Args:
            image_features: (B, C, H, W) multi-scale image features
            depth_map: (B, 1, H, W) sparse depth map
            masks: (B, H, W) instance segmentation masks
            calib: list of calibration dicts
        Returns:
            virtual_points: list of (N_i, 3) 3D virtual points for each batch
            virtual_features: list of (N_i, C) features for virtual points
        """
        B, C, H, W = image_features.shape
        
        # Create depth-aware features
        depth_features = torch.cat([image_features, depth_map], dim=1)
        depth_features = self.depth_conv(depth_features)  # (B, C, H, W)
        
        batch_virtual_points = []
        batch_virtual_features = []
        
        for b in range(B):
            # Get reference points (non-zero depth locations)
            depth_b = depth_map[b, 0]  # (H, W)
            ref_mask = depth_b > 0
            ref_coords = ref_mask.nonzero(as_tuple=False)  # (M, 2) [v, u]
            ref_depths = depth_b[ref_mask]  # (M,)
            reference_points = torch.cat([ref_coords.float(), ref_depths.unsqueeze(1)], dim=1)  # (M, 3)
            
            # Sample seeds from masks
            seeds = self.sample_seeds_from_masks(masks[b:b+1], num_seeds_per_mask=50)[0]  # (N, 2)
            
            if len(seeds) == 0 or len(reference_points) == 0:
                batch_virtual_points.append(torch.zeros((0, 3), device=image_features.device))
                batch_virtual_features.append(torch.zeros((0, C), device=image_features.device))
                continue
            
            # Retrieve k-nearest depths
            multi_depths = self.retrieve_k_nearest_depths(seeds, reference_points, self.k_nearest)  # (N, k)
            
            # Extract features at seed locations
            seed_features = depth_features[b, :, seeds[:, 0], seeds[:, 1]]  # (N, C)
            
            # Compute dynamic weights for each depth
            N = len(seeds)
            k = self.k_nearest
            
            # Expand features for k depths
            expanded_features = seed_features.unsqueeze(1).expand(-1, k, -1).reshape(N*k, C)  # (N*k, C)
            expanded_depths = multi_depths.reshape(N*k, 1)  # (N*k, 1)
            
            # Compute weights
            weight_input = torch.cat([expanded_features, expanded_depths], dim=1)  # (N*k, C+1)
            weights = self.weight_net(weight_input)  # (N*k, 1)
            
            # Modulate features
            modulated_features = expanded_features * weights  # (N*k, C)
            
            # Unproject to 3D
            P2 = torch.from_numpy(calib[b]['P2']).float().to(image_features.device)
            intrinsics = P2[:3, :3]
            
            points_3d = self.unproject_to_3d(seeds, multi_depths, intrinsics)  # (N*k, 3)
            
            # Filter by valid features
            valid_idx = (multi_depths.reshape(-1) > 0)
            points_3d = points_3d[valid_idx]
            final_features = modulated_features[valid_idx]
            
            batch_virtual_points.append(points_3d)
            batch_virtual_features.append(final_features)
        
        return batch_virtual_points, batch_virtual_features


class GatedModalityAwareConv(nn.Module):
    """
    Gated Modality-Aware Convolution (GMA-Conv)
    Performs fine-grained LiDAR-camera fusion in voxel space
    """
    
    def __init__(self, lidar_channels, camera_channels, output_channels):
        super().__init__()
        
        self.lidar_channels = lidar_channels
        self.camera_channels = camera_channels
        self.output_channels = output_channels
        
        # Gate for camera features conditioned on LiDAR
        self.gate_net = nn.Sequential(
            nn.Linear(lidar_channels, 64),
            nn.ReLU(),
            nn.Linear(64, camera_channels),
            nn.ReLU()
        )
        
        # Modality-specific convolutions
        self.lidar_conv = spconv.SubMConv3d(
            lidar_channels, output_channels, 3, padding=1, bias=False, indice_key='gma_lidar'
        )
        self.camera_conv = spconv.SubMConv3d(
            camera_channels, output_channels, 3, padding=1, bias=False, indice_key='gma_camera'
        )
        self.fused_conv = spconv.SubMConv3d(
            lidar_channels + camera_channels, output_channels, 3, padding=1, bias=False, indice_key='gma_fused'
        )
        
        # Aggregation
        self.aggregate_conv = spconv.SubMConv3d(
            output_channels, output_channels, 3, padding=1, bias=False, indice_key='gma_agg'
        )
        self.bn = nn.BatchNorm1d(output_channels)
        self.relu = nn.ReLU()
    
    def forward(self, lidar_voxels, camera_voxels):
        """
        Args:
            lidar_voxels: SparseConvTensor with LiDAR voxel features
            camera_voxels: SparseConvTensor with camera voxel features
        Returns:
            fused_voxels: SparseConvTensor with fused features
        """
        # Separate voxels by modality
        lidar_indices = lidar_voxels.indices
        camera_indices = camera_voxels.indices
        
        # Find LiDAR-only, camera-only, and fused voxels
        # For simplicity, we'll process them together and use masking
        
        # Apply gating: Use nearest LiDAR voxel as reference for camera voxels
        # This is a simplified version - full implementation needs efficient nearest neighbor search
        
        # Gate camera features
        if camera_voxels.features.shape[0] > 0 and lidar_voxels.features.shape[0] > 0:
            # Simple gating: use global average LiDAR feature as reference
            lidar_ref = lidar_voxels.features.mean(dim=0, keepdim=True)  # (1, C)
            gate = self.gate_net(lidar_ref)  # (1, camera_C)
            camera_gated = camera_voxels.replace_feature(
                camera_voxels.features * gate
            )
        else:
            camera_gated = camera_voxels
        
        # Apply modality-specific convolutions
        lidar_out = self.lidar_conv(lidar_voxels)
        camera_out = self.camera_conv(camera_gated)
        
        # Aggregate: Combine all voxel features
        # In practice, we need to handle the case where voxels overlap
        # For now, we'll concatenate and process
        
        # Simple aggregation by addition
        # This requires aligning indices - simplified here
        fused_features = lidar_out.features + camera_out.features
        
        fused_out = lidar_out.replace_feature(fused_features)
        
        # Final aggregation convolution
        out = self.aggregate_conv(fused_out)
        out = out.replace_feature(self.bn(out.features))
        out = out.replace_feature(self.relu(out.features))
        
        return out


class MSMDFusion(nn.Module):
    """Complete MSMDFusion model"""
    
    def __init__(self, num_classes=3, voxel_size=[0.05, 0.05, 0.1], 
                 point_cloud_range=[0, -40, -3, 70.4, 40, 1]):
        super().__init__()
        
        self.num_classes = num_classes
        self.voxel_size = voxel_size
        self.point_cloud_range = point_cloud_range
        
        # Compute spatial shape
        self.spatial_shape = [
            int((point_cloud_range[5] - point_cloud_range[2]) / voxel_size[2]),
            int((point_cloud_range[4] - point_cloud_range[1]) / voxel_size[1]),
            int((point_cloud_range[3] - point_cloud_range[0]) / voxel_size[0])
        ]
        
        # Backbones
        self.lidar_backbone = VoxelBackbone(input_channels=4, output_channels=128)
        self.image_backbone = ImageBackboneFPN(pretrained=True)
        
        # Multi-Depth Unprojection at multiple scales
        self.mdu_layers = nn.ModuleList([
            MultiDepthUnprojection(k_nearest=6, feature_dim=256) for _ in range(4)
        ])
        
        # GMA-Conv at multiple scales
        self.gma_layers = nn.ModuleList([
            GatedModalityAwareConv(16, 256, 128),
            GatedModalityAwareConv(32, 256, 128),
            GatedModalityAwareConv(64, 256, 128),
            GatedModalityAwareConv(128, 256, 128),
        ])
        
        # BEV encoder
        self.bev_encoder = nn.Sequential(
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        
        # Detection head (simplified)
        self.detection_head = nn.Sequential(
            nn.Conv2d(256, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Conv2d(256, num_classes + 7, 1),  # class + box(7)
        )
    
    def voxelize_virtual_points(self, virtual_points, virtual_features, batch_size):
        """Convert virtual points to voxel representation"""
        # This is a simplified voxelization
        # In practice, you'd use a proper voxelization function
        
        all_voxels = []
        all_coords = []
        all_features = []
        
        for b in range(batch_size):
            points = virtual_points[b]
            features = virtual_features[b]
            
            if len(points) == 0:
                continue
            
            # Compute voxel coordinates
            coords = torch.floor(
                (points - torch.tensor(self.point_cloud_range[:3]).to(points.device)) / 
                torch.tensor(self.voxel_size).to(points.device)
            ).long()
            
            # Add batch index
            batch_idx = torch.full((len(coords), 1), b, device=coords.device, dtype=torch.long)
            coords = torch.cat([batch_idx, coords[:, [2, 1, 0]]], dim=1)  # [b, z, y, x]
            
            all_coords.append(coords)
            all_features.append(features)
        
        if len(all_coords) == 0:
            return None
        
        all_coords = torch.cat(all_coords, dim=0)
        all_features = torch.cat(all_features, dim=0)
        
        return spconv.SparseConvTensor(
            features=all_features,
            indices=all_coords,
            spatial_shape=self.spatial_shape,
            batch_size=batch_size
        )
    
    def forward(self, batch_dict):
        """
        Args:
            batch_dict: dict containing:
                - voxels: (N, max_points, C)
                - voxel_coords: (N, 4) [batch_idx, z, y, x]
                - voxel_num_points: (N,)
                - images: (B, 3, H, W)
                - depth_maps: (B, 1, H, W)
                - batch_size: int
        """
        batch_size = batch_dict['batch_size']
        
        # Extract LiDAR features
        voxel_features = batch_dict['voxels'].mean(dim=1)  # Mean pooling: (N, C)
        
        lidar_dict = self.lidar_backbone(
            voxel_features,
            batch_dict['voxel_coords'],
            batch_size,
            self.spatial_shape
        )
        lidar_features = lidar_dict['features']
        
        # Extract image features
        image_features_list = self.image_backbone(batch_dict['images'])  # [P1, P2, P3, P4]
        
        # Multi-scale fusion
        fused_features = []
        
        # Generate instance masks (simplified - in practice use a 2D detector)
        masks = self.generate_simple_masks(batch_dict['images'])
        
        for scale_idx in range(4):
            # Multi-Depth Unprojection
            virtual_points, virtual_features = self.mdu_layers[scale_idx](
                image_features_list[scale_idx],
                batch_dict['depth_maps'],
                masks,
                batch_dict['calib']
            )
            
            # Convert to voxels
            camera_voxels = self.voxelize_virtual_points(
                virtual_points, virtual_features, batch_size
            )
            
            if camera_voxels is None:
                fused_features.append(lidar_features[scale_idx])
                continue
            
            # GMA-Conv fusion
            fused = self.gma_layers[scale_idx](
                lidar_features[scale_idx],
                camera_voxels
            )
            fused_features.append(fused)
        
        # Convert to BEV
        # Flatten height dimension
        final_features = fused_features[-1]  # Use finest scale
        bev_features = self.sparse_to_dense_bev(final_features, batch_size)
        
        # BEV encoding
        bev_features = self.bev_encoder(bev_features)
        
        # Detection
        predictions = self.detection_head(bev_features)
        
        return {
            'predictions': predictions,
            'bev_features': bev_features
        }
    
    def generate_simple_masks(self, images):
        """Generate simple instance masks (placeholder)"""
        B, _, H, W = images.shape
        # In practice, use a 2D detector like CenterNet2
        # Here we create simple grid-based masks
        masks = torch.zeros((B, H, W), device=images.device, dtype=torch.long)
        return masks
    
    def sparse_to_dense_bev(self, sparse_tensor, batch_size):
        """Convert sparse voxel features to dense BEV"""
        features = sparse_tensor.features
        indices = sparse_tensor.indices
        
        # Create dense BEV map
        Z, Y, X = self.spatial_shape
        bev_features = torch.zeros(
            (batch_size, features.shape[1], Y, X),
            device=features.device
        )
        
        # Aggregate over height
        for i in range(len(indices)):
            b, z, y, x = indices[i]
            bev_features[b, :, y, x] = torch.max(
                bev_features[b, :, y, x],
                features[i]
            )
        
        return bev_features


if __name__ == '__main__':