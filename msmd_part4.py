"""
MSMDFusion: Multi-Scale Multi-Depth Fusion for KITTI 3D Object Detection
Part 4: Evaluation, Metrics, and Advanced Visualization
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Rectangle
import seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score
import cv2
from tqdm import tqdm


class KITTIEvaluator:
    """Evaluator for KITTI 3D Object Detection"""
    
    def __init__(self, classes=['Car', 'Pedestrian', 'Cyclist'], 
                 iou_thresholds={'Car': 0.7, 'Pedestrian': 0.5, 'Cyclist': 0.5}):
        self.classes = classes
        self.iou_thresholds = iou_thresholds
        self.difficulties = ['easy', 'moderate', 'hard']
        
        # Results storage
        self.predictions = {cls: {diff: [] for diff in self.difficulties} for cls in classes}
        self.ground_truths = {cls: {diff: [] for diff in self.difficulties} for cls in classes}
    
    def compute_iou_bev(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Compute IoU in Bird's Eye View
        box: [x, y, z, l, w, h, ry]
        """
        from shapely.geometry import Polygon
        
        # Get corners in BEV (x, y plane)
        def get_bev_corners(box):
            x, y, z, l, w, h, ry = box
            # Corners in local frame
            corners = np.array([
                [l/2, w/2],
                [l/2, -w/2],
                [-l/2, -w/2],
                [-l/2, w/2]
            ])
            
            # Rotate
            rot_mat = np.array([
                [np.cos(ry), -np.sin(ry)],
                [np.sin(ry), np.cos(ry)]
            ])
            corners = corners @ rot_mat.T
            
            # Translate
            corners[:, 0] += x
            corners[:, 1] += y
            
            return corners
        
        corners1 = get_bev_corners(box1)
        corners2 = get_bev_corners(box2)
        
        poly1 = Polygon(corners1)
        poly2 = Polygon(corners2)
        
        try:
            intersection = poly1.intersection(poly2).area
            union = poly1.union(poly2).area
            iou = intersection / (union + 1e-8)
        except:
            iou = 0.0
        
        return iou
    
    def compute_iou_3d(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Compute 3D IoU
        box: [x, y, z, l, w, h, ry]
        """
        # First check BEV IoU
        iou_bev = self.compute_iou_bev(box1, box2)
        
        if iou_bev == 0:
            return 0.0
        
        # Compute height overlap
        z1_min, z1_max = box1[2] - box1[5]/2, box1[2] + box1[5]/2
        z2_min, z2_max = box2[2] - box2[5]/2, box2[2] + box2[5]/2
        
        h_overlap = max(0, min(z1_max, z2_max) - max(z1_min, z2_min))
        h_union = max(z1_max, z2_max) - min(z1_min, z2_min)
        
        # Approximate 3D IoU
        vol1 = box1[3] * box1[4] * box1[5]
        vol2 = box2[3] * box2[4] * box2[5]
        
        # Use BEV intersection area and height overlap
        from shapely.geometry import Polygon
        
        def get_bev_corners(box):
            x, y, z, l, w, h, ry = box
            corners = np.array([
                [l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]
            ])
            rot_mat = np.array([[np.cos(ry), -np.sin(ry)], [np.sin(ry), np.cos(ry)]])
            corners = corners @ rot_mat.T
            corners[:, 0] += x
            corners[:, 1] += y
            return corners
        
        corners1 = get_bev_corners(box1)
        corners2 = get_bev_corners(box2)
        poly1 = Polygon(corners1)
        poly2 = Polygon(corners2)
        
        intersection = poly1.intersection(poly2).area * h_overlap
        union = vol1 + vol2 - intersection
        
        iou_3d = intersection / (union + 1e-8)
        
        return iou_3d
    
    def add_prediction(self, pred_boxes: np.ndarray, pred_scores: np.ndarray, 
                      pred_classes: List[str], difficulty: str = 'moderate'):
        """Add predictions for evaluation"""
        for box, score, cls in zip(pred_boxes, pred_scores, pred_classes):
            if cls in self.classes:
                self.predictions[cls][difficulty].append({
                    'box': box,
                    'score': score
                })
    
    def add_ground_truth(self, gt_boxes: np.ndarray, gt_classes: List[str], 
                        difficulty: str = 'moderate'):
        """Add ground truth for evaluation"""
        for box, cls in zip(gt_boxes, gt_classes):
            if cls in self.classes:
                self.ground_truths[cls][difficulty].append({
                    'box': box,
                    'matched': False
                })
    
    def compute_ap(self, class_name: str, difficulty: str) -> float:
        """Compute Average Precision for a class and difficulty"""
        preds = self.predictions[class_name][difficulty]
        gts = self.ground_truths[class_name][difficulty]
        
        if len(gts) == 0:
            return 0.0
        
        if len(preds) == 0:
            return 0.0
        
        # Sort predictions by score
        preds = sorted(preds, key=lambda x: x['score'], reverse=True)
        
        # Reset matched flags
        for gt in gts:
            gt['matched'] = False
        
        tp = np.zeros(len(preds))
        fp = np.zeros(len(preds))
        
        iou_thresh = self.iou_thresholds[class_name]
        
        for i, pred in enumerate(preds):
            max_iou = 0
            max_gt_idx = -1
            
            for j, gt in enumerate(gts):
                if gt['matched']:
                    continue
                
                iou = self.compute_iou_bev(pred['box'], gt['box'])
                
                if iou > max_iou:
                    max_iou = iou
                    max_gt_idx = j
            
            if max_iou >= iou_thresh and max_gt_idx >= 0:
                if not gts[max_gt_idx]['matched']:
                    tp[i] = 1
                    gts[max_gt_idx]['matched'] = True
                else:
                    fp[i] = 1
            else:
                fp[i] = 1
        
        # Compute precision and recall
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        recalls = tp_cumsum / len(gts)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-8)
        
        # Compute AP using 11-point interpolation
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11.0
        
        return ap
    
    def evaluate(self) -> Dict:
        """Compute evaluation metrics"""
        results = {}
        
        for cls in self.classes:
            results[cls] = {}
            for diff in self.difficulties:
                ap = self.compute_ap(cls, diff)
                results[cls][diff] = ap
        
        # Compute mAP
        all_aps = []
        for cls in self.classes:
            for diff in self.difficulties:
                all_aps.append(results[cls][diff])
        
        results['mAP'] = np.mean(all_aps)
        
        return results
    
    def print_results(self, results: Dict):
        """Print evaluation results in a nice format"""
        print("\n" + "="*80)
        print("KITTI 3D Object Detection Evaluation Results")
        print("="*80)
        
        # Print per-class, per-difficulty results
        for cls in self.classes:
            print(f"\n{cls}:")
            print("-" * 60)
            for diff in self.difficulties:
                ap = results[cls][diff]
                print(f"  {diff:10s}: AP = {ap*100:.2f}%")
        
        # Print overall mAP
        print("\n" + "="*80)
        print(f"Overall mAP: {results['mAP']*100:.2f}%")
        print("="*80 + "\n")


class VisualizationTools:
    """Advanced visualization tools for MSMDFusion"""
    
    @staticmethod
    def visualize_detection_results(
        image: np.ndarray,
        points: np.ndarray,
        pred_boxes: np.ndarray,
        gt_boxes: np.ndarray,
        calib: Dict,
        scores: Optional[np.ndarray] = None,
        save_path: Optional[str] = None
    ):
        """
        Comprehensive visualization of detection results
        """
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Image with 2D projections
        ax1 = fig.add_subplot(2, 3, 1)
        ax1.imshow(image)
        ax1.set_title('Image with Projected 3D Boxes')
        ax1.axis('off')
        
        # Project boxes to image
        def project_3d_to_2d(box_3d, calib):
            """Project 3D box to 2D image"""
            # Get 8 corners
            x, y, z, l, w, h, ry = box_3d
            corners_3d = np.array([
                [l/2, 0, w/2], [l/2, 0, -w/2], [-l/2, 0, -w/2], [-l/2, 0, w/2],
                [l/2, -h, w/2], [l/2, -h, -w/2], [-l/2, -h, -w/2], [-l/2, -h, w/2]
            ])
            
            # Rotate
            rot_mat = np.array([
                [np.cos(ry), 0, np.sin(ry)],
                [0, 1, 0],
                [-np.sin(ry), 0, np.cos(ry)]
            ])
            corners_3d = corners_3d @ rot_mat.T
            corners_3d[:, 0] += x
            corners_3d[:, 1] += y
            corners_3d[:, 2] += z
            
            # Project to camera
            Tr_velo_to_cam = calib['Tr_velo_to_cam']
            R0_rect = calib['R0_rect']
            P2 = calib['P2']
            
            corners_3d_hom = np.hstack([corners_3d, np.ones((8, 1))])
            corners_cam = corners_3d_hom @ Tr_velo_to_cam.T
            corners_cam_rect = corners_cam @ R0_rect.T
            corners_cam_rect_hom = np.hstack([corners_cam_rect, np.ones((8, 1))])
            corners_img = corners_cam_rect_hom @ P2.T
            corners_img[:, 0] /= corners_img[:, 2]
            corners_img[:, 1] /= corners_img[:, 2]
            
            return corners_img[:, :2]
        
        # Draw predicted boxes in red
        for i, box in enumerate(pred_boxes):
            corners_2d = project_3d_to_2d(box, calib)
            
            # Draw box edges
            edges = [[0,1],[1,2],[2,3],[3,0],  # bottom
                    [4,5],[5,6],[6,7],[7,4],  # top
                    [0,4],[1,5],[2,6],[3,7]]  # vertical
            
            for edge in edges:
                ax1.plot(corners_2d[edge, 0], corners_2d[edge, 1], 'r-', linewidth=2)
            
            if scores is not None:
                ax1.text(corners_2d[0, 0], corners_2d[0, 1], 
                        f'{scores[i]:.2f}', color='red', fontsize=10)
        
        # Draw GT boxes in green
        for box in gt_boxes:
            corners_2d = project_3d_to_2d(box, calib)
            
            for edge in [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]:
                ax1.plot(corners_2d[edge, 0], corners_2d[edge, 1], 'g-', linewidth=2)
        
        # 2. BEV with boxes
        ax2 = fig.add_subplot(2, 3, 2)
        mask = points[:, 2] > -1.5
        ax2.scatter(points[mask, 0], points[mask, 1], c=points[mask, 2], 
                   s=1, cmap='jet', alpha=0.3)
        
        def draw_bev_box(ax, box, color, label=None, score=None):
            x, y, z, l, w, h, ry = box
            corners = np.array([
                [l/2, w/2], [l/2, -w/2], [-l/2, -w/2], [-l/2, w/2]
            ])
            rot_mat = np.array([[np.cos(ry), -np.sin(ry)], [np.sin(ry), np.cos(ry)]])
            corners = corners @ rot_mat.T
            corners[:, 0] += x
            corners[:, 1] += y
            corners = np.vstack([corners, corners[0]])
            ax.plot(corners[:, 0], corners[:, 1], color=color, linewidth=2, label=label)
            
            # Draw heading
            heading = np.array([[x, y], [x + l/2 * np.cos(ry), y + l/2 * np.sin(ry)]])
            ax.plot(heading[:, 0], heading[:, 1], color=color, linewidth=3)
            
            if score is not None:
                ax.text(x, y, f'{score:.2f}', color=color, fontsize=8)
        
        for i, box in enumerate(pred_boxes):
            score = scores[i] if scores is not None else None
            draw_bev_box(ax2, box, 'red', 'Prediction' if i == 0 else None, score)
        
        for i, box in enumerate(gt_boxes):
            draw_bev_box(ax2, box, 'green', 'Ground Truth' if i == 0 else None)
        
        ax2.set_xlabel('X (m)')
        ax2.set_ylabel('Y (m)')
        ax2.set_title('Bird\'s Eye View')
        ax2.axis('equal')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. 3D Point Cloud with boxes
        ax3 = fig.add_subplot(2, 3, 3, projection='3d')
        sample_idx = np.random.choice(len(points), min(5000, len(points)), replace=False)
        sample_points = points[sample_idx]
        ax3.scatter(sample_points[:, 0], sample_points[:, 1], sample_points[:, 2],
                   c=sample_points[:, 2], s=1, cmap='jet', alpha=0.5)
        
        def draw_3d_box(ax, box, color):
            x, y, z, l, w, h, ry = box
            corners = np.array([
                [l/2, 0, w/2], [l/2, 0, -w/2], [-l/2, 0, -w/2], [-l/2, 0, w/2],
                [l/2, -h, w/2], [l/2, -h, -w/2], [-l/2, -h, -w/2], [-l/2, -h, w/2]
            ])
            rot_mat = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            corners = corners @ rot_mat.T
            corners[:, 0] += x
            corners[:, 1] += y
            corners[:, 2] += z
            
            edges = [[0,1],[1,2],[2,3],[3,0],[4,5],[5,6],[6,7],[7,4],[0,4],[1,5],[2,6],[3,7]]
            for edge in edges:
                ax.plot3D(*zip(corners[edge[0]], corners[edge[1]]), color=color, linewidth=2)
        
        for box in pred_boxes:
            draw_3d_box(ax3, box, 'red')
        for box in gt_boxes:
            draw_3d_box(ax3, box, 'green')
        
        ax3.set_xlabel('X')
        ax3.set_ylabel('Y')
        ax3.set_zlabel('Z')
        ax3.set_title('3D View')
        
        # 4. Confidence histogram
        ax4 = fig.add_subplot(2, 3, 4)
        if scores is not None and len(scores) > 0:
            ax4.hist(scores, bins=20, color='blue', alpha=0.7, edgecolor='black')
            ax4.axvline(0.5, color='red', linestyle='--', label='Threshold=0.5')
            ax4.set_xlabel('Confidence Score')
            ax4.set_ylabel('Count')
            ax4.set_title('Prediction Confidence Distribution')
            ax4.legend()
            ax4.grid(True, alpha=0.3)
        
        # 5. Distance distribution
        ax5 = fig.add_subplot(2, 3, 5)
        if len(pred_boxes) > 0:
            pred_distances = np.sqrt(pred_boxes[:, 0]**2 + pred_boxes[:, 1]**2)
            ax5.scatter(pred_distances, scores if scores is not None else np.ones(len(pred_boxes)),
                       c='red', alpha=0.6, s=100, label='Predictions')
        if len(gt_boxes) > 0:
            gt_distances = np.sqrt(gt_boxes[:, 0]**2 + gt_boxes[:, 1]**2)
            ax5.scatter(gt_distances, np.ones(len(gt_boxes)),
                       c='green', alpha=0.6, s=100, label='Ground Truth')
        ax5.set_xlabel('Distance from Ego (m)')
        ax5.set_ylabel('Confidence Score')
        ax5.set_title('Detection Distance vs Confidence')
        ax5.legend()
        ax5.grid(True, alpha=0.3)
        
        # 6. Statistics text
        ax6 = fig.add_subplot(2, 3, 6)
        ax6.axis('off')
        
        stats_text = f"""
        Detection Statistics:
        {'='*40}
        
        Predictions: {len(pred_boxes)}
        Ground Truth: {len(gt_boxes)}
        
        Point Cloud:
          Total Points: {len(points)}
          Range X: [{points[:, 0].min():.1f}, {points[:, 0].max():.1f}] m
          Range Y: [{points[:, 1].min():.1f}, {points[:, 1].max():.1f}] m
          Range Z: [{points[:, 2].min():.1f}, {points[:, 2].max():.1f}] m
        """
        
        if scores is not None and len(scores) > 0:
            stats_text += f"""
        Confidence:
          Mean: {scores.mean():.3f}
          Min: {scores.min():.3f}
          Max: {scores.max():.3f}
          Std: {scores.std():.3f}
        """
        
        ax6.text(0.1, 0.5, stats_text, fontsize=11, family='monospace',
                verticalalignment='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Saved visualization to {save_path}")
        
        plt.show()
    
    @staticmethod
    def visualize_feature_maps(
        lidar_features: torch.Tensor,
        camera_features: torch.Tensor,
        fused_features: torch.Tensor,
        save_path: Optional[str] = None
    ):
        """Visualize multi-modal feature maps"""
        fig, axes = plt.subplots(3, 4, figsize=(16, 12))
        
        def plot_feature_grid(features, axes_row, title_prefix):
            # Convert sparse tensor to dense if needed
            if hasattr(features, 'dense'):
                features = features.dense()
            
            features = features.detach().cpu()
            B, C, H, W = features.shape
            
            for i in range(4):
                if i < C:
                    feat_map = features[0, i, :, :]
                    im = axes_row[i].imshow(feat_map, cmap='viridis')
                    axes_row[i].set_title(f'{title_prefix} Channel {i}')
                    axes_row[i].axis('off')
                    plt.colorbar(im, ax=axes_row[i])
        
        plot_feature_grid(lidar_features, axes[0], 'LiDAR')
        plot_feature_grid(camera_features, axes[1], 'Camera')
        plot_feature_grid(fused_features, axes[2], 'Fused')
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
    
    @staticmethod
    def plot_precision_recall_curve(
        evaluator: KITTIEvaluator,
        save_path: Optional[str] = None
    ):
        """Plot precision-recall curves for each class"""
        fig, axes = plt.subplots(1, len(evaluator.classes), figsize=(6*len(evaluator.classes), 5))
        
        if len(evaluator.classes) == 1:
            axes = [axes]
        
        for idx, cls in enumerate(evaluator.classes):
            ax = axes[idx]
            
            for diff in evaluator.difficulties:
                preds = evaluator.predictions[cls][diff]
                gts = evaluator.ground_truths[cls][diff]
                
                if len(preds) == 0 or len(gts) == 0:
                    continue
                
                # Sort by score
                preds = sorted(preds, key=lambda x: x['score'], reverse=True)
                
                # Reset matched
                for gt in gts:
                    gt['matched'] = False
                
                tp = []
                scores = []
                
                for pred in preds:
                    scores.append(pred['score'])
                    max_iou = 0
                    max_gt_idx = -1
                    
                    for j, gt in enumerate(gts):
                        if gt['matched']:
                            continue
                        iou = evaluator.compute_iou_bev(pred['box'], gt['box'])
                        if iou > max_iou:
                            max_iou = iou
                            max_gt_idx = j
                    
                    if max_iou >= evaluator.iou_thresholds[cls] and max_gt_idx >= 0:
                        if not gts[max_gt_idx]['matched']:
                            tp.append(1)
                            gts[max_gt_idx]['matched'] = True
                        else:
                            tp.append(0)
                    else:
                        tp.append(0)
                
                tp = np.array(tp)
                tp_cumsum = np.cumsum(tp)
                
                recall = tp_cumsum / len(gts)
                precision = tp_cumsum / np.arange(1, len(tp)+1)
                
                ax.plot(recall, precision, label=diff, linewidth=2)
            
            ax.set_xlabel('Recall')
            ax.set_ylabel('Precision')
            ax.set_title(f'{cls} Precision-Recall Curve')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_xlim([0, 1])
            ax.set_ylim([0, 1])
        
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()


def run_inference_and_evaluate(model, data_loader, device='cuda', visualize=True):
    """Run inference and evaluation"""
    model.eval()
    evaluator = KITTIEvaluator()
    vis_tools = VisualizationTools()
    
    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(data_loader, desc="Evaluating")):
            # Move to device
            for key in ['images', 'depth_maps', 'voxels', 'voxel_coords', 'voxel_num_points']:
                if key in batch:
                    batch[key] = batch[key].to(device)
            
            # Forward pass
            predictions = model(batch)
            
            # Post-process predictions (simplified)
            pred_tensor = predictions['predictions']  # (B, C+7, H, W)
            B = pred_tensor.shape[0]
            
            for b in range(B):
                # Extract predictions
                cls_pred = pred_tensor[b, :model.num_classes].max(dim=0)[0]  # (H, W)
                box_pred = pred_tensor[b, model.num_classes:]  # (7, H, W)
                
                # Simple NMS and thresholding
                conf_thresh = 0.3
                mask = cls_pred > conf_thresh
                
                if mask.sum() == 0:
                    pred_boxes = np.zeros((0, 7))
                    pred_scores = np.zeros(0)
                else:
                    # Get predicted boxes
                    coords = mask.nonzero(as_tuple=False)
                    pred_boxes_list = []
                    pred_scores_list = []
                    
                    for coord in coords:
                        y, x = coord
                        box = box_pred[:, y, x].cpu().numpy()
                        score = cls_pred[y, x].cpu().item()
                        
                        pred_boxes_list.append(box)
                        pred_scores_list.append(score)
                    
                    pred_boxes = np.array(pred_boxes_list)
                    pred_scores = np.array(pred_scores_list)
                
                # Get ground truth
                gt_boxes = batch['gt_boxes'][b]
                gt_names = batch['gt_names'][b]
                
                # Add to evaluator
                evaluator.add_prediction(
                    pred_boxes, pred_scores, 
                    ['Car'] * len(pred_boxes),  # Simplified
                    difficulty='moderate'
                )
                evaluator.add_ground_truth(
                    gt_boxes, gt_names,
                    difficulty='moderate'
                )
                
                # Visualize first few samples
                if visualize and batch_idx < 3:
                    from msmd_part1 import KITTIDataset
                    
                    # Get original data
                    dataset = data_loader.dataset
                    sample = dataset[batch_idx * data_loader.batch_size + b]
                    
                    vis_tools.visualize_detection_results(
                        sample['image'],
                        sample['points'],
                        pred_boxes,
                        gt_boxes,
                        batch['calib'][b],
                        pred_scores,
                        save_path=f'detection_result_{batch_idx}_{b}.png'
                    )
    
    # Compute metrics
    results = evaluator.evaluate()
    evaluator.print_results(results)
    
    # Plot PR curves
    vis_tools.plot_precision_recall_curve(
        evaluator,
        save_path='precision_recall_curves.png'
    )
    
    return results


if __name__ == '__main__':
    # Example usage
    from msmd_part1 import KITTIDataset, collate_batch
    from msmd_part2 import MSMDFusion
    from torch.utils.data import DataLoader
    
    # Load model
    config = {
        'num_classes': 3,
        'point_cloud_range': [0, -40, -3, 70.4, 40, 1],
        'voxel_size': [0.05, 0.05, 0.1],
    }
    
    model = MSMDFusion(
        num_classes=config['num_classes'],
        voxel_size=config['voxel_size'],
        point_cloud_range=config['point_cloud_range