import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import get_laplacian, to_dense_adj, remove_self_loops, add_self_loops
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.typing import OptTensor
from torch.nn import Parameter
from scipy.special import comb
from collections import defaultdict
import random
import math

from gnn import GNN_Backbone
import warnings
warnings.filterwarnings("ignore", ".*num_faces.*is deprecated.*", UserWarning)
initial_weights = {
    'standard': 1.0,
    'env': 1.0,
}

def get_scheduled_weights(epoch, total_epochs, standard_base=1.0, env_base=1.0):
    progress = epoch / total_epochs
    
    weights = {
        'standard': 0.0 + standard_base * progress,  
        'env': env_base * (1.0 + np.cos(np.pi * progress)), 
    }
    
    return weights

class NodeIGM(nn.Module):

    def __init__(self,
                 input_dim,
                 out_dim,
                 emb_dim=64,
                 num_layers=2,
                 gnn_type='gcn',
                 dropout=0.0,
                 env_weight=1.0,
                 degree_threshold=50,
                 **kwargs):
        super(NodeIGM, self).__init__()
        
        self.gnn_encoder = GNN_Backbone(
            input_dim=input_dim,
            hidden_dim=emb_dim,
            num_layers=num_layers,
            dropout=dropout,
            backbone_type=gnn_type
        )
        
        self.spatial_edge_extractor = nn.Sequential(
            nn.Linear(emb_dim * 2, emb_dim * 4),
            nn.GELU(),
            nn.Linear(emb_dim * 4, 1),
            nn.Sigmoid()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(emb_dim, out_dim)
        )
        
        self.dropout = dropout
        self.env_weight = env_weight
        self.degree_threshold = degree_threshold

    def extract_global_causal_env_subgraphs(self, data):

        node_representations = self.gnn_encoder(data.x, data.edge_index)
        
        spatial_edge_importance = self.compute_spatial_edge_importance(
            node_representations, data.edge_index
        )
    
        spatial_causal_edges, spatial_env_edges = self._split_edges_by_importance(
            data.edge_index, spatial_edge_importance
        )

        spatial_causal_subgraph = Data(
            x=data.x,
            edge_index=spatial_causal_edges,
            y=data.y if hasattr(data, 'y') else None,
            train_idx=data.train_idx if hasattr(data, 'train_idx') else None,
            valid_idx=data.valid_idx if hasattr(data, 'valid_idx') else None,
            test_in_idx=data.test_in_idx if hasattr(data, 'test_in_idx') else None,
            test_ood_idx=data.test_ood_idx if hasattr(data, 'test_ood_idx') else None,
            num_nodes=data.num_nodes
        )        

        env_subgraph = Data(
            x=data.x,
            edge_index=spatial_env_edges,
            y=data.y if hasattr(data, 'y') else None,
            train_idx=data.train_idx if hasattr(data, 'train_idx') else None,
            valid_idx=data.valid_idx if hasattr(data, 'valid_idx') else None,
            test_in_idx=data.test_in_idx if hasattr(data, 'test_in_idx') else None,
            test_ood_idx=data.test_ood_idx if hasattr(data, 'test_ood_idx') else None,
            num_nodes=data.num_nodes
        )
        
        return spatial_causal_subgraph, env_subgraph

    def compute_spatial_edge_importance(self, node_features, edge_index):
        if edge_index.size(1) == 0:
            return torch.empty(0, device=edge_index.device)
        
        row, col = edge_index
        edge_features = torch.cat([node_features[row], node_features[col]], dim=-1)
        
        importance_scores = self.spatial_edge_extractor(edge_features).squeeze(-1)
        
        return importance_scores

    def loss_compute(self, data, criterion, args):
        device = data.x.device
        train_nodes = data.train_idx.to(device)
        valid_mask = (train_nodes >= 0) & (train_nodes < data.num_nodes)
        train_nodes = train_nodes[valid_mask]        
        
        if len(train_nodes) == 0:
            return torch.tensor(0.0, device=device, requires_grad=True)
        
        causal_subgraph, env_subgraph = self.extract_global_causal_env_subgraphs(data)
        
        causal_node_repr = self.gnn_encoder(causal_subgraph.x, causal_subgraph.edge_index)
        train_predictions = self.classifier(causal_node_repr[train_nodes])
        train_labels = self._process_labels(data.y[train_nodes], criterion)
        standard_loss = criterion(train_predictions, train_labels)

        env_mixup_loss = self._compute_global_environment_mixup_loss(
            causal_subgraph, env_subgraph, train_nodes, criterion
        )

        current_epoch = getattr(args, 'current_epoch', 0)
        total_epochs = getattr(args, 'epochs', 500)
        standard_base = getattr(args, 'standard_weight', 10.0)
        env_base = getattr(args, 'env_weight', 1.0)
        
        scheduled_weights = get_scheduled_weights(current_epoch, total_epochs, 
                                                standard_base, env_base)
        
        total_loss = (standard_loss * scheduled_weights['standard'] + 
                     env_mixup_loss * scheduled_weights['env'])
        return total_loss

    def _split_edges_by_importance(self, edge_index, edge_decisions):
        
        if edge_index.size(1) == 0:
            return edge_index, edge_index
        
        node_degrees = self._compute_node_degrees(edge_index, edge_index.max().item() + 1)
        
        row, col = edge_index[0], edge_index[1]
        degree_threshold = getattr(self, 'degree_threshold', 50)
        
        high_degree_mask = (node_degrees[row] > degree_threshold) | (node_degrees[col] > degree_threshold)
        
        causal_mask = edge_decisions > 0.5
        
        final_causal_mask = causal_mask | high_degree_mask
    
        env_mask = ~final_causal_mask
        
        causal_edges = edge_index[:, final_causal_mask]
        env_edges = edge_index[:, env_mask]
        
        return causal_edges, env_edges

    def generate_mixed_environments(self, causal_subgraph, env_subgraph):
        mixed_environments = []
        
        mix_ratios = [0.1, 1.0]
        for i in range(len(mix_ratios)):
            mix_ratio = mix_ratios[i]
            mixed_subgraph = self.mix_global_subgraphs(causal_subgraph, env_subgraph, mix_ratio)
            mixed_environments.append(mixed_subgraph)
        
        return mixed_environments

    def mix_global_subgraphs(self, causal_subgraph, env_subgraph, mix_ratio=0.5):
        
    
        if env_subgraph.edge_index.size(1) > 0:
            num_env_edges_to_add = int(env_subgraph.edge_index.size(1) * mix_ratio)
            if num_env_edges_to_add > 0:

                perm = torch.randperm(env_subgraph.edge_index.size(1))[:num_env_edges_to_add]
                selected_env_edges = env_subgraph.edge_index[:, perm]
                
                mixed_edge_index = torch.cat([causal_subgraph.edge_index, selected_env_edges], dim=1)
            else:
                mixed_edge_index = causal_subgraph.edge_index
        else:
            mixed_edge_index = causal_subgraph.edge_index
        
        mixed_subgraph = Data(
            x=causal_subgraph.x,
            edge_index=mixed_edge_index,
            y=causal_subgraph.y if hasattr(causal_subgraph, 'y') else None,
            train_idx=causal_subgraph.train_idx if hasattr(causal_subgraph, 'train_idx') else None,
            valid_idx=causal_subgraph.valid_idx if hasattr(causal_subgraph, 'valid_idx') else None,
            test_in_idx=causal_subgraph.test_in_idx if hasattr(causal_subgraph, 'test_in_idx') else None,
            test_ood_idx=causal_subgraph.test_ood_idx if hasattr(causal_subgraph, 'test_ood_idx') else None
        )
        return mixed_subgraph

    def forward(self, data, return_type="pred"):

        node_representations = self.gnn_encoder(data.x, data.edge_index)
        
        node_predictions = self.classifier(node_representations)
        
        if return_type == "pred":
            return node_predictions
        elif return_type == "repr":
            return node_representations
        else:
            return node_predictions, node_representations

    def _compute_global_environment_mixup_loss(self, causal_subgraph, env_subgraph, train_nodes, criterion):
        try:
            device = causal_subgraph.x.device
            
            mixed_environments = self.generate_mixed_environments(causal_subgraph, env_subgraph)
            
            if not mixed_environments:
                return torch.tensor(0.0, device=device)
            
            causal_layer_reprs = self._get_layer_representations(causal_subgraph.x, causal_subgraph.edge_index)
            
            all_environments_reprs = [causal_layer_reprs]
            
            for i, mixed_subgraph in enumerate(mixed_environments):
                mixed_layer_reprs = self._get_layer_representations(mixed_subgraph.x, mixed_subgraph.edge_index)
                all_environments_reprs.append(mixed_layer_reprs)
            
            env_risks = []
            num_environments = len(all_environments_reprs)
            
            for i in range(num_environments):
                for j in range(i + 1, num_environments):
                    env_risk = self._compute_representation_similarity_risk(
                        all_environments_reprs[i], all_environments_reprs[j])
                    env_risks.append(env_risk)
            
            if not env_risks:
                return torch.tensor(0.0, device=device, requires_grad=True)
            
  
            mean_risk = torch.stack(env_risks).mean()
            
   
            vrex_penalty = torch.var(torch.stack(env_risks))
            
            total_loss = mean_risk + vrex_penalty
            return total_loss
            
        except Exception as e:
            print(f"Error in global environment mixup loss computation: {e}")
            return torch.tensor(0.0, device=causal_subgraph.x.device)

    def _get_layer_representations(self, x, edge_index):
        layer_reprs = []
        current_x = x
        
        if hasattr(self.gnn_encoder, 'convs'):
            for i, conv_layer in enumerate(self.gnn_encoder.convs):
                current_x = conv_layer(current_x, edge_index)
                if hasattr(self.gnn_encoder, 'dropout') and self.gnn_encoder.dropout > 0:
                    current_x = F.dropout(current_x, p=self.gnn_encoder.dropout, training=self.training)
                if hasattr(self.gnn_encoder, 'activation'):
                    current_x = self.gnn_encoder.activation(current_x)
                layer_reprs.append(current_x)
        else:
            final_repr = self.gnn_encoder(x, edge_index)
            layer_reprs.append(final_repr)

        classifier_output = self.classifier(current_x)
        layer_reprs.append(classifier_output)
        return layer_reprs

    def _process_labels(self, labels, criterion=None):
        if labels.dim() > 1:
            if labels.size(1) == 1:
                labels = labels.squeeze(1)
            else:
                labels = labels.argmax(dim=1)
        
        if criterion is not None and isinstance(criterion, nn.BCEWithLogitsLoss):
            out_dim = self.classifier[-1].out_features
            if out_dim > 1:
                device = labels.device
                return F.one_hot(labels.long(), num_classes=out_dim).float()
        
        return labels

    def reset_parameters(self):

        def reset_module(module):
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()
            else:
                for submodule in module.modules():
                    if submodule != module and hasattr(submodule, 'reset_parameters'):
                        submodule.reset_parameters()
        
        for module in self.children():
            reset_module(module)
        

    def _compute_representation_similarity_risk(self, causal_layer_reprs, mixed_layer_reprs):
 
        device = causal_layer_reprs[0].device
        total_risk = torch.tensor(0.0, device=device)
        
        min_layers = min(len(causal_layer_reprs), len(mixed_layer_reprs))

        for layer_idx in range(min_layers):
            causal_repr = causal_layer_reprs[layer_idx]
            mixed_repr = mixed_layer_reprs[layer_idx]
            
            l2_dist = torch.norm(causal_repr - mixed_repr, p=2, dim=1)
            layer_risk = l2_dist.mean()
            
            total_risk += layer_risk
        
        return total_risk / max(min_layers, 1)

    def _compute_node_degrees(self, edge_index, num_nodes):
        device = edge_index.device
        degrees = torch.zeros(num_nodes, device=device, dtype=torch.long)
        
        if edge_index.size(1) > 0:
            degrees = degrees.scatter_add(0, edge_index[0], torch.ones(edge_index.size(1), device=device, dtype=torch.long))
            degrees = degrees.scatter_add(0, edge_index[1], torch.ones(edge_index.size(1), device=device, dtype=torch.long))
            degrees = degrees // 2
        
        return degrees

    def print_model_parameters(self):
        gnn_params = sum(p.numel() for p in self.gnn_encoder.parameters() if p.requires_grad)
        classifier_params = sum(p.numel() for p in self.classifier.parameters() if p.requires_grad)
        total_params = gnn_params + classifier_params
        
        print(f'[INFO] GNN Encoder parameters: {gnn_params:,}')
        print(f'[INFO] Classifier parameters: {classifier_params:,}')
        print(f'[INFO] Total parameters (GNN + Classifier): {total_params:,}')
        
        return gnn_params, classifier_params, total_params