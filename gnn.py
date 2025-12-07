import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch.nn.parameter import Parameter
from torch_geometric.utils import remove_self_loops, add_self_loops, degree
from torch_sparse import SparseTensor, matmul


def gcn_conv(x, edge_index):
    N = x.shape[0]
    row, col = edge_index
    
    edge_index_loop, _ = add_self_loops(edge_index, num_nodes=N)
    row, col = edge_index_loop
    
    deg = degree(col, N).float()
    
    #  D^(-1/2) * A * D^(-1/2)
    deg_inv_sqrt = deg.pow(-0.5)
    deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0.0
    
    norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    
    adj = SparseTensor(row=row, col=col, value=norm, sparse_sizes=(N, N))
    
    return matmul(adj, x)  # [N, D]

class CustomGCNConv(nn.Module):
    
    def __init__(self, in_features, out_features, residual=False):
        super(CustomGCNConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.residual = residual
        
        self.weight = Parameter(torch.FloatTensor(in_features*2, out_features))
        if self.residual and in_features != out_features:
            self.weight_r = Parameter(torch.FloatTensor(in_features, out_features))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.out_features)
        self.weight.data.uniform_(-stdv, stdv)
        if hasattr(self, 'weight_r'):
            self.weight_r.data.uniform_(-stdv, stdv)
    
    def forward(self, x, edge_index):
     
        hi = gcn_conv(x, edge_index)
      
        hi = torch.cat([hi, x], dim=1)  # [N, D*2]
      
        output = torch.mm(hi, self.weight)  # [N, out_features]
        
        if self.residual:
            if self.in_features == self.out_features:
                output = output + x
            else:
                output = output + torch.mm(x, self.weight_r)
        
        return output

class CustomGATConv(nn.Module):

    
    def __init__(self, in_features, out_features, residual=False):
        super(CustomGATConv, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.residual = residual
        
        self.weight = Parameter(torch.zeros(in_features, out_features))
        self.a = Parameter(torch.zeros(2 * out_features, 1))
        self.leakyrelu = nn.LeakyReLU()
        
        if self.residual and in_features != out_features:
            self.weight_r = Parameter(torch.FloatTensor(in_features, out_features))
        
        self.reset_parameters()
    
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight.data, gain=1.414)
        nn.init.xavier_uniform_(self.a.data, gain=1.414)
        if hasattr(self, 'weight_r'):
            stdv = 1. / math.sqrt(self.out_features)
            self.weight_r.data.uniform_(-stdv, stdv)
    
    def specialspmm(self, adj, spm, size, h):
        
        adj = SparseTensor(row=adj[0], col=adj[1], value=spm, sparse_sizes=size)
        return matmul(adj, h)
    
    def forward(self, x, edge_index):
        N = x.size(0)
         
        h = torch.mm(x, self.weight)  # [N, out_features]
    
        adj, _ = remove_self_loops(edge_index)
        adj, _ = add_self_loops(adj, num_nodes=N)
        
        edge_h = torch.cat((h[adj[0, :], :], h[adj[1, :], :]), dim=1)  # [E, 2*out_features]
        logits = self.leakyrelu(torch.mm(edge_h, self.a)).squeeze(1)  # [E]
        
        logits_max = torch.max(logits)
        edge_e = torch.exp(logits - logits_max)  # [E]
        
        eps = 1e-8
        e_expsum = self.specialspmm(adj, edge_e, torch.Size([N, N]), torch.ones(N, 1).to(x.device)) + eps
        
        output = self.specialspmm(adj, edge_e, torch.Size([N, N]), h)
        output = torch.div(output, e_expsum)  # [N, out_features]
        
        if self.residual:
            if self.in_features == self.out_features:
                output = output + x
            else:
                output = output + torch.mm(x, self.weight_r)
        
        return output

class GNN_Backbone(nn.Module):
    
    def __init__(self, input_dim, hidden_dim, num_layers, dropout=0.0, backbone_type='gcn'):
        super(GNN_Backbone, self).__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.backbone_type = backbone_type
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        if backbone_type == 'gcn':
            self.convs.append(CustomGCNConv(input_dim, hidden_dim))
        elif backbone_type == 'gat':
            self.convs.append(CustomGATConv(input_dim, hidden_dim))
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")
            
        self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        for _ in range(num_layers - 2):
            if backbone_type == 'gcn':
                self.convs.append(CustomGCNConv(hidden_dim, hidden_dim, residual=True))
            elif backbone_type == 'gat':
                self.convs.append(CustomGATConv(hidden_dim, hidden_dim, residual=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        if num_layers > 1:
            if backbone_type == 'gcn':
                self.convs.append(CustomGCNConv(hidden_dim, hidden_dim, residual=True))
            elif backbone_type == 'gat':
                self.convs.append(CustomGATConv(hidden_dim, hidden_dim, residual=True))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
    
    def forward(self, x, edge_index, batch=None):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.batch_norms):
                x = self.batch_norms[i](x)
            if i < len(self.convs) - 1: 
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x

