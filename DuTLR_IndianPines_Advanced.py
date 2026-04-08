import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import scipy.io
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix
import os
import urllib.request
import random
import seaborn as sns
import numpy as np
import csv
import os
from torch.utils.data import Dataset
import random
import h5py



class SEBlock(nn.Module):
  
    def __init__(self, channel, reduction=16):
        super(SEBlock, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class HybridFeatureExtractor(nn.Module):
   
    def __init__(self, in_channels, out_channels):
        super(HybridFeatureExtractor, self).__init__()
        # 3D Conv: (B, 1, D, H, W) -> (B, 8, D, H, W)
       
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 8, kernel_size=(3, 3, 3), padding=(1, 1, 1)),
            nn.BatchNorm3d(8),
            nn.ReLU(inplace=True)
        )
        # Reshape & Reduce via 2D Conv
        self.conv2d = nn.Sequential(
            nn.Conv2d(8 * in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        # Input x: [B, C, H, W] -> [B, 1, C, H, W] for 3D Conv
        x = x.unsqueeze(1)
        x = self.conv3d(x)
        # Flatten Spectral dimension into Channels: [B, 8, C, H, W] -> [B, 8*C, H, W]
        B, K, D, H, W = x.shape
        x = x.view(B, K * D, H, W)
        x = self.conv2d(x)
        return x


class CrossScaleManifoldAlignment(nn.Module):
  
    def __init__(self, hidden_dim=64):
        super(CrossScaleManifoldAlignment, self).__init__()

        self.query = nn.Conv2d(hidden_dim, hidden_dim // 8, 1)
        self.key   = nn.Conv2d(hidden_dim, hidden_dim // 8, 1)
        self.value = nn.Conv2d(hidden_dim, hidden_dim, 1)

        self.se = SEBlock(hidden_dim) # Add SE Block
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, feat_g, feat_l):
        B, C, H, W = feat_g.size()

        # Self-Attention mechanism
        q = self.query(feat_g).view(B, -1, H*W).permute(0, 2, 1)
        k = self.key(feat_l).view(B, -1, H*W)
        v = self.value(feat_l).view(B, -1, H*W)

        attn = F.softmax(torch.bmm(q, k), dim=-1)


        rectified = torch.bmm(v, attn.permute(0, 2, 1)).view(B, -1, H, W)

        out = self.gamma * rectified + feat_g
        return self.se(out) # Refine with SE



class LearnableSoftThreshold(nn.Module):
    def __init__(self, channels):
        super(LearnableSoftThreshold, self).__init__()
        self.threshold = nn.Parameter(torch.tensor([0.01] * channels).view(1, -1, 1, 1))

    def forward(self, x):
        return torch.sign(x) * torch.relu(torch.abs(x) - self.threshold)

class UnrolledBlock(nn.Module):
    def __init__(self, dim):
        super(UnrolledBlock, self).__init__()
        
        self.conv_x = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.conv_z = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.prox = LearnableSoftThreshold(dim)
        self.bn = nn.BatchNorm2d(dim)
        self.dropout = nn.Dropout2d(0.1) 

    def forward(self, x, z_prev):
        update = self.conv_x(x) + self.conv_z(z_prev)
        z_curr = self.prox(update)
        z_curr = self.bn(z_curr)
        return self.dropout(z_curr)

class DuTLR_Net_Advanced(nn.Module):
    def __init__(self, global_dim, local_dim, num_classes, layers=3):
        super(DuTLR_Net_Advanced, self).__init__()
        self.layers = layers
        HIDDEN = 64
        
        
        self.feat_extract_g = HybridFeatureExtractor(global_dim, HIDDEN)
        self.feat_extract_l = nn.Sequential(
            nn.Conv2d(local_dim, HIDDEN, 1),
            nn.BatchNorm2d(HIDDEN),
            nn.ReLU()
        )
        
       
        self.csma = CrossScaleManifoldAlignment(hidden_dim=HIDDEN)
        
       
        self.init_z = nn.Conv2d(HIDDEN, HIDDEN, 3, padding=1)
        self.unrolled_layers = nn.ModuleList([UnrolledBlock(HIDDEN) for _ in range(layers)])
        
        
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(HIDDEN, HIDDEN // 2),
            nn.ReLU(),
            nn.Dropout(0.4), # Stronger Dropout
            nn.Linear(HIDDEN // 2, num_classes)
        )

    def forward(self, x_g, x_l):
        # Extract features
        f_g = self.feat_extract_g(x_g)
        f_l = self.feat_extract_l(x_l)
        
        # Fusion
        x = self.csma(f_g, f_l)
        
        # Unrolling
        z = self.init_z(x)
        for layer in self.unrolled_layers:
            z = layer(x, z)
            
        return self.classifier(z)


def load_data(data_path, gt_path):

    if data_path == 'data/indian/Indian_pines_corrected.mat':
        data = scipy.io.loadmat(data_path)['indian_pines_corrected']
        gt = scipy.io.loadmat(gt_path)['indian_pines_gt']
    elif data_path == 'data/Pavia/Pavia.mat':
        data = scipy.io.loadmat(data_path)['pavia']
        gt = scipy.io.loadmat(gt_path)['pavia_gt']
    elif data_path == 'data/PaviaU/PaviaU.mat':
        data = scipy.io.loadmat(data_path)['paviaU']
        gt = scipy.io.loadmat(gt_path)['paviaU_gt']
    elif data_path == 'data/Salinas/Salinas_corrected.mat':
        data = scipy.io.loadmat(data_path)['salinas_corrected']
        gt = scipy.io.loadmat(gt_path)['salinas_gt']
    elif data_path == 'data/SalinasA/SalinasA_corrected.mat':
        data = scipy.io.loadmat(data_path)['salinasA_corrected']
        gt = scipy.io.loadmat(gt_path)['salinasA_gt']
    elif data_path == 'data/KSC/KSC.mat':
        data = scipy.io.loadmat(data_path)['KSC']
        gt = scipy.io.loadmat(gt_path)['KSC_gt']
    elif data_path == 'data/Botswana/Botswana.mat':
        data = scipy.io.loadmat(data_path)['Botswana']
        gt = scipy.io.loadmat(gt_path)['Botswana_gt']
    elif data_path == 'data/WHU-Hi-LongKou/WHU_Hi_LongKou.mat':
        data = scipy.io.loadmat(data_path)['WHU_Hi_LongKou']
        gt = scipy.io.loadmat(gt_path)['WHU_Hi_LongKou_gt']
    elif data_path == 'data/WHU-Hi-HanChuan/WHU_Hi_HanChuan.mat':
        data = scipy.io.loadmat(data_path)['WHU_Hi_HanChuan']
        gt = scipy.io.loadmat(gt_path)['WHU_Hi_HanChuan_gt']
    elif data_path == 'data/WHU-Hi-HongHu/WHU_Hi_HongHu.mat':
        data = scipy.io.loadmat(data_path)['WHU_Hi_HongHu']
        gt = scipy.io.loadmat(gt_path)['WHU_Hi_HongHu_gt']
    elif data_path == 'data/Houston18/Houston18.mat':
        data = scipy.io.loadmat(data_path)['WHU_Hi_HongHu']
        gt = scipy.io.loadmat(gt_path)['WHU_Hi_HongHu_gt']
    elif data_path == 'data/HyRank/Dioni.mat':
        data = scipy.io.loadmat(data_path)['ori_data']
        gt = scipy.io.loadmat(gt_path)['map']
    elif data_path == 'data/HH/GF_YC_data.mat':
        data = scipy.io.loadmat(data_path)['Data']
        gt = scipy.io.loadmat(gt_path)['DataClass']
    elif data_path == 'data/houston/houston_merged.mat':
        data = scipy.io.loadmat(data_path)['houston']
        gt = scipy.io.loadmat(gt_path)['houston_gt_te']

    return data, gt






def preprocess(data, gt, patch_size=11, pca_components=30):
    
    H, W, C = data.shape
    scaler = StandardScaler()
    data_reshaped = data.reshape(-1, C)
    data_scaled = scaler.fit_transform(data_reshaped).reshape(H, W, C)
    
    pca = PCA(n_components=pca_components)
    data_pca = pca.fit_transform(data_reshaped).reshape(H, W, pca_components)
    
    pad_width = patch_size // 2
    data_pca_pad = np.pad(data_pca, ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), mode='reflect')

    '''  
         Use raw scaled data for local branch, but reduce dim slightly via selection or use all
         Here we use top 50 variance bands from scaled data
    '''
    variances = np.var(data_scaled.reshape(-1, C), axis=0)
    top_indices = np.argsort(variances)[::-1][:50]
    data_sel_pad = np.pad(data_scaled[:,:,top_indices], ((pad_width, pad_width), (pad_width, pad_width), (0, 0)), mode='reflect')
    
    return data_pca_pad, data_sel_pad, gt




class HSIDataset(Dataset):
    def __init__(self, data_pca, data_sel, gt, patch_size=11, phase='train', train_ratio=0.1, min_train_samples=3):
        
       
        self.data_pca = data_pca
        self.data_sel = data_sel
        self.gt = gt
        self.patch_size = patch_size
        self.half = patch_size // 2
        self.phase = phase
        self.total_train_ratio = train_ratio
        self.min_train_samples = min_train_samples

        
        mask = gt > 0
        r, c = np.where(mask)
        self.indices = np.array(list(zip(r, c)))  
        self.labels = gt[mask] - 1 

       
        np.random.seed(2023)
        random.seed(2023)

       
        self.train_indices, self.test_indices = self.weighted_split_by_class()

       
        self.final_coords = self.indices[self.train_indices] if phase == 'train' else self.indices[self.test_indices]
        self.final_labels = self.labels[self.train_indices] if phase == 'train' else self.labels[self.test_indices]

       
# 
    def weighted_split_by_class(self):
       
        train_indices = []
        test_indices = []

        unique_labels = np.unique(self.labels)
        N = len(self.labels)

        
        class_stats = []
        for cls in unique_labels:
            cls_idx = np.where(self.labels == cls)[0]
            class_stats.append((cls, cls_idx, len(cls_idx)))

       
        total_train = int(round(N * self.total_train_ratio))

       
        base_alloc = np.array([cnt / N * total_train for _, _, cnt in class_stats])

       
        eps = 1e-6
        lambda_boost = 0.3  

        boost = []
        for _, _, cnt in class_stats:
            ratio = cnt / N
            
            b = 1.0 + lambda_boost * (1.0 / np.sqrt(ratio + eps) - 1.0)
            boost.append(b)

        boost = np.array(boost)
        raw_alloc = base_alloc * boost
        raw_alloc = raw_alloc / raw_alloc.sum() * total_train
        alloc = np.floor(raw_alloc).astype(int)

        remain = total_train - alloc.sum()
        frac = raw_alloc - alloc
        order = np.argsort(-frac)
        for i in order:
            if remain <= 0:
                break
            alloc[i] += 1
            remain -= 1

       
        counts = np.array([cnt for _, _, cnt in class_stats])
        alloc = np.maximum(alloc, self.min_train_samples)
        alloc = np.minimum(alloc, counts)
        def rebalance(alloc, counts, total):
            alloc = alloc.copy()
            while alloc.sum() != total:
                diff = alloc.sum() - total
                if diff > 0:
                    i = np.argmax(alloc)
                    if alloc[i] > self.min_train_samples:
                        alloc[i] -= 1
                else:
                    room = counts - alloc
                    i = np.argmax(room)
                    if room[i] > 0:
                        alloc[i] += 1
            return alloc

        alloc = rebalance(alloc, counts, total_train)

        for (cls, cls_idx, cnt), cls_train in zip(class_stats, alloc):
            np.random.shuffle(cls_idx)
            train_idx = cls_idx[:cls_train]
            test_idx = cls_idx[cls_train:]

            train_indices.extend(train_idx)
            test_indices.extend(test_idx)


        return np.array(train_indices), np.array(test_indices)

   
    def __len__(self):
        return len(self.final_labels)

    def __getitem__(self, idx):
        
        r, c = self.final_coords[idx]
        r_pad, c_pad = r + self.half, c + self.half

        
        patch_g = self.data_pca[r_pad - self.half : r_pad + self.half + 1,
                                c_pad - self.half : c_pad + self.half + 1]
        patch_l = self.data_sel[r_pad - self.half : r_pad + self.half + 1,
                                c_pad - self.half : c_pad + self.half + 1]

       
        if self.phase == 'train':
           
            if random.random() > 0.5:
                patch_g = np.flip(patch_g, axis=1)
                patch_l = np.flip(patch_l, axis=1)
            if random.random() > 0.5:
                patch_g = np.flip(patch_g, axis=0)
                patch_l = np.flip(patch_l, axis=0)
            k = random.randint(0, 3)
            patch_g = np.rot90(patch_g, k, axes=(0, 1))
            patch_l = np.rot90(patch_l, k, axes=(0, 1))

        patch_g = torch.FloatTensor(patch_g.copy()).permute(2, 0, 1)
        patch_l = torch.FloatTensor(patch_l.copy()).permute(2, 0, 1)
        label = torch.LongTensor([self.final_labels[idx]]).squeeze()

        return patch_g, patch_l, label



def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    torch.cuda.reset_peak_memory_stats()
    for g, l, targets in loader:
        g, l, targets = g.to(device), l.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(g, l)
        loss = criterion(outputs, targets)
        loss.backward()

        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)

        optimizer.step()

        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += targets.size(0)
        correct += (predicted == targets).sum().item()
    peak_mem_train = torch.cuda.max_memory_allocated() / 1024 ** 2

    return running_loss / len(loader), correct / total, peak_mem_train





def evaluate(model, loader, device, num_classes, n_repeats=5):
  
    model.eval()
    
    all_oa = [] 
    all_aa = [] 
    all_kappa = []  
    all_class_acc = []  
    all_global_correct = []  

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(n_repeats):  
            batch_preds = []
            batch_targets = []
            class_correct = np.zeros(num_classes)
            class_total = np.zeros(num_classes)

            for g, l, targets in loader:
                g = g.to(device)
                l = l.to(device)
                targets = targets.to(device)

                outputs = model(g, l)
                _, predicted = torch.max(outputs, 1)

                batch_preds.extend(predicted.cpu().numpy())
                batch_targets.extend(targets.cpu().numpy())

                for c in range(num_classes):
                    mask = (targets == c)
                    class_correct[c] += (predicted[mask] == c).sum().item()
                    class_total[c] += mask.sum().item()

            batch_preds = np.array(batch_preds)
            batch_targets = np.array(batch_targets)

            global_correct = (batch_preds == batch_targets).astype(int)
            oa = global_correct.mean()
            all_oa.append(oa)
            all_global_correct.append(global_correct)

            kappa = cohen_kappa_score(batch_targets, batch_preds)
            all_kappa.append(kappa)

            class_acc = class_correct / np.maximum(class_total, 1)  
            all_class_acc.append(class_acc)
            valid_classes = class_total > 0
            aa = class_acc[valid_classes].mean() if valid_classes.any() else 0.0
            all_aa.append(aa)

   
    oa_mean = np.mean(all_oa)
    oa_std = np.std(np.concatenate(all_global_correct))

   
    kappa_mean = np.mean(all_kappa)
    kappa_std = np.std(all_kappa)

    
    all_class_acc = np.array(all_class_acc)  
    class_acc_mean = np.mean(all_class_acc, axis=0)  
    class_acc_std = np.std(all_class_acc, axis=0) 

    valid_classes = (np.sum(class_total, axis=0) > 0)  
    aa_mean = np.mean(class_acc_mean[valid_classes])  
    aa_std = np.std(all_class_acc[:, valid_classes])  

    peak_mem_test = torch.cuda.max_memory_allocated() / 1024 ** 2

   
    return (oa_mean, oa_std,
            kappa_mean, kappa_std,
            class_acc_mean, class_acc_std,
            aa_mean, aa_std,
            peak_mem_test)