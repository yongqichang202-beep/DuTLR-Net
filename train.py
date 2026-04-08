import time

from DuTLR_IndianPines_Advanced import *


def main():
    kappa_list = []
    oa_list = []

    # Configuration
    PATCH_SIZE = 13  # Increased context
    PCA_DIM = 30
    SEL_DIM = 50
    EPOCHS = 200  # More epochs for scheduler to work
    LR = 1e-3  # Slightly higher initial LR for CosineAnnealing
    BATCH_SIZE = 128  # Larger batch size

    train_ratio = 0.01
    num_classes = 16
    min_train_samples = 2

    save_dir = "set/Salinas"

    DATASET = save_dir[8:]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on {device} with Advanced DuTLR...")

    raw_data, gt_mat = load_data('data/Salinas/Salinas_corrected.mat', 'data/Salinas/Salinas_gt.mat')
    d_pca, d_sel, gt = preprocess(raw_data, gt_mat, PATCH_SIZE, PCA_DIM)

    # Split 15% train to stabilize result (Indian Pines is tricky)
    train_set = HSIDataset(d_pca, d_sel, gt, PATCH_SIZE, 'train', train_ratio=train_ratio,
                           min_train_samples=min_train_samples)
    test_set = HSIDataset(d_pca, d_sel, gt, PATCH_SIZE, 'test', train_ratio=train_ratio,
                          min_train_samples=min_train_samples)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE * 2, shuffle=False, num_workers=0)

    print(f"Train samples: {len(train_set)}, Test samples: {len(test_set)}")

    # Model
    model = DuTLR_Net_Advanced(global_dim=PCA_DIM, local_dim=SEL_DIM, num_classes=num_classes, layers=3).to(device)

    def count_parameters(model):
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    params = count_parameters(model)
    print(f"#Params: {params / 1e6:.6f} M")

    def model_size_mb(model, dtype_bytes=4):
        params = count_parameters(model)
        return params * dtype_bytes / 1024 ** 2

    model_size = model_size_mb(model)  # FP32
    print(f"Model Size: {model_size:.6f} MB")

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    # Cosine Annealing
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

    criterion = nn.CrossEntropyLoss()
    print()
    print("Start Training...")
    # Loop
    history = {'loss': [], 'acc': []}

    patience = 20
    early_stop_counter = 0

    best_oa = 0.0
    best_epoch = 0

    total_train_time = 0.0
    total_test_time = 0.0

    for epoch in range(EPOCHS):

        # ===== Training =====
        torch.cuda.synchronize()
        train_start = time.time()
        loss, train_acc, peak_mem_train = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )

        scheduler.step()

        torch.cuda.synchronize()
        train_time = time.time() - train_start
        total_train_time += train_time

        history['loss'].append(loss)
        history['acc'].append(train_acc)

        # ===== Testing =====
        torch.cuda.synchronize()
        test_start = time.time()
        (oa, oa_std,
         kappa_mean, kappa_std,
         class_acc_mean, class_acc_std,
         aa, aa_std,
         peak_mem_test) = evaluate(
            model, test_loader, device, num_classes=num_classes, n_repeats=10
        )

        torch.cuda.synchronize()
        test_time = time.time() - test_start
        total_test_time += test_time

        # ===== Early Stopping Logic =====
        if oa > best_oa:
            best_oa = oa
            best_epoch = epoch
            early_stop_counter = 0

            # torch.save(model.state_dict(), f'{save_dir}/best_model_tr={train_ratio}_{DATASET[:]}_lr={LR}_batchsize={BATCH_SIZE}_patchsize={PATCH_SIZE}.pth')

            print(
                f"Epoch {epoch + 1:03d} | "
                f"Loss: {loss:.4f} | "
                f"Train Acc: {train_acc * 100:.1f}% | "
                f"Test OA: {oa * 100:.2f}% (Best) | "
                f"Mean Acc: {aa * 100:.2f}% | "
                f"Train Time: {train_time:.2f}s | "
                f"Test Time: {test_time:.2f}s | "
                f"Peak Train GPU Memory: {peak_mem_train:.2f} MB"
            )
        else:
            early_stop_counter += 1

            print(
                f"Epoch {epoch + 1:03d} | "
                f"Loss: {loss:.4f} | "
                f"Train Acc: {train_acc * 100:.1f}% | "
                f"Test OA: {oa * 100:.2f}% | "
                f"Mean Acc: {aa * 100:.2f}% | "
                f"Train Time: {train_time:.2f}s | "
                f"Test Time: {test_time:.2f}s | "
                f"Peak Train GPU Memory: {peak_mem_train:.2f} MB |"
                f"No Improve ({early_stop_counter}/{patience})"
            )

            if early_stop_counter >= patience:
                print(
                    f"\nEarly stopping triggered at epoch {epoch + 1}\n"
                    f"Best OA: {best_oa * 100:.2f}% at epoch {best_epoch + 1}\n"
                    f"Total Train Time: {total_train_time:.2f}s\n"
                    f"Total Test Time: {total_test_time:.2f}s\n"
                    f"Peak Train GPU Memory: {peak_mem_train:.2f} MB"
                )
                break

    print("\nFinal Evaluation (Best Model)...")

    model.load_state_dict(torch.load('results/Indian/best_model_Indian.pth'))

    torch.cuda.synchronize()
    final_test_start = time.time()

    (oa, oa_std,
     kappa, kappa_std,
     class_acc, class_acc_std,
     aa, aa_std,
     peak_mem) = evaluate(
        model, test_loader, device, num_classes=num_classes, n_repeats=10
    )

    torch.cuda.synchronize()
    final_test_time = time.time() - final_test_start

    print(
        f"Final OA: {oa * 100:.2f}% ± {oa_std:.4f}\n"
        f"Mean Acc: {aa * 100:.2f}% ± {aa_std:.4f}\n"
        f"Kappa: {kappa * 100:.2f} ± {kappa_std:.4f}\n"
        f"Test Time: {final_test_time:.4f}s\n"
        f"Peak Test GPU Memory: {peak_mem:.4f} MB"
    )

    kappa_list.append(kappa)
    oa_list.append(oa)
    H, W = gt.shape

    class FullMapDataset(Dataset):
        def __init__(self, d_pca, d_sel, p_size):
            self.d_pca, self.d_sel = d_pca, d_sel
            self.half = p_size // 2
            self.rows, self.cols = d_pca.shape[0] - p_size + 1, d_pca.shape[1] - p_size + 1

        def __len__(self):
            return H * W

        def __getitem__(self, idx):
            r = idx // W
            c = idx % W
            r_pad, c_pad = r + self.half, c + self.half
            p_g = self.d_pca[r_pad - self.half: r_pad + self.half + 1, c_pad - self.half: c_pad + self.half + 1]
            p_l = self.d_sel[r_pad - self.half: r_pad + self.half + 1, c_pad - self.half: c_pad + self.half + 1]
            return torch.FloatTensor(p_g).permute(2, 0, 1), torch.FloatTensor(p_l).permute(2, 0, 1)

    full_dataset = FullMapDataset(d_pca, d_sel, PATCH_SIZE)
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)
    preds_list = []
    with torch.no_grad():
        for g, l in full_loader:
            g, l = g.to(device), l.to(device)
            out = model(g, l)
            preds_list.extend(torch.max(out, 1)[1].cpu().numpy())

    full_pred_map = np.array(preds_list).reshape(H, W) + 1  
    full_pred_map[gt == 0] = 0  

    
    plt.figure(figsize=(6, 4))
    plt.plot(history['loss'], label='Loss')
    plt.plot(history['acc'], label='Train Accuracy')
    plt.legend()
    plt.title("Training Dynamics")
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    plt.show()
    plt.close()  

    
    plt.figure(figsize=(6, 6))
    plt.imshow(gt, cmap='nipy_spectral')
    # plt.title("Ground Truth")
    plt.axis('off')
    plt.show()
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.imshow(full_pred_map, cmap='nipy_spectral')
    plt.axis('off')
    plt.show()
    plt.close()


if __name__ == '__main__':
    main()
