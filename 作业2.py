import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torchvision.models import resnet18
from torch.cuda.amp import GradScaler, autocast

plt.switch_backend('Agg')


def setup_data():
    cifar_mean = (0.4914, 0.4822, 0.4465)
    cifar_std = (0.2470, 0.2435, 0.2616)

    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=cifar_mean, std=cifar_std)
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=cifar_mean, std=cifar_std)
    ])

    full_train_set = datasets.CIFAR10(
        root='./data', train=True, download=True, transform=train_transform
    )
    test_set = datasets.CIFAR10(
        root='./data', train=False, download=True, transform=test_transform
    )

    train_size = int(0.8 * len(full_train_set))
    val_size = len(full_train_set) - train_size
    train_set, val_set = random_split(full_train_set, [train_size, val_size])

    batch_size = 32
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    class_names = ['airplane', 'car', 'bird', 'cat', 'deer',
                   'dog', 'frog', 'horse', 'ship', 'truck']

    return train_loader, val_loader, test_loader, class_names


def cutmix_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size()[0]
    device = x.device
    rand_index = torch.randperm(batch_size).to(device)
    y_a, y_b = y, y[rand_index]

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x[:, :, bbx1:bbx2, bby1:bby2] = x[rand_index, :, bbx1:bbx2, bby1:bby2]
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))
    return x, y_a, y_b, lam


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, embed_dim=128):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.num_patches = (img_size // patch_size) ** 2
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x):
        x = self.proj(x)  # (B, embed_dim, num_patches_h, num_patches_w)
        x = x.flatten(2)  # (B, embed_dim, num_patches)
        x = x.transpose(1, 2)  # (B, num_patches, embed_dim)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=4, qkv_bias=False, attn_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        batch_size, num_patches, dim = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_patches, 3, self.num_heads, dim // self.num_heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(batch_size, num_patches, dim)
        x = self.proj(x)
        return x


class TransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, attn_drop=drop)
        self.norm2 = nn.LayerNorm(dim)

        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(mlp_hidden_dim, dim),
            nn.Dropout(drop)
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class BaseViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=128, num_heads=4, num_blocks=4, drop=0.):
        super().__init__()
        self.num_classes = num_classes

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_chans, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop)

        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, drop=drop)
            for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        batch_size = x.shape[0]
        x = self.patch_embed(x)

        cls_token = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)[:, 0]
        x = self.head(x)
        return x


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_dim, out_dim, kernel_size=1, stride=1, padding=0):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_dim, in_dim, kernel_size=kernel_size, stride=stride,
            padding=padding, groups=in_dim, bias=False
        )
        self.pointwise = nn.Conv2d(in_dim, out_dim, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_dim)
        self.relu = nn.GELU()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class LightViT(nn.Module):
    def __init__(self, img_size=32, patch_size=4, in_chans=3, num_classes=10,
                 embed_dim=128, num_heads=4, num_blocks=2, drop=0.):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim

        self.cnn_backbone = nn.Sequential(
            nn.Conv2d(in_chans, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32→16
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )

        self.patch_embed = PatchEmbedding(
            img_size=16, patch_size=4, in_chans=128, embed_dim=embed_dim
        )
        self.num_patches = self.patch_embed.num_patches  # 16个patch

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop)

        self.blocks = nn.ModuleList([
            self._build_light_block(embed_dim, num_heads, drop)
            for _ in range(num_blocks)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    class ReshapeLayer(nn.Module):
        def forward(self, x):
            # x shape: (B, num_patches, dim) → transpose → (B, dim, num_patches)
            x = x.transpose(1, 2)
            batch_size, dim, num_patches = x.shape
            # 动态计算空间维度（num_patches = H*W）
            h = w = int(np.sqrt(num_patches))
            return x.reshape(batch_size, dim, h, w)

    class FlattenLayer(nn.Module):
        def forward(self, x):
            # x shape: (B, dim, h, w) → flatten → (B, dim, h*w) → transpose → (B, h*w, dim)
            return x.flatten(2).transpose(1, 2)

    def _build_light_block(self, dim, num_heads, drop):
        mlp_hidden_dim = int(dim * 4.)
        return nn.Sequential(
            nn.LayerNorm(dim),
            Attention(dim, num_heads=num_heads, attn_drop=drop),
            nn.LayerNorm(dim),
            nn.Sequential(
                self.ReshapeLayer(),  # 动态reshape
                DepthwiseSeparableConv(dim, mlp_hidden_dim, kernel_size=1),
                DepthwiseSeparableConv(mlp_hidden_dim, dim, kernel_size=1),
                self.FlattenLayer()
            )
        )

    def forward(self, x):
        batch_size = x.shape[0]

        # 1. CNN Backbone: (B,3,32,32) → (B,128,16,16)
        x = self.cnn_backbone(x)

        # 2. Patch Embedding: (B,128,16,16) → (B,16,128)
        x_patch = self.patch_embed(x)

        # 3. 添加CLS Token: (B,16,128) → (B,17,128)
        cls_token = self.cls_token.expand(batch_size, -1, self.embed_dim)
        x = torch.cat((cls_token, x_patch), dim=1)

        # 4. 位置编码
        x = x + self.pos_embed
        x = self.pos_drop(x)

        # 5. Transformer Blocks
        for block in self.blocks:
            # 分离cls_token和patch_tokens
            cls_token = x[:, 0:1, :]  # (B,1,128)
            patch_tokens = x[:, 1:, :]  # (B,16,128)

            # 只对patch_tokens做block处理
            patch_tokens = patch_tokens + block(patch_tokens)

            # 合并回cls_token和patch_tokens
            x = torch.cat((cls_token, patch_tokens), dim=1)

        # 6. 分类头
        x = self.norm(x)[:, 0]
        x = self.head(x)
        return x


def train_one_epoch(model, train_loader, criterion, optimizer, device, scaler, use_cutmix=True):
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch_idx, (data, targets) in enumerate(train_loader):
        data, targets = data.to(device), targets.to(device)
        optimizer.zero_grad()

        with autocast():
            if use_cutmix:
                data, targets_a, targets_b, lam = cutmix_data(data, targets, alpha=1.0)
                outputs = model(data)
                loss = lam * criterion(outputs, targets_a) + (1 - lam) * criterion(outputs, targets_b)
            else:
                outputs = model(data)
                loss = criterion(outputs, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * data.size(0)
        _, preds = torch.max(outputs, 1)
        if use_cutmix:
            correct = lam * preds.eq(targets_a).sum().item() + (1 - lam) * preds.eq(targets_b).sum().item()
        else:
            correct = preds.eq(targets).sum().item()
        total_correct += correct
        total_samples += data.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples * 100
    return avg_loss, avg_acc


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, targets in val_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            loss = criterion(outputs, targets)

            total_loss += loss.item() * data.size(0)
            _, preds = torch.max(outputs, 1)
            total_correct += preds.eq(targets).sum().item()
            total_samples += data.size(0)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples * 100
    return avg_loss, avg_acc, all_preds, all_targets


def train_model(model_name, model, train_loader, val_loader, criterion, optimizer,
                device, epochs=20, patience=3):
    print(f"\n=== 开始训练 {model_name} ===")
    scaler = GradScaler()
    best_val_acc = 0.0
    early_stop_counter = 0
    train_loss_history = []
    val_loss_history = []
    train_acc_history = []
    val_acc_history = []

    for epoch in range(epochs):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, scaler
        )
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)
        train_acc_history.append(train_acc)
        val_acc_history.append(val_acc)

        print(f"Epoch [{epoch + 1}/{epochs}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            early_stop_counter = 0
            torch.save(model.state_dict(), f"./best_{model_name}.pth")
            print(f"→ 保存{model_name}最优模型（Val Acc: {best_val_acc:.2f}%）")
        else:
            early_stop_counter += 1
            if early_stop_counter >= patience:
                print(f"→ 早停！验证准确率连续{patience}轮未提升")
                break

    model.load_state_dict(torch.load(f"./best_{model_name}.pth"))
    return model, train_loss_history, val_loss_history, train_acc_history, val_acc_history


def plot_training_curves(model_names, all_train_loss, all_val_loss, all_train_acc, all_val_acc):
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.set_title("Training & Validation Loss", fontsize=12)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    colors = ['blue', 'red', 'green']
    for i, name in enumerate(model_names):
        ax1.plot(all_train_loss[i], label=f"{name} Train", color=colors[i], linestyle='-')
        ax1.plot(all_val_loss[i], label=f"{name} Val", color=colors[i], linestyle='--')
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_title("Training & Validation Accuracy", fontsize=12)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    for i, name in enumerate(model_names):
        ax2.plot(all_train_acc[i], label=f"{name} Train", color=colors[i], linestyle='-')
        ax2.plot(all_val_acc[i], label=f"{name} Val", color=colors[i], linestyle='--')
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("./training_curves.png", dpi=300, bbox_inches='tight')
    plt.close()
    print("\n→ 训练曲线已保存为 training_curves.png")


def plot_confusion_matrix(model, test_loader, class_names, device, model_name):
    model.eval()
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            outputs = model(data)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())

    cm = confusion_matrix(all_targets, all_preds)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm_normalized, annot=True, fmt='.2f', cmap='Blues',
        xticklabels=class_names, yticklabels=class_names
    )
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f'Confusion Matrix ({model_name})')
    plt.tight_layout()
    plt.savefig(f"./confusion_matrix_{model_name}.png", dpi=300, bbox_inches='tight')
    plt.close()
    print(f"→ {model_name}混淆矩阵已保存为 confusion_matrix_{model_name}.png")

    print(f"\n=== {model_name} 分类报告 ===")
    print(classification_report(
        all_targets, all_preds, target_names=class_names, digits=4
    ))


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.cuda.empty_cache()
    print(f"使用设备: {device}")

    train_loader, val_loader, test_loader, class_names = setup_data()
    print(f"\n数据加载完成：")
    print(f"- 训练集：{len(train_loader.dataset)} 样本")
    print(f"- 验证集：{len(val_loader.dataset)} 样本")
    print(f"- 测试集：{len(test_loader.dataset)} 样本")

    models = {
        "ResNet-18": resnet18(weights=None, num_classes=10).to(device),
        "BaseViT": BaseViT(num_classes=10).to(device),
        "LightViT": LightViT(num_classes=10).to(device)
    }

    criterion = nn.CrossEntropyLoss()
    optimizers = {
        name: optim.AdamW(model.parameters(), lr=1e-4, weight_decay=5e-4)
        for name, model in models.items()
    }

    train_history = {}
    for name, model in models.items():
        model, train_loss, val_loss, train_acc, val_acc = train_model(
            name, model, train_loader, val_loader, criterion, optimizers[name],
            device, epochs=20, patience=3
        )
        train_history[name] = {
            "train_loss": train_loss,
            "val_loss": val_loss,
            "train_acc": train_acc,
            "val_acc": val_acc
        }

    model_names = list(models.keys())
    all_train_loss = [train_history[name]["train_loss"] for name in model_names]
    all_val_loss = [train_history[name]["val_loss"] for name in model_names]
    all_train_acc = [train_history[name]["train_acc"] for name in model_names]
    all_val_acc = [train_history[name]["val_acc"] for name in model_names]
    plot_training_curves(model_names, all_train_loss, all_val_loss, all_train_acc, all_val_acc)

    for name, model in models.items():
        model.load_state_dict(torch.load(f"./best_{name}.pth"))
        test_loss, test_acc, _, _ = validate(model, test_loader, criterion, device)
        print(f"\n=== {name} 测试结果 ===")
        print(f"测试损失：{test_loss:.4f}")
        print(f"测试准确率：{test_acc:.2f}%")
        plot_confusion_matrix(model, test_loader, class_names, device, name)

    print("\n=== 所有任务完成！结果文件已保存到当前目录 ===")
    print("- 训练曲线：training_curves.png")
    print("- 混淆矩阵：confusion_matrix_*.png")
    print("- 最优模型权重：best_*.pth")


if __name__ == "__main__":
    main()