import os
import json
import math
import random
from typing import List, Tuple
import gc

# ==========================================
# 1. 全局配置与超参数设置
# ==========================================
GPU_ID = "0"                     # 例如 "0" 或 "1"
os.environ["CUDA_VISIBLE_DEVICES"] = GPU_ID
# os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:128"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from opacus import PrivacyEngine
from opacus.validators import ModuleValidator

from torchvision.models import resnet18, ResNet18_Weights
from torchvision.models.resnet import ResNet, BasicBlock
import types

SEED = 42
NUM_PARTITIONS = 5               # 将 CIFAR-10 训练集等分为 5 份，每份 10,000
EPSILONS = [0.5, 0.8, 1.2, 1.6, 2.0]  # 需要训练的隐私预算版本
# RUN_PARTS = [1, 2, 3, 4, 5]               # 本次脚本只训练哪些分区
RUN_PARTS = [2, 3, 4, 5]               # 本次脚本只训练哪些分区

# 模型与训练配置
USE_IMAGENET_PRETRAIN = True     # ResNet-9 无官方预训练；这里采用 ResNet-18 的同名层做部分加载
VAL_RATIO = 0.1                  # 从每个 partition 中再切 10% 做验证集
BATCH_SIZE = 128                 # 2080Ti + Opacus 下更稳妥
EPOCHS = 20
LR = 0.01
WEIGHT_DECAY = 5e-4
MOMENTUM = 0.9
MAX_GRAD_NORM = 1.0
NUM_WORKERS = 4
PIN_MEMORY = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SAVE_DIR = "./target_models_resnet9"


# ==========================================
# 2. 严谨的随机种子控制函数
# ==========================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ==========================================
# 3. ResNet-9 定义（采用 ResNet[1,1,1,1] 形式）
#    说明：torchvision 没有官方 resnet9，这里构造一个 9 层卷积风格的轻量 ResNet。
#    好处：
#      1) 比 ResNet-18 更轻；
#      2) 可以从 ImageNet 预训练的 ResNet-18 中部分加载同名权重。
# ==========================================
class ResNet9(ResNet):
    def __init__(self, num_classes: int = 10):
        super().__init__(block=BasicBlock, layers=[1, 1, 1, 1], num_classes=num_classes)


def fix_resnet_inplace(model: nn.Module) -> nn.Module:
    """
    修复 torchvision ResNet / BasicBlock 中的 inplace 操作，使其兼容 Opacus。
    1) 把所有 ReLU(inplace=True) 改成 inplace=False
    2) 把残差里的 out += identity 改为 out = out + identity
    """
    for module in model.modules():
        if isinstance(module, nn.ReLU):
            module.inplace = False

    def new_forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity  # 禁止 inplace 加法
        out = self.relu(out)
        return out

    for module in model.modules():
        if isinstance(module, BasicBlock):
            module.forward = types.MethodType(new_forward, module)

    return model


def build_resnet9(num_classes: int = 10, use_imagenet_pretrain: bool = True) -> nn.Module:
    model = ResNet9(num_classes=num_classes)

    if use_imagenet_pretrain:
        # 只加载形状匹配的参数；fc 和不存在的 layer*.1 会自动跳过
        pretrained = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        pretrained_state = pretrained.state_dict()
        model_state = model.state_dict()

        filtered_state = {}
        for k, v in pretrained_state.items():
            if k in model_state and model_state[k].shape == v.shape:
                filtered_state[k] = v

        missing, unexpected = model.load_state_dict(filtered_state, strict=False)
        print(f"📦 已从 ImageNet 预训练 ResNet-18 部分初始化 ResNet-9")
        print(f"   - 未加载参数数量: {len(missing)}")
        print(f"   - 多余参数数量: {len(unexpected)}")

    # 先做 BN->GN 修复，再做 inplace 修复，确保送入 Opacus 的最终模型安全
    model = ModuleValidator.fix(model)
    model = fix_resnet_inplace(model)
    ModuleValidator.validate(model, strict=True)
    return model


# ==========================================
# 4. 数据与评估
# ==========================================
def build_transforms(use_imagenet_pretrain: bool) -> Tuple[transforms.Compose, transforms.Compose]:
    if use_imagenet_pretrain:
        # 使用 ImageNet 预训练时，输入尺寸对齐到 224，并使用 ImageNet 归一化
        train_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
        eval_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
        eval_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])
    return train_transform, eval_transform




def evaluate(model: nn.Module, dataloader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            outputs = model(images)
            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    avg_loss = total_loss / max(total, 1)
    acc = 100.0 * correct / max(total, 1)
    return avg_loss, acc


# ==========================================
# 5. 核心训练函数
# ==========================================
def train_dp_model(train_dataset, val_dataset, part_idx: int, epsilon: float) -> None:
    print(f"\n[{'='*60}]")
    print(f"🚀 开始训练: 数据集 Part-{part_idx}, 目标 ε={epsilon} (GPU: {GPU_ID})")
    print(f"   - 训练样本数: {len(train_dataset)}")
    print(f"   - 验证样本数: {len(val_dataset)}")

    target_delta = 1.0 / len(train_dataset)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        drop_last=False,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )

    model = build_resnet9(num_classes=10, use_imagenet_pretrain=USE_IMAGENET_PRETRAIN)
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=LR, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=EPOCHS)

    privacy_engine = PrivacyEngine()
    model, optimizer, train_loader = privacy_engine.make_private_with_epsilon(
        module=model,
        optimizer=optimizer,
        data_loader=train_loader,
        epochs=EPOCHS,
        target_epsilon=epsilon,
        target_delta=target_delta,
        max_grad_norm=MAX_GRAD_NORM,
    )

    print(f"🔒 目标 δ: {target_delta:.6e}")
    print(f"🔒 Opacus 自动计算的噪声乘数 (sigma): {optimizer.noise_multiplier:.4f}")

    best_val_acc = -1.0
    best_epoch = -1
    final_train_acc = 0.0
    final_val_acc = 0.0
    final_epsilon = 0.0

    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", leave=False)
        for images, labels in pbar:
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            pbar.set_postfix({
                'loss': f"{loss.item():.3f}",
                'acc': f"{100.0 * correct / max(total, 1):.1f}%"
            })

        scheduler.step()

        train_loss = running_loss / max(total, 1)
        final_train_acc = 100.0 * correct / max(total, 1)
        val_loss, final_val_acc = evaluate(model, val_loader, criterion)
        final_epsilon = privacy_engine.get_epsilon(target_delta)

        if final_val_acc > best_val_acc:
            best_val_acc = final_val_acc
            best_epoch = epoch + 1

        print(
            f"Epoch {epoch+1:02d} | "
            f"Train Loss: {train_loss:.4f}, Train Acc: {final_train_acc:.2f}% | "
            f"Val Loss: {val_loss:.4f}, Val Acc: {final_val_acc:.2f}% | "
            f"Consumed ε: {final_epsilon:.3f}"
        )

    os.makedirs(SAVE_DIR, exist_ok=True)
    base_name = f"resnet9_part{part_idx}_eps{epsilon}"

    model_save_path = os.path.join(SAVE_DIR, f"{base_name}.pth")
    clean_state_dict = model._module.state_dict() if hasattr(model, "_module") else model.state_dict()
    torch.save(clean_state_dict, model_save_path)

    log_save_path = os.path.join(SAVE_DIR, f"{base_name}.json")
    log_data = {
        "architecture": "ResNet9(ResNet[1,1,1,1])",
        "use_imagenet_pretrain": USE_IMAGENET_PRETRAIN,
        "part_index": part_idx,
        "target_epsilon": epsilon,
        "actual_epsilon": final_epsilon,
        "target_delta": target_delta,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "best_val_acc": best_val_acc,
        "best_epoch": best_epoch,
        "final_train_acc": final_train_acc,
        "final_val_acc": final_val_acc,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "momentum": MOMENTUM,
        "max_grad_norm": MAX_GRAD_NORM,
        "noise_multiplier": float(optimizer.noise_multiplier),
        "gpu_id": GPU_ID,
    }
    with open(log_save_path, "w", encoding="utf-8") as f:
        json.dump(log_data, f, indent=4, ensure_ascii=False)

    print(f"✅ 模型已保存至: {model_save_path}")
    print(f"✅ 日志已保存至: {log_save_path}")

    del model, optimizer, scheduler, criterion, privacy_engine
    del train_loader, val_loader
    gc.collect()
    torch.cuda.empty_cache()
    if torch.cuda.is_available():
        torch.cuda.ipc_collect()


# ==========================================
# 6. 主程序逻辑
# ==========================================
def main() -> None:
    set_seed(SEED)
    print(f"🖥️ 当前设备: {DEVICE}")
    print(f"📌 架构: ResNet-9 | ImageNet 预训练: {USE_IMAGENET_PRETRAIN}")

    train_transform, eval_transform = build_transforms(USE_IMAGENET_PRETRAIN)

    print("⏳ 正在准备 CIFAR-10 数据集...")
    # 两个基础数据集：同一份 CIFAR-10，但 transform 不同
    full_train_train = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=train_transform
    )
    full_train_eval = torchvision.datasets.CIFAR10(
        root="./data", train=True, download=True, transform=eval_transform
    )

    part_size = len(full_train_train) // NUM_PARTITIONS
    lengths = [part_size] * NUM_PARTITIONS
    generator = torch.Generator().manual_seed(SEED)

    # 先只在“索引空间”里切分
    all_indices = list(range(len(full_train_train)))
    raw_partitions = random_split(all_indices, lengths, generator=generator)

    for part_idx, raw_subset in enumerate(raw_partitions, start=1):
        if part_idx not in RUN_PARTS:
            print(f"⏭️ 忽略 Part-{part_idx} (不在 RUN_PARTS 中)")
            continue

        indices = list(raw_subset)
        val_size = int(len(indices) * VAL_RATIO)
        train_size = len(indices) - val_size
        split_generator = torch.Generator().manual_seed(SEED + part_idx)

        train_subset, val_subset = random_split(indices, [train_size, val_size], generator=split_generator)

        train_indices = list(train_subset)
        val_indices = list(val_subset)

        train_dataset = Subset(full_train_train, train_indices)
        val_dataset = Subset(full_train_eval, val_indices)

        for eps in EPSILONS:
            train_dp_model(train_dataset, val_dataset, part_idx, eps)


if __name__ == "__main__":
    main()
    # os.system("/usr/bin/shutdown")
