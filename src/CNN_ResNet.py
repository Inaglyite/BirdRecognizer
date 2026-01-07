import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torchvision.models as models
from torch.optim.lr_scheduler import ReduceLROnPlateau, StepLR
import cv2
import glob
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from PIL import Image
import time
from collections import defaultdict
import gc

# 设置随机种子
torch.manual_seed(42)
np.random.seed(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = True


class BirdDataset(Dataset):
    """鸟类数据集类"""

    def __init__(self, images, labels, transform=None):
        """
        初始化数据集

        参数:
        images: 图像数据列表
        labels: 标签列表
        transform: 数据增强变换
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)
        else:
            # 转换为PyTorch张量
            image = torch.tensor(image).permute(2, 0, 1).float()

        return image, torch.tensor(label, dtype=torch.long)


class BirdClassifierPyTorch:
    """使用PyTorch的鸟类分类器"""

    def __init__(self, img_size=(224, 224), batch_size=32, model_name='resnet50'):
        """
        初始化鸟类分类器

        参数:
        img_size: 图像尺寸 (height, width)
        batch_size: 批处理大小
        model_name: 预训练模型名称 ('resnet50', 'efficientnet_b0', 'mobilenet_v2', 'vgg16', 'densenet121')
        """

        self.img_size = img_size
        self.batch_size = batch_size
        self.model_name = model_name.lower()
        self.class_names = ['苍鹭', '朱颈斑鸠', '白头鹎', '夜鹭', '麻雀', '喜鹊', '乌鸦']
        self.class_names_pinyin = ['canglu', 'zhujingbanjiu', 'baitoubei', 'yelv', 'maque', 'xique', 'wuya']
        self.num_classes = len(self.class_names)
        self.model = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")

        # 训练历史记录
        self.train_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }

    def get_pretrained_model(self):
        """获取预训练模型"""
        if self.model_name == 'resnet50':
            model = models.resnet50(pretrained=True)
            # 替换最后的全连接层
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(128),
                nn.Linear(128, self.num_classes)
            )

        elif self.model_name == 'efficientnet_b0':
            from torchvision.models import efficientnet_b0
            model = efficientnet_b0(pretrained=True)
            num_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(128),
                nn.Linear(128, self.num_classes)
            )

        elif self.model_name == 'mobilenet_v2':
            model = models.mobilenet_v2(pretrained=True)
            num_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(128),
                nn.Linear(128, self.num_classes)
            )

        elif self.model_name == 'vgg16':
            model = models.vgg16(pretrained=True)
            num_features = model.classifier[6].in_features
            model.classifier[6] = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(128),
                nn.Linear(128, self.num_classes)
            )

        elif self.model_name == 'densenet121':
            model = models.densenet121(pretrained=True)
            num_features = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(128),
                nn.Linear(128, self.num_classes)
            )

        else:
            print(f"模型 {self.model_name} 不支持，使用默认的 ResNet50")
            model = models.resnet50(pretrained=True)
            num_features = model.fc.in_features
            model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 256),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(256),
                nn.Dropout(0.5),
                nn.Linear(256, 128),
                nn.ReLU(inplace=True),
                nn.BatchNorm1d(128),
                nn.Linear(128, self.num_classes)
            )

        return model.to(self.device)

    def create_transforms(self, phase='train'):
        """创建数据变换"""
        if phase == 'train':
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.RandomResizedCrop(self.img_size),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
                transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:  # val/test
            transform = transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((self.img_size[0] + 32, self.img_size[1] + 32)),
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

        return transform

    def load_and_prepare_data(self, data_dir):
        """加载并准备数据"""
        images = []
        labels = []

        label_map = {bird_name: idx for idx, bird_name in enumerate(self.class_names)}

        print("开始加载数据...")
        print(f"数据目录: {data_dir}")

        # 遍历每种鸟类文件夹
        for bird_name in self.class_names:
            bird_folder = os.path.join(data_dir, bird_name)

            if not os.path.exists(bird_folder):
                print(f"警告: 文件夹不存在 - {bird_folder}")
                continue

            # 查找该文件夹中的所有图片文件
            image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.JPEG', '*.PNG']
            bird_images = []

            for ext in image_extensions:
                pattern = os.path.join(bird_folder, ext)
                bird_images.extend(glob.glob(pattern))

            print(f"{bird_name}: 找到 {len(bird_images)} 张图片")

            # 读取和预处理图片
            loaded_count = 0
            for img_path in bird_images[:150]:
                try:
                    # 使用PIL读取图片以保持一致性
                    img = Image.open(img_path).convert('RGB')

                    # 调整大小
                    img = img.resize(self.img_size)

                    # 转换为numpy数组
                    img = np.array(img).astype('float32') / 255.0

                    images.append(img)
                    labels.append(label_map[bird_name])
                    loaded_count += 1

                except Exception as e:
                    print(f"读取图片 {img_path} 时出错: {e}")

        if len(images) == 0:
            print("错误: 没有找到任何图片！")
            return None, None, None, None

        images = np.array(images)
        labels = np.array(labels)

        print(f"\n总共加载了 {len(images)} 张图片")

        # 划分训练集和测试集
        X_train, X_test, y_train, y_test = [], [], [], []

        for class_idx in range(self.num_classes):
            class_indices = np.where(labels == class_idx)[0]

            if len(class_indices) == 0:
                continue

            np.random.shuffle(class_indices)

            # 100张训练，50张测试
            train_count = min(100, len(class_indices))
            test_count = min(50, len(class_indices) - train_count)

            train_indices = class_indices[:train_count]
            test_indices = class_indices[train_count:train_count + test_count]

            X_train.extend(images[train_indices])
            X_test.extend(images[test_indices])
            y_train.extend(labels[train_indices])
            y_test.extend(labels[test_indices])

        X_train = np.array(X_train)
        X_test = np.array(X_test)
        y_train = np.array(y_train)
        y_test = np.array(y_test)

        # 打乱数据
        train_shuffle = np.random.permutation(len(X_train))
        X_train = X_train[train_shuffle]
        y_train = y_train[train_shuffle]

        test_shuffle = np.random.permutation(len(X_test))
        X_test = X_test[test_shuffle]
        y_test = y_test[test_shuffle]

        print(f"\n数据划分完成:")
        print(f"训练集: {X_train.shape}")
        print(f"测试集: {X_test.shape}")

        return X_train, X_test, y_train, y_test

    def build_model(self, trainable_layers=30):
        """构建模型"""
        print(f"使用预训练模型: {self.model_name.upper()}")

        self.model = self.get_pretrained_model()

        # 冻结基础模型的参数
        if hasattr(self.model, 'features'):
            # 对于VGG等模型
            for param in self.model.features.parameters():
                param.requires_grad = False
            # 解冻最后几层
            if trainable_layers > 0:
                for layer in list(self.model.features.children())[-trainable_layers:]:
                    for param in layer.parameters():
                        param.requires_grad = True
        else:
            # 对于ResNet等模型
            for param in self.model.parameters():
                param.requires_grad = False
            # 解冻最后几层
            if trainable_layers > 0:
                for name, child in self.model.named_children():
                    if name in ['layer4', 'fc', 'classifier']:  # 最后几层
                        for param in child.parameters():
                            param.requires_grad = True

        # 显示可训练参数
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())

        print(f"\n模型结构:")
        print(self.model)
        print(f"\n可训练参数: {trainable_params:,}")
        print(f"总参数: {total_params:,}")
        print(f"可训练比例: {trainable_params / total_params:.2%}")

        return self.model

    def train_model(self, X_train, X_test, y_train, y_test,
                    epochs=100, fine_tune_epochs=30, learning_rate=1e-3):
        """训练模型"""
        print(f"\n开始训练模型...")
        start_time = time.time()

        # 创建数据加载器
        train_transform = self.create_transforms('train')
        val_transform = self.create_transforms('val')

        train_dataset = BirdDataset(X_train, y_train, transform=train_transform)
        val_dataset = BirdDataset(X_test, y_test, transform=val_transform)

        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )

        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True if self.device.type == 'cuda' else False
        )

        # 第一阶段：训练新添加的层
        print("\n第一阶段：训练新添加的层（冻结预训练层）")

        # 只优化需要梯度的参数
        optimizer = optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=learning_rate,
            weight_decay=1e-4
        )

        # 修正：将 verbose=True 改为布尔值，或者如果该版本不支持 verbose 参数，则移除它
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=10
            # verbose=True  # 某些版本可能不支持这个参数
        )

        criterion = nn.CrossEntropyLoss()

        best_val_acc = 0.0
        best_model_state = None

        for epoch in range(epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()

                # 显示进度
                if batch_idx % 10 == 0:
                    print(f'Epoch: {epoch + 1}/{epochs} | '
                          f'Batch: {batch_idx}/{len(train_loader)} | '
                          f'Loss: {loss.item():.4f}')

            # 验证阶段
            val_loss, val_acc = self._validate_model(val_loader, criterion)

            # 更新学习率
            scheduler.step(val_loss)

            # 记录历史
            train_acc = 100. * train_correct / train_total
            self.train_history['train_loss'].append(train_loss / len(train_loader.dataset))
            self.train_history['train_acc'].append(train_acc)
            self.train_history['val_loss'].append(val_loss)
            self.train_history['val_acc'].append(val_acc)
            self.train_history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f'Epoch: {epoch + 1}/{epochs} | '
                  f'Train Loss: {train_loss / len(train_loader.dataset):.4f} | '
                  f'Train Acc: {train_acc:.2f}% | '
                  f'Val Loss: {val_loss:.4f} | '
                  f'Val Acc: {val_acc:.2f}% | '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = self.model.state_dict().copy()
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'train_history': self.train_history
                }, f'best_bird_{self.model_name}_stage1.pth')
                print(f'保存最佳模型，验证准确率: {val_acc:.2f}%')

        # 第二阶段：微调
        print("\n第二阶段：微调预训练层")

        # 解冻更多层
        for param in self.model.parameters():
            param.requires_grad = True

        # 重新创建优化器，使用更小的学习率
        optimizer = optim.Adam(
            self.model.parameters(),
            lr=learning_rate * 0.1,
            weight_decay=1e-4
        )

        # 修正：同样移除 verbose 参数
        scheduler = ReduceLROnPlateau(
            optimizer,
            mode='min',
            factor=0.5,
            patience=5
            # verbose=True  # 某些版本可能不支持这个参数
        )

        # 加载第一阶段最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        for epoch in range(fine_tune_epochs):
            # 训练阶段
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                optimizer.zero_grad()
                outputs = self.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()

                if batch_idx % 10 == 0:
                    print(f'Fine-tune Epoch: {epoch + 1}/{fine_tune_epochs} | '
                          f'Batch: {batch_idx}/{len(train_loader)} | '
                          f'Loss: {loss.item():.4f}')

            # 验证阶段
            val_loss, val_acc = self._validate_model(val_loader, criterion)

            # 更新学习率
            scheduler.step(val_loss)

            # 记录历史
            train_acc = 100. * train_correct / train_total
            self.train_history['train_loss'].append(train_loss / len(train_loader.dataset))
            self.train_history['train_acc'].append(train_acc)
            self.train_history['val_loss'].append(val_loss)
            self.train_history['val_acc'].append(val_acc)
            self.train_history['lr'].append(optimizer.param_groups[0]['lr'])

            print(f'Fine-tune Epoch: {epoch + 1}/{fine_tune_epochs} | '
                  f'Train Loss: {train_loss / len(train_loader.dataset):.4f} | '
                  f'Train Acc: {train_acc:.2f}% | '
                  f'Val Loss: {val_loss:.4f} | '
                  f'Val Acc: {val_acc:.2f}% | '
                  f'LR: {optimizer.param_groups[0]["lr"]:.6f}')

            # 保存最佳微调模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save({
                    'epoch': epoch + epochs,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'val_acc': val_acc,
                    'train_history': self.train_history
                }, f'best_bird_{self.model_name}_finetuned.pth')
                print(f'保存最佳微调模型，验证准确率: {val_acc:.2f}%')

        training_time = time.time() - start_time
        print(f'\n训练完成！总耗时: {training_time:.2f}秒')
        print(f'最佳验证准确率: {best_val_acc:.2f}%')

        return self.train_history

    def _validate_model(self, val_loader, criterion):
        """验证模型"""
        self.model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(self.device), targets.to(self.device)

                outputs = self.model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()

        val_loss = val_loss / len(val_loader.dataset)
        val_acc = 100. * val_correct / val_total

        return val_loss, val_acc

    def evaluate_model(self, X_test, y_test):
        """评估模型"""
        print("\n" + "=" * 60)
        print("模型评估结果")
        print("=" * 60)

        # 创建测试数据加载器
        test_transform = self.create_transforms('val')
        test_dataset = BirdDataset(X_test, y_test, transform=test_transform)
        test_loader = DataLoader(
            test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4
        )

        self.model.eval()
        all_preds = []
        all_targets = []

        with torch.no_grad():
            for inputs, targets in test_loader:
                inputs = inputs.to(self.device)
                outputs = self.model(inputs)
                _, preds = outputs.max(1)

                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())

        # 计算评估指标
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

        accuracy = accuracy_score(all_targets, all_preds)
        precision = precision_score(all_targets, all_preds, average='weighted', zero_division=0)
        recall = recall_score(all_targets, all_preds, average='weighted', zero_division=0)
        f1 = f1_score(all_targets, all_preds, average='weighted', zero_division=0)

        print(f"测试准确率: {accuracy:.4f}")
        print(f"精确率: {precision:.4f}")
        print(f"召回率: {recall:.4f}")
        print(f"F1分数: {f1:.4f}")

        # 分类报告
        print("\n分类报告:")
        print(classification_report(all_targets, all_preds,
                                    target_names=self.class_names, digits=4))

        # 混淆矩阵
        self.plot_confusion_matrix(all_targets, all_preds)

        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

    def plot_confusion_matrix(self, y_true, y_pred):
        """绘制混淆矩阵"""
        cm = confusion_matrix(y_true, y_pred)

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names_pinyin,
                    yticklabels=self.class_names_pinyin)
        plt.title('confusion matrix', fontsize=16)
        plt.xlabel('pre label', fontsize=14)
        plt.ylabel('real label', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_{self.model_name}.png', dpi=150)
        plt.show()

        # 计算每类准确率
        class_accuracy = cm.diagonal() / cm.sum(axis=1)
        print("\n每类准确率:")
        for i, acc in enumerate(class_accuracy):
            print(f"  {self.class_names[i]}: {acc:.2%}")

    def plot_training_history(self):
        """绘制训练历史"""
        if not self.train_history['train_loss']:
            print("没有训练历史！")
            return

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # 损失曲线
        epochs = range(1, len(self.train_history['train_loss']) + 1)
        axes[0, 0].plot(epochs, self.train_history['train_loss'], label='Training loss', linewidth=2)
        axes[0, 0].plot(epochs, self.train_history['val_loss'], label='Val loss', linewidth=2)
        axes[0, 0].set_title(f'{self.model_name.upper()} - loss curve', fontsize=14)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 准确率曲线
        axes[0, 1].plot(epochs, self.train_history['train_acc'], label='Train acc', linewidth=2)
        axes[0, 1].plot(epochs, self.train_history['val_acc'], label='Val acc', linewidth=2)
        axes[0, 1].set_title(f'{self.model_name.upper()} - acc curve', fontsize=14)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('acc (%)')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 学习率曲线
        axes[1, 0].plot(epochs, self.train_history['lr'], label='Learning rate', linewidth=2, color='red')
        axes[1, 0].set_title(f'{self.model_name.upper()} - Learning rate curve', fontsize=14)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Learning rate')
        axes[1, 0].set_yscale('log')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # 训练和验证损失对比
        axes[1, 1].scatter(self.train_history['train_loss'], self.train_history['val_loss'],
                           alpha=0.5, edgecolors='k')
        axes[1, 1].plot([0, max(self.train_history['train_loss'])],
                        [0, max(self.train_history['val_loss'])],
                        'r--', alpha=0.5)
        axes[1, 1].set_title('Training loss vs Val loss', fontsize=14)
        axes[1, 1].set_xlabel('training loss')
        axes[1, 1].set_ylabel('val loss')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'training_history_{self.model_name}.png', dpi=150, bbox_inches='tight')
        plt.show()

    def save_model(self, model_path=None):
        """保存模型"""
        if model_path is None:
            model_path = f'bird_classifier_{self.model_name}_final.pth'

        torch.save({
            'model_state_dict': self.model.state_dict(),
            'model_name': self.model_name,
            'img_size': self.img_size,
            'class_names': self.class_names,
            'num_classes': self.num_classes,
            'train_history': self.train_history
        }, model_path)

        print(f"模型已保存到 {model_path}")

        # 保存类别名称
        with open('class_names.json', 'w', encoding='utf-8') as f:
            json.dump(self.class_names, f, ensure_ascii=False, indent=2)

    def load_model(self, model_path):
        """加载模型"""
        checkpoint = torch.load(model_path, map_location=self.device)

        # 重建模型
        self.model_name = checkpoint.get('model_name', self.model_name)
        self.model = self.get_pretrained_model()
        self.model.load_state_dict(checkpoint['model_state_dict'])

        if 'train_history' in checkpoint:
            self.train_history = checkpoint['train_history']

        print(f"模型已从 {model_path} 加载")
        return self.model

    def predict_single_image(self, image_path, return_features=False):
        """预测单张图像"""
        self.model.eval()

        # 加载和预处理图像
        transform = transforms.Compose([
            transforms.Resize((self.img_size[0] + 32, self.img_size[1] + 32)),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        try:
            image = Image.open(image_path).convert('RGB')
            input_tensor = transform(image).unsqueeze(0).to(self.device)
        except Exception as e:
            print(f"读取图像失败: {e}")
            return None

        with torch.no_grad():
            # 获取预测结果
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)

            # 获取top-k预测
            top_k = 3
            top_probs, top_indices = torch.topk(probabilities, top_k)

            result = {
                'predicted_class': self.class_names[predicted_idx.item()],
                'confidence': confidence.item(),
                'all_predictions': []
            }

            for i in range(top_k):
                result['all_predictions'].append({
                    'class': self.class_names[top_indices[0][i].item()],
                    'probability': top_probs[0][i].item()
                })

        # 可视化预测结果
        self.visualize_prediction(image_path, result)

        return result

    def visualize_prediction(self, image_path, prediction_result):
        """可视化预测结果"""
        # 读取图像
        image = cv2.imread(image_path)
        if image is None:
            print(f"无法读取图像: {image_path}")
            return

        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

        # 显示图像
        ax1.imshow(image_rgb)
        ax1.set_title('输入图像', fontsize=14)
        ax1.axis('off')

        # 添加预测文本
        pred_text = f"预测: {prediction_result['predicted_class']}\n"
        pred_text += f"置信度: {prediction_result['confidence']:.2%}"
        ax1.text(0.05, 0.95, pred_text, transform=ax1.transAxes,
                 fontsize=12, verticalalignment='top',
                 bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.5))

        # 显示预测条形图
        classes = [p['class'] for p in prediction_result['all_predictions']]
        probs = [p['probability'] for p in prediction_result['all_predictions']]
        colors = ['green' if i == 0 else 'blue' for i in range(len(classes))]

        bars = ax2.barh(classes[::-1], probs[::-1], color=colors[::-1])
        ax2.set_xlim(0, 1)
        ax2.set_xlabel('概率', fontsize=12)
        ax2.set_title('Top-3 预测结果', fontsize=14)
        ax2.grid(True, axis='x', alpha=0.3)

        # 在条形上添加文本
        for i, (bar, prob) in enumerate(zip(bars, probs[::-1])):
            ax2.text(prob + 0.01, bar.get_y() + bar.get_height() / 2,
                     f'{prob:.2%}', va='center', fontsize=10)

        plt.tight_layout()
        plt.savefig('single_prediction.png', dpi=150, bbox_inches='tight')
        plt.show()


def cleanup_memory():
    """清理GPU和CPU内存"""
    import gc

    # 清理PyTorch GPU缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    # 清理Python垃圾回收
    gc.collect()

    print("内存清理完成")


def compare_pytorch_models(data_dir):
    """比较不同PyTorch模型的性能"""
    models_to_test = ['resnet50', 'efficientnet_b0', 'mobilenet_v2', 'vgg16']
    results = {}

    for model_name in models_to_test:
        print(f"\n{'=' * 60}")
        print(f"测试模型: {model_name.upper()}")
        print('=' * 60)

        # 创建分类器
        classifier = BirdClassifierPyTorch(
            img_size=(224, 224),
            batch_size=16,
            model_name=model_name
        )

        # 加载数据
        X_train, X_test, y_train, y_test = classifier.load_and_prepare_data(data_dir)

        if X_train is None:
            continue

        # 构建模型
        classifier.build_model(trainable_layers=10)

        # 训练模型（简化版）
        print(f"\n训练 {model_name}...")

        # 创建数据加载器
        train_transform = classifier.create_transforms('train')
        val_transform = classifier.create_transforms('val')

        train_dataset = BirdDataset(X_train[:200], y_train[:200], transform=train_transform)
        val_dataset = BirdDataset(X_test[:50], y_test[:50], transform=val_transform)

        train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False)

        # 训练几轮快速比较
        classifier.model.train()
        optimizer = optim.Adam(classifier.model.parameters(), lr=1e-3)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(10):
            train_loss = 0.0
            train_correct = 0
            train_total = 0

            for inputs, targets in train_loader:
                inputs, targets = inputs.to(classifier.device), targets.to(classifier.device)

                optimizer.zero_grad()
                outputs = classifier.model(inputs)
                loss = criterion(outputs, targets)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                train_total += targets.size(0)
                train_correct += predicted.eq(targets).sum().item()

            # 快速验证
            classifier.model.eval()
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for inputs, targets in val_loader:
                    inputs, targets = inputs.to(classifier.device), targets.to(classifier.device)

                    outputs = classifier.model(inputs)
                    _, predicted = outputs.max(1)
                    val_total += targets.size(0)
                    val_correct += predicted.eq(targets).sum().item()

            train_acc = 100. * train_correct / train_total
            val_acc = 100. * val_correct / val_total

            print(f'Epoch {epoch + 1}/10 | '
                  f'Train Acc: {train_acc:.2f}% | '
                  f'Val Acc: {val_acc:.2f}%')

        # 完整评估
        eval_results = classifier.evaluate_model(X_test, y_test)

        results[model_name] = {
            'accuracy': eval_results['accuracy'],
            'params': sum(p.numel() for p in classifier.model.parameters()),
            'trainable_params': sum(p.numel() for p in classifier.model.parameters() if p.requires_grad)
        }

        print(f"{model_name.upper()} 测试准确率: {eval_results['accuracy']:.4f}")

        # 清理内存
        cleanup_memory()
        del classifier
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # 绘制比较图
    plt.figure(figsize=(12, 8))

    # 准确率比较
    plt.subplot(2, 1, 1)
    models_list = list(results.keys())
    accuracies = [results[m]['accuracy'] for m in models_list]

    colors = plt.cm.Set3(np.linspace(0, 1, len(models_list)))
    bars = plt.bar(models_list, accuracies, color=colors, edgecolor='black')

    plt.title('不同PyTorch模型性能比较', fontsize=16)
    plt.ylabel('测试准确率', fontsize=14)
    plt.ylim(0, 1.0)
    plt.grid(True, axis='y', alpha=0.3)

    # 在柱状图上显示准确率
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2., height + 0.02,
                 f'{acc:.3f}', ha='center', va='bottom', fontsize=12)

    # 参数量比较
    plt.subplot(2, 1, 2)
    total_params = [results[m]['params'] / 1e6 for m in models_list]  # 转换为百万
    trainable_params = [results[m]['trainable_params'] / 1e6 for m in models_list]

    x = np.arange(len(models_list))
    width = 0.35

    bars1 = plt.bar(x - width / 2, total_params, width, label='总参数', color='lightblue')
    bars2 = plt.bar(x + width / 2, trainable_params, width, label='可训练参数', color='lightcoral')

    plt.title('模型参数量比较 (百万)', fontsize=16)
    plt.xlabel('模型', fontsize=14)
    plt.ylabel('参数量 (百万)', fontsize=14)
    plt.xticks(x, models_list)
    plt.legend()
    plt.grid(True, axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('pytorch_model_comparison.png', dpi=150)
    plt.show()

    # 打印详细结果
    print("\n" + "=" * 60)
    print("PyTorch模型比较结果")
    print("=" * 60)
    for model_name, result in results.items():
        print(f"\n{model_name.upper()}:")
        print(f"  测试准确率: {result['accuracy']:.4f}")
        print(f"  总参数量: {result['params']:,}")
        print(f"  可训练参数量: {result['trainable_params']:,}")

    return results


def main():
    """主训练函数"""
    print("使用PyTorch的鸟类识别系统")
    print("=" * 60)

    # 数据目录
    data_dir = "/home/inaglyite/MyProjects/PythonProject/BirdRecognize/bird_images_150"

    # 可选：先比较不同模型
    # compare_pytorch_models(data_dir)

    # 选择模型
    model_name = 'resnet50'  # 可以根据比较结果选择最好的

    print(f"\n使用模型: {model_name.upper()}")

    # 创建分类器
    classifier = BirdClassifierPyTorch(
        img_size=(224, 224),
        batch_size=32,
        model_name=model_name
    )

    # 加载数据
    print("\n加载数据...")
    X_train, X_test, y_train, y_test = classifier.load_and_prepare_data(data_dir)

    if X_train is None:
        print("数据加载失败！")
        return

    # 数据预览
    print(f"\n数据预览:")
    print(f"训练集样本数: {len(X_train)}")
    print(f"测试集样本数: {len(X_test)}")
    print(f"类别数: {len(classifier.class_names)}")

    # 构建模型
    print("\n构建模型...")
    classifier.build_model(trainable_layers=30)

    # 训练模型
    print("\n开始训练...")
    classifier.train_model(X_train, X_test, y_train, y_test,
                           epochs=100, fine_tune_epochs=100, learning_rate=1e-3)

    # 评估模型
    print("\n评估模型...")
    classifier.evaluate_model(X_test, y_test)

    # 可视化训练过程
    print("\n生成可视化结果...")
    classifier.plot_training_history()

    # 保存模型
    print("\n保存模型...")
    classifier.save_model()

    # 测试单张图片预测
    print("\n测试单张图片预测...")
    # 这里可以添加一张测试图片的路径
    # if os.path.exists("test_bird.jpg"):
    #     result = classifier.predict_single_image("test_bird.jpg")
    #     print(f"预测结果: {result}")

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳模型已保存为: best_bird_{model_name}_finetuned.pth")
    print(f"最终模型已保存为: bird_classifier_{model_name}_final.pth")
    print("=" * 60)


if __name__ == "__main__":
    # 检查必要的库
    required_libs = ['torch', 'torchvision', 'opencv-python', 'matplotlib', 'seaborn', 'scikit-learn']

    for lib in required_libs:
        try:
            if lib == 'torch':
                import torch
            elif lib == 'torchvision':
                import torchvision
            elif lib == 'opencv-python':
                import cv2
            elif lib == 'matplotlib':
                import matplotlib
            elif lib == 'seaborn':
                import seaborn
            elif lib == 'scikit-learn':
                import sklearn
        except ImportError:
            print(f"请安装 {lib}: pip install {lib}")
            if lib == 'opencv-python':
                print("或者: pip install opencv-python-headless (无GUI版本)")

    # 运行主程序
    main()