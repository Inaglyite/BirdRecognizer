"""
TensorFlow/Keras版本的鸟类分类器
重构自PyTorch版本，保持相同的功能和架构
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers
from tensorflow.keras.applications import (
    ResNet50, EfficientNetB0, MobileNetV2, VGG16, DenseNet121
)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    ModelCheckpoint, ReduceLROnPlateau, EarlyStopping, TensorBoard
)
import cv2
import glob
import json
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
import seaborn as sns
from PIL import Image
import time
from datetime import datetime

# 设置随机种子
np.random.seed(42)
tf.random.set_seed(42)

# 配置GPU
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"使用GPU: {len(gpus)} 个")
    except RuntimeError as e:
        print(e)


class BirdClassifierTensorFlow:
    """使用TensorFlow/Keras的鸟类分类器"""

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

        # 训练历史记录
        self.train_history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'lr': []
        }

        print(f"TensorFlow版本: {tf.__version__}")
        print(f"使用模型: {self.model_name.upper()}")

    def get_pretrained_model(self, trainable_base=False):
        """获取预训练模型"""
        input_shape = (*self.img_size, 3)

        # 创建输入层
        inputs = keras.Input(shape=input_shape)

        # 选择基础模型
        if self.model_name == 'resnet50':
            base_model = ResNet50(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling='avg'
            )
        elif self.model_name == 'efficientnet_b0':
            base_model = EfficientNetB0(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling='avg'
            )
        elif self.model_name == 'mobilenet_v2':
            base_model = MobileNetV2(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling='avg'
            )
        elif self.model_name == 'vgg16':
            base_model = VGG16(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling='avg'
            )
        elif self.model_name == 'densenet121':
            base_model = DenseNet121(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling='avg'
            )
        else:
            print(f"模型 {self.model_name} 不支持，使用默认的 ResNet50")
            base_model = ResNet50(
                include_top=False,
                weights='imagenet',
                input_tensor=inputs,
                pooling='avg'
            )

        # 冻结基础模型
        base_model.trainable = trainable_base

        # 构建分类头（对应PyTorch版本的fc层）
        x = base_model.output
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(256, activation='relu', name='fc1')(x)
        x = layers.BatchNormalization(name='bn1')(x)
        x = layers.Dropout(0.5)(x)
        x = layers.Dense(128, activation='relu', name='fc2')(x)
        x = layers.BatchNormalization(name='bn2')(x)
        outputs = layers.Dense(self.num_classes, activation='softmax', name='predictions')(x)

        # 创建完整模型
        model = keras.Model(inputs=inputs, outputs=outputs, name=f'bird_classifier_{self.model_name}')

        return model

    def create_data_generators(self):
        """创建数据增强生成器"""
        # 导入ResNet50专用预处理
        from tensorflow.keras.applications.resnet50 import preprocess_input

        # 训练数据增强
        train_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input,  # 使用ResNet50预处理
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            brightness_range=[0.8, 1.2],
            fill_mode='nearest'
        )

        # 验证/测试数据只做预处理
        val_datagen = ImageDataGenerator(
            preprocessing_function=preprocess_input  # 使用ResNet50预处理
        )

        return train_datagen, val_datagen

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
                    # 使用PIL读取图片（不做归一化，保持0-255范围）
                    img = Image.open(img_path).convert('RGB')
                    img = img.resize(self.img_size)
                    img = np.array(img).astype('float32')  # 保持0-255范围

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

        # 转换标签为one-hot编码
        y_train_onehot = keras.utils.to_categorical(y_train, self.num_classes)
        y_test_onehot = keras.utils.to_categorical(y_test, self.num_classes)

        return X_train, X_test, y_train_onehot, y_test_onehot, y_train, y_test

    def build_model(self, trainable_base=False):
        """构建模型"""
        print(f"\n使用预训练模型: {self.model_name.upper()}")

        self.model = self.get_pretrained_model(trainable_base=trainable_base)

        # 显示模型信息
        print(f"\n模型结构:")
        self.model.summary()

        trainable_params = sum([tf.size(w).numpy() for w in self.model.trainable_weights])
        total_params = sum([tf.size(w).numpy() for w in self.model.weights])

        print(f"\n可训练参数: {trainable_params:,}")
        print(f"总参数: {total_params:,}")
        print(f"可训练比例: {trainable_params / total_params:.2%}")

        return self.model

    def train_model(self, X_train, X_test, y_train, y_test, y_train_idx, y_test_idx,
                    epochs=100, fine_tune_epochs=30, learning_rate=1e-3):
        """训练模型（两阶段训练）"""
        print(f"\n开始训练模型...")
        start_time = time.time()

        # 创建数据生成器
        train_datagen, val_datagen = self.create_data_generators()

        # 第一阶段：只训练分类头
        print("\n" + "="*60)
        print("第一阶段：训练分类头（冻结预训练层）")
        print("="*60)

        # 冻结基础模型
        for layer in self.model.layers[:-6]:  # 保持分类头可训练
            layer.trainable = False

        # 编译模型
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # 回调函数
        callbacks_stage1 = [
            ModelCheckpoint(
                f'models/best_bird_{self.model_name}_stage1.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=5,  # 减少patience
                min_lr=1e-7,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=10,  # 减少patience
                restore_best_weights=True,
                verbose=1
            )
        ]

        # 训练生成器
        train_generator = train_datagen.flow(
            X_train, y_train,
            batch_size=self.batch_size,
            shuffle=True
        )

        val_generator = val_datagen.flow(
            X_test, y_test,
            batch_size=self.batch_size,
            shuffle=False
        )

        # 第一阶段训练
        history_stage1 = self.model.fit(
            train_generator,
            steps_per_epoch=len(X_train) // self.batch_size,
            epochs=epochs,
            validation_data=val_generator,
            validation_steps=len(X_test) // self.batch_size,
            callbacks=callbacks_stage1,
            verbose=1
        )

        # 记录第一阶段历史
        for key in history_stage1.history.keys():
            if key == 'loss':
                self.train_history['train_loss'].extend(history_stage1.history[key])
            elif key == 'accuracy':
                self.train_history['train_acc'].extend(history_stage1.history[key])
            elif key == 'val_loss':
                self.train_history['val_loss'].extend(history_stage1.history[key])
            elif key == 'val_accuracy':
                self.train_history['val_acc'].extend(history_stage1.history[key])

        # 第二阶段：微调
        print("\n" + "="*60)
        print("第二阶段：微调整个网络")
        print("="*60)

        # 解冻所有层
        for layer in self.model.layers:
            layer.trainable = True

        # 使用更小的学习率重新编译
        self.model.compile(
            optimizer=optimizers.Adam(learning_rate=learning_rate * 0.1),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        # 回调函数
        callbacks_stage2 = [
            ModelCheckpoint(
                f'models/best_bird_{self.model_name}_finetuned.h5',
                monitor='val_accuracy',
                save_best_only=True,
                mode='max',
                verbose=1
            ),
            ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,  # 微调阶段更短的patience
                min_lr=1e-8,
                verbose=1
            ),
            EarlyStopping(
                monitor='val_accuracy',
                patience=8,  # 微调阶段更短的patience
                restore_best_weights=True,
                verbose=1
            )
        ]

        # 第二阶段训练
        history_stage2 = self.model.fit(
            train_generator,
            steps_per_epoch=len(X_train) // self.batch_size,
            epochs=fine_tune_epochs,
            validation_data=val_generator,
            validation_steps=len(X_test) // self.batch_size,
            callbacks=callbacks_stage2,
            verbose=1
        )

        # 记录第二阶段历史
        for key in history_stage2.history.keys():
            if key == 'loss':
                self.train_history['train_loss'].extend(history_stage2.history[key])
            elif key == 'accuracy':
                self.train_history['train_acc'].extend(history_stage2.history[key])
            elif key == 'val_loss':
                self.train_history['val_loss'].extend(history_stage2.history[key])
            elif key == 'val_accuracy':
                self.train_history['val_acc'].extend(history_stage2.history[key])

        training_time = time.time() - start_time
        print(f'\n训练完成！总耗时: {training_time:.2f}秒')

        # 最终评估
        val_generator_final = val_datagen.flow(X_test, y_test, batch_size=self.batch_size, shuffle=False)
        final_loss, final_acc = self.model.evaluate(val_generator_final, verbose=0)
        print(f'最终验证准确率: {final_acc:.4f}')

        return self.train_history

    def evaluate_model(self, X_test, y_test, y_test_idx):
        """评估模型"""
        print("\n" + "=" * 60)
        print("模型评估结果")
        print("=" * 60)

        # 预测 - 使用正确的预处理
        from tensorflow.keras.applications.resnet50 import preprocess_input
        val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
        test_generator = val_datagen.flow(X_test, batch_size=self.batch_size, shuffle=False)

        y_pred_probs = self.model.predict(test_generator, verbose=1)
        y_pred = np.argmax(y_pred_probs, axis=1)

        # 计算评估指标
        accuracy = accuracy_score(y_test_idx, y_pred)
        precision = precision_score(y_test_idx, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test_idx, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test_idx, y_pred, average='weighted', zero_division=0)

        print(f"测试准确率: {accuracy:.4f}")
        print(f"精确率: {precision:.4f}")
        print(f"召回率: {recall:.4f}")
        print(f"F1分数: {f1:.4f}")

        # 分类报告
        print("\n分类报告:")
        print(classification_report(y_test_idx, y_pred,
                                    target_names=self.class_names, digits=4))

        # 混淆矩阵
        self.plot_confusion_matrix(y_test_idx, y_pred)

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
        plt.title('Confusion Matrix', fontsize=16)
        plt.xlabel('Predicted Label', fontsize=14)
        plt.ylabel('True Label', fontsize=14)
        plt.tight_layout()
        plt.savefig(f'confusion_matrix_{self.model_name}_tf.png', dpi=150)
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

        epochs = range(1, len(self.train_history['train_loss']) + 1)

        # 损失曲线
        axes[0, 0].plot(epochs, self.train_history['train_loss'], label='Training Loss', linewidth=2)
        axes[0, 0].plot(epochs, self.train_history['val_loss'], label='Validation Loss', linewidth=2)
        axes[0, 0].set_title(f'{self.model_name.upper()} - Loss Curve', fontsize=14)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # 准确率曲线
        axes[0, 1].plot(epochs, self.train_history['train_acc'], label='Training Accuracy', linewidth=2)
        axes[0, 1].plot(epochs, self.train_history['val_acc'], label='Validation Accuracy', linewidth=2)
        axes[0, 1].set_title(f'{self.model_name.upper()} - Accuracy Curve', fontsize=14)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # 训练和验证损失对比
        axes[1, 0].scatter(self.train_history['train_loss'], self.train_history['val_loss'],
                           alpha=0.5, edgecolors='k')
        axes[1, 0].plot([0, max(self.train_history['train_loss'])],
                        [0, max(self.train_history['val_loss'])],
                        'r--', alpha=0.5)
        axes[1, 0].set_title('Training Loss vs Validation Loss', fontsize=14)
        axes[1, 0].set_xlabel('Training Loss')
        axes[1, 0].set_ylabel('Validation Loss')
        axes[1, 0].grid(True, alpha=0.3)

        # 准确率对比
        axes[1, 1].scatter(self.train_history['train_acc'], self.train_history['val_acc'],
                           alpha=0.5, edgecolors='k')
        axes[1, 1].plot([0, max(self.train_history['train_acc'])],
                        [0, max(self.train_history['val_acc'])],
                        'r--', alpha=0.5)
        axes[1, 1].set_title('Training Accuracy vs Validation Accuracy', fontsize=14)
        axes[1, 1].set_xlabel('Training Accuracy')
        axes[1, 1].set_ylabel('Validation Accuracy')
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(f'training_history_{self.model_name}_tf.png', dpi=150, bbox_inches='tight')
        plt.show()

    def save_model(self, model_path=None):
        """保存模型"""
        if model_path is None:
            model_path = f'models/bird_classifier_{self.model_name}_final.h5'

        # 确保目录存在
        os.makedirs(os.path.dirname(model_path), exist_ok=True)

        # 保存完整模型
        self.model.save(model_path)
        print(f"模型已保存到 {model_path}")

        # 保存类别名称
        with open('class_names.json', 'w', encoding='utf-8') as f:
            json.dump(self.class_names, f, ensure_ascii=False, indent=2)

        # 保存训练历史
        history_path = model_path.replace('.h5', '_history.json')
        with open(history_path, 'w') as f:
            json.dump(self.train_history, f, indent=2)

    def load_model(self, model_path):
        """加载模型"""
        self.model = keras.models.load_model(model_path)
        print(f"模型已从 {model_path} 加载")
        return self.model

    def convert_to_tflite(self, output_path=None, quantize=True):
        """转换为TensorFlow Lite格式"""
        if output_path is None:
            output_path = f'models/bird_classifier_{self.model_name}.tflite'

        print(f"\n转换为TensorFlow Lite格式...")

        # 创建转换器
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        if quantize:
            print("  使用动态范围量化")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

        # 转换
        tflite_model = converter.convert()

        # 保存
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'wb') as f:
            f.write(tflite_model)

        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"✓ TFLite模型已保存: {output_path}")
        print(f"✓ 文件大小: {file_size:.1f} MB")
        print(f"✓ 包含完整训练权重！")

        return output_path

    def predict_single_image(self, image_path):
        """预测单张图像"""
        try:
            from tensorflow.keras.applications.resnet50 import preprocess_input

            # 加载和预处理图像
            img = Image.open(image_path).convert('RGB')
            img = img.resize(self.img_size)
            img_array = np.array(img).astype('float32')  # 保持0-255范围
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)  # ResNet50专用预处理

            # 预测
            predictions = self.model.predict(img_array, verbose=0)[0]

            # 获取top-3预测
            top_k = 3
            top_indices = np.argsort(predictions)[-top_k:][::-1]

            result = {
                'predicted_class': self.class_names[top_indices[0]],
                'confidence': float(predictions[top_indices[0]]),
                'all_predictions': []
            }

            for idx in top_indices:
                result['all_predictions'].append({
                    'class': self.class_names[idx],
                    'probability': float(predictions[idx])
                })

            # 可视化预测结果
            self.visualize_prediction(image_path, result)

            return result

        except Exception as e:
            print(f"预测失败: {e}")
            return None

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
        plt.savefig('single_prediction_tf.png', dpi=150, bbox_inches='tight')
        plt.show()


def main():
    """主训练函数"""
    print("=" * 60)
    print("TensorFlow/Keras版本的鸟类识别系统")
    print("=" * 60)

    # 数据目录
    data_dir = "/home/inaglyite/MyProjects/PythonProject/BirdRecognize/bird_images_150"

    # 选择模型
    model_name = 'resnet50'  # 可选: 'efficientnet_b0', 'mobilenet_v2', 'vgg16', 'densenet121'

    print(f"\n使用模型: {model_name.upper()}")

    # 创建分类器
    classifier = BirdClassifierTensorFlow(
        img_size=(224, 224),
        batch_size=32,
        model_name=model_name
    )

    # 加载数据
    print("\n加载数据...")
    result = classifier.load_and_prepare_data(data_dir)

    if result is None or result[0] is None:
        print("数据加载失败！")
        return

    X_train, X_test, y_train, y_test, y_train_idx, y_test_idx = result

    # 数据预览
    print(f"\n数据预览:")
    print(f"训练集样本数: {len(X_train)}")
    print(f"测试集样本数: {len(X_test)}")
    print(f"类别数: {len(classifier.class_names)}")

    # 构建模型
    print("\n构建模型...")
    classifier.build_model(trainable_base=False)

    # 训练模型
    print("\n开始训练...")
    classifier.train_model(X_train, X_test, y_train, y_test, y_train_idx, y_test_idx,
                          epochs=30, fine_tune_epochs=30, learning_rate=1e-3)

    # 评估模型
    print("\n评估模型...")
    classifier.evaluate_model(X_test, y_test, y_test_idx)

    # 可视化训练过程
    print("\n生成可视化结果...")
    classifier.plot_training_history()

    # 保存模型
    print("\n保存模型...")
    classifier.save_model()

    # 转换为TFLite
    print("\n转换为TFLite格式...")
    tflite_path = classifier.convert_to_tflite(quantize=True)

    # 测试单张图片预测
    print("\n测试单张图片预测...")
    test_image = "test_bird.jpg"
    if os.path.exists(test_image):
        result = classifier.predict_single_image(test_image)
        if result:
            print(f"预测结果: {result['predicted_class']} ({result['confidence']:.2%})")

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"最佳阶段1模型: models/best_bird_{model_name}_stage1.h5")
    print(f"最佳微调模型: models/best_bird_{model_name}_finetuned.h5")
    print(f"最终模型: models/bird_classifier_{model_name}_final.h5")
    print(f"TFLite模型: {tflite_path}")
    print("=" * 60)


if __name__ == "__main__":
    # 检查必要的库
    required_libs = {
        'tensorflow': tf,
        'numpy': np,
        'opencv-python': cv2,
        'matplotlib': plt,
        'seaborn': sns,
        'scikit-learn': None,
        'pillow': Image
    }

    print("检查依赖库...")
    all_ok = True
    for lib_name, lib_module in required_libs.items():
        try:
            if lib_module is None:
                if lib_name == 'scikit-learn':
                    import sklearn
            print(f"✓ {lib_name}")
        except ImportError:
            print(f"✗ {lib_name} - 请安装: pip install {lib_name}")
            all_ok = False

    if all_ok:
        print("\n所有依赖库已安装，开始训练...\n")
        main()
    else:
        print("\n请先安装缺失的依赖库！")

