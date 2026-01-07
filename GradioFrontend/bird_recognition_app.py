"""
Gradio + YOLOv10 + 自定义分类模型的鸟类识别系统
"""

import os
import cv2
import torch
import numpy as np
import gradio as gr
from PIL import Image
import json
import time
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')


# ==================== 安装检查 ====================
def check_installations():
    """检查并安装必要的库"""
    required_packages = {
        'ultralytics': 'ultralytics',
        'torch': 'torch',
        'torchvision': 'torchvision',
        'opencv-python': 'opencv-python',
        'Pillow': 'Pillow',
        'numpy': 'numpy'
    }

    print("检查依赖包...")
    missing_packages = []

    for package_name, import_name in required_packages.items():
        try:
            __import__(import_name)
            print(f"✓ {package_name}")
        except ImportError:
            missing_packages.append(package_name)
            print(f"✗ {package_name} 未安装")

    gradio_required_version = "6.0.2"
    gradio_package_spec = f"gradio=={gradio_required_version}"
    try:
        import gradio as gr_module
        current_version = getattr(gr_module, "__version__", "unknown")
        if current_version == gradio_required_version:
            print(f"✓ gradio=={gradio_required_version}")
        else:
            print(f"✗ gradio 版本 {current_version} 不匹配 (需要 {gradio_required_version})")
            missing_packages.append(gradio_package_spec)
    except ImportError:
        print(f"✗ gradio 未安装 (需要 {gradio_required_version})")
        missing_packages.append(gradio_package_spec)

    if missing_packages:
        unique_packages = []
        for pkg in missing_packages:
            if pkg not in unique_packages:
                unique_packages.append(pkg)

        print(f"\n正在安装缺失的包: {unique_packages}")
        import subprocess
        try:
            subprocess.check_call(["pip", "install"] + unique_packages)
            print("安装完成！")
        except subprocess.CalledProcessError as exc:
            print(f"自动安装失败: {exc}")
            print("请在可以访问 PyPI 的环境中手动运行: pip install " + " ".join(unique_packages))
            return False

    print("\n所有依赖包已就绪！")
    return True


# ==================== YOLOv10 检测器 ====================
class BirdDetector:
    """鸟类检测器 - 使用 YOLOv10"""

    def __init__(self, model_size='n', conf_threshold=0.5, device=None):
        """
        初始化检测器

        参数:
            model_size: YOLOv10 模型大小 ('n', 's', 'm', 'l', 'x')
            conf_threshold: 置信度阈值
            device: 运行设备 ('cuda' 或 'cpu')
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'

        self.device = device
        self.conf_threshold = conf_threshold
        self.model_size = model_size

        print(f"初始化 YOLOv10-{model_size.upper()} 检测器")
        print(f"设备: {device}")
        print(f"置信度阈值: {conf_threshold}")

        # 加载模型
        self.load_model()

    def load_model(self, model_path=None):
        """加载 YOLOv10 模型"""
        try:
            from ultralytics import YOLO

            if model_path is None:
                # 使用预训练模型
                model_name = f'yolov10{self.model_size}'
                print(f"加载预训练模型: {model_name}")
                self.model = YOLO(model_name)
            else:
                # 加载自定义模型
                print(f"加载自定义模型: {model_path}")
                self.model = YOLO(model_path)

            # 移动到指定设备
            self.model.to(self.device)
            print("模型加载成功！")

        except Exception as e:
            print(f"加载模型失败: {e}")
            print("请确保已安装 ultralytics: pip install ultralytics")
            raise

    def detect_birds(self, image):
        """
        检测图像中的鸟类

        参数:
            image: 输入图像 (numpy array 或 PIL Image)

        返回:
            detections: 检测结果列表，每个元素包含:
                - bbox: 边界框 [x1, y1, x2, y2]
                - confidence: 置信度
                - class_id: 类别ID (0=bird)
                - class_name: 类别名称
            annotated_image: 带标注的图像
        """
        # 转换图像格式
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image.copy()

        if len(image_np.shape) == 2:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_GRAY2RGB)
        elif image_np.shape[2] == 4:
            image_np = cv2.cvtColor(image_np, cv2.COLOR_RGBA2RGB)

        # 记录原始尺寸
        original_h, original_w = image_np.shape[:2]

        # 执行检测
        results = self.model(
            source=image_np,
            conf=self.conf_threshold,
            iou=0.45,
            imgsz=640,
            device=self.device,
            verbose=False
        )

        # 解析检测结果
        detections = []
        annotated_image = image_np.copy()

        if results and results[0].boxes is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()  # 边界框
            confidences = results[0].boxes.conf.cpu().numpy()  # 置信度
            class_ids = results[0].boxes.cls.cpu().numpy().astype(int)  # 类别ID

            # 假设YOLO已经训练过检测"bird"类别
            # 如果使用通用模型，可能需要过滤特定类别
            for box, conf, class_id in zip(boxes, confidences, class_ids):
                if conf < self.conf_threshold:
                    continue
                # 转换为整数坐标
                x1, y1, x2, y2 = map(int, box)

                # 确保边界框在图像范围内
                x1 = max(0, min(x1, original_w))
                y1 = max(0, min(y1, original_h))
                x2 = max(0, min(x2, original_w))
                y2 = max(0, min(y2, original_h))

                detection = {
                    'bbox': [x1, y1, x2, y2],
                    'confidence': float(conf),
                    'class_id': int(class_id),
                    'class_name': 'bird'  # 这里假设检测到的都是鸟
                }
                detections.append(detection)

                # 在图像上绘制边界框
                cv2.rectangle(annotated_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"Bird: {conf:.2f}"
                cv2.putText(annotated_image, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        print(f"检测到 {len(detections)} 只鸟")
        return detections, annotated_image

    def crop_bird_regions(self, image, detections, padding=20):
        """
        根据检测结果裁剪鸟类区域

        参数:
            image: 原始图像
            detections: 检测结果
            padding: 边界扩展像素

        返回:
            cropped_regions: 裁剪后的图像列表
            region_info: 每个区域的信息
        """
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image.copy()

        cropped_regions = []
        region_info = []

        for i, detection in enumerate(detections):
            x1, y1, x2, y2 = detection['bbox']

            # 添加边界扩展
            h, w = image_np.shape[:2]
            x1_pad = max(0, x1 - padding)
            y1_pad = max(0, y1 - padding)
            x2_pad = min(w, x2 + padding)
            y2_pad = min(h, y2 + padding)

            # 裁剪区域
            cropped = image_np[y1_pad:y2_pad, x1_pad:x2_pad]

            if cropped.size > 0:  # 确保裁剪区域有效
                cropped_regions.append(cropped)
                region_info.append({
                    'index': i,
                    'bbox': detection['bbox'],
                    'confidence': detection['confidence'],
                    'crop_bbox': [x1_pad, y1_pad, x2_pad, y2_pad]
                })

        return cropped_regions, region_info


# ==================== 分类模型 ====================
class BirdClassifier:
    """鸟类分类器 - 使用你训练好的模型"""

    def __init__(self, model_path=None, class_names=None):
        """
        初始化分类器

        参数:
            model_path: 模型路径
            class_names: 类别名称列表
        """
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"初始化分类器 - 设备: {self.device}")

        # 类别名称
        if class_names is None:
            # 默认类别（根据你的训练数据修改）
            self.class_names = [
                '苍鹭', '朱颈斑鸠', '白头鹎', '夜鹭',
                '麻雀', '喜鹊', '乌鸦'
            ]
        else:
            self.class_names = class_names

        # 加载模型
        self.load_model(model_path)

        # 图像预处理
        self.setup_transforms()

    def load_model(self, model_path=None):
        """加载分类模型"""
        try:
            if model_path is None:
                # 尝试加载默认模型
                model_path = 'models/bird_classifier_resnet50_final.pth'

                if os.path.exists(model_path):
                    print(f"加载分类模型: {model_path}")

                    # 根据模型类型加载
                    # 这里是PyTorch模型
                    if model_path.endswith('.pth'):
                        self.model = self._load_pytorch_model(model_path)
                    elif model_path.endswith('.h5'):
                        self.model = self._load_keras_model(model_path)
                    else:
                        raise ValueError(f"不支持的模型格式: {model_path}")
                else:
                    print(f"模型文件不存在: {model_path}")
                    print("使用虚拟分类器进行演示")
                    self.model = None
            else:
                # 加载指定模型
                print(f"加载分类模型: {model_path}")
                if model_path.endswith('.pth'):
                    self.model = self._load_pytorch_model(model_path)
                elif model_path.endswith('.h5'):
                    self.model = self._load_keras_model(model_path)
                else:
                    raise ValueError(f"不支持的模型格式: {model_path}")

        except Exception as e:
            print(f"加载分类模型失败: {e}")
            print("使用虚拟分类器进行演示")
            self.model = None

    def _load_pytorch_model(self, model_path):
        """加载PyTorch模型"""
        import torch
        from torchvision import models

        # 创建模型结构（根据你的模型修改）
        model = models.resnet50(pretrained=False)
        num_features = model.fc.in_features

        # 修改最后的全连接层（根据你的类别数）
        model.fc = torch.nn.Sequential(
            torch.nn.Dropout(0.5),
            torch.nn.Linear(num_features, 256),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(256),
            torch.nn.Dropout(0.5),
            torch.nn.Linear(256, 128),
            torch.nn.ReLU(),
            torch.nn.BatchNorm1d(128),
            torch.nn.Linear(128, len(self.class_names))
        )

        # 加载权重
        checkpoint = torch.load(model_path, map_location=self.device)
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)

        model = model.to(self.device)
        model.eval()

        return model

    def _load_keras_model(self, model_path):
        """加载Keras模型"""
        try:
            import tensorflow as tf
            model = tf.keras.models.load_model(model_path)
            return model
        except ImportError:
            print("TensorFlow未安装，无法加载Keras模型")
            return None

    def setup_transforms(self):
        """设置图像预处理"""
        from torchvision import transforms

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])

    def classify_bird(self, image):
        """
        对单个鸟类图像进行分类

        参数:
            image: 鸟类图像 (numpy array)

        返回:
            predictions: 预测结果字典
        """
        if self.model is None:
            # 虚拟分类器（演示用）
            return self._dummy_classify(image)

        try:
            # 转换为PIL图像
            if isinstance(image, np.ndarray):
                pil_image = Image.fromarray(image)
            else:
                pil_image = image

            # 预处理
            input_tensor = self.transform(pil_image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)

            # 推理
            with torch.no_grad():
                if isinstance(self.model, torch.nn.Module):
                    # PyTorch模型
                    output = self.model(input_batch)
                    probabilities = torch.nn.functional.softmax(output[0], dim=0)
                    probs = probabilities.cpu().numpy()
                else:
                    # Keras模型
                    # 这里需要根据你的模型调整
                    probs = self.model.predict(input_batch.numpy())[0]

            # 获取Top-3预测
            top_indices = np.argsort(probs)[-3:][::-1]

            predictions = {
                'all_classes': self.class_names,
                'all_probabilities': probs.tolist(),
                'top_predictions': []
            }

            for idx in top_indices:
                predictions['top_predictions'].append({
                    'class': self.class_names[idx],
                    'probability': float(probs[idx]),
                    'index': int(idx)
                })

            return predictions

        except Exception as e:
            print(f"分类失败: {e}")
            return self._dummy_classify(image)

    def _dummy_classify(self, image):
        """虚拟分类器（用于演示）"""
        # 随机生成一些预测结果
        np.random.seed(hash(str(image.shape)) % 10000)

        fake_probs = np.random.dirichlet(np.ones(len(self.class_names)))
        top_indices = np.argsort(fake_probs)[-3:][::-1]

        predictions = {
            'all_classes': self.class_names,
            'all_probabilities': fake_probs.tolist(),
            'top_predictions': []
        }

        for idx in top_indices:
            predictions['top_predictions'].append({
                'class': self.class_names[idx],
                'probability': float(fake_probs[idx]),
                'index': int(idx)
            })

        return predictions


# ==================== 集成系统 ====================
class BirdRecognitionSystem:
    """完整的鸟类识别系统"""

    def __init__(self, detector_config=None, classifier_config=None):
        """
        初始化识别系统

        参数:
            detector_config: 检测器配置
            classifier_config: 分类器配置
        """
        print("=" * 60)
        print("初始化鸟类识别系统")
        print("=" * 60)

        # 默认配置
        if detector_config is None:
            detector_config = {
                'model_size': 'n',
                'conf_threshold': 0.6,
                'device': None
            }

        if classifier_config is None:
            classifier_config = {
                'model_path': '/home/inaglyite/MyProjects/PythonProject/BirdRecognize/models/bird_classifier_resnet50_final.pth',
                'class_names': ['苍鹭', '朱颈斑鸠','夜鹭','白头鹎', '麻雀', '喜鹊', '乌鸦']
            }

        # 初始化检测器
        print("\n初始化检测器...")
        self.detector = BirdDetector(**detector_config)

        # 初始化分类器
        print("\n初始化分类器...")
        self.classifier = BirdClassifier(**classifier_config)

        print("\n系统初始化完成！")

    def process_image(self, input_image):
        """
        处理单张图像

        参数:
            input_image: 输入图像

        返回:
            results: 处理结果字典
        """
        print(f"\n处理图像: {input_image.shape if isinstance(input_image, np.ndarray) else 'PIL Image'}")

        # 计时
        start_time = time.time()

        try:
            # 1. 检测鸟类
            print("步骤1: 检测鸟类...")
            detections, annotated_image = self.detector.detect_birds(input_image)

            if not detections:
                print("未检测到鸟类")
                return {
                    'detections': [],
                    'classifications': [],
                    'annotated_image': annotated_image,
                    'total_birds': 0,
                    'processing_time': time.time() - start_time,
                    'status': 'no_birds_detected'
                }

            # 2. 裁剪鸟类区域
            print(f"步骤2: 裁剪 {len(detections)} 个鸟类区域...")
            cropped_regions, region_info = self.detector.crop_bird_regions(
                input_image, detections, padding=20
            )

            # 3. 对每个区域进行分类
            print("步骤3: 分类识别...")
            classifications = []

            for i, (region, info) in enumerate(zip(cropped_regions, region_info)):
                print(f"  分类第 {i + 1} 只鸟...")
                classification_result = self.classifier.classify_bird(region)
                classifications.append({
                    'region_index': i,
                    'detection_info': info,
                    'classification_result': classification_result,
                    'cropped_image': region
                })

            # 4. 在图像上添加分类结果
            print("步骤4: 可视化结果...")
            final_image = self._visualize_results(
                annotated_image, detections, classifications
            )

            # 计算处理时间
            processing_time = time.time() - start_time

            print(f"处理完成！耗时: {processing_time:.2f}秒")

            # 返回结果
            return {
                'detections': detections,
                'classifications': classifications,
                'annotated_image': final_image,
                'total_birds': len(detections),
                'processing_time': processing_time,
                'status': 'success'
            }

        except Exception as e:
            print(f"处理失败: {e}")
            import traceback
            traceback.print_exc()

            return {
                'detections': [],
                'classifications': [],
                'annotated_image': input_image,
                'total_birds': 0,
                'processing_time': time.time() - start_time,
                'status': f'error: {str(e)}'
            }

    def _visualize_results(self, image, detections, classifications):
        """在图像上可视化检测和分类结果"""
        result_image = image.copy()

        for i, (detection, classification) in enumerate(zip(detections, classifications)):
            x1, y1, x2, y2 = detection['bbox']
            conf = detection['confidence']

            # 获取分类结果
            if classification['classification_result']['top_predictions']:
                top_pred = classification['classification_result']['top_predictions'][0]
                bird_name = top_pred['class']
                bird_conf = top_pred['probability']

                # 绘制边界框和标签
                color = (0, 255, 0)  # 绿色
                cv2.rectangle(result_image, (x1, y1), (x2, y2), color, 3)

                # 标签文本
                label = f"{bird_name} ({bird_conf:.2f})"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]

                # 标签背景
                cv2.rectangle(result_image,
                              (x1, y1 - label_size[1] - 10),
                              (x1 + label_size[0], y1),
                              color, -1)

                # 标签文字
                cv2.putText(result_image, label,
                            (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (255, 255, 255), 2)

                # 检测置信度
                detect_label = f"Detect: {conf:.2f}"
                cv2.putText(result_image, detect_label,
                            (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                            (0, 255, 255), 1)

        return result_image


# ==================== Gradio界面 ====================
class GradioBirdRecognitionApp:
    """Gradio Web应用"""

    def __init__(self, recognition_system):
        """
        初始化Gradio应用

        参数:
            recognition_system: 鸟类识别系统实例
        """
        self.system = recognition_system

        # 创建界面
        self.interface = self._create_interface()

    def _create_interface(self):
        """创建Gradio界面"""
        title = "🐦 智能鸟类识别系统"
        description = """
        ## YOLOv10检测 + ResNet50模型分类

        **功能特点:**
        1. 🎯 使用YOLOv10检测图像中的鸟类
        2. 🔍 对每个检测到的鸟类进行细粒度分类
        3. 📊 显示置信度和详细预测结果
        4. 💾 支持下载处理结果

        **使用方法:**
        1. 上传鸟类图片（支持JPG、PNG格式）
        2. 点击"开始识别"按钮
        3. 查看识别结果和详细分析
        """

        example_images = self._get_example_images()

        with gr.Blocks() as interface:
            gr.Markdown(f"# {title}")
            gr.Markdown(description)

            with gr.Row():
                with gr.Column(scale=1):
                    input_image = gr.Image(
                        label="上传鸟类图片",
                        type="numpy",
                        height=300
                    )

                    with gr.Row():
                        clear_btn = gr.Button("清空", variant="secondary")
                        submit_btn = gr.Button("开始识别 🚀", variant="primary")

                    if example_images:
                        gr.Examples(
                            examples=example_images,
                            inputs=input_image,
                            label="示例图片（点击使用）",
                            cache_examples=False
                        )

                with gr.Column(scale=2):
                    output_image = gr.Image(
                        label="识别结果",
                        type="numpy",
                        height=400
                    )

                    stats_text = gr.Textbox(
                        label="识别统计",
                        interactive=False
                    )

                    with gr.Accordion("📋 详细识别结果", open=False):
                        results_table = gr.Dataframe(
                            label="每只鸟的识别结果",
                            headers=["序号", "位置", "检测置信度", "种类", "分类置信度"],
                            interactive=False
                        )

                    download_btn = gr.Button("📥 下载结果", variant="secondary")

            submit_btn.click(
                fn=self.process_and_display,
                inputs=[input_image],
                outputs=[output_image, stats_text, results_table]
            )

            clear_btn.click(
                fn=lambda: [None, "", None],
                inputs=[],
                outputs=[input_image, stats_text, results_table]
            )

            download_output = gr.File(label="下载结果")
            download_btn.click(fn=self.download_results, inputs=[input_image], outputs=[download_output])

        return interface

    def _get_example_images(self):
        """获取示例图片"""
        example_dir = "example_images"
        example_images = []

        if os.path.exists(example_dir):
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                for img_path in Path(example_dir).glob(ext):
                    example_images.append([str(img_path)])

        # 如果没有示例图片，使用内置的占位符
        if not example_images:
            print("未找到示例图片，将创建占位符")
            # 可以在这里创建一些测试图片

        return example_images

    def process_and_display(self, input_image):
        """处理图像并显示结果"""
        if input_image is None:
            return None, "请先上传图片", None

        # 处理图像
        results = self.system.process_image(input_image)

        # 提取统计信息
        stats_text = self._format_stats(results)

        # 提取表格数据
        table_data = self._format_table_data(results)

        return results['annotated_image'], stats_text, table_data

    def _format_stats(self, results):
        """格式化统计信息"""
        if results['status'] != 'success':
            return f"状态: {results['status']}"

        stats = [
            f"🔍 检测到鸟类: {results['total_birds']} 只",
            f"⏱️ 处理时间: {results['processing_time']:.2f}秒",
            f"📊 状态: 识别成功"
        ]

        # 添加分类统计
        if results['classifications']:
            bird_types = {}
            for classification in results['classifications']:
                top_pred = classification['classification_result']['top_predictions'][0]
                bird_name = top_pred['class']
                bird_types[bird_name] = bird_types.get(bird_name, 0) + 1

            stats.append("\n🐦 鸟类分布:")
            for bird_name, count in bird_types.items():
                stats.append(f"  {bird_name}: {count} 只")

        return "\n".join(stats)

    def _format_table_data(self, results):
        """格式化表格数据"""
        if not results['classifications']:
            return None

        table_data = []

        for i, classification in enumerate(results['classifications']):
            detection_info = classification['detection_info']
            classification_result = classification['classification_result']

            # 位置信息
            bbox = detection_info['bbox']
            position = f"({bbox[0]}, {bbox[1]})"

            # 检测置信度
            detect_conf = detection_info['confidence']

            # 分类结果
            if classification_result['top_predictions']:
                top_pred = classification_result['top_predictions'][0]
                bird_name = top_pred['class']
                class_conf = top_pred['probability']
            else:
                bird_name = "未知"
                class_conf = 0.0

            table_data.append([
                i + 1,
                position,
                f"{detect_conf:.3f}",
                bird_name,
                f"{class_conf:.3f}"
            ])

        return table_data

    def download_results(self, input_image):
        """下载处理结果"""
        if input_image is None:
            return None

        # 处理图像
        results = self.system.process_image(input_image)

        # 创建临时文件
        import tempfile
        timestamp = time.strftime("%Y%m%d_%H%M%S")

        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_img:
            # 保存结果图像
            result_image = results['annotated_image']
            if isinstance(result_image, np.ndarray):
                cv2.imwrite(tmp_img.name, cv2.cvtColor(result_image, cv2.COLOR_RGB2BGR))
            else:
                result_image.save(tmp_img.name)

            img_path = tmp_img.name

        # 保存结果数据
        json_path = img_path.replace('.jpg', '.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            # 简化结果数据以便保存
            simplified_results = {
                'timestamp': timestamp,
                'total_birds': results['total_birds'],
                'processing_time': results['processing_time'],
                'detections': results['detections'],
                'classifications': []
            }

            for classification in results['classifications']:
                simplified_classification = {
                    'detection_confidence': classification['detection_info']['confidence'],
                    'top_predictions': classification['classification_result']['top_predictions']
                }
                simplified_results['classifications'].append(simplified_classification)

            json.dump(simplified_results, f, ensure_ascii=False, indent=2)

        # 创建ZIP文件
        import zipfile
        zip_path = f"bird_recognition_results_{timestamp}.zip"

        with zipfile.ZipFile(zip_path, 'w') as zipf:
            zipf.write(img_path, 'result_image.jpg')
            zipf.write(json_path, 'result_data.json')

        # 清理临时文件
        os.unlink(img_path)
        os.unlink(json_path)

        return zip_path

    def launch(self, share=False, server_name="0.0.0.0", server_port=7860):
        """启动Web应用"""
        print(f"\n启动Gradio Web应用...")
        print(f"访问地址: http://{server_name}:{server_port}")
        print("按 Ctrl+C 停止应用")

        self.interface.launch(
            share=share,
            server_name=server_name,
            server_port=server_port,
            show_error=True
        )


# ==================== 主函数 ====================
def main():
    """主函数"""
    print("=" * 60)
    print("智能鸟类识别系统 - Gradio部署")
    print("=" * 60)

    # 检查依赖
    if not check_installations():
        print("\n依赖安装未完成，退出程序。")
        return

    # 配置系统
    detector_config = {
        'model_size': 'm',  # 可以选择 'n', 's', 'm', 'l', 'x'
        'conf_threshold': 0.83,
        'device': None  # 自动选择
    }

    classifier_config = {
        'model_path': 'models/bird_classifier_resnet50_final.pth',  # 修改为你的模型路径
        'class_names': None  # 使用默认类别
    }

    try:
        # 创建识别系统
        print("\n创建识别系统...")
        recognition_system = BirdRecognitionSystem(
            detector_config=detector_config,
            classifier_config=classifier_config
        )

        # 创建Gradio应用
        print("\n创建Gradio应用...")
        app = GradioBirdRecognitionApp(recognition_system)

        # 启动应用
        app.launch(
            share=False,  # 设置为True可创建公开链接
            server_port=7860
        )

    except KeyboardInterrupt:
        print("\n用户中断，退出程序")
    except Exception as e:
        print(f"\n启动失败: {e}")
        import traceback
        traceback.print_exc()


# ==================== 快速测试 ====================
def quick_test():
    """快速测试函数"""
    print("进行快速测试...")

    # 创建一个简单的测试图像
    test_image = np.zeros((400, 600, 3), dtype=np.uint8)
    test_image[100:300, 200:400] = [255, 200, 100]  # 模拟鸟类区域

    # 创建系统（使用最小配置）
    system = BirdRecognitionSystem(
        detector_config={'conf_threshold': 0.1},
        classifier_config={'model_path': None}  # 使用虚拟分类器
    )

    # 处理测试图像
    results = system.process_image(test_image)

    print(f"测试完成!")
    print(f"检测到鸟类: {results['total_birds']} 只")
    print(f"处理时间: {results['processing_time']:.2f}秒")
    print(f"状态: {results['status']}")


if __name__ == "__main__":
    # 运行主程序
    main()

    # 或者运行快速测试
    # quick_test()