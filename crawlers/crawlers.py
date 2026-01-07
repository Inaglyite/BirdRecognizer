import requests
import os
import time
import json
from typing import Optional, Dict, List
from datetime import datetime
import logging
from urllib.parse import quote
import hashlib


class APIBirdCrawler:
    def __init__(self, unsplash_key: Optional[str] = None, pexels_key: Optional[str] = None):
        """
        初始化爬虫
        """
        self.unsplash_key = unsplash_key
        self.pexels_key = pexels_key


        # 鸟类名称映射
        # 第一项是搜索关键词（使用更常见的名称）
        # 第二项开始是备选关键词
        self.bird_names_mapping = {
            # 原有的7种鸟类
            '苍鹭': {
                'search_keywords': ['grey heron', 'heron'],
                'baidu_keywords': ['苍鹭'],
                'save_name': '苍鹭'
            },
            '朱颈斑鸠': {
                'search_keywords': ['spotted dove', 'dove'],
                'baidu_keywords': ['朱颈斑鸠', '斑鸠'],
                'save_name': '朱颈斑鸠'
            },
            '白头鹎': {
                'search_keywords': ['chinese bulbul', 'light-vented bulbul', 'white-headed bird'],
                'baidu_keywords': ['白头鹎', '白头翁'],
                'save_name': '白头鹎'
            },
            '夜鹭': {
                'search_keywords': ['black-crowned night heron', 'night heron'],
                'baidu_keywords': ['夜鹭'],
                'save_name': '夜鹭'
            },
            '麻雀': {
                'search_keywords': ['sparrow', 'tree sparrow'],
                'baidu_keywords': ['麻雀'],
                'save_name': '麻雀'
            },
            '喜鹊': {
                'search_keywords': ['magpie', 'eurasian magpie'],
                'baidu_keywords': ['喜鹊'],
                'save_name': '喜鹊'
            },
            '乌鸦': {
                'search_keywords': ['crow', 'raven', 'corvus'],
                'baidu_keywords': ['乌鸦'],
                'save_name': '乌鸦'
            },
            # 新增鸟类 - 雀形目
            '家燕': {
                'search_keywords': ['barn swallow', 'swallow'],
                'baidu_keywords': ['家燕'],
                'save_name': '家燕'
            },
            '画眉': {
                'search_keywords': ['chinese hwamei', 'hwamei', 'melodious laughingthrush'],
                'baidu_keywords': ['画眉', '画眉鸟'],
                'save_name': '画眉'
            },
            '八哥': {
                'search_keywords': ['crested myna', 'myna bird'],
                'baidu_keywords': ['八哥', '八哥鸟'],
                'save_name': '八哥'
            },
            '黄鹂': {
                'search_keywords': ['black-naped oriole', 'oriole'],
                'baidu_keywords': ['黄鹂', '黄莺'],
                'save_name': '黄鹂'
            },
            '红嘴蓝鹊': {
                'search_keywords': ['red-billed blue magpie', 'blue magpie'],
                'baidu_keywords': ['红嘴蓝鹊', '蓝鹊'],
                'save_name': '红嘴蓝鹊'
            },
            '大山雀': {
                'search_keywords': ['great tit', 'tit bird'],
                'baidu_keywords': ['大山雀', '山雀'],
                'save_name': '大山雀'
            },
            '柳莺': {
                'search_keywords': ['willow warbler', 'warbler'],
                'baidu_keywords': ['柳莺'],
                'save_name': '柳莺'
            },
            '乌鸫': {
                'search_keywords': ['common blackbird', 'blackbird', 'eurasian blackbird'],
                'baidu_keywords': ['乌鸫'],
                'save_name': '乌鸫'
            },
            '黄腰柳莺': {
                'search_keywords': ['pallas leaf warbler', 'yellow-rumped warbler'],
                'baidu_keywords': ['黄腰柳莺'],
                'save_name': '黄腰柳莺'
            },
            '黑尾蜡嘴雀': {
                'search_keywords': ['yellow-billed grosbeak', 'chinese grosbeak'],
                'baidu_keywords': ['黑尾蜡嘴雀', '蜡嘴雀'],
                'save_name': '黑尾蜡嘴雀'
            },
            '丝光椋鸟': {
                'search_keywords': ['red-billed starling', 'silky starling'],
                'baidu_keywords': ['丝光椋鸟', '椋鸟'],
                'save_name': '丝光椋鸟'
            },
            '红耳鹎': {
                'search_keywords': ['red-whiskered bulbul', 'bulbul'],
                'baidu_keywords': ['红耳鹎'],
                'save_name': '红耳鹎'
            },
            '暗绿绣眼鸟': {
                'search_keywords': ['japanese white-eye', 'white-eye bird'],
                'baidu_keywords': ['暗绿绣眼鸟', '绣眼鸟'],
                'save_name': '暗绿绣眼鸟'
            },
            # 新增鸟类 - 猛禽
            '雀鹰': {
                'search_keywords': ['eurasian sparrowhawk', 'sparrowhawk'],
                'baidu_keywords': ['雀鹰'],
                'save_name': '雀鹰'
            },
            '红隼': {
                'search_keywords': ['common kestrel', 'kestrel'],
                'baidu_keywords': ['红隼'],
                'save_name': '红隼'
            },
            '普通鵟': {
                'search_keywords': ['common buzzard', 'buzzard'],
                'baidu_keywords': ['普通鵟', '鵟'],
                'save_name': '普通鵟'
            },
            # 新增鸟类 - 水鸟
            '绿头鸭': {
                'search_keywords': ['mallard duck', 'mallard'],
                'baidu_keywords': ['绿头鸭'],
                'save_name': '绿头鸭'
            },
            '小䴙䴘': {
                'search_keywords': ['little grebe', 'grebe'],
                'baidu_keywords': ['小䴙䴘'],
                'save_name': '小䴙䴘'
            },
            '白鹭': {
                'search_keywords': ['little egret', 'egret'],
                'baidu_keywords': ['白鹭'],
                'save_name': '白鹭'
            },
            '黑水鸡': {
                'search_keywords': ['common moorhen', 'moorhen'],
                'baidu_keywords': ['黑水鸡'],
                'save_name': '黑水鸡'
            },
            # 新增鸟类 - 其他
            '戴胜': {
                'search_keywords': ['eurasian hoopoe', 'hoopoe'],
                'baidu_keywords': ['戴胜'],
                'save_name': '戴胜'
            },
            '珠颈斑鸠': {
                'search_keywords': ['spotted dove', 'spotted-necked dove'],
                'baidu_keywords': ['珠颈斑鸠', '斑鸠'],
                'save_name': '珠颈斑鸠'
            },
            '大斑啄木鸟': {
                'search_keywords': ['great spotted woodpecker', 'woodpecker'],
                'baidu_keywords': ['大斑啄木鸟', '啄木鸟'],
                'save_name': '大斑啄木鸟'
            }
        }

        # 存储目录
        self.base_dir = "bird_images_350"
        os.makedirs(self.base_dir, exist_ok=True)

        # 统计信息
        self.stats = {
            'total_downloaded': 0,
            'per_bird': {},
            'per_source': {'unsplash': 0, 'pexels': 0, 'baidu': 0},
            'errors': [],
            'start_time': time.time()
        }

        # 设置日志
        self.setup_logging()

        # 图片质量筛选阈值（KB）
        self.min_file_size = 50  # 最小50KB
        self.max_file_size = 10240  # 最大10MB

    def setup_logging(self):
        """设置日志"""
        log_dir = os.path.join(self.base_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(os.path.join(log_dir, f"download_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def _check_existing_files(self, bird_save_name: str) -> int:
        """检查已有文件数量"""
        bird_dir = os.path.join(self.base_dir, bird_save_name)
        if os.path.exists(bird_dir):
            return len([f for f in os.listdir(bird_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.webp'))])
        return 0

    def download_from_unsplash(self, bird_data: Dict, count: int = 75) -> int:
        """
        从Unsplash下载图片
        """
        if not self.unsplash_key:
            self.logger.warning(f"未提供Unsplash API密钥")
            return 0

        bird_save_name = bird_data['save_name']
        search_keywords = bird_data['search_keywords']

        self.logger.info(f"开始从Unsplash下载 {bird_save_name}")
        self.logger.info(f"搜索关键词: {', '.join(search_keywords)}")

        downloaded = 0
        page = 1

        while downloaded < count:
            for keyword in search_keywords:
                if downloaded >= count:
                    break

                try:
                    url = "https://api.unsplash.com/search/photos"
                    params = {
                        'query': keyword,
                        'per_page': 30,
                        'page': page,
                        'orientation': 'landscape'
                    }

                    headers = {
                        'Authorization': f'Client-ID {self.unsplash_key}',
                        'Accept-Version': 'v1'
                    }

                    response = requests.get(url, headers=headers, params=params, timeout=15)

                    # 检查API限制
                    remaining = response.headers.get('X-Ratelimit-Remaining', 'unknown')
                    self.logger.info(f"Unsplash API剩余请求次数: {remaining}")

                    if response.status_code != 200:
                        self.logger.error(f"Unsplash API错误: {response.status_code}")
                        continue

                    data = response.json()

                    if 'results' not in data or len(data['results']) == 0:
                        self.logger.warning(f"未找到图片: {keyword}")
                        continue

                    photos = data['results']
                    total_photos = data.get('total', 0)
                    self.logger.info(f"找到 {len(photos)} 张图片（共 {total_photos} 张）")

                    for photo in photos:
                        if downloaded >= count:
                            break

                        try:
                            # 检查图片描述是否相关
                            if not self.is_relevant_photo(photo, bird_save_name, keyword):
                                continue

                            # 获取高质量图片URL
                            img_url = photo.get('urls', {}).get('full') or photo.get('urls', {}).get('regular')

                            # 下载图片
                            success = self.download_image(
                                img_url,
                                bird_save_name,
                                downloaded + 1,
                                'unsplash',
                                keyword
                            )

                            if success:
                                downloaded += 1
                                self.stats['total_downloaded'] += 1
                                self.stats['per_source']['unsplash'] += 1

                                # 保存元数据
                                self.save_metadata(photo, bird_save_name, downloaded, 'unsplash', keyword)

                            time.sleep(0.5)

                        except Exception as e:
                            self.logger.error(f"下载单张图片失败: {e}")
                            continue

                    page += 1
                    time.sleep(2)

                except Exception as e:
                    self.logger.error(f"Unsplash请求失败: {e}")
                    break

        self.logger.info(f"从Unsplash下载完成 {bird_save_name}: {downloaded}/{count} 张")
        return downloaded

    def download_from_pexels(self, bird_data: Dict, count: int = 75) -> int:
        """
        从Pexels下载图片
        """
        if not self.pexels_key:
            self.logger.warning(f"未提供Pexels API密钥")
            return 0

        bird_save_name = bird_data['save_name']
        search_keywords = bird_data['search_keywords']

        self.logger.info(f"开始从Pexels下载 {bird_save_name}")
        self.logger.info(f"搜索关键词: {', '.join(search_keywords)}")

        downloaded = 0
        page = 1

        while downloaded < count:
            for keyword in search_keywords:
                if downloaded >= count:
                    break

                try:
                    url = "https://api.pexels.com/v1/search"
                    headers = {'Authorization': self.pexels_key}
                    params = {
                        'query': keyword,
                        'per_page': 80,
                        'page': page,
                        'orientation': 'landscape'
                    }

                    response = requests.get(url, headers=headers, params=params, timeout=15)

                    if response.status_code != 200:
                        self.logger.error(f"Pexels API错误: {response.status_code}")
                        continue

                    data = response.json()

                    if 'photos' not in data or len(data['photos']) == 0:
                        self.logger.warning(f"未找到图片: {keyword}")
                        continue

                    photos = data['photos']
                    total_results = data.get('total_results', 0)
                    self.logger.info(f"找到 {len(photos)} 张图片（共 {total_results} 张）")

                    for photo in photos:
                        if downloaded >= count:
                            break

                        try:
                            # 检查图片描述是否相关
                            if not self.is_relevant_photo(photo, bird_save_name, keyword, source='pexels'):
                                continue

                            # 获取高质量图片URL
                            img_url = photo.get('src', {}).get('original') or photo.get('src', {}).get('large')

                            # 下载图片
                            success = self.download_image(
                                img_url,
                                bird_save_name,
                                downloaded + 1,
                                'pexels',
                                keyword
                            )

                            if success:
                                downloaded += 1
                                self.stats['total_downloaded'] += 1
                                self.stats['per_source']['pexels'] += 1

                                # 保存元数据
                                self.save_metadata(photo, bird_save_name, downloaded, 'pexels', keyword)

                            time.sleep(0.5)

                        except Exception as e:
                            self.logger.error(f"下载单张图片失败: {e}")
                            continue

                    page += 1
                    time.sleep(1)

                except Exception as e:
                    self.logger.error(f"Pexels请求失败: {e}")
                    break

        self.logger.info(f"从Pexels下载完成 {bird_save_name}: {downloaded}/{count} 张")
        return downloaded

    def download_from_baidu(self, bird_data: Dict, count: int = 150) -> int:
        """
        从百度图片下载图片
        """
        bird_save_name = bird_data['save_name']
        baidu_keywords = bird_data.get('baidu_keywords', [bird_save_name])

        self.logger.info(f"开始从百度图片下载 {bird_save_name}")
        self.logger.info(f"搜索关键词: {', '.join(baidu_keywords)}")

        downloaded = 0

        for keyword in baidu_keywords:
            if downloaded >= count:
                break

            try:
                # 百度图片搜索API（通过搜索页面抓取）
                keyword_encoded = quote(keyword)
                page_num = 0

                while downloaded < count:
                    try:
                        # 百度图片搜索URL
                        url = f"https://image.baidu.com/search/acjson?tn=resultjson_com&word={keyword_encoded}&pn={page_num * 30}&rn=30"

                        headers = {
                            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
                            'Referer': 'https://image.baidu.com',
                            'Accept': 'text/plain, */*; q=0.01',
                            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
                        }

                        response = requests.get(url, headers=headers, timeout=15)

                        if response.status_code != 200:
                            self.logger.error(f"百度图片API错误: {response.status_code}")
                            break

                        # 解析JSON
                        try:
                            data = response.json()
                        except:
                            self.logger.error(f"百度图片响应解析失败")
                            break

                        if 'data' not in data or len(data['data']) == 0:
                            self.logger.warning(f"未找到图片: {keyword}")
                            break

                        images = data['data']
                        self.logger.info(f"找到 {len(images)} 张图片")

                        for img_data in images:
                            if downloaded >= count:
                                break

                            # 跳过非图片数据
                            if 'thumbURL' not in img_data and 'middleURL' not in img_data:
                                continue

                            try:
                                # 优先使用中等尺寸图片
                                img_url = img_data.get('middleURL') or img_data.get('thumbURL') or img_data.get('objURL')

                                if not img_url:
                                    continue

                                # 下载图片
                                success = self.download_image(
                                    img_url,
                                    bird_save_name,
                                    downloaded + 1,
                                    'baidu',
                                    keyword
                                )

                                if success:
                                    downloaded += 1
                                    self.stats['total_downloaded'] += 1
                                    self.stats['per_source']['baidu'] += 1

                                time.sleep(0.5)

                            except Exception as e:
                                self.logger.error(f"下载单张图片失败: {e}")
                                continue

                        page_num += 1
                        time.sleep(2)  # 百度反爬，增加延迟

                    except Exception as e:
                        self.logger.error(f"百度图片页面请求失败: {e}")
                        break

            except Exception as e:
                self.logger.error(f"百度图片关键词 {keyword} 请求失败: {e}")
                continue

        self.logger.info(f"从百度图片下载完成 {bird_save_name}: {downloaded}/{count} 张")
        return downloaded

    def is_relevant_photo(self, photo_data: Dict, bird_name: str, keyword: str, source: str = 'unsplash') -> bool:
        """
        检查图片是否相关（过滤无关图片）
        """
        try:
            if source == 'unsplash':
                # 检查描述
                description = photo_data.get('description', '').lower()
                alt_description = photo_data.get('alt_description', '').lower()

                # 白头鹎的特定过滤（避免下载到无关的白头鸟）
                if bird_name == '白头鹎':
                    # 排除明显不是白头鹎的鸟类
                    exclude_keywords = ['eagle', 'owl', 'hawk', 'falcon', 'parrot', 'penguin',
                                        'flamingo', 'peacock', 'swan', 'goose', 'duck', 'chicken']
                    text = f"{description} {alt_description}"
                    for exclude in exclude_keywords:
                        if exclude in text:
                            self.logger.debug(f"排除不相关图片: 包含{exclude}")
                            return False

            elif source == 'pexels':
                # Pexels相关过滤
                photographer = photo_data.get('photographer', '').lower()
                url = photo_data.get('url', '').lower()

                if bird_name == '白头鹎':
                    # 可以添加Pexels特定的过滤逻辑
                    pass

            return True

        except Exception as e:
            self.logger.error(f"检查图片相关性失败: {e}")
            return True  # 如果检查失败，默认接受

    def download_image(self, url: str, bird_save_name: str, index: int, source: str, keyword: str) -> bool:
        """
        下载并保存单张图片
        """
        try:
            # 创建目录
            bird_dir = os.path.join(self.base_dir, bird_save_name)
            os.makedirs(bird_dir, exist_ok=True)

            # 生成文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            filename = f"{bird_save_name}_{source}_{index:03d}_{timestamp}.jpg"
            filepath = os.path.join(bird_dir, filename)

            # 检查文件是否已存在
            if os.path.exists(filepath):
                return True

            # 下载图片
            headers = {'User-Agent': 'Mozilla/5.0'}
            response = requests.get(url, headers=headers, timeout=30, stream=True)
            response.raise_for_status()

            # 保存图片
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)

            # 检查文件大小和质量
            file_size = os.path.getsize(filepath)

            if file_size < self.min_file_size * 1024:
                os.remove(filepath)
                self.logger.warning(f"图片太小({file_size / 1024:.1f}KB < {self.min_file_size}KB)，已删除")
                return False

            if file_size > self.max_file_size * 1024:
                os.remove(filepath)
                self.logger.warning(f"图片太大({file_size / 1024:.1f}KB > {self.max_file_size}KB)，已删除")
                return False

            self.logger.info(f"已保存: {filename} ({file_size / 1024:.1f}KB) - {keyword}")

            time.sleep(0.3)
            return True

        except Exception as e:
            self.logger.error(f"下载失败 {url}: {e}")
            self.stats['errors'].append(f"下载失败: {bird_save_name} #{index}")
            return False

    def save_metadata(self, photo_data: dict, bird_save_name: str, index: int, source: str, keyword: str):
        """
        保存图片元数据
        """
        try:
            metadata_dir = os.path.join(self.base_dir, bird_save_name, 'metadata')
            os.makedirs(metadata_dir, exist_ok=True)

            if source == 'unsplash':
                metadata = {
                    'bird_name': bird_save_name,
                    'index': index,
                    'source': source,
                    'search_keyword': keyword,
                    'download_time': datetime.now().isoformat(),
                    'photo_id': photo_data.get('id', ''),
                    'photographer': photo_data.get('user', {}).get('name', ''),
                    'description': photo_data.get('description', ''),
                    'alt_description': photo_data.get('alt_description', ''),
                    'url': photo_data.get('links', {}).get('html', ''),
                    'image_url': photo_data.get('urls', {}).get('regular', '')
                }
            else:  # pexels
                metadata = {
                    'bird_name': bird_save_name,
                    'index': index,
                    'source': source,
                    'search_keyword': keyword,
                    'download_time': datetime.now().isoformat(),
                    'photo_id': photo_data.get('id', ''),
                    'photographer': photo_data.get('photographer', ''),
                    'url': photo_data.get('url', ''),
                    'image_url': photo_data.get('src', {}).get('large', '')
                }

            metadata_file = os.path.join(metadata_dir, f"{bird_save_name}_{source}_{index:03d}.json")

            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(metadata, f, ensure_ascii=False, indent=2)

        except Exception as e:
            self.logger.error(f"保存元数据失败: {e}")

    def crawl_single_bird(self, bird_key: str, bird_data: Dict):
        """
        爬取单种鸟类的图片
        """
        bird_save_name = bird_data['save_name']

        self.logger.info(f"\n{'=' * 60}")
        self.logger.info(f"开始处理: {bird_save_name}")
        self.logger.info(f"搜索关键词: {', '.join(bird_data['search_keywords'])}")
        self.logger.info(f"百度关键词: {', '.join(bird_data.get('baidu_keywords', [bird_save_name]))}")
        self.logger.info(f"目标: Unsplash 100张 + Pexels 100张 + 百度 150张 = 350张")
        self.logger.info(f"{'=' * 60}")

        # 检查已有图片
        existing = self._check_existing_files(bird_save_name)
        if existing >= 150:
            self.logger.info(f"{bird_save_name} 已有 {existing} 张图片，跳过")
            self.stats['per_bird'][bird_save_name] = existing
            return

        self.logger.info(f"当前已有 {existing} 张，还需 {350 - existing} 张")

        # 从Unsplash下载（目标100张）
        unsplash_downloaded = 0
        if self.unsplash_key:
            unsplash_target = min(100, 350 - existing)
            if unsplash_target > 0:
                unsplash_downloaded = self.download_from_unsplash(bird_data, unsplash_target)

        # 从Pexels下载（目标100张）
        pexels_downloaded = 0
        if self.pexels_key:
            current_total = existing + unsplash_downloaded
            pexels_target = min(100, 350 - current_total)
            if pexels_target > 0:
                pexels_downloaded = self.download_from_pexels(bird_data, pexels_target)

        # 从百度下载（目标150张）
        baidu_downloaded = 0
        current_total = existing + unsplash_downloaded + pexels_downloaded
        baidu_target = min(150, 350 - current_total)
        if baidu_target > 0:
            baidu_downloaded = self.download_from_baidu(bird_data, baidu_target)

        # 更新统计
        total_downloaded = self._check_existing_files(bird_save_name)
        self.stats['per_bird'][bird_save_name] = total_downloaded

        self.logger.info(f"完成 {bird_save_name}: 共 {total_downloaded} 张图片")
        self.logger.info(f"Unsplash: {unsplash_downloaded}张, Pexels: {pexels_downloaded}张, 百度: {baidu_downloaded}张")

        # 鸟类间延迟
        time.sleep(3)

    def run(self):
        """
        运行爬虫，下载所有鸟类图片
        """
        self.logger.info("=" * 60)
        self.logger.info("鸟类图片爬虫启动")
        self.logger.info(f"目标: {len(self.bird_names_mapping)} 种鸟类，每种350张")
        self.logger.info(f"策略: Unsplash 100张 + Pexels 100张 + 百度 150张")
        self.logger.info(f"图片质量要求: {self.min_file_size}KB - {self.max_file_size}KB")
        self.logger.info("=" * 60)

        for bird_key, bird_data in self.bird_names_mapping.items():
            try:
                self.crawl_single_bird(bird_key, bird_data)

            except Exception as e:
                self.logger.error(f"处理 {bird_data['save_name']} 时发生严重错误: {e}")
                self.stats['errors'].append(f"处理失败: {bird_data['save_name']} - {str(e)}")

        # 打印最终统计
        self.print_final_stats()

    def print_final_stats(self):
        """打印最终统计信息"""
        elapsed_time = time.time() - self.stats['start_time']

        print("\n" + "=" * 80)
        print("鸟类图片下载任务完成！")
        print("=" * 80)
        print(f"总耗时: {elapsed_time:.2f} 秒 ({elapsed_time / 60:.1f} 分钟)")
        print(f"总下载图片数: {self.stats['total_downloaded']} 张")
        print("\n各鸟类下载统计：")
        print("-" * 50)

        for bird_key, bird_data in self.bird_names_mapping.items():
            bird_name = bird_data['save_name']
            count = self.stats['per_bird'].get(bird_name, 0)
            status = "✓ 完成" if count >= 350 else f"⚠ 不足 ({count}/350)"
            print(f"  {bird_name:10} : {count:3d} 张  {status}")

        print("\n存储位置：")
        print(f"  图片目录: {os.path.abspath(self.base_dir)}")
        print(f"  日志文件: {os.path.abspath(os.path.join(self.base_dir, 'logs'))}")

        if self.stats['errors']:
            print(f"\n错误数量: {len(self.stats['errors'])}")
            print("前5个错误：")
            for i, error in enumerate(self.stats['errors'][:5]):
                print(f"  {i + 1}. {error}")

        print("=" * 80)


def get_api_keys():
    """获取API密钥"""
    config_file = "api_keys.json"

    # 尝试从配置文件读取
    if os.path.exists(config_file):
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            unsplash_key = config.get('unsplash_api_key')
            pexels_key = config.get('pexels_api_key')

            if unsplash_key and pexels_key:
                print(f"从配置文件读取API密钥")
                return unsplash_key, pexels_key
        except:
            pass

    # 从环境变量读取
    unsplash_key = os.environ.get('UNSPLASH_API_KEY')
    pexels_key = os.environ.get('PEXELS_API_KEY')

    if unsplash_key and pexels_key:
        print(f"从环境变量读取API密钥")
        return unsplash_key, pexels_key

    # 手动输入
    print("\n" + "=" * 50)
    print("API密钥配置")
    print("=" * 50)

    if not unsplash_key:
        unsplash_key = input("请输入Unsplash API密钥: ").strip()
        if not unsplash_key:
            print("未提供Unsplash API密钥，部分功能将不可用")

    if not pexels_key:
        pexels_key = input("请输入Pexels API密钥: ").strip()
        if not pexels_key:
            print("未提供Pexels API密钥，部分功能将不可用")

    # 询问是否保存
    if unsplash_key or pexels_key:
        save = input("\n是否保存API密钥到配置文件？(y/n): ").strip().lower()
        if save == 'y':
            with open(config_file, 'w') as f:
                json.dump({
                    'unsplash_api_key': unsplash_key,
                    'pexels_api_key': pexels_key
                }, f, indent=2)
            print(f"API密钥已保存到 {config_file}")

    return unsplash_key, pexels_key


if __name__ == "__main__":
    print("鸟类图片下载器")
    print("=" * 50)
    print("特别注意：")
    print("- 白头鹎 将使用英文名称 'chinese bulbul' 搜索")
    print("- 但保存的文件名仍为 '白头鹎'")
    print("=" * 50)

    unsplash_key, pexels_key = get_api_keys()

    if not unsplash_key and not pexels_key:
        print("错误：至少需要一个API密钥")
        exit(1)

    try:
        crawler = APIBirdCrawler(
            unsplash_key=unsplash_key,
            pexels_key=pexels_key
        )
        crawler.run()

    except KeyboardInterrupt:
        print("\n\n用户中断下载")
    except Exception as e:
        print(f"\n程序发生错误: {e}")
        import traceback

        traceback.print_exc()