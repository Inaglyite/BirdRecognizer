import requests
import os
import time
import re
import json
import hashlib
from urllib.parse import quote, urlencode, unquote
from datetime import datetime
import logging
from typing import List, Optional, Tuple
import random


class BaiduBirdCrawler:
    def __init__(self):
        """初始化百度图片爬虫"""
        # 搜索关键词（可以尝试不同组合）
        self.search_keywords = [
            "白头鹎",  # 标准名称
            "白头鹎 鸟类",  # 增加限定词
            "白头鹎 鸟",  # 简单搜索
            "白头翁",  # 俗称
            "白头翁 鸟",  # 俗称+限定
            "chinese bulbul",  # 英文名
            "白头鹎 高清",  # 高清图片
            "白头鹎 摄影",  # 摄影作品
            "白头鹎 野外"  # 野外拍摄
        ]

        # 设置存储目录
        self.base_dir = "bird_images_150/白头鹎"
        os.makedirs(self.base_dir, exist_ok=True)

        # 设置请求头
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'zh-CN,zh;q=0.9,en;q=0.8',
            'Accept-Encoding': 'gzip, deflate, br',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Sec-Fetch-Dest': 'document',
            'Sec-Fetch-Mode': 'navigate',
            'Sec-Fetch-Site': 'same-origin',
            'Cache-Control': 'max-age=0',
            'Referer': 'https://image.baidu.com/'
        }

        # 设置日志
        self.setup_logging()

        # 统计信息
        self.stats = {
            'total_downloaded': 0,
            'keywords_used': {},
            'failed_urls': [],
            'start_time': time.time()
        }

        # 已下载图片的MD5集合（用于去重）
        self.downloaded_md5 = set()
        self.load_existing_md5()

    def setup_logging(self):
        """设置日志系统"""
        log_dir = os.path.join(self.base_dir, "logs")
        os.makedirs(log_dir, exist_ok=True)

        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(
                    os.path.join(log_dir, f"baidu_crawl_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)

    def load_existing_md5(self):
        """加载已有图片的MD5值（去重）"""
        for filename in os.listdir(self.base_dir):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                try:
                    filepath = os.path.join(self.base_dir, filename)
                    with open(filepath, 'rb') as f:
                        file_hash = hashlib.md5(f.read()).hexdigest()
                        self.downloaded_md5.add(file_hash)
                except:
                    continue

    def get_image_md5(self, image_data: bytes) -> str:
        """计算图片的MD5值"""
        return hashlib.md5(image_data).hexdigest()

    def search_baidu_images(self, keyword: str, page: int = 0, per_page: int = 30) -> List[str]:
        """
        搜索百度图片
        """
        image_urls = []

        try:
            # 百度图片搜索URL
            base_url = "https://image.baidu.com/search/acjson"

            params = {
                'tn': 'resultjson_com',
                'logid': str(int(time.time() * 1000)),
                'ipn': 'rj',
                'ct': 201326592,
                'is': '',
                'fp': 'result',
                'fr': '',
                'word': keyword,
                'queryWord': keyword,
                'cl': 2,
                'lm': -1,
                'ie': 'utf-8',
                'oe': 'utf-8',
                'adpicid': '',
                'st': -1,
                'z': '',
                'ic': '',
                'hd': '',
                'latest': '',
                'copyright': '',
                's': '',
                'se': '',
                'tab': '',
                'width': '',
                'height': '',
                'face': 0,
                'istype': 2,
                'qc': '',
                'nc': 1,
                'expermode': '',
                'nojc': '',
                'isAsync': '',
                'pn': page * per_page,  # 起始位置
                'rn': per_page,  # 每页数量
                'gsm': hex(page * per_page)[2:],
                str(int(time.time() * 1000)): ''
            }

            # 添加随机延迟
            time.sleep(random.uniform(1, 2))

            response = requests.get(
                base_url,
                params=params,
                headers=self.headers,
                timeout=15
            )

            if response.status_code != 200:
                self.logger.error(f"搜索失败: {keyword} - 状态码: {response.status_code}")
                return []

            # 尝试解析JSON
            try:
                data = response.json()
            except:
                # 如果不是标准JSON，尝试提取数据
                text = response.text
                self.logger.warning(f"非标准JSON响应，尝试解析: {keyword}")
                data = self.parse_baidu_response(text)

            # 提取图片URL
            if data and 'data' in data:
                for item in data['data']:
                    if item and 'thumbURL' in item:
                        img_url = item['thumbURL']
                        if img_url and img_url.startswith('http'):
                            # 尝试获取高清URL
                            high_res_url = item.get('middleURL') or item.get('hoverURL') or img_url
                            image_urls.append(high_res_url)

            self.logger.info(f"搜索 '{keyword}' 第{page + 1}页，找到 {len(image_urls)} 张图片")

        except Exception as e:
            self.logger.error(f"搜索异常: {keyword} - {str(e)}")

        return image_urls

    def parse_baidu_response(self, text: str) -> dict:
        """解析百度非标准JSON响应"""
        try:
            # 尝试提取JSON部分
            json_start = text.find('{')
            json_end = text.rfind('}') + 1
            if json_start >= 0 and json_end > json_start:
                json_str = text[json_start:json_end]
                return json.loads(json_str)
        except:
            pass

        # 尝试正则匹配
        image_urls = re.findall(r'"thumbURL":"(.*?)"', text)
        if image_urls:
            return {'data': [{'thumbURL': url} for url in image_urls]}

        return {}

    def download_image(self, img_url: str, keyword: str, index: int) -> bool:
        """
        下载单张图片
        """
        try:
            # 设置图片请求头
            img_headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
                'Referer': 'https://image.baidu.com/',
                'Accept': 'image/webp,image/apng,image/*,*/*;q=0.8'
            }

            # 下载图片
            response = requests.get(img_url, headers=img_headers, timeout=20, stream=True)
            response.raise_for_status()

            # 获取图片数据
            image_data = b''
            for chunk in response.iter_content(chunk_size=8192):
                image_data += chunk

            # 检查图片大小（至少10KB）
            if len(image_data) < 10 * 1024:
                self.logger.warning(f"图片太小: {len(image_data)} bytes")
                return False

            # 检查图片格式
            if not self.is_valid_image(image_data):
                self.logger.warning("无效图片格式")
                return False

            # 计算MD5去重
            image_md5 = self.get_image_md5(image_data)
            if image_md5 in self.downloaded_md5:
                self.logger.info(f"重复图片，跳过")
                return False

            # 生成文件名
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            safe_keyword = re.sub(r'[\\/*?:"<>|]', '_', keyword)
            filename = f"白头鹎_{safe_keyword}_{index:04d}_{timestamp}.jpg"
            filepath = os.path.join(self.base_dir, filename)

            # 保存图片
            with open(filepath, 'wb') as f:
                f.write(image_data)

            # 更新统计
            self.downloaded_md5.add(image_md5)
            self.stats['total_downloaded'] += 1
            self.stats['keywords_used'][keyword] = self.stats['keywords_used'].get(keyword, 0) + 1

            file_size = len(image_data) / 1024  # KB
            self.logger.info(f"下载成功: {filename} ({file_size:.1f}KB)")

            return True

        except Exception as e:
            self.logger.error(f"下载失败 {img_url}: {str(e)}")
            self.stats['failed_urls'].append(img_url)
            return False

    def is_valid_image(self, image_data: bytes) -> bool:
        """检查是否为有效图片"""
        # 检查常见的图片文件头
        if image_data.startswith(b'\xff\xd8\xff'):  # JPEG
            return True
        elif image_data.startswith(b'\x89PNG\r\n\x1a\n'):  # PNG
            return True
        elif image_data.startswith(b'GIF8'):  # GIF
            return True
        elif image_data.startswith(b'BM'):  # BMP
            return True
        elif image_data.startswith(b'RIFF') and image_data[8:12] == b'WEBP':  # WEBP
            return True
        return False

    def crawl_with_keyword(self, keyword: str, target_count: int = 30) -> int:
        """
        使用特定关键词爬取图片
        """
        self.logger.info(f"\n开始使用关键词爬取: '{keyword}'")
        self.logger.info(f"目标数量: {target_count}张")

        downloaded = 0
        page = 0
        max_pages = 10  # 最大翻页数

        # 先检查已有图片
        existing_count = len([f for f in os.listdir(self.base_dir)
                              if f.endswith(('.jpg', '.jpeg', '.png')) and keyword in f])

        if existing_count >= target_count:
            self.logger.info(f"已有 {existing_count} 张图片，跳过此关键词")
            return 0

        while downloaded < target_count and page < max_pages:
            try:
                # 搜索图片
                self.logger.info(f"搜索第 {page + 1} 页...")
                image_urls = self.search_baidu_images(keyword, page, per_page=30)

                if not image_urls:
                    self.logger.warning(f"第 {page + 1} 页没有找到图片")
                    break

                # 下载图片
                for i, img_url in enumerate(image_urls):
                    if downloaded >= target_count:
                        break

                    # 下载图片
                    success = self.download_image(img_url, keyword, downloaded + existing_count + 1)

                    if success:
                        downloaded += 1
                        self.logger.info(f"进度: {downloaded}/{target_count}")

                    # 随机延迟，避免被封
                    time.sleep(random.uniform(0.5, 1.5))

                page += 1

                # 页面间延迟
                time.sleep(random.uniform(2, 4))

            except Exception as e:
                self.logger.error(f"爬取异常: {str(e)}")
                break

        self.logger.info(f"关键词 '{keyword}' 完成: {downloaded}/{target_count}张")
        return downloaded

    def smart_crawl_strategy(self, total_target: int = 150) -> int:
        """
        智能爬取策略：使用多个关键词，达到目标自动停止
        """
        self.logger.info(f"\n{'=' * 60}")
        self.logger.info("开始智能爬取白头鹎图片")
        self.logger.info(f"总目标: {total_target}张")
        self.logger.info(f"关键词列表: {self.search_keywords}")
        self.logger.info(f"{'=' * 60}")

        # 先统计已有图片
        existing_count = len([f for f in os.listdir(self.base_dir)
                              if f.endswith(('.jpg', '.jpeg', '.png'))])

        if existing_count >= total_target:
            self.logger.info(f"已有 {existing_count} 张图片，已达到目标")
            return existing_count

        self.logger.info(f"当前已有 {existing_count} 张，还需 {total_target - existing_count} 张")

        # 智能分配每个关键词的目标数量
        keywords_count = len(self.search_keywords)
        base_per_keyword = max(20, (total_target - existing_count) // keywords_count)

        total_downloaded = 0

        for keyword in self.search_keywords:
            # 检查是否已达到总目标
            current_total = existing_count + total_downloaded
            if current_total >= total_target:
                self.logger.info(f"已达到总目标 {total_target} 张，停止爬取")
                break

            # 计算这个关键词还需要下载多少
            needed = min(base_per_keyword, total_target - current_total)

            if needed > 0:
                downloaded = self.crawl_with_keyword(keyword, needed)
                total_downloaded += downloaded

                # 关键词间延迟
                time.sleep(random.uniform(3, 5))

        # 如果还不够，尝试第二轮
        final_count = existing_count + total_downloaded
        if final_count < total_target:
            self.logger.info(f"第一轮后共 {final_count} 张，还差 {total_target - final_count} 张")
            self.logger.info("开始第二轮爬取...")

            # 第二轮使用效果好的关键词
            effective_keywords = sorted(
                self.stats['keywords_used'].items(),
                key=lambda x: x[1],
                reverse=True
            )[:3]  # 取效果最好的3个关键词

            for keyword, count in effective_keywords:
                needed = total_target - final_count
                if needed <= 0:
                    break

                downloaded = self.crawl_with_keyword(keyword, min(needed, 30))
                total_downloaded += downloaded
                final_count += downloaded

                time.sleep(random.uniform(3, 5))

        return existing_count + total_downloaded

    def verify_images(self) -> Tuple[int, List[str]]:
        """
        验证下载的图片，删除无效图片
        """
        valid_count = 0
        invalid_files = []

        self.logger.info(f"\n开始验证图片质量...")

        for filename in os.listdir(self.base_dir):
            if filename.endswith(('.jpg', '.jpeg', '.png')):
                filepath = os.path.join(self.base_dir, filename)

                try:
                    with open(filepath, 'rb') as f:
                        data = f.read()

                    # 检查文件大小
                    if len(data) < 10 * 1024:  # 小于10KB
                        invalid_files.append(filename)
                        os.remove(filepath)
                        self.logger.warning(f"删除小文件: {filename} ({len(data) / 1024:.1f}KB)")
                        continue

                    # 检查图片有效性
                    if not self.is_valid_image(data):
                        invalid_files.append(filename)
                        os.remove(filepath)
                        self.logger.warning(f"删除无效图片: {filename}")
                        continue

                    valid_count += 1

                except Exception as e:
                    self.logger.error(f"验证失败 {filename}: {str(e)}")

        return valid_count, invalid_files

    def run(self, target_count: int = 150):
        """
        运行爬虫
        """
        print("\n" + "=" * 60)
        print("百度图片爬虫 - 白头鹎专版")
        print("=" * 60)
        print(f"目标数量: {target_count}张")
        print(f"搜索关键词: {self.search_keywords}")
        print(f"存储目录: {os.path.abspath(self.base_dir)}")
        print("=" * 60)

        start_time = time.time()

        try:
            # 执行爬取
            total_downloaded = self.smart_crawl_strategy(target_count)

            # 验证图片质量
            valid_count, invalid_files = self.verify_images()

            # 打印统计信息
            self.print_statistics(start_time, total_downloaded, valid_count, invalid_files)

        except KeyboardInterrupt:
            self.logger.info("用户中断爬取")
            self.print_statistics(start_time, self.stats['total_downloaded'], 0, [])

        except Exception as e:
            self.logger.error(f"爬虫异常: {str(e)}")
            import traceback
            traceback.print_exc()

    def print_statistics(self, start_time: float, total_downloaded: int, valid_count: int, invalid_files: List[str]):
        """打印统计信息"""
        elapsed = time.time() - start_time

        print("\n" + "=" * 80)
        print("爬取任务完成统计")
        print("=" * 80)

        print(f"\n📊 时间统计:")
        print(f"   总耗时: {elapsed:.1f}秒 ({elapsed / 60:.1f}分钟)")

        print(f"\n📈 下载统计:")
        print(f"   尝试下载: {total_downloaded}张")
        print(f"   有效图片: {valid_count}张")
        print(f"   无效删除: {len(invalid_files)}张")

        if self.stats['keywords_used']:
            print(f"\n🔍 关键词效果:")
            for keyword, count in sorted(self.stats['keywords_used'].items(), key=lambda x: x[1], reverse=True):
                print(f"   {keyword:20} : {count:3d}张")

        print(f"\n📁 存储信息:")
        print(f"   目录: {os.path.abspath(self.base_dir)}")
        print(f"   图片: {valid_count}张")

        if invalid_files:
            print(f"\n🗑️  删除的无效文件:")
            for i, filename in enumerate(invalid_files[:10]):  # 最多显示10个
                print(f"   {i + 1}. {filename}")
            if len(invalid_files) > 10:
                print(f"   ... 还有{len(invalid_files) - 10}个")

        if self.stats['failed_urls']:
            print(f"\n❌ 失败的URL: {len(self.stats['failed_urls'])}个")

        print(f"\n💡 建议:")
        if valid_count < 150:
            print(f"   当前只有 {valid_count} 张有效图片，建议:")
            print("   1. 重新运行程序继续下载")
            print("   2. 添加更多搜索关键词")
            print("   3. 增加爬取页数")
        else:
            print("   ✅ 目标完成！可以开始使用图片")

        print("=" * 80)


# 备用方法：使用Selenium模拟浏览器（如果上面方法失效）
class BaiduSeleniumCrawler:
    """使用Selenium模拟浏览器爬取（备用方案）"""

    def __init__(self):
        from selenium import webdriver
        from selenium.webdriver.common.by import By
        from selenium.webdriver.support.ui import WebDriverWait
        from selenium.webdriver.support import expected_conditions as EC

        self.driver = None
        self.setup_driver()

    def setup_driver(self):
        """设置Selenium驱动"""
        try:
            from selenium import webdriver
            from selenium.webdriver.chrome.options import Options

            options = Options()
            options.add_argument('--headless')  # 无头模式
            options.add_argument('--no-sandbox')
            options.add_argument('--disable-dev-shm-usage')
            options.add_argument('--disable-gpu')
            options.add_argument('--window-size=1920,1080')
            options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36')

            self.driver = webdriver.Chrome(options=options)

        except Exception as e:
            print(f"Selenium初始化失败: {e}")
            print("请安装: pip install selenium webdriver-manager")

    def crawl_with_selenium(self, keyword: str, count: int = 30):
        """使用Selenium爬取"""
        if not self.driver:
            return []

        # 这里可以添加Selenium的具体实现
        pass


# 使用示例
if __name__ == "__main__":
    print("百度图片爬虫启动中...")
    print("注意：")
    print("1. 本爬虫专门用于爬取白头鹎图片")
    print("2. 会自动去重和验证图片质量")
    print("3. 会使用多个关键词组合搜索")
    print("4. 达到目标数量会自动停止")
    print("=" * 60)

    # 创建爬虫
    crawler = BaiduBirdCrawler()

    # 设置目标数量
    target = 200

    # 运行爬虫
    crawler.run(target)

    # 可选：询问是否继续
    while True:
        current_count = len([f for f in os.listdir(crawler.base_dir)
                             if f.endswith(('.jpg', '.jpeg', '.png'))])

        if current_count >= target:
            print(f"\n已达到目标 {current_count} 张图片！")
            break

        print(f"\n当前有 {current_count} 张，还差 {target - current_count} 张")
        choice = input("是否继续爬取？(y/n): ").lower()

        if choice == 'y':
            crawler.run(target - current_count)
        else:
            break