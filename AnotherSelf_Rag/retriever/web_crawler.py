"""
AnotherSelf_Rag - Web Crawler & Scraper
비동기 크롤링 & 스크래핑 라이브러리
기능: 비동기 처리, CSS/XPath 셀렉터, 다양한 포맷 저장
"""

import asyncio
import aiohttp
import json
import csv
import sqlite3
from pathlib import Path
from typing import List, Dict, Any, Optional, Callable
from urllib.parse import urljoin, urlparse
from dataclasses import dataclass, field, asdict
from bs4 import BeautifulSoup
from lxml import etree
import time


@dataclass
class ScrapeRule:
    """스크래핑 규칙 정의"""
    name: str
    selector: str
    selector_type: str = "css"  # "css" or "xpath"
    attribute: Optional[str] = None  # None이면 텍스트 추출, 아니면 해당 속성
    multiple: bool = False  # True면 모든 매칭 요소, False면 첫 번째만
    transform: Optional[Callable] = None  # 후처리 함수


@dataclass
class CrawlConfig:
    """크롤러 설정"""
    max_pages: int = 50
    max_concurrent: int = 10  # 동시 요청 수
    delay: float = 0.5  # 요청 간 딜레이 (초)
    timeout: int = 30
    same_domain_only: bool = True
    user_agent: str = "AnotherSelf_Rag/1.0"
    allowed_patterns: List[str] = field(default_factory=list)  # URL 패턴 필터
    headers: Dict[str, str] = field(default_factory=dict)


@dataclass
class PageData:
    """페이지 데이터"""
    url: str
    status: int
    crawled_at: str
    data: Dict[str, Any] = field(default_factory=dict)


class AsyncCrawlScraper:
    """비동기 크롤러 & 스크래퍼"""

    def __init__(self, base_url: str, config: Optional[CrawlConfig] = None):
        self.base_url = base_url
        self.domain = urlparse(base_url).netloc
        self.config = config or CrawlConfig()

        self.visited: set = set()
        self.to_visit: asyncio.Queue = asyncio.Queue()
        self.results: List[PageData] = []
        self.scrape_rules: List[ScrapeRule] = []

        # 세마포어로 동시 요청 수 제한
        self.semaphore = asyncio.Semaphore(self.config.max_concurrent)

    def add_rule(self, name: str, selector: str,
                 selector_type: str = "css",
                 attribute: Optional[str] = None,
                 multiple: bool = False,
                 transform: Optional[Callable] = None) -> 'AsyncCrawlScraper':
        """스크래핑 규칙 추가 (메서드 체이닝 지원)"""
        rule = ScrapeRule(
            name=name,
            selector=selector,
            selector_type=selector_type,
            attribute=attribute,
            multiple=multiple,
            transform=transform
        )
        self.scrape_rules.append(rule)
        return self

    def add_rules(self, rules: List[Dict]) -> 'AsyncCrawlScraper':
        """여러 규칙 한번에 추가"""
        for rule in rules:
            self.add_rule(**rule)
        return self

    async def _fetch(self, session: aiohttp.ClientSession, url: str) -> tuple:
        """페이지 가져오기 (비동기)"""
        async with self.semaphore:
            try:
                headers = {"User-Agent": self.config.user_agent, **self.config.headers}
                async with session.get(url, timeout=self.config.timeout, headers=headers) as response:
                    html = await response.text()
                    await asyncio.sleep(self.config.delay)  # 딜레이
                    return html, response.status
            except Exception as e:
                print(f"Error [{url}]: {e}")
                return None, 0

    def _extract_by_css(self, soup: BeautifulSoup, rule: ScrapeRule) -> Any:
        """CSS 셀렉터로 추출"""
        elements = soup.select(rule.selector)

        if not elements:
            return [] if rule.multiple else None

        def get_value(el):
            if rule.attribute:
                return el.get(rule.attribute)
            return el.get_text(strip=True)

        if rule.multiple:
            values = [get_value(el) for el in elements]
        else:
            values = get_value(elements[0])

        if rule.transform:
            if rule.multiple:
                values = [rule.transform(v) for v in values]
            else:
                values = rule.transform(values)

        return values

    def _extract_by_xpath(self, html: str, rule: ScrapeRule) -> Any:
        """XPath로 추출"""
        tree = etree.HTML(html)
        elements = tree.xpath(rule.selector)

        if not elements:
            return [] if rule.multiple else None

        def get_value(el):
            if isinstance(el, str):
                return el.strip()
            if rule.attribute:
                return el.get(rule.attribute)
            return el.text.strip() if el.text else ""

        if rule.multiple:
            values = [get_value(el) for el in elements]
        else:
            values = get_value(elements[0])

        if rule.transform:
            if rule.multiple:
                values = [rule.transform(v) for v in values]
            else:
                values = rule.transform(values)

        return values

    def _scrape(self, html: str, url: str) -> Dict[str, Any]:
        """규칙에 따라 데이터 스크래핑"""
        soup = BeautifulSoup(html, 'html.parser')
        data = {}

        for rule in self.scrape_rules:
            if rule.selector_type == "css":
                data[rule.name] = self._extract_by_css(soup, rule)
            elif rule.selector_type == "xpath":
                data[rule.name] = self._extract_by_xpath(html, rule)

        return data

    def _extract_links(self, html: str, current_url: str) -> List[str]:
        """페이지에서 링크 추출"""
        soup = BeautifulSoup(html, 'html.parser')
        links = []

        for link in soup.find_all('a', href=True):
            full_url = urljoin(current_url, link['href'])
            parsed = urlparse(full_url)

            # 같은 도메인 체크
            if self.config.same_domain_only and parsed.netloc != self.domain:
                continue

            # URL 패턴 필터
            if self.config.allowed_patterns:
                if not any(p in full_url for p in self.config.allowed_patterns):
                    continue

            # 중복 및 앵커 제거
            clean_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            if clean_url not in self.visited:
                links.append(clean_url)

        return links

    async def _process_page(self, session: aiohttp.ClientSession, url: str):
        """단일 페이지 처리"""
        if url in self.visited or len(self.visited) >= self.config.max_pages:
            return

        self.visited.add(url)
        print(f"Crawling: {url} ({len(self.visited)}/{self.config.max_pages})")

        html, status = await self._fetch(session, url)
        if not html:
            return

        # 스크래핑
        scraped_data = self._scrape(html, url)

        page_data = PageData(
            url=url,
            status=status,
            crawled_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            data=scraped_data
        )
        self.results.append(page_data)

        # 링크 추출 및 큐에 추가
        for link in self._extract_links(html, url):
            if link not in self.visited:
                await self.to_visit.put(link)

    async def _worker(self, session: aiohttp.ClientSession):
        """작업자 코루틴"""
        while True:
            try:
                url = await asyncio.wait_for(self.to_visit.get(), timeout=3)
                await self._process_page(session, url)
                self.to_visit.task_done()
            except asyncio.TimeoutError:
                break

    async def crawl(self) -> List[PageData]:
        """크롤링 실행 (비동기)"""
        await self.to_visit.put(self.base_url)

        connector = aiohttp.TCPConnector(limit=self.config.max_concurrent)
        async with aiohttp.ClientSession(connector=connector) as session:
            workers = [
                asyncio.create_task(self._worker(session))
                for _ in range(self.config.max_concurrent)
            ]
            await asyncio.gather(*workers)

        print(f"Completed: {len(self.results)} pages crawled")
        return self.results

    def run(self) -> List[PageData]:
        """동기식 실행 (편의 메서드)"""
        return asyncio.run(self.crawl())


class DataSaver:
    """데이터 저장 클래스"""

    @staticmethod
    def to_json(data: List[PageData], filepath: str, indent: int = 2):
        """JSON 파일로 저장"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        serializable = [asdict(item) for item in data]
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, ensure_ascii=False, indent=indent)
        print(f"Saved to JSON: {filepath}")

    @staticmethod
    def to_csv(data: List[PageData], filepath: str, flatten: bool = True):
        """CSV 파일로 저장"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        if not data:
            print("No data to save.")
            return

        # 필드 추출
        if flatten:
            # data 딕셔너리를 펼쳐서 저장
            rows = []
            all_keys = set(['url', 'status', 'crawled_at'])

            for item in data:
                row = {'url': item.url, 'status': item.status, 'crawled_at': item.crawled_at}
                for key, value in item.data.items():
                    all_keys.add(key)
                    # 리스트는 문자열로 변환
                    if isinstance(value, list):
                        row[key] = ' | '.join(str(v) for v in value)
                    else:
                        row[key] = value
                rows.append(row)

            fieldnames = ['url', 'status', 'crawled_at'] + sorted(all_keys - {'url', 'status', 'crawled_at'})
        else:
            rows = [asdict(item) for item in data]
            fieldnames = ['url', 'status', 'crawled_at', 'data']

        with open(filepath, 'w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"Saved to CSV: {filepath}")

    @staticmethod
    def to_sqlite(data: List[PageData], filepath: str, table_name: str = "scraped_data"):
        """SQLite 데이터베이스로 저장"""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        conn = sqlite3.connect(filepath)
        cursor = conn.cursor()

        # 테이블 생성
        cursor.execute(f'''
            CREATE TABLE IF NOT EXISTS {table_name} (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                url TEXT,
                status INTEGER,
                crawled_at TEXT,
                data JSON
            )
        ''')

        # 데이터 삽입
        for item in data:
            cursor.execute(f'''
                INSERT INTO {table_name} (url, status, crawled_at, data)
                VALUES (?, ?, ?, ?)
            ''', (item.url, item.status, item.crawled_at, json.dumps(item.data, ensure_ascii=False)))

        conn.commit()
        conn.close()
        print(f"Saved to SQLite: {filepath} (table: {table_name})")


def quick_scrape(url: str, rules: List[Dict], save_to: Optional[str] = None) -> List[PageData]:
    """빠른 단일 페이지 스크래핑"""
    config = CrawlConfig(max_pages=1)
    crawler = AsyncCrawlScraper(url, config)
    crawler.add_rules(rules)
    results = crawler.run()

    if save_to:
        ext = Path(save_to).suffix.lower()
        if ext == '.json':
            DataSaver.to_json(results, save_to)
        elif ext == '.csv':
            DataSaver.to_csv(results, save_to)
        elif ext in ['.db', '.sqlite']:
            DataSaver.to_sqlite(results, save_to)

    return results
