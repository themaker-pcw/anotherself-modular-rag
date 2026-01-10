"""
AnotherSelf_Rag - Structure Loader
PP-Structure 기반 문서 레이아웃 복원 로더 (GPU 가속)

Author: Another Self
Project: AnotherSelf_Rag
"""

# langchain 호환성 패치 (paddlex에서 구버전 langchain 모듈을 참조하는 문제 해결)
import sys
import types


def _setup_langchain_compat():
    """langchain 호환성 레이어 설정 (lazy loading)"""
    try:
        from langchain_core.documents import Document

        # langchain.docstore 모듈 생성
        docstore_module = types.ModuleType("langchain.docstore")
        docstore_document_module = types.ModuleType("langchain.docstore.document")
        docstore_document_module.Document = Document
        docstore_module.document = docstore_document_module
        sys.modules["langchain.docstore"] = docstore_module
        sys.modules["langchain.docstore.document"] = docstore_document_module

        # langchain.text_splitter 모듈 - lazy loading으로 처리
        class LazyTextSplitterModule(types.ModuleType):
            def __getattr__(self, name):
                if name == "RecursiveCharacterTextSplitter":
                    from langchain_text_splitters import RecursiveCharacterTextSplitter

                    return RecursiveCharacterTextSplitter
                raise AttributeError(f"module has no attribute '{name}'")

        text_splitter_module = LazyTextSplitterModule("langchain.text_splitter")
        sys.modules["langchain.text_splitter"] = text_splitter_module
    except ImportError:
        pass


_setup_langchain_compat()

import fitz  # PyMuPDF
from pathlib import Path
from typing import Iterator, List, Optional, Callable, Literal, Union
from dataclasses import dataclass, field
import numpy as np
from PIL import Image
import io
import time
import os


@dataclass
class LayoutElement:
    """레이아웃 요소"""

    type: str  # text, title, table, figure, list, header, footer, reference
    bbox: List[float]  # [x1, y1, x2, y2]
    text: str = ""
    confidence: float = 0.0
    table_html: str = ""  # 표인 경우 HTML
    image_path: str = ""  # 이미지인 경우 경로


@dataclass
class StructuredPage:
    """구조화된 페이지 결과"""

    page_num: int
    elements: List[LayoutElement] = field(default_factory=list)
    text: str = ""  # 읽기 순서대로 정렬된 텍스트
    source: str = ""
    process_time: float = 0.0


@dataclass
class RecoveredDocument:
    """복원된 문서"""

    pages: List[StructuredPage]
    source: str
    total_time: float
    output_path: str = ""
    output_format: str = ""  # docx, pdf


class AnotherStructureLoader:
    """
    PP-Structure 기반 문서 구조 분석 및 복원 로더 (GPU 가속)

    Features:
        - 레이아웃 분석 (텍스트, 표, 그림, 제목 등)
        - 표 구조 인식 및 HTML 변환
        - 읽기 순서 정렬
        - Word/Excel 문서로 복원

    Example:
        loader = AnotherStructureLoader("교재.pdf")
        result = loader.load()

        # Word 문서로 복원
        loader = AnotherStructureLoader("교재.pdf", recovery=True)
        result = loader.load(output_dir="./output", output_format="docx")

        # PDF 문서로 복원
        result = loader.load(output_dir="./output", output_format="pdf")
    """

    QUALITY_PRESETS = {
        "fast": {"dpi": 150, "det_limit": 640},
        "balanced": {"dpi": 200, "det_limit": 960},
        "accurate": {"dpi": 300, "det_limit": 1280},
    }

    def __init__(
        self,
        file_path: str,
        lang: str = "korean",
        dpi: int = None,
        quality_mode: str = "balanced",
        recovery: bool = False,
        table_recognition: bool = True,
        layout_analysis: bool = True,
        return_ocr_result_in_table: bool = True,
    ):
        """
        Args:
            file_path: PDF 파일 경로
            lang: OCR 언어 (korean, en, ch 등)
            dpi: 이미지 해상도 (None이면 quality_mode에 따라 결정)
            quality_mode: 품질 모드 (fast, balanced, accurate)
            recovery: 문서 복원 모드 (True면 Word 문서로 복원)
            table_recognition: 표 인식 활성화
            layout_analysis: 레이아웃 분석 활성화
            return_ocr_result_in_table: 표 내 OCR 결과 포함
        """
        self.file_path = Path(file_path)
        self.lang = lang
        self.recovery = recovery
        self.table_recognition = table_recognition
        self.layout_analysis = layout_analysis
        self.return_ocr_result_in_table = return_ocr_result_in_table
        self._engine = None
        self._is_v3 = False  # PPStructureV3 여부
        self._use_fallback = False  # 엔진 초기화 실패 시 일반 OCR 사용

        preset = self.QUALITY_PRESETS.get(
            quality_mode, self.QUALITY_PRESETS["balanced"]
        )
        self.dpi = dpi or preset["dpi"]
        self.det_limit_side_len = preset["det_limit"]

        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {file_path}")

    @property
    def engine(self):
        """PP-Structure 엔진 (Lazy Loading)"""
        if self._engine is None:
            # PPStructureV3 (최신 버전) 시도
            try:
                from paddleocr import PPStructureV3

                print("🚀 PPStructureV3 엔진을 초기화합니다...")
                self._engine = PPStructureV3(lang=self.lang)
                self._is_v3 = True
                print("✅ PPStructureV3 엔진 초기화 완료")
            except Exception as e:
                print(f"⚠️ PPStructureV3 초기화 실패: {e}")
                # Fallback: AnotherPDFLoader (일반 OCR)
                print("⚠️ 일반 OCR 모드로 전환합니다...")
                self._use_fallback = True
                from .pdf_loader import AnotherPDFLoader

                self._engine = AnotherPDFLoader(
                    str(self.file_path), lang=self.lang, dpi=self.dpi
                )

        return self._engine

    def _run_engine(self, img_array: np.ndarray):
        """엔진 실행 (V3와 구버전 호환)"""
        engine = self.engine

        if self._use_fallback:
            # 일반 OCR 엔진 사용
            return engine._ocr_image(img_array)

        if self._is_v3:
            # PPStructureV3는 predict 메서드 사용
            result = list(engine.predict(img_array))
            return result
        else:
            # 구버전은 직접 호출
            return engine(img_array)

    def _page_to_image(self, page: fitz.Page) -> np.ndarray:
        """PDF 페이지를 이미지로 변환"""
        pix = page.get_pixmap(dpi=self.dpi)
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        if img.mode == "RGBA":
            img = img.convert("RGB")

        return np.array(img)

    def _parse_structure_result(self, result: Union[List, dict]) -> tuple:
        """PP-Structure 결과 파싱 (V3와 구버전 호환)"""
        elements = []
        full_text = ""

        if not result:
            return elements, full_text

        # Fallback 모드 결과 (dict)
        if self._use_fallback and isinstance(result, dict):
            full_text = result.get("text", "")
            bboxes = result.get("bboxes", [])

            for item in bboxes:
                element = LayoutElement(
                    type="text",
                    bbox=item.get("bbox", []),
                    text=item.get("text", ""),
                    confidence=item.get("confidence", 0.0),
                    table_html="",
                    image_path="",
                )
                elements.append(element)
            return elements, full_text

        # PPStructureV3 결과 (LayoutParsingResultV2)
        if self._is_v3 and len(result) > 0:
            r = result[0]

            # markdown_texts에서 전체 텍스트 추출
            if hasattr(r, "markdown"):
                md = r.markdown
                if isinstance(md, dict):
                    full_text = md.get("markdown_texts", "")
                elif isinstance(md, str):
                    full_text = md

            # parsing_res_list에서 요소 추출
            if hasattr(r, "get") and r.get("parsing_res_list"):
                for item in r["parsing_res_list"]:
                    elem_type = (
                        getattr(item, "label", "text")
                        if hasattr(item, "label")
                        else "text"
                    )
                    bbox = getattr(item, "bbox", []) if hasattr(item, "bbox") else []
                    text = getattr(item, "text", "") if hasattr(item, "text") else ""

                    # LayoutBlock에서 텍스트 추출 시도
                    if not text and hasattr(item, "content"):
                        text = str(item.content) if item.content else ""

                    element = LayoutElement(
                        type=elem_type,
                        bbox=list(bbox) if bbox is not None else [],
                        text=text,
                        confidence=(
                            getattr(item, "score", 0.0)
                            if hasattr(item, "score")
                            else 0.0
                        ),
                        table_html="",
                        image_path="",
                    )
                    elements.append(element)

            return elements, full_text

        # 구버전 PPStructure 결과
        for item in result:
            if isinstance(item, dict):
                elem_type = item.get("type", "text")
                bbox = item.get("bbox", [])

                # 텍스트 추출
                text = ""
                table_html = ""
                if "res" in item:
                    res = item["res"]
                    if isinstance(res, dict):
                        # 표인 경우
                        text = res.get("text", "")
                        table_html = res.get("html", "")
                    elif isinstance(res, list):
                        # OCR 결과 리스트
                        texts = []
                        for line in res:
                            if isinstance(line, dict):
                                texts.append(line.get("text", ""))
                            elif isinstance(line, (list, tuple)) and len(line) >= 2:
                                if isinstance(line[1], (list, tuple)):
                                    texts.append(str(line[1][0]))
                                else:
                                    texts.append(str(line[1]))
                        text = "\n".join(texts)
                    else:
                        text = str(res)

                element = LayoutElement(
                    type=elem_type,
                    bbox=bbox,
                    text=text,
                    confidence=item.get("score", 0.0),
                    table_html=table_html if elem_type == "table" else "",
                    image_path=item.get("img_path", ""),
                )
                elements.append(element)

        return elements, full_text

    def _sort_elements_by_reading_order(
        self, elements: List[LayoutElement]
    ) -> List[LayoutElement]:
        """읽기 순서대로 요소 정렬 (위에서 아래, 왼쪽에서 오른쪽)"""
        if not elements:
            return elements

        def get_sort_key(elem):
            try:
                bbox_len = len(elem.bbox) if hasattr(elem.bbox, "__len__") else 0
                if bbox_len >= 4:
                    # y1 (위쪽) 기준으로 먼저, 같으면 x1 (왼쪽) 기준
                    return (float(elem.bbox[1]), float(elem.bbox[0]))
            except (TypeError, ValueError):
                pass
            return (0, 0)

        return sorted(elements, key=get_sort_key)

    def _elements_to_text(self, elements: List[LayoutElement]) -> str:
        """요소들을 텍스트로 변환"""
        sorted_elements = self._sort_elements_by_reading_order(elements)
        texts = []

        for elem in sorted_elements:
            if elem.text:
                texts.append(elem.text)

        return "\n\n".join(texts)

    def _process_page(
        self, doc: fitz.Document, page_num: int, save_dir: Optional[str] = None
    ) -> StructuredPage:
        """단일 페이지 처리"""
        start_time = time.time()

        page = doc[page_num - 1]

        # Fallback 모드: PyMuPDF 내장 텍스트 추출 사용
        if self._use_fallback:
            # PyMuPDF로 텍스트 직접 추출
            text = page.get_text("text")

            # 텍스트 블록 정보로 LayoutElement 생성
            blocks = page.get_text("dict")["blocks"]
            elements = []

            for block in blocks:
                if block.get("type") == 0:  # 텍스트 블록
                    bbox = block.get("bbox", [])
                    block_text = ""
                    for line in block.get("lines", []):
                        for span in line.get("spans", []):
                            block_text += span.get("text", "") + " "
                        block_text += "\n"

                    if block_text.strip():
                        elements.append(
                            LayoutElement(
                                type="text",
                                bbox=list(bbox),
                                text=block_text.strip(),
                                confidence=1.0,
                                table_html="",
                                image_path="",
                            )
                        )
                elif block.get("type") == 1:  # 이미지 블록
                    bbox = block.get("bbox", [])
                    elements.append(
                        LayoutElement(
                            type="figure",
                            bbox=list(bbox),
                            text="[Image]",
                            confidence=1.0,
                            table_html="",
                            image_path="",
                        )
                    )

            process_time = time.time() - start_time

            return StructuredPage(
                page_num=page_num,
                elements=elements,
                text=text,
                source=str(self.file_path),
                process_time=process_time,
            )

        # 일반 모드: PP-Structure 분석
        img_array = self._page_to_image(page)
        result = self._run_engine(img_array)

        # 결과 파싱
        elements, full_text = self._parse_structure_result(result)

        # 텍스트: V3는 markdown에서, 구버전은 elements에서
        if full_text:
            text = full_text
        else:
            text = self._elements_to_text(elements)

        process_time = time.time() - start_time

        return StructuredPage(
            page_num=page_num,
            elements=elements,
            text=text,
            source=str(self.file_path),
            process_time=process_time,
        )

    def load(
        self,
        on_progress: Optional[Callable[[int, int], None]] = None,
        output_dir: Optional[str] = None,
        output_format: Literal["docx", "pdf"] = "docx",
    ) -> RecoveredDocument:
        """
        문서 로드 및 구조 분석

        Args:
            on_progress: 진행 콜백 함수 (current, total)
            output_dir: 복원 문서 저장 디렉토리 (recovery=True일 때)
            output_format: 출력 형식 ("docx" 또는 "pdf")

        Returns:
            RecoveredDocument: 복원된 문서 객체
        """
        pages = list(self.lazy_load(on_progress))
        total_time = sum(p.process_time for p in pages)

        output_path = ""
        if self.recovery and output_dir:
            os.makedirs(output_dir, exist_ok=True)
            if output_format == "pdf":
                output_path = self._save_to_pdf(pages, output_dir)
            else:
                output_path = self._save_to_docx(pages, output_dir)

        return RecoveredDocument(
            pages=pages,
            source=str(self.file_path),
            total_time=total_time,
            output_path=output_path,
            output_format=output_format if output_path else "",
        )

    def lazy_load(
        self,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> Iterator[StructuredPage]:
        """페이지별 지연 로드"""
        doc = fitz.open(self.file_path)
        total_pages = len(doc)

        for page_num in range(1, total_pages + 1):
            result = self._process_page(doc, page_num)
            if on_progress:
                on_progress(page_num, total_pages)
            yield result

        doc.close()

    def _save_to_docx(self, pages: List[StructuredPage], output_dir: str) -> str:
        """Word 문서로 저장"""
        try:
            from docx import Document as DocxDocument
            from docx.shared import Pt, Inches
            from docx.enum.text import WD_ALIGN_PARAGRAPH
        except ImportError:
            print("python-docx 패키지가 필요합니다: pip install python-docx")
            return ""

        doc = DocxDocument()

        for page in pages:
            # 페이지 구분선
            if page.page_num > 1:
                doc.add_page_break()

            for elem in self._sort_elements_by_reading_order(page.elements):
                if elem.type == "title":
                    heading = doc.add_heading(elem.text, level=1)
                elif elem.type == "table" and elem.table_html:
                    # 표 HTML을 파싱하여 테이블 생성
                    self._add_table_from_html(doc, elem.table_html, elem.text)
                elif elem.type == "figure":
                    # 그림 플레이스홀더
                    p = doc.add_paragraph()
                    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    run = p.add_run("[그림]")
                    run.italic = True
                else:
                    if elem.text:
                        doc.add_paragraph(elem.text)

        output_path = os.path.join(output_dir, f"{self.file_path.stem}_recovered.docx")
        doc.save(output_path)
        print(f"Word 문서 저장: {output_path}")
        return output_path

    def _add_table_from_html(self, doc, html: str, fallback_text: str) -> None:
        """HTML 표를 Word 테이블로 변환"""
        try:
            from bs4 import BeautifulSoup

            soup = BeautifulSoup(html, "html.parser")
            table_tag = soup.find("table")

            if not table_tag:
                doc.add_paragraph(f"[표]\n{fallback_text}")
                return

            rows = table_tag.find_all("tr")
            if not rows:
                doc.add_paragraph(f"[표]\n{fallback_text}")
                return

            # 최대 열 수 계산
            max_cols = 0
            for row in rows:
                cells = row.find_all(["td", "th"])
                col_count = sum(int(cell.get("colspan", 1)) for cell in cells)
                max_cols = max(max_cols, col_count)

            if max_cols == 0:
                doc.add_paragraph(f"[표]\n{fallback_text}")
                return

            # Word 테이블 생성
            table = doc.add_table(rows=len(rows), cols=max_cols)
            table.style = "Table Grid"

            for row_idx, row in enumerate(rows):
                cells = row.find_all(["td", "th"])
                col_idx = 0
                for cell in cells:
                    if col_idx >= max_cols:
                        break
                    cell_text = cell.get_text(strip=True)
                    table.rows[row_idx].cells[col_idx].text = cell_text
                    col_idx += int(cell.get("colspan", 1))

            doc.add_paragraph()  # 표 뒤 빈 줄

        except ImportError:
            doc.add_paragraph(f"[표]\n{fallback_text}")
        except Exception:
            doc.add_paragraph(f"[표]\n{fallback_text}")

    def _save_to_pdf(self, pages: List[StructuredPage], output_dir: str) -> str:
        """PDF 문서로 저장"""
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.units import mm
            from reportlab.pdfgen import canvas
            from reportlab.pdfbase import pdfmetrics
            from reportlab.pdfbase.ttfonts import TTFont
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.platypus import (
                SimpleDocTemplate,
                Paragraph,
                Spacer,
                Table,
                TableStyle,
                PageBreak,
            )
            from reportlab.lib import colors
        except ImportError:
            print("reportlab 패키지가 필요합니다: pip install reportlab")
            return ""

        output_path = os.path.join(output_dir, f"{self.file_path.stem}_recovered.pdf")

        # 한글 폰트 등록 시도
        font_name = "Helvetica"
        korean_fonts = [
            ("C:/Windows/Fonts/malgun.ttf", "MalgunGothic"),
            ("C:/Windows/Fonts/NanumGothic.ttf", "NanumGothic"),
            ("/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "NanumGothic"),
            ("/System/Library/Fonts/AppleGothic.ttf", "AppleGothic"),
        ]

        for font_path, name in korean_fonts:
            if os.path.exists(font_path):
                try:
                    pdfmetrics.registerFont(TTFont(name, font_path))
                    font_name = name
                    break
                except Exception:
                    continue

        # PDF 생성
        doc = SimpleDocTemplate(
            output_path,
            pagesize=A4,
            rightMargin=20 * mm,
            leftMargin=20 * mm,
            topMargin=20 * mm,
            bottomMargin=20 * mm,
        )

        styles = getSampleStyleSheet()

        # 커스텀 스타일
        title_style = ParagraphStyle(
            "CustomTitle",
            parent=styles["Heading1"],
            fontName=font_name,
            fontSize=16,
            spaceAfter=12,
        )

        body_style = ParagraphStyle(
            "CustomBody",
            parent=styles["Normal"],
            fontName=font_name,
            fontSize=10,
            leading=14,
            spaceAfter=8,
        )

        story = []

        for page in pages:
            if page.page_num > 1:
                story.append(PageBreak())

            for elem in self._sort_elements_by_reading_order(page.elements):
                if elem.type == "title":
                    # 특수문자 이스케이프
                    safe_text = self._escape_for_pdf(elem.text)
                    story.append(Paragraph(safe_text, title_style))
                elif elem.type == "table" and elem.table_html:
                    # 표를 reportlab Table로 변환
                    table_obj = self._create_pdf_table(
                        elem.table_html, elem.text, font_name
                    )
                    if table_obj:
                        story.append(table_obj)
                        story.append(Spacer(1, 12))
                elif elem.type == "figure":
                    story.append(Paragraph("<i>[그림]</i>", body_style))
                else:
                    if elem.text:
                        safe_text = self._escape_for_pdf(elem.text)
                        story.append(Paragraph(safe_text, body_style))

        doc.build(story)
        print(f"PDF 문서 저장: {output_path}")
        return output_path

    def _escape_for_pdf(self, text: str) -> str:
        """PDF용 특수문자 이스케이프"""
        if not text:
            return ""
        text = text.replace("&", "&amp;")
        text = text.replace("<", "&lt;")
        text = text.replace(">", "&gt;")
        return text

    def _create_pdf_table(self, html: str, fallback_text: str, font_name: str):
        """HTML 표를 reportlab Table로 변환"""
        try:
            from bs4 import BeautifulSoup
            from reportlab.platypus import Table, TableStyle
            from reportlab.lib import colors

            soup = BeautifulSoup(html, "html.parser")
            table_tag = soup.find("table")

            if not table_tag:
                return None

            rows = table_tag.find_all("tr")
            if not rows:
                return None

            data = []
            for row in rows:
                cells = row.find_all(["td", "th"])
                row_data = [cell.get_text(strip=True) for cell in cells]
                if row_data:
                    data.append(row_data)

            if not data:
                return None

            # 열 수 맞추기
            max_cols = max(len(row) for row in data)
            for row in data:
                while len(row) < max_cols:
                    row.append("")

            table = Table(data)
            table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey),
                        ("TEXTCOLOR", (0, 0), (-1, 0), colors.black),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("FONTNAME", (0, 0), (-1, -1), font_name),
                        ("FONTSIZE", (0, 0), (-1, -1), 9),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("GRID", (0, 0), (-1, -1), 0.5, colors.black),
                    ]
                )
            )
            return table

        except ImportError:
            return None
        except Exception:
            return None

    def load_page(self, page_num: int) -> StructuredPage:
        """특정 페이지만 로드"""
        doc = fitz.open(self.file_path)

        if page_num < 1 or page_num > len(doc):
            doc.close()
            raise ValueError(f"페이지 번호는 1~{len(doc)} 사이여야 합니다")

        result = self._process_page(doc, page_num)
        doc.close()
        return result

    def get_page_count(self) -> int:
        """총 페이지 수"""
        doc = fitz.open(self.file_path)
        count = len(doc)
        doc.close()
        return count

    def get_tables(self) -> List[dict]:
        """문서 내 모든 표 추출"""
        tables = []

        for page in self.lazy_load():
            for elem in page.elements:
                if elem.type == "table":
                    tables.append(
                        {
                            "page": page.page_num,
                            "text": elem.text,
                            "html": elem.table_html,
                            "bbox": elem.bbox,
                        }
                    )

        return tables

    def get_figures(self) -> List[dict]:
        """문서 내 모든 그림 추출"""
        figures = []

        for page in self.lazy_load():
            for elem in page.elements:
                if elem.type == "figure":
                    figures.append(
                        {
                            "page": page.page_num,
                            "bbox": elem.bbox,
                            "image_path": elem.image_path,
                        }
                    )

        return figures

    def to_text(self, separator: str = "\n\n") -> str:
        """전체 문서를 텍스트로 변환 (읽기 순서 정렬)"""
        texts = []
        for page in self.lazy_load():
            texts.append(f"[Page {page.page_num}]\n{page.text}")
        return separator.join(texts)

    def to_langchain_documents(self) -> List:
        """LangChain Document 형식으로 변환"""
        from langchain_core.documents import Document

        documents = []
        for page in self.lazy_load():
            documents.append(
                Document(
                    page_content=page.text,
                    metadata={
                        "source": page.source,
                        "page": page.page_num,
                        "process_time": page.process_time,
                        "loader": "AnotherStructureLoader",
                        "element_count": len(page.elements),
                        "element_types": list(set(e.type for e in page.elements)),
                    },
                )
            )
        return documents

    def save_text(self, output_path: str, separator: str = "\n\n") -> None:
        """텍스트 파일로 저장"""
        text = self.to_text(separator)
        Path(output_path).write_text(text, encoding="utf-8")
        print(f"✅ 저장 완료: {output_path}")


def load_structure(
    file_path: str,
    lang: str = "korean",
    quality_mode: str = "balanced",
    recovery: bool = False,
    output_dir: Optional[str] = None,
    output_format: Literal["docx", "pdf"] = "docx",
) -> RecoveredDocument:
    """
    구조 분석 간단 로드 헬퍼 함수

    Args:
        file_path: PDF 파일 경로
        lang: OCR 언어
        quality_mode: 품질 모드 (fast, balanced, accurate)
        recovery: 문서 복원 모드
        output_dir: 출력 디렉토리 (recovery=True일 때)
        output_format: 출력 형식 ("docx" 또는 "pdf")

    Returns:
        RecoveredDocument: 복원된 문서 객체
    """
    loader = AnotherStructureLoader(
        file_path=file_path,
        lang=lang,
        quality_mode=quality_mode,
        recovery=recovery,
    )
    return loader.load(output_dir=output_dir, output_format=output_format)


if __name__ == "__main__":
    import sys
    import argparse

    parser = argparse.ArgumentParser(
        description="PP-Structure 기반 문서 구조 분석 및 복원"
    )
    parser.add_argument("pdf_file", help="입력 PDF 파일 경로")
    parser.add_argument(
        "-o", "--output", default="./output", help="출력 디렉토리 (기본: ./output)"
    )
    parser.add_argument(
        "-f",
        "--format",
        choices=["docx", "pdf"],
        default="docx",
        help="출력 형식 (docx 또는 pdf, 기본: docx)",
    )
    parser.add_argument(
        "-l", "--lang", default="korean", help="OCR 언어 (기본: korean)"
    )
    parser.add_argument(
        "-q",
        "--quality",
        choices=["fast", "balanced", "accurate"],
        default="balanced",
        help="품질 모드 (기본: balanced)",
    )

    args = parser.parse_args()

    print(f"Loading: {args.pdf_file}")
    print(f"PP-Structure (GPU)")
    print(f"Output: {args.output}")
    print(f"Format: {args.format}")
    print("-" * 50)

    loader = AnotherStructureLoader(
        args.pdf_file,
        lang=args.lang,
        quality_mode=args.quality,
        recovery=True,
    )

    def progress(current, total):
        print(f"  처리 중: {current}/{total} 페이지")

    result = loader.load(
        on_progress=progress,
        output_dir=args.output,
        output_format=args.format,
    )

    print("-" * 50)
    print(f"완료! 총 {len(result.pages)}페이지, {result.total_time:.2f}초")
    if result.output_path:
        print(f"저장됨: {result.output_path}")
    print("-" * 50)

    # 페이지별 요약
    for page in result.pages:
        print(f"\n{'='*50}")
        print(f"Page {page.page_num} ({page.process_time:.2f}초)")
        print(f"   요소 수: {len(page.elements)}")
        types = [e.type for e in page.elements]
        print(f"   요소 타입: {set(types)}")
        print(f"{'='*50}")
        preview = page.text[:300] + "..." if len(page.text) > 300 else page.text
        print(preview)
