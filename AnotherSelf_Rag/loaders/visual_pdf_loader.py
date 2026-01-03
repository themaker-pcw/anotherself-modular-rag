"""
AnotherSelf_Rag - Visual PDF Loader
원본 레이아웃/디자인을 보존하면서 텍스트 레이어를 추가하는 PDF 로더

Author: Another Self
Project: AnotherSelf_Rag

Features:
    - 원본 PDF의 이미지/색상/레이아웃 완벽 보존
    - OCR 텍스트를 투명 레이어로 추가 (검색 가능)
    - 원본과 동일한 시각적 결과물 생성
"""

# langchain 호환성 패치 (paddlex에서 langchain.docstore를 참조하는 문제 해결)
import sys
import types


def _setup_langchain_compat():
    """langchain 호환성 레이어 설정 (lazy loading)"""
    try:
        # langchain_core에서 Document만 임포트 (가벼움)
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
    except ImportError as e:
        pass  # 패치 실패해도 계속 진행


_setup_langchain_compat()

import fitz  # PyMuPDF
from pathlib import Path
from typing import List, Optional, Callable
from dataclasses import dataclass
import numpy as np
from PIL import Image
import io
import time
import os


@dataclass
class VisualPageResult:
    """시각적 페이지 추출 결과"""

    page_num: int
    text: str
    confidence: float
    ocr_boxes: List[dict]  # [{"text": str, "bbox": [x1,y1,x2,y2], "confidence": float}]
    process_time: float


@dataclass
class VisualPDFResult:
    """시각적 PDF 복원 결과"""

    pages: List[VisualPageResult]
    source: str
    output_path: str
    total_time: float


class VisualPDFLoader:
    """
    원본 레이아웃을 보존하는 PDF 로더

    원본 PDF의 각 페이지를 이미지로 변환하고, OCR 결과를 투명 텍스트 레이어로
    추가하여 원본과 동일한 시각적 결과물을 생성합니다.

    Example:
        loader = VisualPDFLoader("원본.pdf", lang="korean")
        result = loader.create_searchable_pdf("output/검색가능_원본.pdf")

        # 진행상황 콜백과 함께
        def progress(current, total):
            print(f"{current}/{total} 페이지 처리 중...")
        result = loader.create_searchable_pdf("output.pdf", on_progress=progress)
    """

    QUALITY_PRESETS = {
        "fast": {"dpi": 150},
        "balanced": {"dpi": 200},
        "accurate": {"dpi": 300},
        "high": {"dpi": 400},
    }

    def __init__(
        self,
        file_path: str,
        lang: str = "korean",
        dpi: int = None,
        quality_mode: str = "balanced",
    ):
        """
        Args:
            file_path: 원본 PDF 파일 경로
            lang: OCR 언어 (korean, en, ch 등)
            dpi: 이미지 해상도 (높을수록 품질 좋음, 처리 시간 증가)
            quality_mode: 품질 모드 (fast, balanced, accurate, high)
        """
        self.file_path = Path(file_path)
        self.lang = lang
        self._ocr = None

        preset = self.QUALITY_PRESETS.get(
            quality_mode, self.QUALITY_PRESETS["balanced"]
        )
        self.dpi = dpi or preset["dpi"]

        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {file_path}")

    @property
    def ocr(self):
        """PaddleOCR 엔진 (Lazy Loading)"""
        if self._ocr is None:
            from paddleocr import PaddleOCR

            try:
                self._ocr = PaddleOCR(lang=self.lang)
            except Exception as e:
                print(f"⚠️ PaddleOCR 초기화 오류: {e}")
                raise
        return self._ocr

    def _page_to_image(self, page: fitz.Page) -> tuple:
        """PDF 페이지를 이미지로 변환

        Returns:
            tuple: (numpy array, PIL Image, pixmap)
        """
        pix = page.get_pixmap(dpi=self.dpi)
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        if img.mode == "RGBA":
            img = img.convert("RGB")

        return np.array(img), img, pix

    def _run_ocr(self, img_array: np.ndarray) -> List[dict]:
        """OCR 실행 및 결과 파싱

        Returns:
            List[dict]: [{"text": str, "bbox": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]], "confidence": float}]
        """
        try:
            result = self.ocr.ocr(img_array)
        except TypeError:
            result = self.ocr.ocr(img_array)

        ocr_boxes = []

        if not result:
            return ocr_boxes

        # PaddleOCR 결과 파싱
        if isinstance(result, list) and len(result) > 0:
            # 첫 번째 요소가 딕셔너리인 경우 (Paddlex 파이프라인 결과)
            if isinstance(result[0], dict):
                page_result = result[0]
                rec_texts = page_result.get("rec_texts", []) or page_result.get(
                    "rec_text", []
                )
                rec_scores = page_result.get("rec_scores", []) or page_result.get(
                    "rec_score", []
                )
                dt_polys = page_result.get("dt_polys", []) or page_result.get(
                    "rec_polys", []
                )

                for i in range(len(rec_texts)):
                    text = rec_texts[i]
                    conf = rec_scores[i] if i < len(rec_scores) else 0.0
                    bbox = dt_polys[i] if i < len(dt_polys) else []

                    if text.strip():
                        ocr_boxes.append(
                            {"text": text, "bbox": bbox, "confidence": float(conf)}
                        )

            # 첫 번째 요소가 리스트인 경우 (일반적인 PaddleOCR 결과)
            elif isinstance(result[0], list):
                page_result = result[0]

                for line in page_result:
                    if isinstance(line, dict):
                        text = line.get("text", "") or line.get("rec_text", "")
                        conf = line.get("score", 0.0) or line.get("rec_score", 0.0)
                        bbox = line.get("poly", []) or line.get("dt_polys", [])
                    elif isinstance(line, list) and len(line) >= 2:
                        bbox = line[0]
                        if isinstance(line[1], (tuple, list)):
                            text = line[1][0]
                            conf = line[1][1]
                        else:
                            text = str(line[1])
                            conf = 0.0
                    else:
                        continue

                    if text.strip():
                        ocr_boxes.append(
                            {"text": text, "bbox": bbox, "confidence": float(conf)}
                        )

        return ocr_boxes

    def _add_text_layer_to_page(
        self,
        output_doc: fitz.Document,
        original_page: fitz.Page,
        ocr_boxes: List[dict],
        img_width: int,
        img_height: int,
    ):
        """원본 페이지에 투명 텍스트 레이어 추가"""
        # 원본 페이지 크기
        page_rect = original_page.rect
        page_width = page_rect.width
        page_height = page_rect.height

        # 스케일 계산 (이미지 좌표 -> PDF 좌표)
        scale_x = page_width / img_width
        scale_y = page_height / img_height

        # 새 페이지 생성 (원본과 동일한 크기)
        new_page = output_doc.new_page(width=page_width, height=page_height)

        # 원본 페이지 내용을 새 페이지에 복사
        new_page.show_pdf_page(
            new_page.rect, original_page.parent, original_page.number
        )

        # 투명 텍스트 레이어 추가
        for box in ocr_boxes:
            text = box["text"]
            bbox = box["bbox"]

            # bbox 유효성 검사 (numpy 배열 또는 리스트)
            try:
                bbox_len = len(bbox) if hasattr(bbox, "__len__") else 0
                if bbox_len < 4:
                    continue
            except (TypeError, ValueError):
                continue

            try:
                # bbox가 4개의 점(폴리곤) 형태인 경우
                if isinstance(bbox[0], (list, tuple)) or (
                    hasattr(bbox[0], "__len__") and len(bbox[0]) >= 2
                ):
                    # [[x1,y1], [x2,y2], [x3,y3], [x4,y4]] -> [x_min, y_min, x_max, y_max]
                    xs = [float(p[0]) for p in bbox]
                    ys = [float(p[1]) for p in bbox]
                    x1, y1 = min(xs), min(ys)
                    x2, y2 = max(xs), max(ys)
                else:
                    # [x1, y1, x2, y2] 형태
                    x1, y1, x2, y2 = (
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                    )

                # PDF 좌표로 변환
                pdf_x1 = x1 * scale_x
                pdf_y1 = y1 * scale_y
                pdf_x2 = x2 * scale_x
                pdf_y2 = y2 * scale_y

                # 텍스트 영역 생성
                text_rect = fitz.Rect(pdf_x1, pdf_y1, pdf_x2, pdf_y2)

                # 폰트 크기 계산 (영역에 맞게)
                rect_height = pdf_y2 - pdf_y1
                font_size = max(1, rect_height * 0.8)

                # 투명 텍스트 삽입 (렌더링 모드 3 = 투명)
                # PyMuPDF에서는 insert_text의 render_mode로 투명 텍스트 생성
                new_page.insert_text(
                    point=(pdf_x1, pdf_y2 - 2),  # 텍스트 시작점 (왼쪽 하단)
                    text=text,
                    fontsize=font_size,
                    fontname="helv",  # 기본 폰트
                    color=(0, 0, 0),  # 검정색
                    render_mode=3,  # 3 = 투명 (invisible)
                )
            except Exception as e:
                # 개별 텍스트 삽입 실패 시 무시하고 계속
                continue

    def create_searchable_pdf(
        self,
        output_path: str,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> VisualPDFResult:
        """
        원본 레이아웃을 보존한 검색 가능한 PDF 생성

        Args:
            output_path: 출력 PDF 파일 경로
            on_progress: 진행상황 콜백 함수 (current, total)

        Returns:
            VisualPDFResult: 처리 결과
        """
        total_start = time.time()

        # 원본 PDF 열기
        src_doc = fitz.open(self.file_path)
        total_pages = len(src_doc)

        # 출력 PDF 생성
        output_doc = fitz.open()

        pages_result = []

        print(f"🚀 원본 레이아웃 보존 PDF 생성 시작 ({total_pages}페이지)")
        print(f"   DPI: {self.dpi}, 언어: {self.lang}")
        print("-" * 50)

        for page_num in range(total_pages):
            page_start = time.time()

            original_page = src_doc[page_num]

            # 페이지를 이미지로 변환
            img_array, img, pix = self._page_to_image(original_page)
            img_width, img_height = img.size

            # OCR 실행
            ocr_boxes = self._run_ocr(img_array)

            # 투명 텍스트 레이어 추가
            self._add_text_layer_to_page(
                output_doc, original_page, ocr_boxes, img_width, img_height
            )

            # 전체 텍스트 추출
            full_text = "\n".join([box["text"] for box in ocr_boxes])
            avg_confidence = (
                sum(box["confidence"] for box in ocr_boxes) / len(ocr_boxes)
                if ocr_boxes
                else 0.0
            )

            page_time = time.time() - page_start

            pages_result.append(
                VisualPageResult(
                    page_num=page_num + 1,
                    text=full_text,
                    confidence=avg_confidence,
                    ocr_boxes=ocr_boxes,
                    process_time=page_time,
                )
            )

            if on_progress:
                on_progress(page_num + 1, total_pages)

            print(
                f"  ✅ 페이지 {page_num + 1}/{total_pages} 완료 "
                f"(신뢰도: {avg_confidence:.1%}, {page_time:.2f}초)"
            )

        # 출력 디렉토리 생성
        output_dir = Path(output_path).parent
        output_dir.mkdir(parents=True, exist_ok=True)

        # PDF 저장
        output_doc.save(output_path)
        output_doc.close()
        src_doc.close()

        total_time = time.time() - total_start

        print("-" * 50)
        print(f"✅ 완료! 저장 위치: {output_path}")
        print(f"   총 처리 시간: {total_time:.2f}초")

        return VisualPDFResult(
            pages=pages_result,
            source=str(self.file_path),
            output_path=output_path,
            total_time=total_time,
        )

    def get_text_only(
        self,
        on_progress: Optional[Callable[[int, int], None]] = None,
    ) -> List[VisualPageResult]:
        """
        PDF에서 텍스트만 추출 (PDF 생성 없이)

        Args:
            on_progress: 진행상황 콜백 함수

        Returns:
            List[VisualPageResult]: 페이지별 텍스트 결과
        """
        src_doc = fitz.open(self.file_path)
        total_pages = len(src_doc)

        pages_result = []

        for page_num in range(total_pages):
            page_start = time.time()

            page = src_doc[page_num]
            img_array, _, _ = self._page_to_image(page)

            ocr_boxes = self._run_ocr(img_array)

            full_text = "\n".join([box["text"] for box in ocr_boxes])
            avg_confidence = (
                sum(box["confidence"] for box in ocr_boxes) / len(ocr_boxes)
                if ocr_boxes
                else 0.0
            )

            page_time = time.time() - page_start

            pages_result.append(
                VisualPageResult(
                    page_num=page_num + 1,
                    text=full_text,
                    confidence=avg_confidence,
                    ocr_boxes=ocr_boxes,
                    process_time=page_time,
                )
            )

            if on_progress:
                on_progress(page_num + 1, total_pages)

        src_doc.close()
        return pages_result


def create_searchable_pdf(
    input_path: str,
    output_path: str,
    lang: str = "korean",
    quality_mode: str = "balanced",
) -> VisualPDFResult:
    """
    간단 헬퍼 함수: 원본 레이아웃 보존 검색 가능 PDF 생성

    Args:
        input_path: 원본 PDF 파일 경로
        output_path: 출력 PDF 파일 경로
        lang: OCR 언어
        quality_mode: 품질 모드 (fast, balanced, accurate, high)

    Returns:
        VisualPDFResult: 처리 결과
    """
    loader = VisualPDFLoader(input_path, lang=lang, quality_mode=quality_mode)
    return loader.create_searchable_pdf(output_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) >= 3:
        input_pdf = sys.argv[1]
        output_pdf = sys.argv[2]
        lang = sys.argv[3] if len(sys.argv) > 3 else "korean"

        print(f"📂 입력: {input_pdf}")
        print(f"📂 출력: {output_pdf}")
        print(f"🌐 언어: {lang}")
        print("=" * 50)

        result = create_searchable_pdf(input_pdf, output_pdf, lang=lang)

        print("\n=== 추출된 텍스트 미리보기 ===")
        for page in result.pages[:2]:  # 처음 2페이지만
            print(f"\n--- Page {page.page_num} ---")
            preview = page.text[:500] + "..." if len(page.text) > 500 else page.text
            print(preview)
    else:
        print("Usage: python visual_pdf_loader.py <input.pdf> <output.pdf> [lang]")
        print("Example: python visual_pdf_loader.py document.pdf searchable.pdf korean")
