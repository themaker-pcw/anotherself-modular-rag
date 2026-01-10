"""
AnotherSelf_Rag - PDF Loader
PaddleOCR 기반 PDF 로더 (GPU 가속)

Author: Another Self
Project: AnotherSelf_Rag
"""

# ============================================================
# 환경변수 및 호환성 패치 (가장 먼저 실행)
# ============================================================
import os
import sys

# PaddleX 환경변수 설정 (모델 호스터 연결 체크 비활성화)
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"

# langchain 호환성 패치 (PaddleX/PaddleOCR이 구버전 langchain API를 사용함)
# - langchain.docstore -> langchain_community.docstore
# - langchain.text_splitter -> langchain_text_splitters
from langchain_community import docstore
import langchain_community.docstore.document as docstore_document
import langchain_text_splitters

sys.modules["langchain.docstore"] = docstore
sys.modules["langchain.docstore.document"] = docstore_document
sys.modules["langchain.text_splitter"] = langchain_text_splitters
# ============================================================

import fitz  # PyMuPDF
from pathlib import Path
from typing import Iterator, List, Optional, Callable
from dataclasses import dataclass
import numpy as np
from PIL import Image
import io
import time


@dataclass
class PageResult:
    """페이지 추출 결과"""

    page_num: int
    text: str
    confidence: float
    bboxes: List[dict]
    source: str
    process_time: float


class AnotherPDFLoader:
    """
    PaddleOCR 기반 PDF 로더 (GPU 가속)

    Features:
        - 한국어 + 영어 동시 인식
        - GPU 가속으로 빠른 처리
        - 진행 상황 콜백

    Example:
        loader = AnotherPDFLoader("교재.pdf")
        results = loader.load()

        # 고정밀 모드
        loader = AnotherPDFLoader("교재.pdf", quality_mode="accurate")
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
        det_limit_side_len: int = None,
        use_angle_cls: bool = True,
    ):
        self.file_path = Path(file_path)
        self.lang = lang
        self.use_angle_cls = use_angle_cls
        self._ocr = None

        preset = self.QUALITY_PRESETS.get(
            quality_mode, self.QUALITY_PRESETS["balanced"]
        )
        self.dpi = dpi or preset["dpi"]
        self.det_limit_side_len = det_limit_side_len or preset["det_limit"]

        if not self.file_path.exists():
            raise FileNotFoundError(f"PDF 파일을 찾을 수 없습니다: {file_path}")

    @property
    def ocr(self):
        """PaddleOCR 엔진 (GPU)"""
        if self._ocr is None:
            from paddleocr import PaddleOCR

            # PaddleOCR 2.7+ 버전에서는 use_gpu 대신 device='gpu' 또는 'cpu' 사용 권장
            # 하지만 PaddleOCR 클래스 인자 처리가 버전에 따라 다를 수 있음
            # 최신 버전에서는 use_gpu 인자가 제거되었을 수 있으므로 예외 처리
            try:
                # 최신 버전 파라미터 시도 (경고 제거용)
                self._ocr = PaddleOCR(
                    use_textline_orientation=self.use_angle_cls,
                    lang=self.lang,
                    use_gpu=True,
                    show_log=False,
                    text_det_limit_side_len=self.det_limit_side_len,
                )
            except (ValueError, TypeError, AttributeError, Exception):
                # 구버전 파라미터 또는 인자 지원 안함
                try:
                    self._ocr = PaddleOCR(
                        use_angle_cls=self.use_angle_cls,
                        lang=self.lang,
                        use_gpu=True,
                        show_log=False,
                        det_limit_side_len=self.det_limit_side_len,
                    )
                except (ValueError, TypeError, AttributeError, Exception):
                    # use_gpu, show_log 인자가 지원되지 않는 경우 (최신 버전)
                    # 최신 버전에서는 인자가 많이 변경되었을 수 있음
                    try:
                        self._ocr = PaddleOCR(
                            use_textline_orientation=self.use_angle_cls,
                            lang=self.lang,
                            text_det_limit_side_len=self.det_limit_side_len,
                        )
                    except (ValueError, TypeError, AttributeError, Exception):
                        try:
                            self._ocr = PaddleOCR(
                                use_angle_cls=self.use_angle_cls,
                                lang=self.lang,
                                det_limit_side_len=self.det_limit_side_len,
                            )
                        except (ValueError, TypeError, AttributeError, Exception):
                            # 정말 최소한의 인자로 시도
                            try:
                                self._ocr = PaddleOCR(
                                    use_angle_cls=self.use_angle_cls, lang=self.lang
                                )
                            except (ValueError, TypeError, AttributeError, Exception):
                                # angle_cls 끄고 시도 (충돌 방지)
                                print(
                                    "⚠️ PaddleOCR 초기화 실패. angle_cls를 끄고 재시도합니다."
                                )
                                self._ocr = PaddleOCR(
                                    use_angle_cls=False, lang=self.lang
                                )
        return self._ocr

    def _page_to_image(self, page: fitz.Page) -> np.ndarray:
        pix = page.get_pixmap(dpi=self.dpi)
        img_data = pix.tobytes("png")
        img = Image.open(io.BytesIO(img_data))

        if img.mode == "RGBA":
            img = img.convert("RGB")

        return np.array(img)

    def _ocr_image(self, img_array: np.ndarray) -> dict:
        # PaddleOCR 최신 버전에서는 cls 인자가 ocr 메서드에서 지원되지 않을 수 있음
        # 이미 __init__에서 use_angle_cls를 설정했으므로 제거 시도
        try:
            result = self.ocr.ocr(img_array, cls=self.use_angle_cls)
        except TypeError:
            result = self.ocr.ocr(img_array)

        texts = []
        bboxes = []
        confidences = []

        if result:
            # PaddleOCR 결과 구조가 버전에 따라 다를 수 있음
            # 일반적인 구조: [[[[x1,y1],[x2,y2],...], ("text", conf)], ...]
            # 또는: {'rec_text': ..., 'rec_score': ...} (dict 형태일 수도 있음)

            # 리스트 형태인 경우
            if isinstance(result, list):
                # 결과가 비어있지 않은 경우
                if len(result) > 0:
                    # 첫 번째 요소가 딕셔너리인 경우 (Paddlex 파이프라인 결과)
                    if isinstance(result[0], dict):
                        page_result = result[0]
                        # 키 이름이 다를 수 있으므로 여러 가지 확인
                        rec_texts = page_result.get("rec_texts", []) or page_result.get(
                            "rec_text", []
                        )
                        rec_scores = page_result.get(
                            "rec_scores", []
                        ) or page_result.get("rec_score", [])
                        dt_polys = page_result.get("dt_polys", []) or page_result.get(
                            "rec_polys", []
                        )

                        for i in range(len(rec_texts)):
                            text = rec_texts[i]
                            conf = rec_scores[i]
                            bbox = dt_polys[i] if i < len(dt_polys) else []

                            texts.append(text)
                            confidences.append(conf)
                            bboxes.append(
                                {"text": text, "bbox": bbox, "confidence": conf}
                            )

                    # 첫 번째 요소가 리스트인 경우 (일반적인 경우 result[0]이 페이지 결과)
                    elif isinstance(result[0], list):
                        page_result = result[0]

                        for line in page_result:
                            # line 구조 확인
                            if isinstance(line, dict):
                                # 딕셔너리 형태인 경우 (최신 버전 일부)
                                # 예: {'poly': ..., 'text': '...', 'score': ...}
                                text = line.get("text", "") or line.get("rec_text", "")
                                conf = line.get("score", 0.0) or line.get(
                                    "rec_score", 0.0
                                )
                                bbox = line.get("poly", []) or line.get("dt_polys", [])
                            elif isinstance(line, list) and len(line) >= 2:
                                # 기존 리스트 형태: [bbox, (text, conf)]
                                bbox = line[0]
                                if isinstance(line[1], tuple) or isinstance(
                                    line[1], list
                                ):
                                    text = line[1][0]
                                    conf = line[1][1]
                                else:
                                    # 구조가 다를 경우
                                    text = str(line[1])
                                    conf = 0.0
                            else:
                                continue

                            texts.append(text)
                            confidences.append(conf)
                            bboxes.append(
                                {"text": text, "bbox": bbox, "confidence": conf}
                            )

            # 딕셔너리 형태인 경우 (Paddlex 파이프라인 결과일 수 있음)
            elif isinstance(result, dict):
                # {'rec_text': [...], 'rec_score': [...], 'dt_polys': [...]}
                rec_texts = result.get("rec_text", [])
                rec_scores = result.get("rec_score", [])
                dt_polys = result.get("dt_polys", [])

                for i in range(len(rec_texts)):
                    text = rec_texts[i]
                    conf = rec_scores[i]
                    bbox = dt_polys[i] if i < len(dt_polys) else []

                    texts.append(text)
                    confidences.append(conf)
                    bboxes.append({"text": text, "bbox": bbox, "confidence": conf})

        avg_confidence = sum(confidences) / len(confidences) if confidences else 0.0

        return {
            "text": "\n".join(texts),
            "confidence": avg_confidence,
            "bboxes": bboxes,
        }

    def _process_page(self, doc: fitz.Document, page_num: int) -> PageResult:
        start_time = time.time()

        page = doc[page_num - 1]
        img_array = self._page_to_image(page)
        result = self._ocr_image(img_array)

        process_time = time.time() - start_time

        return PageResult(
            page_num=page_num,
            text=result["text"],
            confidence=result["confidence"],
            bboxes=result["bboxes"],
            source=str(self.file_path),
            process_time=process_time,
        )

    def load(
        self, on_progress: Optional[Callable[[int, int], None]] = None
    ) -> List[PageResult]:
        return list(self.lazy_load(on_progress))

    def lazy_load(
        self, on_progress: Optional[Callable[[int, int], None]] = None
    ) -> Iterator[PageResult]:
        doc = fitz.open(self.file_path)
        total_pages = len(doc)

        for page_num in range(1, total_pages + 1):
            result = self._process_page(doc, page_num)

            if on_progress:
                on_progress(page_num, total_pages)

            yield result

        doc.close()

    def load_page(self, page_num: int) -> PageResult:
        doc = fitz.open(self.file_path)

        if page_num < 1 or page_num > len(doc):
            doc.close()
            raise ValueError(f"페이지 번호는 1~{len(doc)} 사이여야 합니다")

        result = self._process_page(doc, page_num)
        doc.close()
        return result

    def load_pages(self, page_nums: List[int]) -> List[PageResult]:
        doc = fitz.open(self.file_path)
        results = []

        for page_num in page_nums:
            if 1 <= page_num <= len(doc):
                results.append(self._process_page(doc, page_num))

        doc.close()
        return results

    def get_page_count(self) -> int:
        doc = fitz.open(self.file_path)
        count = len(doc)
        doc.close()
        return count

    def to_langchain_documents(self) -> List:
        from langchain_core.documents import Document

        documents = []
        for page in self.lazy_load():
            documents.append(
                Document(
                    page_content=page.text,
                    metadata={
                        "source": page.source,
                        "page": page.page_num,
                        "confidence": page.confidence,
                        "process_time": page.process_time,
                        "loader": "AnotherPDFLoader",
                    },
                )
            )
        return documents

    def to_text(self, separator: str = "\n\n") -> str:
        texts = [page.text for page in self.lazy_load()]
        return separator.join(texts)

    def save_text(self, output_path: str, separator: str = "\n\n") -> None:
        text = self.to_text(separator)
        Path(output_path).write_text(text, encoding="utf-8")
        print(f"✅ 저장 완료: {output_path}")


def load_pdf(
    file_path: str, lang: str = "korean", quality_mode: str = "balanced"
) -> List[PageResult]:
    """PDF 간단 로드 헬퍼 함수"""
    loader = AnotherPDFLoader(file_path=file_path, lang=lang, quality_mode=quality_mode)
    return loader.load()


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        print(f"📂 Loading: {pdf_path}")
        print(f"🚀 GPU 가속 모드")
        print("-" * 50)

        loader = AnotherPDFLoader(pdf_path, lang="korean")
        total_start = time.time()

        def progress(current, total):
            print(f"  처리 중: {current}/{total} 페이지")

        results = loader.load(on_progress=progress)

        total_time = time.time() - total_start

        print("-" * 50)
        print(f"✅ 완료! 총 {len(results)}페이지, {total_time:.2f}초")
        print(f"   페이지당 평균: {total_time/len(results):.2f}초")
        print("-" * 50)

        for page in results:
            print(f"\n{'='*50}")
            print(
                f"📄 Page {page.page_num} (신뢰도: {page.confidence:.1%}, {page.process_time:.2f}초)"
            )
            print(f"{'='*50}")
            preview = page.text[:500] + "..." if len(page.text) > 500 else page.text
            print(preview)
    else:
        print("Usage: python pdf_loader.py <pdf_file>")
