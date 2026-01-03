# AnotherSelf RAG

**Modular RAG Library with Advanced PDF Processing**

AnotherSelf RAG는 다양한 PDF 처리 요구사항을 충족하는 모듈형 RAG 라이브러리입니다.

## 🌟 주요 기능

### 3가지 PDF 로더 제공

1. **PDF Loader** (⭐ 기본)
   - 순수 텍스트 추출 (OCR)
   - RAG/검색 애플리케이션용
   - 가장 빠르고 간단한 처리

2. **Visual PDF Loader** (⭐⭐ 중급)
   - 원본 PDF 레이아웃 완벽 보존
   - 검색 가능한 투명 텍스트 레이어 추가
   - 아카이브 + 검색 기능 동시 제공

3. **Structure Loader** (⭐⭐⭐ 고급)
   - PP-StructureV3 기반 문서 구조 분석
   - DOCX/PDF 형식으로 복원
   - 편집 가능한 문서 생성

## 📦 설치

### 기본 설치 (PDF Loader + Visual PDF Loader)
```bash
pip install anotherself-rag
```

### Structure Loader 포함 (모든 기능)
```bash
pip install anotherself-rag[all]
```

### 선택적 설치
```bash
# Structure Loader만 추가
pip install anotherself-rag[structure]

# 개발용 패키지 포함
pip install anotherself-rag[dev]
```

## 🚀 빠른 시작

### 1. PDF Loader (기본 OCR)
```python
from AnotherSelf_Rag import load_pdf

# PDF에서 텍스트 추출
pages = load_pdf("document.pdf", use_gpu=True)

for page in pages:
    print(f"Page {page.page_number}:")
    print(page.text)
    print(f"Confidence: {page.confidence:.2%}")
```

### 2. Visual PDF Loader (레이아웃 보존)
```python
from AnotherSelf_Rag.loaders import VisualPDFLoader

# 검색 가능한 PDF 생성
loader = VisualPDFLoader(
    pdf_path="document.pdf",
    use_gpu=True,
    dpi=200
)

result = loader.load()

# 검색 가능한 PDF 저장
loader.save_searchable_pdf("output_searchable.pdf")
```

### 3. Structure Loader (문서 구조 복원)
```python
from AnotherSelf_Rag import load_structure

# DOCX로 문서 복원
doc = load_structure(
    pdf_path="document.pdf",
    output_format="docx",
    use_gpu=True
)

# DOCX 파일 저장
doc.save_docx("output.docx")
```

## 🎯 사용 사례별 가이드

| 사용 목적 | 추천 로더 | 설치 |
|---------|---------|------|
| RAG/벡터 검색 | PDF Loader | 기본 |
| PDF 아카이브 + 검색 | Visual PDF Loader | 기본 |
| 문서 편집/복원 | Structure Loader | `[all]` 필요 |

## ⚙️ 시스템 요구사항

### 필수
- Python 3.8+
- CUDA 12.6+ (GPU 가속용)
- 4GB+ RAM

### 권장
- NVIDIA GPU (RTX 시리즈)
- 8GB+ RAM
- SSD 스토리지

## 🔧 고급 설정

### GPU 설정
```python
# GPU 사용
loader = load_pdf("doc.pdf", use_gpu=True)

# CPU 사용
loader = load_pdf("doc.pdf", use_gpu=False)
```

### DPI 설정 (Visual PDF Loader)
```python
# 고해상도 (더 정확하지만 느림)
loader = VisualPDFLoader("doc.pdf", dpi=300)

# 표준 해상도 (균형)
loader = VisualPDFLoader("doc.pdf", dpi=200)

# 저해상도 (빠르지만 정확도 낮음)
loader = VisualPDFLoader("doc.pdf", dpi=150)
```

## 🏗️ 아키텍처

```
AnotherSelf_Rag/
├── loaders/
│   ├── pdf_loader.py          # 기본 OCR
│   ├── visual_pdf_loader.py   # 레이아웃 보존
│   └── structure_loader.py    # 구조 분석
└── __init__.py
```

## 📝 의존성

### 핵심 의존성
- **PaddleOCR**: OCR 엔진 (PP-OCRv5)
- **PaddlePaddle-GPU**: GPU 가속
- **PyMuPDF**: PDF 처리
- **PIL/Pillow**: 이미지 처리

### Structure Loader 전용
- **PaddleX**: 문서 구조 분석 (PP-StructureV3)
- **python-docx**: DOCX 생성

## 🐛 문제 해결

### PyTorch CUDA 충돌
```bash
# PyTorch CPU 버전 사용 (권장)
pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cpu
```

### langchain 호환성
라이브러리에 자동 호환성 패치가 포함되어 있습니다.

## 📄 라이선스

MIT License

## 🤝 기여

이슈와 PR은 언제나 환영합니다!

## 📞 지원

- Issues: https://github.com/yourusername/anotherself-rag/issues
- Documentation: https://github.com/yourusername/anotherself-rag/blob/main/README.md
