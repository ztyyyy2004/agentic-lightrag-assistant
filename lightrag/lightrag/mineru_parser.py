# type: ignore
"""
MinerU 2.0 parser for RAGAnything compatibility.

RAGAnything expects `from lightrag.mineru_parser import MineruParser`.
PyPI raganything does not include raganything.parser, so we vendor MineruParser
and its Parser base from HKUDS/RAG-Anything (MIT) here.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from queue import Empty, Queue
from typing import Any, Dict, List, Optional, Tuple, Union

__all__ = ["MineruExecutionError", "MineruParser", "Parser"]


class MineruExecutionError(Exception):
    """Raised when mineru CLI fails."""

    def __init__(self, return_code: int, error_msg: Any) -> None:
        self.return_code = return_code
        self.error_msg = error_msg
        super().__init__(f"Mineru command failed with return code {return_code}: {error_msg}")


class Parser:
    """Base class for document parsing. Defines common formats and helpers."""

    OFFICE_FORMATS = {".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx"}
    IMAGE_FORMATS = {".png", ".jpeg", ".jpg", ".bmp", ".tiff", ".tif", ".gif", ".webp"}
    TEXT_FORMATS = {".txt", ".md"}
    logger = logging.getLogger(__name__)

    def __init__(self) -> None:
        pass

    @classmethod
    def convert_office_to_pdf(
        cls, doc_path: Union[str, Path], output_dir: Optional[str] = None
    ) -> Path:
        """Convert Office document to PDF using LibreOffice."""
        import platform

        doc_path = Path(doc_path)
        if not doc_path.exists():
            raise FileNotFoundError(f"Office document does not exist: {doc_path}")
        name_without_suff = doc_path.stem
        base_output_dir = Path(output_dir) if output_dir else doc_path.parent / "libreoffice_output"
        base_output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            commands_to_try = ["libreoffice", "soffice"]
            conversion_successful = False
            for cmd in commands_to_try:
                try:
                    convert_cmd = [
                        cmd, "--headless", "--convert-to", "pdf",
                        "--outdir", str(temp_path), str(doc_path),
                    ]
                    kwargs: Dict[str, Any] = {
                        "capture_output": True, "text": True, "timeout": 60,
                        "encoding": "utf-8", "errors": "ignore",
                    }
                    if platform.system() == "Windows":
                        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
                    result = subprocess.run(convert_cmd, **kwargs)
                    if result.returncode == 0:
                        conversion_successful = True
                        cls.logger.info(f"Successfully converted {doc_path.name} to PDF using {cmd}")
                        break
                except (FileNotFoundError, subprocess.TimeoutExpired, Exception):
                    continue
            if not conversion_successful:
                raise RuntimeError(
                    f"LibreOffice conversion failed for {doc_path.name}. "
                    "Please ensure LibreOffice is installed."
                )
            pdf_files = list(temp_path.glob("*.pdf"))
            if not pdf_files:
                raise RuntimeError(f"PDF conversion failed for {doc_path.name} - no PDF generated.")
            pdf_path = pdf_files[0]
            if pdf_path.stat().st_size < 100:
                raise RuntimeError("Generated PDF appears to be empty or corrupted.")
            final_pdf_path = base_output_dir / f"{name_without_suff}.pdf"
            shutil.copy2(pdf_path, final_pdf_path)
        return final_pdf_path

    @classmethod
    def convert_text_to_pdf(
        cls, text_path: Union[str, Path], output_dir: Optional[str] = None
    ) -> Path:
        """Convert text/markdown file to PDF using ReportLab."""
        text_path = Path(text_path)
        if not text_path.exists():
            raise FileNotFoundError(f"Text file does not exist: {text_path}")
        if text_path.suffix.lower() not in {".txt", ".md"}:
            raise ValueError(f"Unsupported text format: {text_path.suffix}")
        try:
            with open(text_path, "r", encoding="utf-8") as f:
                text_content = f.read()
        except UnicodeDecodeError:
            for enc in ["gbk", "latin-1", "cp1252"]:
                try:
                    with open(text_path, "r", encoding=enc) as f:
                        text_content = f.read()
                    break
                except UnicodeDecodeError:
                    continue
            else:
                raise RuntimeError(f"Could not decode text file {text_path.name}")
        base_output_dir = Path(output_dir) if output_dir else text_path.parent / "reportlab_output"
        base_output_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = base_output_dir / f"{text_path.stem}.pdf"
        try:
            from reportlab.lib.pagesizes import A4
            from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
            from reportlab.lib.units import inch
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

            doc = SimpleDocTemplate(
                str(pdf_path), pagesize=A4,
                leftMargin=inch, rightMargin=inch, topMargin=inch, bottomMargin=inch,
            )
            styles = getSampleStyleSheet()
            normal_style = styles["Normal"]
            story = []
            for line in text_content.split("\n"):
                line = line.rstrip()
                if not line.strip():
                    story.append(Spacer(1, 6))
                    continue
                safe = line.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
                story.append(Paragraph(safe, normal_style))
                story.append(Spacer(1, 3))
            if not story:
                story.append(Paragraph("(Empty text file)", normal_style))
            doc.build(story)
        except ImportError:
            raise RuntimeError("reportlab is required for text-to-PDF. pip install reportlab")
        if not pdf_path.exists() or pdf_path.stat().st_size < 100:
            raise RuntimeError(f"PDF conversion failed for {text_path.name}")
        return pdf_path

    def parse_pdf(self, pdf_path: Union[str, Path], output_dir: Optional[str] = None,
                  method: str = "auto", lang: Optional[str] = None, **kwargs: Any) -> List[Dict[str, Any]]:
        raise NotImplementedError("parse_pdf must be implemented by subclasses")

    def parse_image(self, image_path: Union[str, Path], output_dir: Optional[str] = None,
                    lang: Optional[str] = None, **kwargs: Any) -> List[Dict[str, Any]]:
        raise NotImplementedError("parse_image must be implemented by subclasses")

    def parse_document(self, file_path: Union[str, Path], method: str = "auto",
                       output_dir: Optional[str] = None, lang: Optional[str] = None,
                       **kwargs: Any) -> List[Dict[str, Any]]:
        raise NotImplementedError("parse_document must be implemented by subclasses")

    def check_installation(self) -> bool:
        raise NotImplementedError("check_installation must be implemented by subclasses")


class MineruParser(Parser):
    """MinerU 2.0 document parsing: runs mineru CLI and reads output."""

    __slots__ = ()
    logger = logging.getLogger(__name__)

    def __init__(self) -> None:
        super().__init__()

    @classmethod
    def _run_mineru_command(
        cls,
        input_path: Union[str, Path],
        output_dir: Union[str, Path],
        method: str = "auto",
        lang: Optional[str] = None,
        backend: Optional[str] = None,
        start_page: Optional[int] = None,
        end_page: Optional[int] = None,
        formula: bool = True,
        table: bool = True,
        device: Optional[str] = None,
        source: Optional[str] = None,
        vlm_url: Optional[str] = None,
    ) -> None:
        import platform

        cmd = ["mineru", "-p", str(input_path), "-o", str(output_dir), "-m", method]
        if backend:
            cmd.extend(["-b", backend])
        if source:
            cmd.extend(["--source", source])
        if lang:
            cmd.extend(["-l", lang])
        if start_page is not None:
            cmd.extend(["-s", str(start_page)])
        if end_page is not None:
            cmd.extend(["-e", str(end_page)])
        if not formula:
            cmd.extend(["-f", "false"])
        if not table:
            cmd.extend(["-t", "false"])
        if device:
            cmd.extend(["-d", device])
        if vlm_url:
            cmd.extend(["-u", vlm_url])

        def enqueue_output(pipe: Any, queue: Queue, prefix: str) -> None:
            try:
                for line in iter(pipe.readline, ""):
                    if line.strip():
                        queue.put((prefix, line.strip()))
                pipe.close()
            except Exception as e:
                queue.put((prefix, f"Error reading {prefix}: {e}"))

        kwargs: Dict[str, Any] = {
            "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
            "text": True, "encoding": "utf-8", "errors": "ignore", "bufsize": 1,
        }
        env = os.environ.copy()
        # 若为 local 且未配置 ~/mineru.json，MinerU 会报 'NoneType' object has no attribute 'get'
        # 子进程强制指定模型源；默认 huggingface，可设 LIGHTRAG_MINERU_MODEL_SOURCE=modelscope 改用 ModelScope（国内网络更稳）
        if env.get("MINERU_MODEL_SOURCE", "").strip().lower() in ("", "local"):
            env["MINERU_MODEL_SOURCE"] = (
                os.environ.get("LIGHTRAG_MINERU_MODEL_SOURCE", "huggingface").strip() or "huggingface"
            )
        kwargs["env"] = env
        if platform.system() == "Windows":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        cls.logger.info(f"Executing mineru command: {' '.join(cmd)}")
        process = subprocess.Popen(cmd, **kwargs)
        stdout_queue: Queue = Queue()
        stderr_queue: Queue = Queue()
        error_lines: List[str] = []
        for thread_target, pipe, q in [
            (enqueue_output, process.stdout, stdout_queue),
            (enqueue_output, process.stderr, stderr_queue),
        ]:
            t = threading.Thread(target=thread_target, args=(pipe, q, "STDOUT" if pipe == process.stdout else "STDERR"))
            t.daemon = True
            t.start()
        while process.poll() is None:
            try:
                while True:
                    _, line = stdout_queue.get_nowait()
                    cls.logger.info(f"[MinerU] {line}")
            except Empty:
                pass
            try:
                while True:
                    _, line = stderr_queue.get_nowait()
                    if "error" in line.lower():
                        cls.logger.error(f"[MinerU] {line}")
                        error_lines.append(line.split("\n")[0])
                    elif "warning" in line.lower():
                        cls.logger.warning(f"[MinerU] {line}")
                    else:
                        cls.logger.info(f"[MinerU] {line}")
            except Empty:
                pass
            time.sleep(0.1)
        for q in (stdout_queue, stderr_queue):
            try:
                while True:
                    _, line = q.get_nowait()
                    if "error" in line.lower():
                        error_lines.append(line.split("\n")[0])
                    cls.logger.info(f"[MinerU] {line}")
            except Empty:
                break
        return_code = process.wait()
        if return_code != 0 or error_lines:
            raise MineruExecutionError(return_code, error_lines)

    @classmethod
    def _read_output_files(
        cls, output_dir: Path, file_stem: str, method: str = "auto"
    ) -> Tuple[List[Dict[str, Any]], str]:
        md_file = output_dir / f"{file_stem}.md"
        json_file = output_dir / f"{file_stem}_content_list.json"
        images_base_dir = output_dir
        file_stem_subdir = output_dir / file_stem
        if file_stem_subdir.is_dir():
            found = False
            for subdir in file_stem_subdir.iterdir():
                if not subdir.is_dir():
                    continue
                candidate_json = subdir / f"{file_stem}_content_list.json"
                if candidate_json.exists():
                    md_file = subdir / f"{file_stem}.md"
                    json_file = candidate_json
                    images_base_dir = subdir
                    found = True
                    break
            if not found:
                md_file = file_stem_subdir / method / f"{file_stem}.md"
                json_file = file_stem_subdir / method / f"{file_stem}_content_list.json"
                images_base_dir = file_stem_subdir / method
        md_content = ""
        if md_file.exists():
            try:
                with open(md_file, "r", encoding="utf-8") as f:
                    md_content = f.read()
            except Exception as e:
                cls.logger.warning(f"Could not read markdown file {md_file}: {e}")
        content_list: List[Dict[str, Any]] = []
        if json_file.exists():
            try:
                with open(json_file, "r", encoding="utf-8") as f:
                    content_list = json.load(f)
                for item in content_list:
                    if isinstance(item, dict):
                        for field_name in ["img_path", "table_img_path", "equation_img_path"]:
                            if field_name in item and item[field_name]:
                                item[field_name] = str((images_base_dir / item[field_name]).resolve())
            except Exception as e:
                cls.logger.warning(f"Could not read JSON file {json_file}: {e}")
        return content_list, md_content

    def _parse_pdf(
        self,
        pdf_path: Union[str, Path],
        output_dir: Optional[str] = None,
        method: str = "auto",
        lang: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")
        name_without_suff = pdf_path.stem
        base_output_dir = Path(output_dir) if output_dir else pdf_path.parent / "mineru_output"
        base_output_dir.mkdir(parents=True, exist_ok=True)
        self._run_mineru_command(
            input_path=pdf_path, output_dir=base_output_dir, method=method, lang=lang, **kwargs
        )
        backend = kwargs.get("backend") or ""
        if backend.startswith("vlm-"):
            method = "vlm"
        elif backend.startswith("hybrid-"):
            method = "hybrid_auto"
        return self._read_output_files(base_output_dir, name_without_suff, method=method)

    def _parse_image(
        self,
        image_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        image_path = Path(image_path)
        if not image_path.exists():
            raise FileNotFoundError(f"Image file does not exist: {image_path}")
        all_supported = {".png", ".jpeg", ".jpg", ".bmp", ".tiff", ".tif", ".gif", ".webp"}
        if image_path.suffix.lower() not in all_supported:
            raise ValueError(f"Unsupported image format: {image_path.suffix}")
        actual_image_path = image_path
        temp_converted_file = None
        if image_path.suffix.lower() not in {".png", ".jpeg", ".jpg"}:
            try:
                from PIL import Image
            except ImportError:
                raise RuntimeError("PIL/Pillow required for image conversion. pip install Pillow")
            temp_dir = Path(tempfile.mkdtemp())
            temp_converted_file = temp_dir / f"{image_path.stem}_converted.png"
            try:
                with Image.open(image_path) as img:
                    if img.mode not in ("RGB", "L"):
                        img = img.convert("RGB")
                    img.save(temp_converted_file, "PNG", optimize=True)
                actual_image_path = temp_converted_file
            except Exception as e:
                if temp_converted_file and temp_converted_file.exists():
                    temp_converted_file.unlink()
                raise RuntimeError(f"Failed to convert image {image_path.name}: {e}") from e
        name_without_suff = image_path.stem
        base_output_dir = Path(output_dir) if output_dir else image_path.parent / "mineru_output"
        base_output_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._run_mineru_command(
                input_path=actual_image_path, output_dir=base_output_dir,
                method="ocr", lang=lang, **kwargs
            )
            return self._read_output_files(base_output_dir, name_without_suff, method="ocr")
        finally:
            if temp_converted_file and temp_converted_file.exists():
                try:
                    temp_converted_file.unlink()
                    temp_converted_file.parent.rmdir()
                except Exception:
                    pass

    def _parse_office_doc(
        self,
        doc_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        pdf_path = self.convert_office_to_pdf(doc_path, output_dir)
        return self._parse_pdf(pdf_path, output_dir=output_dir, method="auto", lang=lang, **kwargs)

    def parse_text_file(
        self,
        text_path: Union[str, Path],
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        pdf_path = self.convert_text_to_pdf(text_path, output_dir)
        return self._parse_pdf(pdf_path, output_dir=output_dir, method="auto", lang=lang, **kwargs)

    def _parse_document(
        self,
        file_path: Union[str, Path],
        method: str = "auto",
        output_dir: Optional[str] = None,
        lang: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File does not exist: {file_path}")
        ext = file_path.suffix.lower()
        if ext == ".pdf":
            return self._parse_pdf(file_path, output_dir, method, lang, **kwargs)
        if ext in self.IMAGE_FORMATS:
            return self._parse_image(file_path, output_dir, lang, **kwargs)
        if ext in self.OFFICE_FORMATS:
            return self._parse_office_doc(file_path, output_dir, lang, **kwargs)
        if ext in self.TEXT_FORMATS:
            return self.parse_text_file(file_path, output_dir, lang, **kwargs)
        return self._parse_pdf(file_path, output_dir, method, lang, **kwargs)

    # --- 类方法：供 raganything 以 MineruParser.parse_*(...) 形式调用（无 self 的类级接口）---
    @classmethod
    def parse_pdf(
        cls,
        file_path: Union[str, Path],
        output_dir: Optional[str] = None,
        use_ocr: bool = False,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """RAGAnything 兼容：MineruParser.parse_pdf(file_path, output_dir, use_ocr=...)."""
        parser = cls()
        return parser._parse_pdf(
            file_path, output_dir, method="ocr" if use_ocr else "auto", **kwargs
        )

    @classmethod
    def parse_image(
        cls,
        file_path: Union[str, Path],
        output_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """RAGAnything 兼容：MineruParser.parse_image(file_path, output_dir)."""
        parser = cls()
        return parser._parse_image(file_path, output_dir, **kwargs)

    @classmethod
    def parse_office_doc(
        cls,
        file_path: Union[str, Path],
        output_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """RAGAnything 兼容：MineruParser.parse_office_doc(file_path, output_dir)."""
        parser = cls()
        return parser._parse_office_doc(file_path, output_dir, **kwargs)

    @classmethod
    def parse_document(
        cls,
        file_path: Union[str, Path],
        parse_method: str = "auto",
        output_dir: Optional[str] = None,
        **kwargs: Any,
    ) -> Tuple[List[Dict[str, Any]], str]:
        """RAGAnything 兼容：MineruParser.parse_document(file_path, parse_method=..., output_dir=...)."""
        parser = cls()
        return parser._parse_document(
            file_path, method=parse_method, output_dir=output_dir, **kwargs
        )

    def check_installation(self) -> bool:
        import platform

        kwargs: Dict[str, Any] = {
            "capture_output": True, "text": True, "check": True,
            "encoding": "utf-8", "errors": "ignore",
        }
        if platform.system() == "Windows":
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        try:
            subprocess.run(["mineru", "--version"], **kwargs)
            return True
        except (subprocess.CalledProcessError, FileNotFoundError):
            return False
