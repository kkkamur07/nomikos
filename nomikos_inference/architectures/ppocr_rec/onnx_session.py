"""Open ONNX Runtime sessions behind one typed helper.

Every architecture adapter opens its graph the same way: a CPU
``InferenceSession`` for a file path, with ``ImportError`` and any other
failure rewrapped into the architecture's own ``...UnavailableError``. This
module delegates default ``SessionOptions`` construction to
``nomikos_inference.architectures.shared.onnx_session`` so PP-OCR recognition
shares the same thread limits and memory-arena policy as every other
architecture.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypeVar

from nomikos_inference.architectures.shared.onnx_session import (
    CPU_PROVIDERS,
    build_session_options,
)

if TYPE_CHECKING:
    import onnxruntime as ort

ErrorT = TypeVar("ErrorT", bound=Exception)


def open_onnx_session(
    model_path: str,
    error_cls: type[ErrorT],
    open_message: str,
    missing_message: str,
    *,
    session_options: ort.SessionOptions | None = None,
) -> ort.InferenceSession:
    """Open a CPU session for ``model_path``, rewrapping failures.

    ``open_message`` becomes the ``...UnavailableError`` for anything the
    runtime raises; ``missing_message`` is the one for a missing onnxruntime.
    """
    try:
        import onnxruntime as ort

        resolved_options = (
            build_session_options(ort, unavailable=error_cls)
            if session_options is None
            else session_options
        )
        return ort.InferenceSession(
            model_path,
            sess_options=resolved_options,
            providers=CPU_PROVIDERS,
        )
    except error_cls:
        raise
    except ImportError as error:
        raise error_cls(missing_message) from error
    except Exception as error:
        raise error_cls(open_message) from error


__all__ = [
    "open_onnx_session",
]
