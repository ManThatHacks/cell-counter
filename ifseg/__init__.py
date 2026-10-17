"""IF tissue image analysis engine: nuclei, tissue mask, positive-cell calls."""
__version__ = "0.1.0"

from .settings import Settings  # noqa: E402
from .pipeline import analyze, analyze_batch  # noqa: E402
from .corrections import add_correction, apply_corrections  # noqa: E402

__all__ = ["Settings", "analyze", "analyze_batch", "add_correction", "apply_corrections", "__version__"]
