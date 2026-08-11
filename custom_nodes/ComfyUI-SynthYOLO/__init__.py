from .save_yolo_labels import (
    NODE_CLASS_MAPPINGS as _yolo_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _yolo_disp,
)
from .count_sam3 import (
    NODE_CLASS_MAPPINGS as _count_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _count_disp,
)
from .count_sam3_tiled import (
    NODE_CLASS_MAPPINGS as _tiled_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _tiled_disp,
)
from .image_preprocess import (
    NODE_CLASS_MAPPINGS as _prep_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _prep_disp,
)
from .save_count_json import (
    NODE_CLASS_MAPPINGS as _json_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _json_disp,
)

NODE_CLASS_MAPPINGS = {
    **_yolo_cls,
    **_count_cls,
    **_tiled_cls,
    **_prep_cls,
    **_json_cls,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **_yolo_disp,
    **_count_disp,
    **_tiled_disp,
    **_prep_disp,
    **_json_disp,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
