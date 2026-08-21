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
from .count_bboxes import (
    NODE_CLASS_MAPPINGS as _bbox_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _bbox_disp,
)
from .count_sam3_twostage import (
    NODE_CLASS_MAPPINGS as _twostage_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _twostage_disp,
)
from .count_sam3_by_object import (
    NODE_CLASS_MAPPINGS as _byobj_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _byobj_disp,
)

NODE_CLASS_MAPPINGS = {
    **_yolo_cls,
    **_count_cls,
    **_tiled_cls,
    **_prep_cls,
    **_json_cls,
    **_bbox_cls,
    **_twostage_cls,
    **_byobj_cls,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **_yolo_disp,
    **_count_disp,
    **_tiled_disp,
    **_prep_disp,
    **_json_disp,
    **_bbox_disp,
    **_twostage_disp,
    **_byobj_disp,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
