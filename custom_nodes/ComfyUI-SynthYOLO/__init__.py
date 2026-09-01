from .save_yolo_labels import (
    NODE_CLASS_MAPPINGS as _yolo_cls,
    NODE_DISPLAY_NAME_MAPPINGS as _yolo_disp,
)

NODE_CLASS_MAPPINGS = {
    **_yolo_cls,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    **_yolo_disp,
}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
