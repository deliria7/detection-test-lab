"""Use compiled NMS and reject inference that the upstream NMS truncated."""
import logging

NMS_BACKEND = "torchvision.ops.nms"


class _NmsTimeoutCapture(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.messages = []

    def emit(self, record):
        message = record.getMessage()
        if "NMS time limit" in message and "exceeded" in message:
            self.messages.append(message)


def predict_checked(model, *, image_ids=None, **kwargs):
    # Ultralytics 8.4.84 selects its compiled NMS path when torchvision is loaded.
    import torchvision  # noqa: F401
    from ultralytics.utils import LOGGER

    capture = _NmsTimeoutCapture()
    LOGGER.addHandler(capture)
    try:
        results = model.predict(**kwargs)
    finally:
        LOGGER.removeHandler(capture)
        capture.close()
    if capture.messages:
        identity = f"; image_ids={list(image_ids)}" if image_ids is not None else ""
        raise RuntimeError(
            "NMS timed out; refusing potentially incomplete predictions"
            f"{identity}: {'; '.join(capture.messages)}"
        )
    return results
