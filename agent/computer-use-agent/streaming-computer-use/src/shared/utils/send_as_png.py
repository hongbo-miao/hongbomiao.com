import base64
import io

from PIL import Image


def send_as_png(image: Image.Image) -> Image.Image:
    """Pack a screenshot as an API request would, then unpack it as the server would."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    request_body = base64.b64encode(buffer.getvalue())
    received_image = Image.open(io.BytesIO(base64.b64decode(request_body)))
    received_image.load()
    return received_image
