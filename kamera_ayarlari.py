import cv2


def configure_camera(cap, mjpg=True):
    """Request camera settings; the driver may choose different values."""
    cap.set(cv2.CAP_PROP_CONVERT_RGB, 1)
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)


def describe_camera(cap):
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((code >> (8 * i)) & 255) for i in range(4))
    print("Backend:", cap.getBackendName(), "Format:", repr(fourcc),
          "Size:", int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
          "x", int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), flush=True)
