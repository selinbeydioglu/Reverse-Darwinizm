"""DirectShow video capture device names in OpenCV index order (Windows)."""
import ctypes as C
import os
import uuid


def video_devices():
    if os.name != "nt":
        raise RuntimeError("DirectShow requires Windows.")

    class GUID(C.Structure):
        _fields_ = [("data", C.c_ubyte * 16)]

        @classmethod
        def parse(cls, value):
            return cls((C.c_ubyte * 16).from_buffer_copy(uuid.UUID(value).bytes_le))

    ole = C.OleDLL("ole32")
    aut = C.OleDLL("oleaut32")
    ptr = C.c_void_p
    def method(obj, slot, result, *args):
        table = C.cast(obj, C.POINTER(C.POINTER(ptr))).contents
        return C.WINFUNCTYPE(result, ptr, *args)(table[slot])
    def release(obj):
        if obj:
            method(obj, 2, C.c_ulong)(obj)

    ole.CoInitializeEx.argtypes = [ptr, C.c_ulong]
    ole.CoInitializeEx.restype = C.c_long
    hr = ole.CoInitializeEx(None, 2)
    if hr < 0 and (hr & 0xffffffff) != 0x80010106:
        raise OSError(f"CoInitializeEx: {hr:#x}")
    initialized = hr >= 0
    dev, enum = ptr(), ptr()
    try:
        clsid = GUID.parse("62be5d10-60eb-11d0-bd3b-00a0c911ce86")
        iid = GUID.parse("29840822-5b84-11d0-bd3b-00a0c911ce86")
        category = GUID.parse("860bb310-5d01-11d0-bd3b-00a0c911ce86")
        bag_iid = GUID.parse("55272a00-42cb-11ce-8135-00aa004bb851")
        ole.CoCreateInstance.argtypes = [C.POINTER(GUID), ptr, C.c_ulong, C.POINTER(GUID), C.POINTER(ptr)]
        ole.CoCreateInstance.restype = C.c_long
        hr = ole.CoCreateInstance(C.byref(clsid), None, 1, C.byref(iid), C.byref(dev))
        if hr < 0:
            raise OSError(f"CoCreateInstance: {hr:#x}")
        hr = method(dev, 3, C.c_long, C.POINTER(GUID), C.POINTER(ptr), C.c_ulong)(
            dev, C.byref(category), C.byref(enum), 0)
        if hr == 1 or not enum:
            return []
        if hr < 0:
            raise OSError(f"CreateClassEnumerator: {hr:#x}")
        names = []
        while True:
            mon = ptr()
            fetched = C.c_ulong()
            hr = method(enum, 3, C.c_long, C.c_ulong, C.POINTER(ptr), C.POINTER(C.c_ulong))(
                enum, 1, C.byref(mon), C.byref(fetched))
            if hr != 0 or not mon:
                break
            bag = ptr()
            try:
                hr = method(mon, 9, C.c_long, ptr, ptr, C.POINTER(GUID), C.POINTER(ptr))(
                    mon, None, None, C.byref(bag_iid), C.byref(bag))
                name = "Unknown"
                if hr >= 0 and bag:
                    # VARIANT occupies 16 bytes on 32-bit and 24 on 64-bit.
                    value = C.create_string_buffer(24)
                    hr = method(bag, 3, C.c_long, C.c_wchar_p, ptr, ptr)(
                        bag, "FriendlyName", C.byref(value), None)
                    if hr >= 0:
                        vt = C.cast(value, C.POINTER(C.c_ushort)).contents.value
                        if vt == 8:
                            bstr = C.cast(C.byref(value, 8), C.POINTER(ptr)).contents.value
                            if bstr:
                                name = C.wstring_at(bstr)
                        aut.VariantClear.argtypes = [ptr]
                        aut.VariantClear(C.byref(value))
                names.append(name)
            finally:
                release(bag)
                release(mon)
        return names
    finally:
        release(enum)
        release(dev)
        if initialized:
            ole.CoUninitialize()
