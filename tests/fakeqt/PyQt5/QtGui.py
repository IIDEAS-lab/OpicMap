from ._fake import Auto, FakeObject, module_getattr  # noqa: F401


class QImage(FakeObject):
    def __init__(self, data=None, width=0, height=0, *args):
        self._size = (int(width), int(height))

    def width(self):
        return self._size[0]

    def height(self):
        return self._size[1]

    def copy(self):
        return self

    def setDevicePixelRatio(self, ratio):
        pass


class QFont(FakeObject):
    def __init__(self, family="", *args):
        self._family_name = str(family)

    def family(self):
        return self._family_name


class QColor(FakeObject):
    def __init__(self, *args):
        self._color_name = str(args[0]) if len(args) == 1 and isinstance(args[0], str) else "#000000"

    def name(self):
        return self._color_name

    def isValid(self):
        return True


__getattr__ = module_getattr(globals())
