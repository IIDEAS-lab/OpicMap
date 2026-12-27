from ._fake import Auto, FakeObject, module_getattr, pyqtSignal  # noqa: F401


def qVersion():
    return "fake"


class Qt(FakeObject):
    ShiftModifier = 0x02000000        # a number, because it is used in a calculation


class QObject(FakeObject):
    pass


class QThread(FakeObject):
    """Runs the job at once, in the calling thread."""

    finished = pyqtSignal()

    def start(self):
        self.run()
        self.finished.emit()

    def wait(self, *args):
        return True

    def deleteLater(self):
        pass


class QPointF(FakeObject):
    def __init__(self, x=0.0, y=0.0):
        self._point_xy = (float(x), float(y))

    def x(self):
        return self._point_xy[0]

    def y(self):
        return self._point_xy[1]

    def toPoint(self):
        return QPoint(int(round(self._point_xy[0])), int(round(self._point_xy[1])))


class QPoint(FakeObject):
    def __init__(self, x=0, y=0):
        if not (isinstance(x, int) and isinstance(y, int)):
            raise TypeError("QPoint needs two int values")
        self._point_xy = (x, y)

    def x(self):
        return self._point_xy[0]

    def y(self):
        return self._point_xy[1]


class QTimer(FakeObject):
    """Fires at once: there is no event loop that could wait."""

    timeout = pyqtSignal()

    def start(self, *args):
        self.timeout.emit()

    @staticmethod
    def singleShot(_milliseconds, function):
        function()


__getattr__ = module_getattr(globals())
