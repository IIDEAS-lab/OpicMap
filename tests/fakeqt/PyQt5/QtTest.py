"""Simulated mouse clicks and key presses: they call the widget's own event handlers."""
from ._fake import FakeObject, module_getattr


class _Event(FakeObject):
    def __init__(self, position=None, button=None, key=None, modifiers=None):
        self._event_position = position
        self._event_button = button
        self._event_key = key
        self._event_modifiers = modifiers

    def __getattr__(self, name):
        if name == "position":      # Qt 5 mouse events have pos(), not position()
            raise AttributeError(name)
        return super().__getattr__(name)

    def pos(self):
        return self._event_position

    def button(self):
        return self._event_button

    def key(self):
        return self._event_key

    def modifiers(self):
        return self._event_modifiers


def _target(widget):
    return widget.__dict__.get("_owner_widget", widget)


class QTest(FakeObject):
    @staticmethod
    def mousePress(widget, button, modifier=None, pos=None, delay=-1):
        _target(widget).mousePressEvent(_Event(pos, button))

    @staticmethod
    def mouseRelease(widget, button, modifier=None, pos=None, delay=-1):
        _target(widget).mouseReleaseEvent(_Event(pos, button))

    @staticmethod
    def mouseMove(widget, pos=None, delay=-1):
        _target(widget).mouseMoveEvent(_Event(pos, None))

    @staticmethod
    def mouseClick(widget, button, modifier=None, pos=None, delay=-1):
        QTest.mousePress(widget, button, modifier, pos)
        QTest.mouseRelease(widget, button, modifier, pos)

    @staticmethod
    def mouseDClick(widget, button, modifier=None, pos=None, delay=-1):
        QTest.mouseClick(widget, button, modifier, pos)
        _target(widget).mouseDoubleClickEvent(_Event(pos, button))
        QTest.mouseRelease(widget, button, modifier, pos)

    @staticmethod
    def keyClick(widget, key, modifier=0, delay=-1):
        _target(widget).keyPressEvent(_Event(key=key, modifiers=modifier))


__getattr__ = module_getattr(globals())
