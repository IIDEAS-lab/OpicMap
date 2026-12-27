"""Building blocks of the Qt stand-in (see the package docstring).

Rules the stand-in enforces, because the real PyQt5 enforces them too:

* a NumPy number or array handed to Qt is an error (Qt wants ``int``,
  ``float``, ``str`` ...; ``numpy.int64`` is refused by PyQt5);
* a signal only carries values of the types it was declared with;
* an attribute with an underscore in its name is never Qt's, so asking for
  one that was not set is a mistake in the application.

Set the environment variable ``FAKEQT_RECORD`` to a file name to get a list of
every Qt call the application made, with the types of its arguments.
"""
import atexit
import inspect
import os

ALLOWED_UNDERSCORE_NAMES = {"exec_", "raise_"}
RECORD = {}
_RECORD_FILE = os.environ.get("FAKEQT_RECORD", "")


def path_of(value):
    """Readable name of a stand-in object: its Qt class, or how it was reached."""
    try:
        return object.__getattribute__(value, "_qt_path")
    except AttributeError:
        return qt_class_name(type(value))


def _type_name(value):
    if isinstance(value, Auto):
        return path_of(value)
    if isinstance(value, (list, tuple)) and value:
        return f"{type(value).__name__}[{_type_name(value[0])}]"
    if inspect.isroutine(value) or inspect.isfunction(value):
        return "callable"
    return type(value).__name__


def note_call(path, args=(), kwargs=None):
    """Check the arguments of a Qt call and remember the call."""
    values = list(args) + list((kwargs or {}).values())
    for value in values:
        module = type(value).__module__ or ""
        if module.split(".")[0] == "numpy":
            raise TypeError(f"{path}: a NumPy value ({type(value).__name__}) was passed to Qt; "
                            "convert it first with int(), float(), str() or tobytes()")
    if _RECORD_FILE:
        signature = ", ".join([_type_name(v) for v in args] + [f"{k}={_type_name(v)}" for k, v in (kwargs or {}).items()])
        RECORD.setdefault(path, set()).add(signature)


def _write_record():
    with open(_RECORD_FILE, "w", encoding="utf-8") as handle:
        for path in sorted(RECORD):
            for signature in sorted(RECORD[path]):
                handle.write(f"{path}({signature})\n")


if _RECORD_FILE:
    atexit.register(_write_record)


def qt_class_name(cls):
    """Name of the Qt class behind an application class (MainWindow -> QMainWindow)."""
    for base in cls.__mro__:
        if (base.__module__ or "").startswith("PyQt5.") and not base.__module__.endswith("_fake"):
            return base.__name__
    return cls.__name__


class Auto:
    """Stands in for any Qt object, enum value or number.

    Any attribute without an underscore exists and can be called.
    """

    def __init__(self, *args, **kwargs):
        pass

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        if name.startswith("_") or "_" in name.rstrip("_"):
            return value          # the application's own attribute, or Python's
        if inspect.ismethod(value) and (value.__func__.__module__ or "").startswith("PyQt5"):
            path = f"{path_of(self)}.{name}"

            def checked(*args, **kwargs):
                note_call(path, args, kwargs)
                return value(*args, **kwargs)

            return checked
        return value

    def __getattr__(self, name):
        if name.startswith("__") or ("_" in name and name not in ALLOWED_UNDERSCORE_NAMES):
            raise AttributeError(f"{type(self).__name__!s} has no attribute {name!r}")
        value = Auto()
        object.__setattr__(value, "_qt_path", f"{path_of(self)}.{name}")
        object.__setattr__(self, name, value)
        return value

    def __call__(self, *args, **kwargs):
        path = path_of(self)
        note_call(path, args, kwargs)
        value = Auto()
        object.__setattr__(value, "_qt_path", path + "()")
        return value

    def __bool__(self):
        return True

    def __int__(self):
        return 3

    __index__ = __int__

    def __float__(self):
        return 3.0

    def __str__(self):
        return "fake-qt-value"

    def __or__(self, other):
        return Auto()

    __ror__ = __and__ = __rand__ = __or__

    def __mul__(self, other):
        return 3.0 * float(other)

    __rmul__ = __mul__

    def __add__(self, other):
        return 3.0 + float(other)

    __radd__ = __add__

    def __sub__(self, other):
        return 3.0 - float(other)

    def __rsub__(self, other):
        return float(other) - 3.0

    def __truediv__(self, other):
        return 3.0 / float(other)

    def __lt__(self, other):
        return float(other) > 3.0

    def __gt__(self, other):
        return float(other) < 3.0

    def __le__(self, other):
        return float(other) >= 3.0

    def __ge__(self, other):
        return float(other) <= 3.0

    def __iter__(self):
        return iter(())


class _Meta(type):
    """Class-level names (enum values, static methods) always exist."""

    def __getattr__(cls, name):
        if name.startswith("__"):
            raise AttributeError(name)
        value = Auto()
        object.__setattr__(value, "_qt_path", f"{qt_class_name(cls)}.{name}")
        type.__setattr__(cls, name, value)
        return value

    def __call__(cls, *args, **kwargs):
        if (cls.__module__ or "").startswith("PyQt5."):
            note_call(cls.__name__, args, kwargs)      # a Qt class made directly
        return super().__call__(*args, **kwargs)


class FakeObject(Auto, metaclass=_Meta):
    pass


class BoundSignal:
    def __init__(self, name="", types=()):
        self._slots = []
        self._signal_name = name
        self._signal_types = types

    def connect(self, slot):
        if not (callable(slot) or isinstance(slot, BoundSignal)):
            raise TypeError(f"signal {self._signal_name}: connect() needs something callable")
        self._slots.append(slot)

    def disconnect(self, slot=None):
        self._slots = [s for s in self._slots if slot is not None and s is not slot]

    def emit(self, *args):
        if len(args) != len(self._signal_types):
            raise TypeError(f"signal {self._signal_name}: {len(self._signal_types)} value(s) declared, "
                            f"{len(args)} emitted")
        for value, wanted in zip(args, self._signal_types):
            accepted = (int, float) if wanted is float else wanted
            if wanted is not object and not isinstance(value, accepted):
                raise TypeError(f"signal {self._signal_name}: declared {wanted.__name__}, "
                                f"got {type(value).__name__}")
        for slot in list(self._slots):
            if isinstance(slot, BoundSignal):
                slot.emit(*args)
                continue
            try:
                parameters = inspect.signature(slot).parameters.values()
            except (TypeError, ValueError):
                slot(*args)
                continue
            if any(p.kind == p.VAR_POSITIONAL for p in parameters):
                slot(*args)
            else:
                room = sum(1 for p in parameters if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD))
                slot(*args[:room])


class pyqtSignal:
    """Signals declared on the application's own classes really work."""

    def __init__(self, *types):
        self._declared_types = types
        self._plain_name = ""
        self._slot_name = ""

    def __set_name__(self, owner, name):
        self._plain_name = f"{owner.__name__}.{name}"
        self._slot_name = "_bound_signal_" + name

    def __get__(self, instance, owner):
        if instance is None:
            return self
        bound = instance.__dict__.get(self._slot_name)
        if bound is None:
            bound = BoundSignal(self._plain_name, self._declared_types)
            instance.__dict__[self._slot_name] = bound
        return bound


def module_getattr(namespace):
    """PEP 562 hook: any Qt class that was not written out becomes a generic one."""

    def __getattr__(name):
        if name.startswith("__"):
            raise AttributeError(name)
        cls = _Meta(name, (FakeObject,), {"__module__": namespace["__name__"]})
        namespace[name] = cls
        return cls

    return __getattr__
