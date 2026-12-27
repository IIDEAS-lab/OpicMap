"""Image viewer with zoom, pan, pixel read-out and shapes that can be drawn and adjusted.

Mouse wheel zooms, dragging moves the image. With a drawing tool selected the
mouse draws a shape. A finished shape stays adjustable: dragging inside it
moves it, dragging one of its white squares changes its size, and the arrow
keys move it by one pixel (ten with Shift).

A view holds one shape (a mask) or, with ``many_shapes``, any number of
numbered ones (areas that are measured on a map). Shapes are
:class:`opicmap.core.shapes.Shape` objects in image pixels.
"""
from __future__ import annotations

import logging
from typing import List, Optional, Tuple

import numpy as np

from ..core import masking
from ..core.shapes import Shape
from . import style
from .qt import Qt, QtCore, QtGui, QtWidgets, Signal
from .widgets import to_qimage

log = logging.getLogger(__name__)

DRAG_TOOLS = ("rectangle", "ellipse", "circle2")
CLICK_TOOLS = ("circle3", "polygon")
TOOL_HINTS = {
    "rectangle": "Drag from one corner to the opposite corner.",
    "ellipse": "Drag a box; the ellipse is drawn inside it.",
    "circle2": "Drag along the diameter of the circle.",
    "circle3": "Click three points on the edge of the circle.",
    "polygon": "Click each corner. Double-click (or press Enter) to close the shape.",
}
LINE = "#FFD23F"
GRAB = 9.0           # screen pixels around a square in which the mouse takes hold of it
SMALLEST_DRAWN = 2.0


class ImageView(QtWidgets.QGraphicsView):
    hovered = Signal(float, float)   # image coordinates under the mouse; (-1, -1) outside the image
    shapes_changed = Signal()        # a shape was drawn, moved, changed or removed by the user
    shape_selected = Signal(int)     # which shape has the squares now; -1 for none
    tool_changed = Signal(str)       # active tool name, "" when none
    tool_message = Signal(str)       # explanation when a shape cannot be made

    def __init__(self, parent=None, many_shapes: bool = False):
        super().__init__(parent)
        self._graphics_scene = QtWidgets.QGraphicsScene(self)
        self.setScene(self._graphics_scene)
        self._pixmap_item = self._graphics_scene.addPixmap(QtGui.QPixmap())
        self._pixmap_item.setTransformationMode(Qt.SmoothTransformation)
        self.setRenderHint(QtGui.QPainter.Antialiasing, True)
        self.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, True)
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self.setTransformationAnchor(QtWidgets.QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QtWidgets.QGraphicsView.AnchorViewCenter)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.setAcceptDrops(False)          # files are dropped on the window, not into the picture
        self.setMinimumSize(200, 160)

        self._image_width = 0
        self._image_height = 0
        self._fit_mode = True
        self._active_tool = ""
        self._click_points: List[Tuple[float, float]] = []
        self._draft_items: list = []
        self._marker_items: list = []
        self._many_shapes = bool(many_shapes)
        self._shape_list: List[Shape] = []
        self._shape_items: list = []        # for each shape, the things drawn for it
        self._handle_items: list = []
        self._selected_shape = -1
        self._grab = None                   # (what, index of the square, start x, start y, shape before) while dragging
        self._press_position = None         # where the mouse went down beside all areas
        self._cursor_kind = ""

        self._shape_pen = self._make_pen(LINE, 2)
        self._shadow_pen = self._make_pen(QtGui.QColor(20, 24, 30, 170), 4)
        self._square_pen = self._make_pen("#1F2328", 1)
        # a mask tints what it keeps; an area must not change the colors of the map
        self._shape_brush = QtGui.QBrush(QtGui.QColor(255, 210, 63, 0 if many_shapes else 45))
        self.refresh_theme()

    @staticmethod
    def _make_pen(color, width: int):
        pen = QtGui.QPen(QtGui.QColor(color))
        pen.setWidth(int(width))
        pen.setCosmetic(True)               # same line width at every zoom level
        return pen

    def refresh_theme(self) -> None:
        self.set_ground(style.SURROUND)

    def set_ground(self, color: str) -> None:
        """The color around the image, which also shows through its transparent parts."""
        self.setBackgroundBrush(QtGui.QBrush(QtGui.QColor(color)))

    # ------------------------------------------------------------------ image
    def set_image(self, array: np.ndarray, keep_view: bool = False) -> None:
        """Show a ``uint8`` RGB (or gray / RGBA) array."""
        image = to_qimage(array)
        width, height = int(image.width()), int(image.height())
        same_size = (width, height) == (self._image_width, self._image_height)
        self._pixmap_item.setPixmap(QtGui.QPixmap.fromImage(image))
        self._image_width, self._image_height = width, height
        self._graphics_scene.setSceneRect(QtCore.QRectF(0.0, 0.0, float(width), float(height)))
        if not same_size and self._shape_list:
            self.set_shapes([])
            self.shapes_changed.emit()
        if not (keep_view and same_size):
            self._fit_mode = True
            self.fit_view()

    def has_image(self) -> bool:
        return self._image_width > 0 and self._image_height > 0

    def image_size(self) -> Tuple[int, int]:
        """(width, height)"""
        return self._image_width, self._image_height

    def fit_view(self) -> None:
        self._fit_mode = True
        if self.has_image():
            self.fitInView(self._graphics_scene.sceneRect(), Qt.KeepAspectRatio)

    def actual_size(self) -> None:
        self._fit_mode = False
        self.resetTransform()

    # ------------------------------------------------------------------ tools
    def set_tool(self, name: str) -> None:
        """Select a drawing tool by name, or "" to go back to moving the image."""
        name = name if name in DRAG_TOOLS + CLICK_TOOLS else ""
        if name and not self._many_shapes:
            self.clear_shape()              # one mask at a time: a new shape starts on a clean image
        self._discard_draft()
        self._active_tool = name
        if name:
            self.select_shape(-1)
            self.setDragMode(QtWidgets.QGraphicsView.NoDrag)
            self._show_cursor("draw")
            self.setFocus()
        else:
            self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
            self._show_cursor("")
        self.tool_changed.emit(name)

    def active_tool(self) -> str:
        return self._active_tool

    def _show_cursor(self, kind: str) -> None:
        if kind == self._cursor_kind:
            return
        self._cursor_kind = kind
        shapes = {"draw": Qt.CrossCursor, "move": Qt.SizeAllCursor, "pull": Qt.PointingHandCursor, "": Qt.OpenHandCursor}
        self.viewport().setCursor(shapes[kind])

    # ------------------------------------------------------------------ shapes
    def shapes(self) -> List[Shape]:
        return list(self._shape_list)

    def current_shape(self) -> Optional[Shape]:
        """The mask, or the area that is selected."""
        if self._many_shapes:
            return self._shape_list[self._selected_shape] if self._selected_shape >= 0 else None
        return self._shape_list[0] if self._shape_list else None

    def selected_index(self) -> int:
        return self._selected_shape

    def set_shapes(self, shapes, selected: int = -1) -> None:
        """Show these shapes (what a program does; no signal is sent)."""
        self._shape_list = list(shapes)
        self._selected_shape = int(selected) if 0 <= int(selected) < len(self._shape_list) else -1
        self._grab = None
        self._draw_shapes()

    def set_shape(self, kind: str, data) -> None:
        """Place a finished shape and select it (used by the drawing tools and by tests)."""
        shape = Shape.make(kind, data)
        shapes = self._shape_list + [shape] if self._many_shapes else [shape]
        self.set_shapes(shapes, len(shapes) - 1)
        self.shape_selected.emit(self._selected_shape)
        self.shapes_changed.emit()

    def select_shape(self, index: int) -> None:
        """Give one shape the squares to pull at (-1: none)."""
        index = int(index) if 0 <= int(index) < len(self._shape_list) else -1
        if index != self._selected_shape:
            self._selected_shape = index
            self._draw_handles()
            self.shape_selected.emit(index)

    def clear_shape(self) -> None:
        """Remove the mask, or the selected area."""
        self._discard_draft()
        index = self._selected_shape if self._many_shapes else (0 if self._shape_list else -1)
        if index < 0:
            return
        del self._shape_list[index]
        self.set_shapes(self._shape_list)
        self.shape_selected.emit(-1)
        self.shapes_changed.emit()

    def shape_mask(self, size: Optional[Tuple[int, int]] = None) -> Optional[np.ndarray]:
        """The current shape as a mask (255 inside, 0 outside).

        ``size`` is (height, width) of the mask. Without it the mask has the
        size of the image on screen. A large HDR image is shown reduced; give
        the size of the file to get a mask that fits the file exactly.
        """
        shape = self.current_shape()
        if shape is None or not self.has_image():
            return None
        if size is None:
            size = (self._image_height, self._image_width)
        height, width = int(size[0]), int(size[1])
        return shape.scaled(width / float(self._image_width), height / float(self._image_height)).mask((height, width))

    def _change_shape(self, shape: Shape) -> None:
        self._shape_list[self._selected_shape] = shape
        for item in self._shape_items[self._selected_shape]:
            self._graphics_scene.removeItem(item)
        self._shape_items[self._selected_shape] = self._draw_shape(shape, self._selected_shape)
        self._draw_handles()

    # ---------------------------------------------------------------- drawing
    def _outline(self, shape: Shape, pen, brush):
        scene = self._graphics_scene
        if shape.kind == "polygon":
            polygon = QtGui.QPolygonF([QtCore.QPointF(float(x), float(y)) for x, y in shape.data])
            return scene.addPolygon(polygon, pen, brush)
        x0, y0, x1, y1 = (float(value) for value in shape.bounds())
        rect = QtCore.QRectF(x0, y0, x1 - x0, y1 - y0)
        return scene.addRect(rect, pen, brush) if shape.kind == "rectangle" else scene.addEllipse(rect, pen, brush)

    def _draw_shape(self, shape: Shape, index: int) -> list:
        """The outline (light on dark, so that it shows on every color) and, for areas, the number."""
        clear = QtGui.QBrush(QtGui.QColor(0, 0, 0, 0))
        items = [self._outline(shape, self._shadow_pen, clear),
                 self._outline(shape, self._shape_pen, self._shape_brush)]
        if self._many_shapes:
            x, y = shape.center()
            badge = self._graphics_scene.addEllipse(QtCore.QRectF(-9.0, -9.0, 18.0, 18.0), self._square_pen,
                                                    QtGui.QBrush(QtGui.QColor("#FFFFFF")))
            badge.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
            badge.setPos(float(x), float(y))
            text = str(index + 1)
            font = QtGui.QFont(style.FONT_FAMILY, 8)
            font.setBold(True)
            size = QtGui.QFontMetrics(font)
            label = self._graphics_scene.addSimpleText(text, font)
            label.setParentItem(badge)
            label.setPos(-0.5 * int(size.horizontalAdvance(text)), -0.5 * int(size.height()))
            items.append(badge)             # the number belongs to the badge and goes with it
        return items

    def _draw_shapes(self) -> None:
        for items in self._shape_items:
            for item in items:
                self._graphics_scene.removeItem(item)
        self._shape_items = [self._draw_shape(shape, index) for index, shape in enumerate(self._shape_list)]
        self._draw_handles()

    def _draw_handles(self) -> None:
        for item in self._handle_items:
            self._graphics_scene.removeItem(item)
        self._handle_items = []
        if self._selected_shape < 0:
            return
        for x, y in self._shape_list[self._selected_shape].handles():
            self._handle_items.append(self._add_square(x, y, "#FFFFFF"))

    def _add_square(self, x: float, y: float, color: str):
        """A small square that keeps its size on screen at every zoom level."""
        square = self._graphics_scene.addRect(QtCore.QRectF(-4.5, -4.5, 9.0, 9.0), self._square_pen,
                                              QtGui.QBrush(QtGui.QColor(color)))
        square.setFlag(QtWidgets.QGraphicsItem.ItemIgnoresTransformations, True)
        square.setPos(float(x), float(y))
        return square

    def _discard_draft(self) -> None:
        for item in self._draft_items + self._marker_items:
            self._graphics_scene.removeItem(item)
        self._draft_items = []
        self._marker_items = []
        self._click_points = []

    def _replace_draft(self, kind: str, data) -> None:
        for item in self._draft_items:
            self._graphics_scene.removeItem(item)
        self._draft_items = []
        try:
            shape = Shape.make(kind, data)
        except ValueError:                  # two corners of a polygon: a line, drawn as a very thin triangle
            shape = Shape("polygon", tuple(data) + (data[0],))
        clear = QtGui.QBrush(QtGui.QColor(0, 0, 0, 0))
        self._draft_items = [self._outline(shape, self._shadow_pen, clear),
                             self._outline(shape, self._shape_pen, self._shape_brush)]

    def _draft_for(self, x: float, y: float) -> Optional[tuple]:
        """Shape description for the points clicked so far plus the mouse position."""
        points = self._click_points
        tool = self._active_tool
        if not points:
            return None
        if tool in ("rectangle", "ellipse"):
            return tool, (points[0][0], points[0][1], x, y)
        if tool == "circle2":
            return "circle", masking.circle_from_two_points(points[0], (x, y))
        if tool == "polygon":
            return "polygon", tuple(points) + ((x, y),)
        if tool == "circle3" and len(points) == 2:
            try:
                return "circle", masking.circle_from_three_points(points[0], points[1], (x, y))
            except masking.MaskError:
                return None
        return None

    def _finish_shape(self, x: float, y: float) -> None:
        tool = self._active_tool
        points = list(self._click_points)
        spec = None
        try:
            if tool in ("rectangle", "ellipse") and points:
                if abs(x - points[0][0]) >= SMALLEST_DRAWN and abs(y - points[0][1]) >= SMALLEST_DRAWN:
                    spec = (tool, (points[0][0], points[0][1], x, y))
            elif tool == "circle2" and points:
                circle = masking.circle_from_two_points(points[0], (x, y))
                if circle[2] >= SMALLEST_DRAWN:
                    spec = ("circle", circle)
            elif tool == "circle3" and len(points) >= 3:
                spec = ("circle", masking.circle_from_three_points(*points[:3]))
            elif tool == "polygon":
                corners = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]]
                if len(corners) >= 3:
                    spec = ("polygon", corners)
                else:
                    self.tool_message.emit("A polygon needs at least three corners.")
        except masking.MaskError as exc:
            self.tool_message.emit(str(exc))
        self._discard_draft()
        if spec is not None:
            self.set_tool_silently()
            self.set_shape(*spec)
            self.tool_changed.emit("")

    def set_tool_silently(self) -> None:
        """Back to moving the image, before the new shape is announced."""
        self._active_tool = ""
        self.setDragMode(QtWidgets.QGraphicsView.ScrollHandDrag)
        self._show_cursor("")

    # -------------------------------------------------------------- adjusting
    def _what_is_at(self, position, x: float, y: float) -> Optional[tuple]:
        """("pull", square) or ("move", shape) under the mouse, or None."""
        if self._selected_shape >= 0:
            nearest = None
            for index, (hx, hy) in enumerate(self._shape_list[self._selected_shape].handles()):
                spot = self.mapFromScene(QtCore.QPointF(float(hx), float(hy)))
                distance = max(abs(int(spot.x()) - int(position.x())), abs(int(spot.y()) - int(position.y())))
                if distance <= GRAB and (nearest is None or distance < nearest[0]):
                    nearest = (distance, index)
            if nearest is not None:
                return "pull", nearest[1]
            if self._shape_list[self._selected_shape].contains(x, y):
                return "move", self._selected_shape
        for index in reversed(range(len(self._shape_list))):
            if self._shape_list[index].contains(x, y):
                return "move", index
        return None

    def _drag_shape(self, x: float, y: float) -> None:
        what, index, start_x, start_y, before = self._grab
        if what == "pull":
            self._change_shape(before.with_handle(index, *self._clamp(x, y)))
        else:
            self._change_shape(before.moved(x - start_x, y - start_y, (self._image_width, self._image_height)))

    # ----------------------------------------------------------------- events
    @staticmethod
    def _event_position(event):
        return event.position().toPoint() if hasattr(event, "position") else event.pos()

    def _event_point(self, event) -> Tuple[float, float]:
        point = self.mapToScene(self._event_position(event))
        return float(point.x()), float(point.y())

    def _clamp(self, x: float, y: float) -> Tuple[float, float]:
        return min(max(x, 0.0), float(self._image_width)), min(max(y, 0.0), float(self._image_height))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        if self._fit_mode:
            self.fit_view()

    def wheelEvent(self, event):
        if not self.has_image():
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.25 if delta > 0 else 0.8
        zoom = self.transform().m11()
        if (factor > 1.0 and zoom > 40.0) or (factor < 1.0 and zoom < 0.02):
            return
        self._fit_mode = False
        self.scale(factor, factor)

    def mouseMoveEvent(self, event):
        x, y = self._event_point(event)
        if 0 <= x < self._image_width and 0 <= y < self._image_height:
            self.hovered.emit(x, y)
        else:
            self.hovered.emit(-1.0, -1.0)
        if self._active_tool:
            if self._click_points:
                draft = self._draft_for(*self._clamp(x, y))
                if draft is not None:
                    self._replace_draft(*draft)
        elif self._grab is not None:
            self._drag_shape(x, y)
            event.accept()
            return
        elif self._shape_list:
            found = self._what_is_at(self._event_position(event), x, y)
            self._show_cursor(found[0] if found is not None else "")
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event):
        tool = self._active_tool
        if tool and self.has_image():
            x, y = self._clamp(*self._event_point(event))
            if event.button() == Qt.LeftButton:
                if tool in DRAG_TOOLS:
                    self._click_points = [(x, y)]
                else:
                    self._click_points.append((x, y))
                    self._marker_items.append(self._add_square(x, y, LINE))
                    if tool == "circle3" and len(self._click_points) >= 3:
                        self._finish_shape(x, y)
                event.accept()
                return
            if event.button() == Qt.RightButton and tool == "polygon":
                self._finish_shape(x, y)
                event.accept()
                return
        elif self._shape_list and event.button() == Qt.LeftButton:
            x, y = self._event_point(event)
            found = self._what_is_at(self._event_position(event), x, y)
            if found is not None:
                what, index = found
                if what == "move":
                    self.select_shape(index)
                self._grab = (what, index, x, y, self._shape_list[self._selected_shape])
                self.setFocus()
                event.accept()
                return
            self._press_position = self._event_position(event)
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._active_tool in DRAG_TOOLS and self._click_points and event.button() == Qt.LeftButton:
            self._finish_shape(*self._clamp(*self._event_point(event)))
            event.accept()
            return
        if self._grab is not None:
            before, self._grab = self._grab[4], None
            if self._shape_list[self._selected_shape] != before:
                self.shapes_changed.emit()
            event.accept()
            return
        pressed, self._press_position = self._press_position, None
        if pressed is not None and self._many_shapes:
            here = self._event_position(event)
            if abs(int(here.x()) - int(pressed.x())) + abs(int(here.y()) - int(pressed.y())) <= 4:
                self.select_shape(-1)       # a click beside the areas; dragging only moves the image
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        if self._active_tool == "polygon":
            self._finish_shape(*self._clamp(*self._event_point(event)))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def nudge(self, dx: float, dy: float) -> None:
        """Move the selected shape a little (the arrow keys)."""
        if self._selected_shape < 0:
            return
        shape = self._shape_list[self._selected_shape]
        moved = shape.moved(float(dx), float(dy), (self._image_width, self._image_height))
        if moved != shape:
            self._change_shape(moved)
            self.shapes_changed.emit()

    def keyPressEvent(self, event):
        key = event.key()
        if self._active_tool:
            if key == Qt.Key_Escape:
                self.set_tool("")
                return
            if key in (Qt.Key_Return, Qt.Key_Enter) and self._active_tool == "polygon" and self._click_points:
                self._finish_shape(*self._click_points[-1])
                return
        elif self._selected_shape >= 0:
            step = 10.0 if event.modifiers() & Qt.ShiftModifier else 1.0
            for arrow, dx, dy in ((Qt.Key_Left, -1, 0), (Qt.Key_Right, 1, 0), (Qt.Key_Up, 0, -1), (Qt.Key_Down, 0, 1)):
                if key == arrow:
                    self.nudge(step * dx, step * dy)
                    return
            if key == Qt.Key_Delete:
                self.clear_shape()
                return
            if key == Qt.Key_Escape and self._many_shapes:
                self.select_shape(-1)
                return
        super().keyPressEvent(event)
