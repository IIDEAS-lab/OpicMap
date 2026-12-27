"""Look of the interface, in a light and a dark theme.

The image is the subject, so everything around it stays quiet:

* images sit on a neutral gray, which does not tint the eye's judgment of the
  colors in a false-color map;
* panels are plain cards on a slightly different window color;
* one accent color, a blue-green near 490 nm - the part of the spectrum the
  melanopic response is most sensitive to - marks what is selected or active
  and the one button that is the next step.

Colors of standard controls (lists, edits, check boxes) come from the
palette, so Qt's "Fusion" style draws them itself. The style sheet only
shapes what the palette cannot: ribbon, tabs, cards, buttons and labels.

Other modules read a color as ``style.TEXT`` at the moment they need it; after
:func:`use` they get the one of the new theme.
"""
from __future__ import annotations

LIGHT, DARK = "light", "dark"

THEMES = {
    LIGHT: dict(
        SURROUND="#787878", WINDOW="#F4F5F7", SURFACE="#FFFFFF", ROW_ALT="#F8F9FA", BORDER="#D8DCE1",
        BORDER_STRONG="#B9BFC7", TEXT="#1B1F24", MUTED="#5E6672", DISABLED="#A0A6AE", ACCENT="#0F6B7A",
        FILL="#0F6B7A", FILL_HOVER="#0B5561", FILL_DISABLED="#AFC9CE", ON_FILL="#FFFFFF", ACCENT_SOFT="#E3F0F2",
        ACCENT_PRESSED="#CFE4E8", ACCENT_LINE="#9CC7CE", GUIDE_TEXT="#0B4852", GUIDE_LINE="#C5DEE2",
        BUTTON_OFF="#F0F1F3", TRACK="#E3E6EA", HANDLE_HOVER="#8E96A0", ERROR="#B3261E", WARNING="#7A4F00",
        WARNING_SOFT="#FFF4D6", WARNING_LINE="#EBD48E", OUTLINE_BASE="#F4F5F7"),
    DARK: dict(
        SURROUND="#303030", WINDOW="#191D22", SURFACE="#22272E", ROW_ALT="#272D35", BORDER="#363E48",
        BORDER_STRONG="#55606D", TEXT="#DDE2E8", MUTED="#9CA6B2", DISABLED="#616B77", ACCENT="#62C0CF",
        FILL="#13788A", FILL_HOVER="#1A8DA1", FILL_DISABLED="#2B454B", ON_FILL="#FFFFFF", ACCENT_SOFT="#20393F",
        ACCENT_PRESSED="#2B4D55", ACCENT_LINE="#3B7480", GUIDE_TEXT="#CBE7EC", GUIDE_LINE="#2D4F57",
        BUTTON_OFF="#1F242A", TRACK="#363E48", HANDLE_HOVER="#75818F", ERROR="#FF8A7A", WARNING="#EFC66D",
        WARNING_SOFT="#3A311B", WARNING_LINE="#5E5029", OUTLINE_BASE="#8492A4"),
}

FONT_FAMILY = "Segoe UI"
FONT_SIZE = 9

theme = LIGHT
# the colors of the theme in use; use() fills them in
SURROUND = WINDOW = SURFACE = ROW_ALT = BORDER = BORDER_STRONG = TEXT = MUTED = DISABLED = ACCENT = ""
FILL = FILL_HOVER = FILL_DISABLED = ON_FILL = ACCENT_SOFT = ACCENT_PRESSED = ACCENT_LINE = ""
GUIDE_TEXT = GUIDE_LINE = BUTTON_OFF = TRACK = HANDLE_HOVER = ERROR = WARNING = WARNING_SOFT = ""
WARNING_LINE = OUTLINE_BASE = ""


def use(name: str) -> None:
    """Choose the theme. Widgets that exist already have to be told by the window."""
    global theme
    theme = name if name in THEMES else LIGHT
    globals().update(THEMES[theme])


def is_dark() -> bool:
    return theme == DARK


use(LIGHT)


def apply(app, name: str) -> None:
    """Give the application the colors of a theme, and its font."""
    use(name)
    apply_palette(app)
    app.setStyleSheet(stylesheet())


def apply_palette(app) -> None:
    """Colors of the standard controls, and the font."""
    from .qt import QtGui

    roles = QtGui.QPalette
    palette = QtGui.QPalette()
    for role, color in (
        (roles.Window, WINDOW), (roles.WindowText, TEXT), (roles.Base, SURFACE), (roles.AlternateBase, ROW_ALT),
        (roles.Text, TEXT), (roles.Button, SURFACE), (roles.ButtonText, TEXT), (roles.Highlight, FILL),
        (roles.HighlightedText, ON_FILL), (roles.ToolTipBase, SURFACE), (roles.ToolTipText, TEXT),
        (roles.Link, ACCENT), (roles.Light, BORDER_STRONG), (roles.Midlight, BORDER), (roles.Mid, BORDER),
        (roles.Dark, BORDER_STRONG), (roles.Shadow, BORDER_STRONG), (roles.BrightText, ERROR),
        (roles.PlaceholderText, MUTED),
    ):
        palette.setColor(role, QtGui.QColor(color))
    for role in (roles.WindowText, roles.Text, roles.ButtonText):
        palette.setColor(roles.Disabled, role, QtGui.QColor(DISABLED))
    app.setPalette(palette)
    # Fusion draws the outline of these controls in a darker shade of "Window", which would
    # not show in a dark window. For them "Window" is only that outline, so it gets its own color.
    outlined = QtGui.QPalette(palette)
    outlined.setColor(roles.Window, QtGui.QColor(OUTLINE_BASE))
    for name in ("QCheckBox", "QRadioButton", "QLineEdit", "QComboBox", "QAbstractSpinBox"):
        app.setPalette(outlined, name)
    app.setFont(QtGui.QFont(FONT_FAMILY, FONT_SIZE))


def stylesheet() -> str:
    """The style sheet in the colors of the theme in use."""
    return f"""
QMainWindow, QDialog {{ background: {WINDOW}; }}
QToolTip {{ background: {SURFACE}; color: {TEXT}; border: 1px solid {BORDER_STRONG}; padding: 4px 6px; }}

QMenu {{ background: {SURFACE}; border: 1px solid {BORDER_STRONG}; padding: 4px 0; }}
QMenu::item {{ padding: 6px 28px 6px 24px; }}
QMenu::item:selected {{ background: {FILL}; color: {ON_FILL}; }}
QMenu::item:disabled {{ color: {DISABLED}; }}
QMenu::separator {{ height: 1px; background: {BORDER}; margin: 4px 10px; }}

QFrame#ribbon {{ background: {SURFACE}; border: 0; border-bottom: 1px solid {BORDER_STRONG}; }}
QFrame#ribbonLine {{ background: {BORDER}; border: 0; margin-top: 8px; margin-bottom: 8px; }}
QTabBar#ribbonTabs::tab {{ padding: 6px 14px 5px 14px; margin-right: 2px; color: {TEXT};
    border: 0; border-bottom: 3px solid transparent; }}
QTabBar#ribbonTabs::tab:selected {{ color: {ACCENT}; border-bottom: 3px solid {ACCENT}; }}
QTabBar#ribbonTabs::tab:hover {{ background: {ACCENT_SOFT}; }}
QToolButton {{ padding: 4px 6px; border: 1px solid transparent; border-radius: 4px; background: transparent; }}
QToolButton:hover {{ background: {ACCENT_SOFT}; }}
QToolButton:pressed {{ background: {ACCENT_PRESSED}; }}
QToolButton:checked {{ background: {ACCENT_SOFT}; border-color: {ACCENT_LINE}; }}
QToolButton:disabled {{ color: {DISABLED}; }}
QToolButton#lookButton {{ padding-right: 16px; color: {MUTED}; }}
QLabel[role="ribbon-group"] {{ color: {MUTED}; font-size: 8pt; }}

QPushButton {{ padding: 5px 14px; border: 1px solid {BORDER_STRONG}; border-radius: 4px; background: {SURFACE}; }}
QPushButton:hover {{ border-color: {ACCENT}; }}
QPushButton:pressed {{ background: {ACCENT_SOFT}; }}
QPushButton:checked {{ background: {FILL}; color: {ON_FILL}; border-color: {FILL}; }}
QPushButton:disabled {{ color: {DISABLED}; background: {BUTTON_OFF}; border-color: {BORDER}; }}
QPushButton[kind="primary"] {{ background: {FILL}; color: {ON_FILL}; border-color: {FILL}; padding: 7px 18px; }}
QPushButton[kind="primary"]:hover {{ background: {FILL_HOVER}; border-color: {FILL_HOVER}; }}
QPushButton[kind="primary"]:disabled {{ background: {FILL_DISABLED}; border-color: {FILL_DISABLED}; color: {ON_FILL}; }}
QPushButton[kind="quiet"] {{ border-color: transparent; background: transparent; color: {ACCENT};
    padding: 4px 8px; }}
QPushButton[kind="quiet"]:hover {{ background: {ACCENT_SOFT}; border-color: transparent; }}
QPushButton[kind="quiet"]:disabled {{ color: {DISABLED}; background: transparent; }}
QPushButton[kind="guide"] {{ border-color: {ACCENT_LINE}; background: transparent; color: {GUIDE_TEXT};
    padding: 6px 12px; }}
QPushButton[kind="guide"]:hover {{ background: {ACCENT_PRESSED}; border-color: {ACCENT}; }}
QPushButton[kind="chip"] {{ border: 1px solid {BORDER}; border-radius: 11px; padding: 3px 12px; color: {MUTED};
    background: {WINDOW}; }}
QPushButton[kind="chip"]:hover {{ border-color: {ACCENT}; color: {TEXT}; }}
QPushButton[kind="menu"] {{ padding-right: 26px; }}

QTabWidget::pane {{ border: 0; border-top: 1px solid {BORDER}; top: -1px; }}
QTabBar::tab {{ background: transparent; border: 0; border-bottom: 2px solid transparent; padding: 8px 10px;
    margin-right: 2px; color: {MUTED}; }}
QTabBar::tab:selected {{ color: {TEXT}; border-bottom: 2px solid {ACCENT}; }}
QTabBar::tab:hover {{ color: {TEXT}; }}
QTabBar::scroller {{ width: 44px; }}
QTabBar QToolButton {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 3px; padding: 0; }}
QTabBar QToolButton#tabClose {{ border: 0; background: transparent; }}

QToolButton#tabClose {{ padding: 0; border: 0; border-radius: 3px; background: transparent; }}
QToolButton#tabClose:hover {{ background: {BORDER}; }}

QPushButton#startCard {{ border: 1px solid {BORDER}; border-radius: 6px; background: {SURFACE}; padding: 0; }}
QPushButton#startCard:hover {{ border-color: {ACCENT}; background: {ACCENT_SOFT}; }}
QPushButton#startCard:focus {{ border-color: {ACCENT}; }}
QLabel[role="start-title"] {{ font-size: 11pt; font-weight: 600; background: transparent; }}
QLabel[role="start-text"] {{ color: {MUTED}; background: transparent; }}
QListWidget#pages {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; outline: 0;
    padding: 4px 0; }}
QListWidget#pages::item {{ border: 0; padding: 0 10px; }}
QListWidget#pages::item:selected {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}
QListWidget#pages::item:disabled {{ color: {MUTED}; }}

QTableWidget {{ background: {SURFACE}; alternate-background-color: {ROW_ALT}; border: 1px solid {BORDER};
    selection-background-color: {ACCENT_SOFT}; selection-color: {TEXT}; outline: 0; }}
QTableWidget::item {{ border: 0; padding: 3px 6px; }}
QTableWidget::item:selected {{ background: {ACCENT_SOFT}; color: {TEXT}; }}
QHeaderView::section {{ background: {SURFACE}; color: {MUTED}; border: 0; border-bottom: 1px solid {BORDER};
    padding: 6px 8px; }}

QPlainTextEdit {{ background: {SURFACE}; border: 1px solid {BORDER}; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {BORDER_STRONG}; border-radius: 4px; margin: 1px; }}
QScrollBar::handle:hover {{ background: {HANDLE_HOVER}; }}
QScrollBar::handle:vertical {{ min-height: 28px; }}
QScrollBar::handle:horizontal {{ min-width: 28px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea {{ border: 0; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}
QStatusBar {{ background: {SURFACE}; border-top: 1px solid {BORDER}; }}
QStatusBar::item {{ border: 0; }}
QProgressBar {{ border: 0; border-radius: 3px; background: {TRACK}; min-height: 6px; max-height: 6px; }}
QProgressBar::chunk {{ background: {FILL}; border-radius: 3px; }}
QSplitter::handle {{ background: {BORDER}; }}
QSplitter::handle:hover {{ background: {ACCENT}; }}
QSplitter::handle:horizontal {{ width: 1px; margin: 0 3px; }}
QSplitter::handle:vertical {{ height: 1px; margin: 3px 0; }}
QSplitter#sideSplit::handle:horizontal {{ margin: 8px 3px; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px; margin-top: 12px; padding-top: 8px;
    background: {SURFACE}; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {MUTED}; }}

QFrame#card {{ background: {SURFACE}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#guide {{ background: {ACCENT_SOFT}; border: 0; border-bottom: 1px solid {GUIDE_LINE}; }}
QFrame#notice {{ background: {WARNING_SOFT}; border: 1px solid {WARNING_LINE}; border-radius: 4px; }}
QLabel[role="guide"] {{ color: {GUIDE_TEXT}; }}
QLabel[role="notice"] {{ color: {WARNING}; }}
QLabel[role="card-title"] {{ font-weight: 600; }}
QLabel[role="section"] {{ font-size: 10pt; font-weight: 600; }}
QLabel[role="hint"] {{ color: {MUTED}; }}
QLabel[role="field"] {{ color: {MUTED}; }}
QLabel[role="error"] {{ color: {ERROR}; }}
QLabel[role="warning"] {{ color: {WARNING}; }}
QLabel[role="empty-title"] {{ font-size: 13pt; font-weight: 600; }}
QLabel[role="empty-text"] {{ color: {MUTED}; font-size: 10pt; }}
QLabel[role="stat-name"] {{ color: {MUTED}; font-size: 8pt; }}
QLabel[role="stat-value"] {{ font-size: 11pt; font-weight: 600; }}
QLabel[role="result"] {{ font-size: 11pt; font-weight: 600; }}
"""
