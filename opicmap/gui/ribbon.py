"""The ribbon: tabs with groups of icon commands, like in Office or Autodesk programs.

Three looks, chosen by the user and remembered:

* ``expanded`` - large icons with their names under them and a title per group
* ``compact``  - one row of small icons with their names beside them
* ``tabs``     - only the tab names; a click on a tab shows its icons until a
  command has been chosen

When a window is too narrow for a tab, that tab leaves out the names (the
tooltips still have them). No icon ever disappears.
"""
from __future__ import annotations

from .qt import Qt, QtCore, QtWidgets, Signal
from .icons import icon

EXPANDED, COMPACT, TABS_ONLY = "expanded", "compact", "tabs"
LOOKS = (EXPANDED, COMPACT, TABS_ONLY)


class _Group(QtWidgets.QWidget):
    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self._button_row = QtWidgets.QHBoxLayout()
        self._button_row.setContentsMargins(0, 0, 0, 0)
        self._button_row.setSpacing(2)
        self._title_label = QtWidgets.QLabel(title)
        self._title_label.setProperty("role", "ribbon-group")
        self._title_label.setAlignment(Qt.AlignCenter)
        self._tool_buttons = []
        self._names_group = True
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(6, 4, 6, 3)
        layout.setSpacing(1)
        layout.addLayout(self._button_row, 1)
        layout.addWidget(self._title_label)

    def add(self, action, label: str) -> None:
        """``label`` may hold a line break; it is used under a large icon."""
        button = QtWidgets.QToolButton()
        button.setDefaultAction(action)
        button.setAutoRaise(True)
        button.setFocusPolicy(Qt.NoFocus)
        self._button_row.addWidget(button)
        self._tool_buttons.append((button, action, label))

    def show_look(self, look: str, names: bool) -> None:
        large = look == EXPANDED
        self._title_label.setVisible(large)
        self._names_group = large
        for button, action, label in self._tool_buttons:
            action.setIconText(label if large else label.replace("\n", " "))
            button.setIconSize(QtCore.QSize(32, 32) if large else QtCore.QSize(20, 20))
            if not names:
                button.setToolButtonStyle(Qt.ToolButtonIconOnly)
            else:
                button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon if large else Qt.ToolButtonTextBesideIcon)
            button.setMinimumSize(QtCore.QSize(58 if (large and names) else 0, 78 if (large and names) else 0))


    def wanted_height(self) -> int:
        height = max(max(int(button.sizeHint().height()), int(button.minimumHeight()))
                     for button, _action, _label in self._tool_buttons)
        return height + 7 + (int(self._title_label.sizeHint().height()) + 1 if self._names_group else 0)


class Ribbon(QtWidgets.QFrame):
    look_changed = Signal(str)
    page_changed = Signal(str)        # name of the tab that is open now

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ribbon")
        self._look = EXPANDED
        self._peeking = False         # icons shown for one command although only the tabs are wanted
        self._ribbon_pages = []       # (name, page, groups)

        self._tab_bar = QtWidgets.QTabBar()
        self._tab_bar.setObjectName("ribbonTabs")
        self._tab_bar.setDrawBase(False)
        self._tab_bar.setExpanding(False)
        self._tab_bar.setFocusPolicy(Qt.NoFocus)
        self._look_button = QtWidgets.QToolButton()
        self._look_button.setObjectName("lookButton")
        self._look_button.setIcon(icon("ribbon_large"))
        self._look_button.setText("Ribbon size")
        self._look_button.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self._look_button.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self._look_button.setToolTip("Large icons, small icons, or only the tab names")
        tab_row = QtWidgets.QHBoxLayout()
        tab_row.setContentsMargins(8, 2, 8, 0)
        tab_row.setSpacing(6)
        tab_row.addWidget(self._tab_bar, 1)
        tab_row.addWidget(self._look_button)

        self._page_stack = QtWidgets.QStackedWidget()
        self._page_stack.setObjectName("ribbonPages")
        self._page_stack.setMinimumWidth(1)     # a wide tab must not force the window to be wide
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(tab_row)
        layout.addWidget(self._page_stack)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self._tab_bar.currentChanged.connect(self._on_tab_changed)
        self._tab_bar.tabBarClicked.connect(self._on_tab_clicked)
        self._tab_bar.tabBarDoubleClicked.connect(lambda *_args: self._on_tab_double_clicked())

    # ------------------------------------------------------------------ building
    def add_page(self, name: str, groups) -> None:
        """``groups``: list of (title, [(action, label), ...])."""
        page = QtWidgets.QWidget()
        row = QtWidgets.QHBoxLayout(page)
        row.setContentsMargins(6, 0, 6, 0)
        row.setSpacing(0)
        made = []
        for index, (title, entries) in enumerate(groups):
            if index:
                line = QtWidgets.QFrame()
                line.setObjectName("ribbonLine")
                line.setFixedWidth(1)
                row.addWidget(line)
            group = _Group(title)
            for action, label in entries:
                group.add(action, label)
                action.triggered.connect(lambda *_args: self._end_peek())
            row.addWidget(group)
            made.append(group)
        row.addStretch(1)
        self._page_stack.addWidget(page)
        self._ribbon_pages.append((name, page, made))     # before addTab: that already announces the tab
        self._tab_bar.addTab(name)

    def set_look_menu(self, actions) -> None:
        menu = QtWidgets.QMenu(self._look_button)
        for action in actions:
            menu.addAction(action)
        self._look_button.setMenu(menu)

    # ------------------------------------------------------------------ use
    def look(self) -> str:
        return self._look

    def set_look(self, look: str) -> None:
        self._look = look if look in LOOKS else EXPANDED
        self._peeking = False
        self.refresh_theme()
        self._update_pages()
        self.look_changed.emit(self._look)

    def refresh_theme(self) -> None:
        names = {EXPANDED: "ribbon_large", COMPACT: "ribbon_small", TABS_ONLY: "ribbon_tabs"}
        self._look_button.setIcon(icon(names[self._look]))

    def page_name(self) -> str:
        index = int(self._tab_bar.currentIndex())
        return self._ribbon_pages[index][0] if 0 <= index < len(self._ribbon_pages) else ""

    def show_page(self, name: str) -> None:
        for index, entry in enumerate(self._ribbon_pages):
            if entry[0] == name:
                self._tab_bar.setCurrentIndex(index)

    def _on_tab_changed(self, index) -> None:
        self._page_stack.setCurrentIndex(int(index))
        self._update_pages()
        self.page_changed.emit(self.page_name())

    def _on_tab_clicked(self, index) -> None:
        if self._look == TABS_ONLY and int(index) >= 0:
            self._peeking = not (self._peeking and int(index) == int(self._tab_bar.currentIndex()))
            self._update_pages()

    def _on_tab_double_clicked(self) -> None:
        self.set_look(EXPANDED if self._look == TABS_ONLY else TABS_ONLY)

    def _end_peek(self) -> None:
        if self._peeking:
            self._peeking = False
            self._update_pages()

    def _update_pages(self) -> None:
        self._page_stack.setVisible(self._look != TABS_ONLY or self._peeking)
        look = COMPACT if self._look == COMPACT else EXPANDED
        for _name, page, groups in self._ribbon_pages:
            for group in groups:
                group.show_look(look, True)
            if int(page.sizeHint().width()) > int(self.width()) > 100:
                for group in groups:
                    group.show_look(look, False)
        # Hidden tabs do not report a new size to their layout, so the height is counted here.
        self._page_stack.setFixedHeight(max([group.wanted_height() for _name, _page, groups in self._ribbon_pages
                                             for group in groups] or [0]))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_pages()
