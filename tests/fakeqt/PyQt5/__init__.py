"""A stand-in for PyQt5, used only by tests/test_gui_logic.py.

It lets the interface code run without a display so that its own logic can be
tested: the wiring between menus, jobs, panels and dialogs, the names it uses
on its own objects, and what the dialogs read back. It does NOT check that Qt
is called correctly - for that, run ``python tests/selftest.py`` with the
real PyQt5.
"""
