"""Visual theme, icons and platform integration for the desktop application."""

from __future__ import annotations

import ctypes
import sys
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QColor, QFont, QGuiApplication, QIcon, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QStyleFactory


RESOURCES = Path(__file__).with_name("resources")
APP_ID = "TerraBlender.Desktop"

COLORS = {
    "window": "#16191d",
    "panel": "#1c2025",
    "raised": "#242930",
    "input": "#13161a",
    "hover": "#2c323a",
    "pressed": "#343b44",
    "border": "#2e343c",
    "border_strong": "#3c444e",
    "text": "#e4e8ec",
    "muted": "#98a3ae",
    "faint": "#6c7783",
    "accent": "#4fb488",
    "accent_hover": "#63c79a",
    "accent_ink": "#0d241b",
    "accent_soft": "#1f3b31",
    "warning": "#e8a54b",
    "warning_soft": "#3a2d18",
    "danger": "#e5696a",
}


def stylesheet(c=COLORS) -> str:
    return f"""
* {{ outline: 0; }}
QMainWindow, QDialog {{ background: {c['window']}; }}
QWidget {{ color: {c['text']}; }}
QToolTip {{ background: {c['raised']}; color: {c['text']}; border: 1px solid {c['border_strong']};
    padding: 5px 7px; border-radius: 4px; }}
QLabel[role="muted"] {{ color: {c['muted']}; }}
QLabel[role="faint"] {{ color: {c['faint']}; }}
QLabel[role="heading"] {{ font-weight: 600; }}
QLabel[role="title"] {{ font-size: 20pt; font-weight: 600; }}
QLabel[role="section"] {{ color: {c['muted']}; font-size: 8pt; font-weight: 600; letter-spacing: 0.6px; }}

QMenuBar {{ background: {c['window']}; border-bottom: 1px solid {c['border']}; padding: 2px 4px; }}
QMenuBar::item {{ padding: 5px 10px; border-radius: 4px; background: transparent; }}
QMenuBar::item:selected {{ background: {c['hover']}; }}
QMenu {{ background: {c['raised']}; border: 1px solid {c['border_strong']}; border-radius: 6px; padding: 4px; }}
QMenu::item {{ padding: 6px 26px 6px 10px; border-radius: 4px; }}
QMenu::item:selected {{ background: {c['hover']}; }}
QMenu::item:disabled {{ color: {c['faint']}; }}
QMenu::separator {{ height: 1px; background: {c['border']}; margin: 4px 6px; }}
QMenu::icon {{ padding-left: 8px; }}

QToolBar {{ background: {c['window']}; border: 0; border-bottom: 1px solid {c['border']}; padding: 4px 8px; spacing: 2px; }}
QToolBar::separator {{ width: 1px; background: {c['border']}; margin: 6px 6px; }}
QToolButton {{ background: transparent; border: 1px solid transparent; border-radius: 5px; padding: 4px 7px; }}
QToolButton:hover {{ background: {c['hover']}; border-color: {c['border']}; }}
QToolButton:pressed, QToolButton:checked {{ background: {c['pressed']}; border-color: {c['border_strong']}; }}
QToolButton:disabled {{ color: {c['faint']}; }}
QToolButton[popupMode="1"] {{ padding-right: 16px; }}
QToolButton::menu-button {{ border: 0; width: 14px; }}
QToolButton#primaryTool {{ background: {c['accent']}; color: {c['accent_ink']}; font-weight: 600; }}
QToolButton#primaryTool:hover {{ background: {c['accent_hover']}; }}
QToolButton#primaryTool:disabled {{ background: {c['raised']}; color: {c['faint']}; }}

QPushButton {{ background: {c['raised']}; border: 1px solid {c['border_strong']}; border-radius: 5px;
    padding: 5px 12px; min-height: 18px; }}
QPushButton:hover {{ background: {c['hover']}; }}
QPushButton:pressed {{ background: {c['pressed']}; }}
QPushButton:disabled {{ color: {c['faint']}; background: {c['panel']}; border-color: {c['border']}; }}
QPushButton:default, QPushButton[primary="true"] {{ background: {c['accent']}; color: {c['accent_ink']};
    border-color: {c['accent']}; font-weight: 600; }}
QPushButton:default:hover, QPushButton[primary="true"]:hover {{ background: {c['accent_hover']}; }}
QPushButton[primary="true"]:disabled {{ background: {c['raised']}; color: {c['faint']}; border-color: {c['border']}; }}
QPushButton[flat="true"] {{ background: transparent; border-color: transparent; }}
QPushButton[flat="true"]:hover {{ background: {c['hover']}; }}
QPushButton::menu-indicator {{ subcontrol-position: right center; right: 6px; }}

QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextBrowser {{
    background: {c['input']}; border: 1px solid {c['border_strong']}; border-radius: 5px;
    padding: 4px 8px; selection-background-color: {c['accent_soft']}; selection-color: {c['text']}; }}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus, QPlainTextEdit:focus {{
    border-color: {c['accent']}; }}
QLineEdit:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QComboBox:disabled {{ color: {c['faint']}; }}
QComboBox {{ padding-right: 2px; min-height: 18px; }}
QComboBox::down-arrow {{ image: url("{(RESOURCES / 'icons' / 'chevron.svg').as_posix()}"); width: 13px; height: 13px; }}
QComboBox:hover {{ border-color: {c['faint']}; }}
QComboBox::drop-down {{ border: 0; width: 22px; }}
QComboBox QAbstractItemView {{ background: {c['raised']}; border: 1px solid {c['border_strong']};
    selection-background-color: {c['hover']}; padding: 3px; outline: 0; }}
QSpinBox::up-button, QDoubleSpinBox::up-button, QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 16px; border: 0; background: transparent; }}
QCheckBox {{ spacing: 7px; }}
QPushButton#toggle:checked {{ background: {c['accent_soft']}; border-color: {c['accent']}; color: {c['accent_hover']};
    font-weight: 600; }}

QDockWidget {{ titlebar-close-icon: none; }}
QDockWidget::title {{ background: {c['panel']}; padding: 7px 10px; border-bottom: 1px solid {c['border']}; }}
QFrame#panel, QFrame#viewPanel {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 8px; }}
QFrame#panelHeader {{ background: transparent; border: 0; border-bottom: 1px solid {c['border']};
    border-top-left-radius: 8px; border-top-right-radius: 8px; }}
QFrame#card {{ background: {c['raised']}; border: 1px solid {c['accent']}; border-radius: 6px; }}
QFrame#notice {{ background: {c['warning_soft']}; border: 1px solid #5c4521; border-radius: 6px; }}
QFrame#welcomeCard {{ background: {c['panel']}; border: 1px solid {c['border']}; border-radius: 12px; }}
QFrame#separator {{ background: {c['border']}; max-height: 1px; border: 0; }}

QTreeWidget, QTableWidget, QListWidget {{ background: {c['panel']}; border: 0; alternate-background-color: #1f2328;
    selection-background-color: {c['accent_soft']}; selection-color: {c['text']}; }}
QTreeWidget::item, QListWidget::item {{ padding: 4px 2px; border: 0; }}
QTreeWidget::item:hover, QListWidget::item:hover, QTableWidget::item:hover {{ background: {c['raised']}; }}
QTreeWidget::item:selected, QListWidget::item:selected, QTableWidget::item:selected {{ background: {c['accent_soft']}; }}
QListWidget#recent::item {{ padding: 8px 10px; border-radius: 6px; }}
QTableWidget {{ gridline-color: transparent; }}
QHeaderView::section {{ background: {c['panel']}; color: {c['muted']}; border: 0;
    border-bottom: 1px solid {c['border']}; padding: 5px 8px; font-weight: 600; }}
QTableCornerButton::section {{ background: {c['panel']}; border: 0; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 2px; }}
QScrollBar::handle {{ background: {c['border_strong']}; border-radius: 3px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {c['faint']}; }}
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page {{ width: 0; height: 0; background: none; }}
QSplitter::handle {{ background: {c['window']}; }}
QSplitter::handle:horizontal {{ width: 6px; }}
QSplitter::handle:vertical {{ height: 6px; }}
QMainWindow::separator {{ background: {c['window']}; width: 6px; height: 6px; }}
QStatusBar {{ background: {c['window']}; color: {c['muted']}; border-top: 1px solid {c['border']}; }}
QStatusBar::item {{ border: 0; }}
QLabel#badge {{ background: {c['raised']}; border: 1px solid {c['border']}; border-radius: 9px;
    padding: 1px 8px; color: {c['muted']}; }}
QGroupBox {{ border: 1px solid {c['border']}; border-radius: 8px; margin-top: 14px; padding: 12px 10px 8px 10px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px; color: {c['muted']}; font-weight: 600; }}
QProgressBar {{ background: {c['input']}; border: 1px solid {c['border']}; border-radius: 4px; text-align: center; height: 8px; }}
QProgressBar::chunk {{ background: {c['accent']}; border-radius: 3px; }}
QDialogButtonBox QPushButton {{ min-width: 76px; }}
"""


def interface_font() -> QFont:
    families = ["Segoe UI Variable Text", "Segoe UI", "Inter", "Cantarell", "Noto Sans", "Helvetica Neue", "Arial"]
    font = QFont()
    font.setFamilies(families)
    font.setPointSizeF(9.5 if sys.platform != "win32" else 9.0)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


def palette(c=COLORS) -> QPalette:
    colors = QPalette()
    roles = {
        QPalette.ColorRole.Window: c["window"], QPalette.ColorRole.WindowText: c["text"],
        QPalette.ColorRole.Base: c["input"], QPalette.ColorRole.AlternateBase: c["panel"],
        QPalette.ColorRole.ToolTipBase: c["raised"], QPalette.ColorRole.ToolTipText: c["text"],
        QPalette.ColorRole.Text: c["text"], QPalette.ColorRole.Button: c["raised"],
        QPalette.ColorRole.ButtonText: c["text"], QPalette.ColorRole.Highlight: c["accent"],
        QPalette.ColorRole.HighlightedText: c["accent_ink"], QPalette.ColorRole.Link: c["accent_hover"],
        QPalette.ColorRole.PlaceholderText: c["faint"], QPalette.ColorRole.Mid: c["border"],
        QPalette.ColorRole.Dark: c["window"], QPalette.ColorRole.Light: c["hover"],
    }
    for role, color in roles.items():
        colors.setColor(role, QColor(color))
    for role in (QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText, QPalette.ColorRole.WindowText):
        colors.setColor(QPalette.ColorGroup.Disabled, role, QColor(c["faint"]))
    return colors


@lru_cache(maxsize=None)
def icon(name: str, accent: bool = False) -> QIcon:
    path = RESOURCES / "icons" / f"{name}{'-accent' if accent else ''}.svg"
    return QIcon(str(path)) if path.is_file() else QIcon()


@lru_cache(maxsize=1)
def app_icon() -> QIcon:
    result = QIcon()
    ico = RESOURCES / "terrablender.ico"
    if ico.is_file():
        result.addFile(str(ico))
    svg = RESOURCES / "terrablender.svg"
    if svg.is_file():
        for size in (16, 24, 32, 48, 64, 128, 256):
            result.addFile(str(svg), QSize(size, size))
    return result


def swatch(color: str, size: int = 14) -> QIcon:
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(QColor(COLORS["border_strong"]))
    painter.setBrush(QColor(color))
    painter.drawRoundedRect(1, 1, size - 2, size - 2, 3, 3)
    painter.end()
    return QIcon(pixmap)


def dot(color: str, size: int = 10) -> QIcon:
    pixmap = QPixmap(size * 2, size * 2)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor(color))
    painter.drawEllipse(1, 1, size - 2, size - 2)
    painter.end()
    return QIcon(pixmap)


def prepare_process() -> None:
    """Settings that must be applied before QApplication exists."""
    if sys.platform == "win32":
        try:
            # Group taskbar entries under TerraBlender instead of python.exe.
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
        except (AttributeError, OSError):
            pass
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)


def apply(app: QApplication) -> None:
    app.setStyle(QStyleFactory.create("Fusion"))
    app.setPalette(palette())
    app.setFont(interface_font())
    app.setStyleSheet(stylesheet())
    app.setWindowIcon(app_icon())
    app.setApplicationDisplayName("TerraBlender")


def style_window(widget) -> None:
    """Use a dark Windows 11 title bar that matches the application chrome."""
    if sys.platform != "win32":
        return
    try:
        hwnd = int(widget.winId())
        dwm = ctypes.windll.dwmapi
        enabled = ctypes.c_int(1)
        # DWMWA_USE_IMMERSIVE_DARK_MODE (20; 19 on Windows 10 before 20H1).
        if dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(enabled), ctypes.sizeof(enabled)):
            dwm.DwmSetWindowAttribute(hwnd, 19, ctypes.byref(enabled), ctypes.sizeof(enabled))
        # DWMWA_CAPTION_COLOR (35) and DWMWA_BORDER_COLOR (34) use COLORREF (0x00BBGGRR); Windows 11 only.
        window = QColor(COLORS["window"])
        caption = ctypes.c_uint(window.red() | window.green() << 8 | window.blue() << 16)
        dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(caption), ctypes.sizeof(caption))
        border = QColor(COLORS["border"])
        edge = ctypes.c_uint(border.red() | border.green() << 8 | border.blue() << 16)
        dwm.DwmSetWindowAttribute(hwnd, 34, ctypes.byref(edge), ctypes.sizeof(edge))
    except (AttributeError, OSError, ValueError):
        pass
